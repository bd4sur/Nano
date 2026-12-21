;; ============================================================================
;; 沙盒颗粒物理（Falling Sand）—— 人工生命合集 emergence.scm 的「流沙」页（库）
;;
;; 本文件原本是独立 App（app/fallingsand.scm）。2026-12-21 并入 app/emergence.scm
;; 后**降格为库**：不装定时器、不推屏、不管退出按钮；对外只有
;;   init（一次性初始化）/ tick（推进一步+输入+重绘）/ draw（整屏重绘）/
;;   budget（时间片）/ steps（已推进步数，诊断用）。
;;
;; 106×80 格的颗粒物理沙盒：沙 / 水 / 油 / 火 / 植物 / 酸 / 蒸汽 / 石，八种材质，
;; 触屏撒料与擦除，重力方向实时取自 (Imu.gravity_x, Imu.gravity_y)。物理内核见
;; app/lib/sand_core.scm。
;;
;; 版面全部由人工生命合集共用库 alife_layout.scm 约束：
;;   · 顶栏 = AL.TOP_H（与页签栏同高 = round(1.6 × 中号行高)），本页在顶栏里画
;;     材质按钮 / 重力方位箭头 / 活跃格数+单步耗时读数（栏内垂直居中）；
;;   · 内容区 = AL.CONT_Y .. AL.TAB_Y，106×80 网格按像素铺满内容区；
;;   · 底部材质面板贴内容区底边（TAB_Y 之上，不压页签栏）；
;;   · 退出按钮统一由外壳画在页签栏右端，本库不再画/不再消费返回键。
;;
;; 交互：
;;   · 在画面上按住拖动 = 撒当前材质；选「擦」时是擦除；
;;   · 点顶栏左侧材质方块 = 打开材质面板；点面板里的格子 = 选中并收起；
;;   · 点页签栏切换页面属于外壳输入，本库只看内容区/顶栏里的触摸。
;;
;; 解释器约束（manual.md + doc/AGENTS.md，逐条遵守）：
;;   算术恒二参数、没有一元取负、没有 let/list/map、`/` 与 `mod` 恒返回浮点
;;   （下标一律 Math.floor）、`'()` 是静态槽（长表只 push 一次）、块内只用 set!
;;   且临时量按“谁写谁读”分名（w_/h_/u_/c_/ga_/p_ 前缀）、运行期不造字符串（≤32
;;   字符会被驻留且永不释放）—— 数字一律用 10 个字模逐位贴。
;; ============================================================================

(native Gfx)
(native Math)
(native Touch)
(native Imu)
(native Diag)
(import S "app/lib/sand_core.scm")
(import AL "app/lib/alife_layout.scm")
(AL.ensure)

;; ---- 画布 / 设计基准（沿用合集共用版面：320x240 + 中号 12px）--------------
(define DW 320.0)
(define DH 240.0)
(define SW AL.SW)                ; 屏宽
(define SH AL.SH)                ; 屏高
(define SX 1.0)                  ; SW / 320
(define SY 1.0)                  ; SH / 240
(define SC 1.0)                  ; min(SX, SY)
(define KS 1.0)                  ; PM / 12（诊断用）
(define K AL.K)                  ; 设计 px → 屏幕 px 的厚度比例
(define PMW AL.PM)               ; 宿主语义中号字号（诊断用）
(define PM AL.PM)                ; 有效中号字号（极端字号下逐 px 收小，下限 8）
(define LH AL.LH)                ; 中号行高（现问宿主）
(define IH AL.IH)                ; 中号墨高

;; ---- 画布内网格（像素映射；init 时按 AL 内容区现算）----------------------
(define GX0 1)                   ; 网格左边界像素
(define GY0 AL.CONT_Y)           ; 网格上边界像素（内容区顶）
(define GW 318)                  ; 网格像素宽
(define GH AL.CONT_H)            ; 网格像素高（内容区高）
(define BORDER 1)                ; 左右边框像素宽
(define TAB_Y AL.TAB_Y)          ; 页签栏上沿；内容/面板不得越过

;; ---- 顶部 HUD（外壳顶栏；高度由 AL.TOP_H 统一给）---------------------------
(define BAR_H AL.CONT_Y)         ; 顶栏高 = AL.TOP_H
(define HUD_H AL.CONT_Y)         ; 顶部 HUD 带高（触屏落在这个带里不当撒料）
(define CH_H 16)                 ; 顶栏控件高度
(define CONT_Y 5)                ; 控件统一顶 y（栏内垂直居中；临时量）
(define MB_X 2)                  ; 材质按钮
(define MB_Y 5)
(define MB_W 32)
(define MB_H 16)
(define GA_X 36)                 ; 重力箭头
(define GA_Y 5)
(define GA_W 20)
(define GA_H 16)
(define IF_X 58)                 ; 读数条
(define IF_Y 5)
(define IF_W 110)
(define IF_H 16)

;; 读数条内部文字位置（按实测字宽现算）
(define IF_AX 59)                ; 「活」
(define IF_N1X 72)               ; 活跃格数 4 位数字槽
(define IF_SX 106)               ; 「步」
(define IF_N2X 120)              ; 耗时 4 位数字槽
(define IF_MSX 152)              ; 「ms」
(define IF_TY 7)                 ; 文字墨迹顶（在读数条内垂直居中）
(define DIGW 7)                  ; 单个数字步进宽（现测）
(define SLOT4 28)                ; 4 位数字槽宽

;; ---- 底部材质面板 -----------------------------------------------------------
(define PN_Y 170)
(define PN_H 44)
(define SLOT_W 32.0)             ; 单槽宽 = SW / 10
(define PN_PADT 6)               ; 面板上内边距
(define PN_SWH 16)               ; 色块高度
(define PN_GAP 4)                ; 色块与标签间距
(define PN_BOT 2)                ; 面板下内边距
(define PN_BAND_Y 196)           ; 标签行带顶
(define PN_TY 198)               ; 标签墨迹顶（行带内垂直居中）
(define CHARW 12)                ; 单个面板标签字宽（现测）

;; ---- 材质配色（索引 = 材质编号，见 sand_core.scm） -------------------------
(define CR (quote (10 226 44 92 255 58 150 196 122 26)))
(define CG (quote (11 196 96 70 150 176 240 206 126 28)))
(define CB (quote (18 120 200 46 44 72 60 218 138 34)))
;;                    空 沙 水 油 火 植 酸 蒸 石 墙

;; ---- 运行时状态 -------------------------------------------------------------
(define cur_mat 1)               ; 当前材质（默认沙）
(define palette_open 0)          ; 材质面板是否展开
(define prev_down 0)             ; 上一拍触屏电平（做按下沿判定）
(define last_cx -99)             ; 上一拍撒料的格坐标（做拖影插值）
(define last_cy -99)
(define touch_x 0)
(define touch_y 0)
(define step_ms 0)               ; 上一步物理耗时（界面读数）
(define t_begin 0)
(define imu_ok 0)                ; 姿态是否可用（决定重力箭头配色）

;; ---- 绘制用临时量 -----------------------------------------------------------
(define w_v 0)
(define w_x 0)
(define w_y 0)
(define w_i 0)
(define w_k 0)
(define w_x2 0)
(define w_y2 0)

;; draw_cell 专用（不碰 w_x2/w_y2，避免打断 draw_all 的双层循环）
(define c_v 0)
(define c_cx 0)
(define c_cy 0)
(define c_x 0)
(define c_y 0)
(define c_x2 0)
(define c_y2 0)
(define c_w 0)
(define c_h 0)

;; draw_gravity 专用
(define ga_cx 0)
(define ga_cy 0)
(define ga_r 7)
(define ga_dx 0)
(define ga_dy 0)

;; draw_hud 专用
(define h_swx 0)
(define h_swy 0)
(define h_sww 0)
(define h_swh 0)
(define h_tx0 0)
(define h_tx1 0)
(define h_ty0 0)
(define h_tyc 0)
(define h_ty2 0)

;; draw_palette 专用
(define p_x 0)
(define p_x2 0)
(define p_w 0)
(define p_swx 0)
(define p_swy 0)
(define p_sww 0)
(define p_swh 0)
(define p_lx 0)

;; ---- HUD 数字字模（运行期不造字符串，见文件头说明） -----------------------
(define DIGS (quote ("0" "1" "2" "3" "4" "5" "6" "7" "8" "9")))
(define h_v 0)
(define h_d 0)
(define h_p 0)
(define h_i 0)
(define h_x 0)

;; ---- 材质面板的标签与顺序 ---------------------------------------------------
(define MAT_ORDER (quote (1 2 3 4 5 6 7 8 0 9)))   ; 前 8 格材质；第 8 格=擦除(0)；第 9 格=清屏(9)
(define T_PEN (quote ("沙" "水" "油" "火" "植" "酸" "汽" "石" "擦" "清")))

;; =============================================================================
;; 版面度量与现算
;; =============================================================================

(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

;; 设计 px → 屏幕 px（边距/厚度用；0 仍为 0，其余下限 1）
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
(define metrics
  (lambda ()
    {
      (set! LH (line_h_of PM 15))
      (set! IH (ink_h_of PM 11))
    }))

;; 在 [y, y+h) 内按墨迹盒垂直居中 → draw_text_px 要的墨迹顶
(define vcen
  (lambda (y h)
    (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))

(define layout_calc
  (lambda ()
    (define ok 1)
    (define padx 1)
    (define g1 1)
    (define g2 1)
    (define g3 1)
    (define g4 1)
    (define w_act 12)
    (define w_step 12)
    (define w_ms 12)
    (define content 0)
    (define min_slot 1)
    {
      (set! KS (/ (+ 0.0 PM) 12.0))
      (set! K AL.K)
      (if (< K 0.05) (set! K 0.05) #f)
      (metrics)

      ;; 网格铺满内容区（左右各留边框，上下由 alife_layout 的顶栏/页签栏夹住）
      (set! BORDER (u 1))
      (set! GX0 BORDER)
      (set! GY0 AL.CONT_Y)
      (set! GW (- SW (* 2 BORDER)))
      (if (< GW 1) (set! GW 1) #f)
      (set! GH AL.CONT_H)
      (if (< GH 1) (set! GH 1) #f)
      (set! TAB_Y AL.TAB_Y)
      ;; 顶栏高度由合集外壳统一给（= round(1.6 × 中号行高)），本页只在其内居中摆控件
      (set! BAR_H AL.CONT_Y)
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! HUD_H BAR_H)
      (set! CH_H (min2 BAR_H (max2 (u 16) (+ IH (* 2 (u 2))))))
      (if (< CH_H 1) (set! CH_H 1) #f)
      (set! CONT_Y (Math.floor (/ (- BAR_H CH_H) 2.0)))

      (set! MB_X (u 2))
      (set! MB_W (max2 (u 32) (rnd (* CH_H 2.0))))
      (set! GA_W (max2 (u 20) (rnd (* CH_H 1.25))))
      (set! GA_X (+ (+ MB_X MB_W) (u 2)))
      (set! IF_X (+ (+ GA_X GA_W) (u 2)))
      (set! MB_Y CONT_Y)
      (set! MB_H CH_H)
      (set! GA_Y CONT_Y)
      (set! GA_H CH_H)
      (set! IF_Y CONT_Y)
      (set! IF_H CH_H)

      ;; 读数条内部：按现测字宽从左到右排，位置存入全局供每帧绘制
      (set! padx (max2 1 (u 1)))
      (set! g1 (max2 1 (u 1)))
      (set! g2 (max2 1 (u 6)))
      (set! g3 (max2 1 (u 2)))
      (set! g4 (max2 1 (u 4)))
      (set! w_act (rnd (tw "活")))
      (set! w_step (rnd (tw "步")))
      (set! w_ms (rnd (tw "ms")))
      (set! DIGW (max2 1 (rnd (tw "0"))))
      (set! SLOT4 (* 4 DIGW))
      (set! IF_AX (+ IF_X padx))
      (set! IF_N1X (+ (+ IF_AX w_act) g1))
      (set! IF_SX (+ (+ IF_N1X SLOT4) g2))
      (set! IF_N2X (+ (+ IF_SX w_step) g3))
      (set! IF_MSX (+ (+ IF_N2X SLOT4) g4))
      (set! content (+ (+ IF_MSX w_ms) padx))
      (set! IF_W (max2 (u 110) (- content IF_X)))
      (set! IF_TY (vcen IF_Y IF_H))

      ;; 底部材质面板：高度由内边距 + 色块 + 间距 + 标签行高 + 下内边距现算；
      ;; 贴内容区底边（页签栏上沿 TAB_Y 之上，不压页签栏）
      (set! PN_PADT (u 6))
      (set! PN_SWH (max2 1 (u 16)))
      (set! PN_GAP (u 4))
      (set! PN_BOT (u 2))
      (set! PN_H (+ (+ (+ (+ PN_PADT PN_SWH) PN_GAP) LH) PN_BOT))
      (set! PN_Y (- TAB_Y PN_H))
      (set! PN_BAND_Y (+ (+ (+ PN_Y PN_PADT) PN_SWH) PN_GAP))
      (set! PN_TY (vcen PN_BAND_Y LH))
      (set! SLOT_W (/ (+ 0.0 SW) 10.0))
      (set! CHARW (max2 1 (rnd (tw "沙"))))

      ;; 可行性：顶栏控件不出屏；面板放得进内容区；面板标签放得进槽
      (if (> (+ IF_X IF_W) (- SW (u 2))) (set! ok 0) #f)
      (if (> (+ BAR_H PN_H) TAB_Y) (set! ok 0) #f)
      (if (< PN_Y BAR_H) (set! ok 0) #f)
      (set! min_slot (Math.floor (/ (+ 0.0 SW) 10.0)))
      (if (< min_slot 1) (set! min_slot 1) #f)
      (if (> (+ CHARW (* 2 (u 2))) min_slot) (set! ok 0) #f)
      (if (< GW 1) (set! ok 0) #f)
      (if (< GH 1) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda ()
    {
      (display "[fallingsand] grid x=") (display GX0)
      (display " y=") (display GY0)
      (display " w=") (display GW)
      (display " h=") (display GH)
      (display " border=") (display BORDER)
      (display " top=") (display BAR_H)
      (display " tab=") (display TAB_Y)
      (display " sx=") (display (Math.to_fixed SX 3))
      (display " sy=") (display (Math.to_fixed SY 3))
      (display " sc=") (display (Math.to_fixed SC 3))
      (display " ks=") (display (Math.to_fixed KS 3))
      (display " k=") (display (Math.to_fixed K 3))
      (display " pmw=") (display PMW) (display " pm=") (display PM)
      (display " lh=") (display LH) (display " ih=") (display IH)
      (display " mb=") (display MB_X) (display ",") (display MB_Y)
      (display ",") (display MB_W) (display ",") (display MB_H)
      (display " ga=") (display GA_X) (display ",") (display GA_Y)
      (display ",") (display GA_W) (display ",") (display GA_H)
      (display " if=") (display IF_X) (display ",") (display IF_Y)
      (display ",") (display IF_W) (display ",") (display IF_H)
      (display " pn=") (display PN_Y) (display ",") (display PN_H)
      (display ",") (display SLOT_W) (display ",") (display PN_SWH)
      (newline)
      #t
    }))

(define layout_init
  (lambda ()
    (define done 0)
    {
      (set! SW AL.SW)
      (set! SH AL.SH)
      (set! SX (/ (+ 0.0 SW) DW))
      (set! SY (/ (+ 0.0 SH) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! K AL.K)
      (set! PMW (clampv (rnd AL.PM) 8 48))
      (set! PM PMW)
      (set! done 0)
      (while (== done 0)
        {
          (set! done (layout_calc))
          (if (== done 1)
              #f
              (if (> PM 8)
                  (set! PM (- PM 1))
                  (set! done 1)))
        })
      (diag_layout)
      #t
    }))

;; =============================================================================
;; 绘制基础
;; =============================================================================

(define draw_cell
  (lambda (k)
    (set! c_v (get_item S.g k))
    (set! c_cx (- (mod k S.PWW) 1))
    (set! c_cy (- (Math.floor (/ k S.PWW)) 1))
    (set! c_x (+ GX0 (Math.floor (/ (* c_cx GW) (+ 0.0 S.W)))))
    (set! c_y (+ GY0 (Math.floor (/ (* c_cy GH) (+ 0.0 S.H)))))
    (set! c_x2 (+ GX0 (Math.floor (/ (* (+ c_cx 1) GW) (+ 0.0 S.W)))))
    (set! c_y2 (+ GY0 (Math.floor (/ (* (+ c_cy 1) GH) (+ 0.0 S.H)))))
    (set! c_w (max2 1 (- c_x2 c_x)))
    (set! c_h (max2 1 (- c_y2 c_y)))
    (if (== c_v 4)
        ;; 火：按格子奇偶取两档橙色，看起来才像在抖
        (if (== (mod k 2) 0)
            (Gfx.fill_rect c_x c_y c_w c_h 255 170 40)
            (Gfx.fill_rect c_x c_y c_w c_h 255 120 30))
        (Gfx.fill_rect c_x c_y c_w c_h
                       (get_item CR c_v) (get_item CG c_v) (get_item CB c_v)))))

;; 整屏重绘（启动、清屏、面板收起、退出框关闭后）
(define draw_all
  (lambda ()
    (Gfx.fill_rect 0 GY0 SW GH 10 11 18)
    (set! w_y2 0)
    (while (< w_y2 S.H) {
      (set! w_x2 0)
      (while (< w_x2 S.W) {
        (set! w_k (S.gidx w_x2 w_y2))
        (if (> (get_item S.g w_k) 0) (draw_cell w_k) #f)
        (set! w_x2 (+ w_x2 1)) })
      (set! w_y2 (+ w_y2 1)) })
    ;; 世界边框（左右，仅内容区高度）
    (Gfx.fill_rect 0 GY0 BORDER GH 44 46 56)
    (Gfx.fill_rect (- SW BORDER) GY0 BORDER GH 44 46 56)
    (draw_hud)))

;; 增量重绘：只画内核标脏的格子
(define draw_dirty
  (lambda ()
    (set! w_i 0)
    (while (< w_i S.st_plen) {
      (draw_cell (get_item S.lp w_i))
      (set! w_i (+ w_i 1)) })
    (S.paint_done)))

;; 重画底部面板覆盖的那一段（面板收起后擦掉残影）
(define repaint_panel_area
  (lambda ()
    (set! w_y2 (Math.floor (/ (* (- PN_Y GY0) S.H) (+ 0.0 GH))))
    (if (< w_y2 0) (set! w_y2 0) #f)
    (if (> w_y2 (- S.H 1)) (set! w_y2 (- S.H 1)) #f)
    (while (< w_y2 S.H) {
      (set! w_x2 0)
      (while (< w_x2 S.W) {
        (set! w_k (S.gidx w_x2 w_y2))
        (if (> (get_item S.g w_k) 0)
            (draw_cell w_k)
            {
              (set! c_x (+ GX0 (Math.floor (/ (* w_x2 GW) (+ 0.0 S.W)))))
              (set! c_y (+ GY0 (Math.floor (/ (* w_y2 GH) (+ 0.0 S.H)))))
              (set! c_x2 (+ GX0 (Math.floor (/ (* (+ w_x2 1) GW) (+ 0.0 S.W)))))
              (set! c_y2 (+ GY0 (Math.floor (/ (* (+ w_y2 1) GH) (+ 0.0 S.H)))))
              (set! c_w (max2 1 (- c_x2 c_x)))
              (set! c_h (max2 1 (- c_y2 c_y)))
              (Gfx.fill_rect c_x c_y c_w c_h 10 11 18)
            })
        (set! w_x2 (+ w_x2 1)) })
      (set! w_y2 (+ w_y2 1)) })
    ;; 被面板盖住的左右边框也恢复（只到页签栏上沿）
    (Gfx.fill_rect 0 PN_Y BORDER (- TAB_Y PN_Y) 44 46 56)
    (Gfx.fill_rect (- SW BORDER) PN_Y BORDER (- TAB_Y PN_Y) 44 46 56)))

;; =============================================================================
;; HUD
;; =============================================================================

;; 无前导零的整数（逐位贴字模；位数固定 4，左侧留空）
(define draw_num
  (lambda (val x y r g b)
    (set! h_v val)
    (if (> h_v 9999) (set! h_v 9999) #f)
    (if (< h_v 0) (set! h_v 0) #f)
    (set! h_p (+ x SLOT4))
    (set! h_i 0)
    (while (< h_i 4) {
      (set! h_d (Math.floor (mod h_v 10)))
      ;; 高位留空（不留前导零）：h_v 已经数完就不画
      (if (and (== h_v 0) (> h_i 0))
          #f
          (Gfx.draw_text_px PM (get_item DIGS h_d) (- h_p DIGW) y r g b))
      (set! h_v (Math.floor (/ h_v 10)))
      (set! h_p (- h_p DIGW))
      (set! h_i (+ h_i 1)) })))

;; 重力方位箭头
(define draw_gravity
  (lambda ()
    (Gfx.fill_rect GA_X GA_Y GA_W GA_H 16 18 28)
    (Gfx.draw_rect GA_X GA_Y GA_W GA_H 60 64 82)
    ;; 圆心
    (set! ga_cx (+ GA_X (Math.floor (/ GA_W 2.0))))
    (set! ga_cy (+ GA_Y (Math.floor (/ GA_H 2.0))))
    (set! ga_r (max2 2 (- (Math.floor (/ (min2 GA_W GA_H) 2.0)) 1)))
    ;; 方向向量（与物理同向：屏幕 x 右、y 下）
    (set! ga_dx (Math.round (* ga_r (/ S.d_gx 9.8))))
    (set! ga_dy (Math.round (* ga_r (/ S.d_gy 9.8))))
    (Gfx.draw_line ga_cx ga_cy (+ ga_cx ga_dx) (+ ga_cy ga_dy) 120 220 140)
    (Gfx.fill_circle (+ ga_cx ga_dx) (+ ga_cy ga_dy)
                     (max2 1 (Math.round (/ ga_r 7.0))) 200 255 200)
    ;; 参考圈
    (Gfx.draw_circle ga_cx ga_cy ga_r 50 60 74)))

(define draw_hud
  (lambda ()
    ;; 顶栏底色（本页顶栏内摆材质按钮 / 重力箭头 / 读数条）
    (Gfx.fill_rect 0 0 SW BAR_H 10 11 18)
    ;; ① 材质按钮：填当前材质色 + 描边（色块在按钮内垂直居中）
    (Gfx.fill_rect MB_X MB_Y MB_W MB_H 16 18 28)
    (set! h_swx (+ MB_X (u 3)))
    (set! h_sww (max2 1 (- (- MB_W (u 3)) (u 10))))
    (set! h_swh (max2 1 (rnd (* MB_H 0.5))))
    (set! h_swy (+ MB_Y (Math.floor (/ (- MB_H h_swh) 2.0))))
    (Gfx.fill_rect h_swx h_swy h_sww h_swh
                   (get_item CR cur_mat) (get_item CG cur_mat) (get_item CB cur_mat))
    (Gfx.draw_rect MB_X MB_Y MB_W MB_H 90 96 116)
    ;; 右侧小三角 = “点这里可以展开材质面板”
    (set! h_tx1 (- (+ MB_X MB_W) (u 7)))
    (set! h_tx0 (- (+ MB_X MB_W) (u 9)))
    (set! h_tyc (+ MB_Y (Math.floor (/ MB_H 2.0))))
    (set! h_ty0 (- h_tyc (u 2)))
    (set! h_ty2 (+ h_tyc (u 2)))
    (Gfx.draw_line h_tx0 h_ty0 h_tx1 h_tyc 150 156 172)
    (Gfx.draw_line h_tx1 h_tyc h_tx0 h_ty2 150 156 172)
    (Gfx.draw_line h_tx0 h_ty0 h_tx1 h_ty0 150 156 172)
    ;; ② 重力箭头
    (draw_gravity)
    ;; ③ 读数条：活跃格数 + 单步毫秒（文字按墨迹盒在栏内垂直居中）
    (Gfx.fill_rect IF_X IF_Y IF_W IF_H 16 18 28)
    (Gfx.draw_text_px PM "活" IF_AX IF_TY 150 156 172)
    (draw_num S.st_pending IF_N1X IF_TY 150 220 180)
    (Gfx.draw_text_px PM "步" IF_SX IF_TY 150 156 172)
    (draw_num step_ms IF_N2X IF_TY 220 200 140)
    (Gfx.draw_text_px PM "ms" IF_MSX IF_TY 130 136 150)))

;; 材质面板
(define draw_palette
  (lambda ()
    (Gfx.fill_rect 0 PN_Y SW PN_H 22 24 34)
    (Gfx.fill_rect 0 PN_Y SW (u 1) 60 64 84)
    (set! w_i 0)
    (while (< w_i 10) {
      (set! p_x (Math.floor (/ (* w_i SW) 10.0)))
      (set! p_x2 (Math.floor (/ (* (+ w_i 1) SW) 10.0)))
      (set! p_w (- p_x2 p_x))
      (set! w_v (get_item MAT_ORDER w_i))
      ;; 槽底
      (Gfx.fill_rect p_x (+ PN_Y (u 2)) p_w (- PN_H (* 2 (u 2))) 30 32 44)
      ;; 色块（擦除/清屏格特殊画）
      (set! p_swh PN_SWH)
      (set! p_sww (max2 1 (- p_w (* 2 (u 6)))))
      (set! p_swx (+ p_x (Math.floor (/ (- p_w p_sww) 2.0))))
      (set! p_swy (+ PN_Y PN_PADT))
      (if (== w_i 8)
          {
            (Gfx.fill_rect p_swx p_swy p_sww p_swh 12 13 20)
            (Gfx.draw_line p_swx p_swy
                           (+ p_swx (- p_sww 1)) (+ p_swy (- p_swh 1)) 180 90 90)
            (Gfx.draw_line p_swx (+ p_swy (- p_swh 1))
                           (+ p_swx (- p_sww 1)) p_swy 180 90 90)
          }
          (if (== w_i 9)
              (Gfx.fill_rect p_swx p_swy p_sww p_swh 90 40 60)
              (Gfx.fill_rect p_swx p_swy p_sww p_swh
                             (get_item CR w_v) (get_item CG w_v) (get_item CB w_v))))
      ;; 选中高亮
      (if (and (== w_i 8) (== cur_mat 0))
          (Gfx.draw_rect (+ p_x (u 1)) (+ PN_Y (u 3))
                         (- p_w (* 2 (u 1))) (- PN_H (* 2 (u 3))) 240 240 240)
          #f)
      (if (and (< w_i 8) (== cur_mat w_v))
          (Gfx.draw_rect (+ p_x (u 1)) (+ PN_Y (u 3))
                         (- p_w (* 2 (u 1))) (- PN_H (* 2 (u 3))) 240 240 240)
          #f)
      ;; 标签（槽内水平居中，行带内按墨迹垂直居中）
      (set! p_lx (+ p_x (Math.floor (/ (- p_w CHARW) 2.0))))
      (Gfx.draw_text_px PM (get_item T_PEN w_i) p_lx PN_TY 210 214 226)
      (set! w_i (+ w_i 1)) })))

;; =============================================================================
;; 输入
;; =============================================================================

;; 触屏像素 → 网格坐标（返回 0 表示落在画布外）
(define pick_cell
  (lambda (px py)
    (set! w_x (Math.floor (/ (* (- px GX0) S.W) (+ 0.0 GW))))
    (set! w_y (Math.floor (/ (* (- py GY0) S.H) (+ 0.0 GH))))
    (if (< w_x 0) (set! w_x 0) #f)
    (if (> w_x (- S.W 1)) (set! w_x (- S.W 1)) #f)
    (if (< w_y 0) (set! w_y 0) #f)
    (if (> w_y (- S.H 1)) (set! w_y (- S.H 1)) #f)
    (if (and (>= px GX0) (< px (+ GX0 GW)))
        (if (and (>= py GY0) (< py (+ GY0 GH))) 1 0)
        0)))

;; 点按材质面板：返回 1 表示已处理（不撒料）
(define palette_tap
  (lambda (px py)
    (if (and (>= py PN_Y) (< py TAB_Y))
        {
          (set! w_i (Math.floor (/ (* px 10) (+ 0.0 SW))))
          (if (< w_i 0) (set! w_i 0) #f)
          (if (> w_i 9) (set! w_i 9) #f)
          (if (== w_i 9)
              {
                ;; 清屏
                (S.clear_all)
                (draw_all)
              }
              (set! cur_mat (get_item MAT_ORDER w_i)))
          (set! palette_open 0)
          (repaint_panel_area)
          (draw_hud)
          1
        }
        {
          ;; 面板外点按：收起面板（这一次不撒料）
          (set! palette_open 0)
          (repaint_panel_area)
          (draw_hud)
          1
        })))

;; 撒料（含拖动插值：上一拍与这一拍之间最多补一格，避免快速拖动画出虚线）
(define do_pour
  (lambda (px py)
    (if (== (pick_cell px py) 1)
        {
          (if (and (>= last_cx 0) (> (Math.abs (- w_x last_cx)) 1))
              (S.pour (Math.floor (/ (+ w_x last_cx) 2)) w_y cur_mat)
              #f)
          (if (and (>= last_cy 0) (> (Math.abs (- w_y last_cy)) 1))
              (S.pour w_x (Math.floor (/ (+ w_y last_cy) 2)) cur_mat)
              #f)
          (S.pour w_x w_y cur_mat)
          (set! last_cx w_x)
          (set! last_cy w_y)
        }
        #f)))

(define read_touch
  (lambda ()
    (set! touch_x (Touch.x))
    (set! touch_y (Touch.y))
    (if (Touch.is_pressed)
        {
          ;; 页签栏（>= TAB_Y）归外壳处理：这里只保持电平记账，不触发面板/撒料
          (if (>= touch_y TAB_Y)
              (set! prev_down 1)
              {
                (if (== prev_down 0)
                    {
                      ;; ---- 按下沿 ----
                      (set! last_cx -99)
                      (set! last_cy -99)
                      (if (== palette_open 1)
                          (palette_tap touch_x touch_y)
                          (if (and (and (>= touch_x MB_X) (< touch_x (+ MB_X MB_W)))
                                   (and (>= touch_y MB_Y) (< touch_y (+ MB_Y MB_H))))
                              {
                                (set! palette_open (- 1 palette_open))
                                (if (== palette_open 1)
                                    (draw_palette)
                                    {
                                      (repaint_panel_area)
                                      (draw_hud)
                                    })
                              }
                              #f))
                    }
                    #f)
                ;; ---- 按住拖动：撒料（HUD 带与面板不撒）----
                (if (== palette_open 0)
                    (if (>= touch_y HUD_H)
                        (do_pour touch_x touch_y)
                        #f)
                    #f)
                (set! prev_down 1)
              })
        }
        (set! prev_down 0))))

;; =============================================================================
;; 对外入口（外壳 App 只调 init / tick / draw / budget / steps）
;; =============================================================================

(define step_no 0)

;; 单帧时间片：本页一步最多处理 MAXPROC 个活跃格，给默认的 2 倍预算（宿主夹在 4 倍内）
(define budget 625000)

;; 一拍：姿态→重力、物理一步、输入（撒料/面板）→ 增量重绘 → 顶栏/面板
(define tick
  (lambda ()
    {
      ;; 姿态 → 重力方向（8 方位量化）
      (S.set_gravity (Imu.gravity_x) (Imu.gravity_y))

      ;; 物理一步（带耗时读数）
      (set! t_begin (Diag.ms))
      (S.step)
      (set! step_ms (- (Diag.ms) t_begin))
      (set! step_no (+ step_no 1))

      ;; 输入（撒料）→ 增量重绘 → HUD
      (read_touch)
      (draw_dirty)
      (draw_hud)
      (if (== palette_open 1) (draw_palette) #f)
    }))

;; 只重绘（切页回来 / 模态框关闭后的补帧，不改物理状态）
(define draw
  (lambda ()
    {
      (draw_all)
      (if (== palette_open 1) (draw_palette) #f)
    }))

;; 已推进的步数（诊断用，见 alife_gol.scm 的同名条目）
(define steps
  (lambda () step_no))

;; 一次性初始化（宿主启动时调一次，之后状态一直留在本模块里）
(define init
  (lambda ()
    {
      (layout_init)
      (set! prev_down 0)
      (set! last_cx -99)
      (set! last_cy -99)
      (set! imu_ok (if (Imu.is_available) 1 0))
      (S.scene_init)
      (draw)
    }))

;; ---- 启动：本模块作为库被 import 时**不做任何事**（不装定时器、不刷屏）------
