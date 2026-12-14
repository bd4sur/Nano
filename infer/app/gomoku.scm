;@id=gomoku
;@title=五子棋
;@version=2026-12-14
;; ============================================================================
;; 五子棋（Gomoku）—— Nano「灵机应用程序」Scheme App（AI 与人对弈）
;;
;; 玩法：15×15 棋盘，人执黑先行，AI 执白。点交叉点落子；AI 用
;;       「活三 / 冲四」棋形打分 + α-β（深度 2~4，迭代加深 + 700ms 预算）计算应手，
;;       并把**候选点分数热图**画在棋盘上（越红越热）。
;;
;; 分工（同 app/tetris.scm + app/lib/tetris_core.scm 的惯例）：
;;   · app/lib/gomoku_core.scm —— 纯逻辑：棋盘、棋形评分、增量局面评估、α-β 搜索；
;;   · 本文件 —— 布局、绘制、触屏交互、节拍。
;;
;; 交互（全部触屏，右侧面板是按钮区）：
;;   棋盘交叉点   —— 落子（只在你方回合、且该点为空时生效）
;;   新局 / 悔棋 / 热图 / 强度（深度 2~4）
;;   右上角「退出」—— 与硬 A/ESC 同一条通道（app/lib/exit.scm 的全局确认框）
;;
;; 界面口径：
;;   · 热图 = 当前**轮到你**这一方在每个候选空点落子所能形成的棋形分
;;     （活四/冲四/活三/眠三/活二，四方向叠加；取对数归一化后着色）。
;;   · 面板显示：轮到谁、搜索深度、AI 上一手耗时/节点数、局面评估分。
;;
;; ---- 分辨率 / 字号适配（2026-12-14）--------------------------------------
;; 早期版本按 **320×240 固定分辨率 + 固定 12px 字模** 写死了全部几何：顶栏 17、
;; 格距 CELL=13、第 0 列/行交叉点 (8,22)、棋盘线跨度 182、棋盘列宽 196、面板
;; 120 宽 @x200、按钮 114×20 @y92/116/140/164、面板行 22/38/54/70、忙块 34..78、
;; 页脚 188/206、底部提示 210/224、结果横幅 170×56 @(14,84)、棋子半径 5/4、
;; 热图 11×11、星位 3×3、最后一手 5×5、判定容差 0.62 格。现在改成 **以 320×240
;; 的版面比例为基准、由画布尺寸 + 宿主语义字号现算**（与 g2048 / bridge /
;; evolution / spectrogram 等同一口径）：
;;   · 顶栏高 = round(1.6 × 中号字行高)（下限：容得下右上角「退出」按钮），栏内
;;     标题与「退出」按钮一律按**墨迹盒**垂直居中（(EX.set_bar_h) 让 exit.scm 自己
;;     在栏内居中），底边一条 u(1) 分隔线；
;;   · 厚度量（外边距 6、两栏目间隙 4、面板内衬 4/2、星位 3、最后一手 0.385·格距）
;;     走 u(n) = max(1, round(n × K))，
;;     K = min(max(min(W/320, H/240), 中号px/12), H/240)（字号比分辨率大时控件跟着字长，
;;     但不比屏高比例更高；320×240 + 中号 12px 时 K = 1，逐项复现旧版面比例）；
;;   · 棋盘列宽 = 屏宽 − 面板宽 − u(4)；格距 CELL = floor(min(棋盘列宽, 可用高度)/15)
;;     —— 14 格 + 两侧各半格给棋子外扩，保证边缘棋子不被裁；棋盘在列内水平居中、
;;     在 [顶栏底, 底栏顶] 之间竖直居中（480×480 / 960×720 这类非 4:3 画布不会一侧
;;     空得离谱）；棋子半径 / 热图方块 / 星位 / 最后一手标记全部是 CELL 的定比；
;;   · 面板宽 = max(120×K, 内容实测所需)，上限 0.55×屏宽；放不下就把面板字号逐 px
;;     收小（下限 8px = 宿主最小字号）。面板各行（标签行 / 三行信息 / 四枚按钮 /
;;     两行页脚）由行高 PLH 现算，行内文字一律按墨迹盒居中；
;;   · 底栏两行提示 = 2×行高 + u(4)（字号放不下就收小），行内墨迹居中；结果横幅
;;     高 = 3.73×行高、宽 = 棋盘跨度 − 2×u(6)，居中于棋盘，两行文字墨迹居中；
;;   · 文字一律走**显式 px 接口**（draw_text_px / text_width_px / font_info_px /
;;     glyph_metrics），不再依赖 (Gfx.set_font) 的进程级单例，也不再按 12px 等宽
;;     步进估宽（换矢量字体后是比例字体，按字符数推算必然错位）。
;; 见 layout_init（启动一次；从后台/设置页回来时经 (EX.on_resume relayout) 再算一次）。
;;
;; 解释器约束（manual.md）：算术恒二参数、无一元取负、无 let/list/map、
;; cond 每子句单个表达式、块内不 define、'() 字面量是静态槽（本 App 的动态表
;; 都用 push/原地改，清空用 pop 到空）、break/continue 必须写裸符号。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Diag)
(native App)

(import G "app/lib/gomoku_core.scm")
(import EX "app/lib/exit.scm")

;; ---- 设计基准（改造前的固定值，只作为**比例来源**：320×240、中号 12px、
;;      行高 15、墨高 11、顶栏 17、格距 13、面板 120×223、按钮 114×20） --------
(define DW_BASE 320.0)
(define DH_BASE 240.0)

;; ---- 版面（下面的初值 = 320×240 + 中号 12px 那一档的结果；layout_init 现算）----
(define SW 320)                  ; 画布宽
(define SH 240)                  ; 画布高
(define K 1.0)                   ; 设计 px → 屏幕 px 的整体比例（厚度量）
(define SC 1.0)                  ; 纯分辨率比例 min(W/320, H/240)
(define PM 12)                   ; 中号字 px（宿主语义档位 1）
(define LHM 15)                  ; 中号行高
(define INKM 11)                 ; 中号墨迹高（「中」的基线上高 + 基线下深）
(define HDR_H 24)                ; 顶栏高 = round(1.6 × 中号行高)
(define BOT_H 34)                ; 底部提示带高 = 2 × 提示行高 + u(4)
(define LW 1)                    ; 线宽（格线 / 分隔线 / 顶栏底线）

;; 棋盘（CELL 是交叉点间距；SPAN 是 14 格的跨度）
(define CELL 12)
(define SPAN 168)
(define BX 14)                   ; 第 0 列交叉点 x
(define BY 31)                   ; 第 0 行交叉点 y
(define BD_W 196)                ; 棋盘列宽（右侧留白给棋子半径）
(define SRIM 5)                  ; 棋子亮环半径
(define SBODY 4)                 ; 棋子子身半径
(define HS 10) (define HHO 5)    ; 热图方块边长 / 半边长
(define LMS 5) (define LMO 2)    ; 最后一手标记边长 / 半边长
(define STSZ 3) (define SOPT 1)  ; 星位点边长 / 半边长

;; 右侧面板
(define PANEL_X 200)             ; 面板起点 x
(define PANEL_W 120)             ; 面板宽
(define PADP 4)                  ; 面板左右内衬
(define PFP 12)                  ; 面板字号（放不下时由 layout_init 逐 px 收小）
(define PLH 15)                  ; 面板行高（= PFP 的行高）
(define PINK 11)                 ; 面板墨迹高
(define P_ROW 16)                ; 面板行距（= PLH + u(1)）
(define P_LAB 27)                ; 标签行「轮到你」盒顶
(define P_I0 44) (define P_I1 60) (define P_I2 76)   ; 三行信息盒顶
(define BZ_Y 42) (define BZ_H 52)                    ; 「AI 思考中」高亮块
(define BTN_X 202) (define BTN_W 114) (define BTN_H 20)
(define BTN_Y0 98) (define BTN_DY 24)                ; 四枚按钮（一列）
(define P_BTX 12) (define P_BINK 11)                 ; 按钮标签字号 / 墨迹高
(define P_F0 196) (define P_F1 212)                  ; 两行页脚盒顶
(define P_BOT 227) (define P_NEED_W 0)               ; 面板内容底 / 内容所需宽

;; 底部两行提示
(define HNT_F 12) (define HNT_LH 15) (define HNT_INK 11)
(define HNT_Y1 208) (define HNT_Y2 223)              ; 两行的盒顶

;; 结果横幅（居中于棋盘）
(define BR_X 20) (define BR_Y 84) (define BR_W 156) (define BR_H 56)
(define BR_F 12) (define BR_LH 15) (define BR_INK 11) (define BR_ROW 20)
(define BR_T1 96) (define BR_T2 116)                 ; 两行文字的墨迹顶

;; 配色
(define C_HDR_R 18) (define C_HDR_G 22) (define C_HDR_B 31)
(define C_BOARD_R 24) (define C_BOARD_G 30) (define C_BOARD_B 42)
(define C_PANEL_R 14) (define C_PANEL_G 16) (define C_PANEL_B 22)
(define C_GRID_R 62) (define C_GRID_G 76) (define C_GRID_B 100)
(define C_BTN_R 44) (define C_BTN_G 48) (define C_BTN_B 62)
(define C_BTN_ON_R 30) (define C_BTN_ON_G 96) (define C_BTN_ON_B 120)

;; ---- 对局状态 ------------------------------------------------------------
(define human 1)        ; 人执黑
(define ai 2)           ; AI 执白
(define side 1)         ; 轮到谁
(define over 0)         ; 是否终局
(define winner 0)       ; 0 无 / 1 黑胜 / 2 白胜 / 3 和棋
(define depth 4)        ; AI 搜索深度（2~4，可切换）
(define budget 700)     ; AI 每手时间预算（ms）
(define showheat 1)     ; 是否显示候选点热图
(define thinkms 0)      ; AI 上一手耗时
(define thinkn 0)       ; AI 上一手搜索节点数
(define evalv 0)        ; AI 对上一手后局面的评估
(define nmove 0)        ; 已走手数
(define dirty 1)        ; 需要重绘
(define busy 0)         ; 正在思考（绘制用）

;; 历史（原地表：每手 push x, y, pl）
(define hist '())
(define hlen 0)

;; 触屏采样
(define tp 0) (define tr 0)
(define px0 0) (define py0 0)
(define pressed 0)
(define hitx 0) (define hity 0) (define hitc 0) (define hitr 0)
(define tcx 0) (define tcy 0)
(define _timer 0)

;; 绘制临时量
(define dr 0) (define dc 0) (define dx 0) (define dy 0) (define dv 0)
(define hr 0) (define hg 0) (define hb 0)

;; ============================================================================
;; 版面工具：设计 px → 屏幕 px、宿主字模度量、墨迹盒居中
;; ============================================================================
;; 解释器没有 min/max/let；算术恒二元。
(define mini (lambda (a b) (if (< a b) a b)))
(define maxi (lambda (a b) (if (> a b) a b)))
(define rint (lambda (x) (Math.round x)))

;; 设计 px → 屏幕 px（厚度/间距/内衬/半径/线宽；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (maxi (rint (* (* 1.0 n) K)) 1))))

;; 文字宽度：交宿主按**该字号**实测（非基准档位下宿主可能切到比例字体）
(define twp (lambda (px s) (Gfx.text_width_px px s)))

;; 字模度量：行高 / 墨高（墨高 = CJK「中」的基线上高 + 基线下深）
(define line_h_of
  (lambda (px fb)
    {
      (define fi (Gfx.font_info_px px))
      (if (list? fi) (maxi (rint (get_item fi 2)) 1) fb)
    }))
(define ink_h_of
  (lambda (px fb)
    {
      (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; 20013 = U+4E2D「中」
      (if (list? gm) (maxi (rint (+ (get_item gm 1) (get_item gm 2))) 1) fb)
    }))

;; 中号字在 [y, y+h) 里垂直居中后的**墨迹顶**
(define vcenm (lambda (y h) (+ y (Math.floor (/ (- h INKM) 2.0)))))
;; 任意字号在盒里垂直居中后的墨迹顶（ih = 该字号的墨迹高）
(define vcen_k
  (lambda (y h ih) (+ y (Math.floor (/ (- h ih) 2.0)))))

;; 在矩形里居中画一行字：墨迹盒垂直居中 + 水平居中；比盒子宽就贴左缘
(define tbox
  (lambda (s x y w h px ih r g b)
    (define ww (twp px s))
    (define tx (if (> ww w) x (+ x (Math.floor (/ (* 1.0 (- w ww)) 2.0)))))
    (Gfx.draw_text_px px s tx (+ y (Math.floor (/ (* 1.0 (- h ih)) 2.0))) r g b)))

;; 以 cx 为水平中心画一行字（y = 墨迹顶）
(define dcx
  (lambda (px s cx y r g b)
    (Gfx.draw_text_px px s (- cx (Math.floor (/ (* 1.0 (twp px s)) 2.0))) y r g b)))

;; 字号收到字符串放得下为止（下限 8px = 宿主最小字号）
(define fit_px
  (lambda (s maxw px)
    {
      (define p (mini px 48))
      (define w (twp p s))
      (while (and (> p 8) (> w maxw))
        {
          (set! p (- p 1))
          (set! w (twp p s))
        })
      p
    }))

;; ============================================================================
;; 绘制辅助
;; ============================================================================

(define gx (lambda (c) (+ BX (* c CELL))))
(define gy (lambda (r) (+ BY (* r CELL))))

;; 面板里画一行（盒顶 box_y、盒高 PLH）：字号放不下就收小，墨迹居中
(define draw_p_text
  (lambda (s box_y r g b)
    (define f (fit_px s (- PANEL_W (* 2 PADP)) PFP))
    (define ih (ink_h_of f PINK))
    (Gfx.draw_text_px f s (+ PANEL_X PADP) (vcen_k box_y PLH ih) r g b)))

;; 按钮（on=1 时用高亮配色）
(define draw_btn
  (lambda (by0 label on)
    (if (== on 1)
        (Gfx.fill_rect BTN_X by0 BTN_W BTN_H C_BTN_ON_R C_BTN_ON_G C_BTN_ON_B)
        (Gfx.fill_rect BTN_X by0 BTN_W BTN_H C_BTN_R C_BTN_G C_BTN_B))
    (Gfx.draw_rect BTN_X by0 BTN_W BTN_H 96 102 122)
    (tbox label BTN_X by0 BTN_W BTN_H P_BTX P_BINK 232 236 244)))

;; 热图着色：按**棋形等级**分档（分数 = 四方向棋形分之和）
;;   五连红 / 活四橙红 / 冲四橙 / 活三黄 / 活二青 / 其余极暗（只留"活跃区域"的痕迹）
(define heat_color
  (lambda (v)
    (cond
      ((>= v G.S_FIVE) { (set! hr 255) (set! hg 78) (set! hb 70) })
      ((>= v G.S_OPEN4) { (set! hr 252) (set! hg 118) (set! hb 56) })
      ((>= v G.S_FOUR) { (set! hr 240) (set! hg 170) (set! hb 68) })
      ((>= v G.S_OPEN3) { (set! hr 184) (set! hg 200) (set! hb 84) })
      ((>= v G.S_OPEN2) { (set! hr 52) (set! hg 156) (set! hb 138) })
      ((>= v 1) { (set! hr 28) (set! hg 36) (set! hb 54) })
      (else { (set! hr 0) (set! hg 0) (set! hb 0) }))))

;; ============================================================================
;; 棋盘绘制
;; ============================================================================

(define draw_grid
  (lambda ()
    (define lo (Math.floor (/ (* 1.0 (- LW 1)) 2.0)))
    (set! dc 0)
    (while (< dc 15) {
      (Gfx.fill_rect (- (gx dc) lo) (- BY lo) LW (+ SPAN LW)
                     C_GRID_R C_GRID_G C_GRID_B)
      (Gfx.fill_rect (- BX lo) (- (gy dc) lo) (+ SPAN LW) LW
                     C_GRID_R C_GRID_G C_GRID_B)
      (set! dc (+ dc 1))
    })
    ;; 星位
    (Gfx.fill_rect (- (gx 3) SOPT) (- (gy 3) SOPT) STSZ STSZ 132 144 168)
    (Gfx.fill_rect (- (gx 11) SOPT) (- (gy 3) SOPT) STSZ STSZ 132 144 168)
    (Gfx.fill_rect (- (gx 3) SOPT) (- (gy 11) SOPT) STSZ STSZ 132 144 168)
    (Gfx.fill_rect (- (gx 11) SOPT) (- (gy 11) SOPT) STSZ STSZ 132 144 168)
    (Gfx.fill_rect (- (gx 7) SOPT) (- (gy 7) SOPT) STSZ STSZ 152 164 188)))

;; 候选点热图（画在格线之下、棋盘底色之上）
(define draw_heat
  (lambda ()
    (if (== showheat 1)
        {
          (set! dc 0)
          (while (< dc G.hn) {
            (set! dx (get_item G.hmx dc))
            (set! dy (get_item G.hmy dc))
            (set! dv (get_item G.hms dc))
            (if (>= dv 1)
                {
                  (heat_color dv)
                  (Gfx.fill_rect (- (gx dx) HHO) (- (gy dy) HHO) HS HS hr hg hb)
                }
                #f)
            (set! dc (+ dc 1))
          })
        }
        #f)))

(define draw_stones
  (lambda ()
    (set! dc 0)
    (while (< dc 15) {
      (set! dr 0)
      (while (< dr 15) {
        (set! dv (G.cell dc dr))
        (if (== dv 1)
            {
              ;; 黑子：亮环 + 深色子身（在暗色棋盘上清晰可辨）
              (Gfx.fill_circle (gx dc) (gy dr) SRIM 172 178 194)
              (Gfx.fill_circle (gx dc) (gy dr) SBODY 24 26 34)
            }
            (if (== dv 2)
                {
                  (Gfx.fill_circle (gx dc) (gy dr) SRIM 120 126 142)
                  (Gfx.fill_circle (gx dc) (gy dr) SBODY 236 238 244)
                }
                #f))
        (set! dr (+ dr 1))
      })
      (set! dc (+ dc 1))
    })))

;; 最后一手的标记：在棋子正中的小方块（黑子用亮色、白子用深色）
(define draw_last
  (lambda ()
    (if (> nmove 0)
        {
          (set! dc (get_item hist (- hlen 3)))
          (set! dr (get_item hist (- hlen 2)))
          (set! dv (get_item hist (- hlen 1)))
          (if (== dv 1)
              (Gfx.fill_rect (- (gx dc) LMO) (- (gy dr) LMO) LMS LMS 250 176 72)
              (Gfx.fill_rect (- (gx dc) LMO) (- (gy dr) LMO) LMS LMS 24 24 32))
        }
        #f)))

;; ============================================================================
;; 顶栏 / 面板 / 底部提示 / 结果
;; ============================================================================

(define draw_header
  (lambda ()
    (Gfx.fill_rect 0 0 SW HDR_H C_HDR_R C_HDR_G C_HDR_B)
    (Gfx.draw_text_px PM "五子棋" (u 6) (vcenm 0 HDR_H) 226 232 244)
    ;; 顶栏底线（右上角「退出」按钮随后由 exit.scm 画在同一中线上）
    (Gfx.fill_rect 0 (- HDR_H LW) SW LW 40 44 58)))

(define side_label
  (lambda ()
    (cond ((== over 1) (cond ((== winner 1) "你胜") ((== winner 2) "AI胜") (else "和棋")))
          ((== side human) "轮到你")
          (else "AI 思考"))))

(define draw_panel
  (lambda ()
    (Gfx.fill_rect PANEL_X HDR_H PANEL_W (- SH HDR_H) C_PANEL_R C_PANEL_G C_PANEL_B)
    (Gfx.fill_rect (- PANEL_X LW) HDR_H LW (- SH HDR_H) 40 44 58)
    ;; 极端字号下（面板字号已收到 8px 仍放不下）按面板矩形裁剪，绝不允许糊到外面
    (Gfx.set_clip PANEL_X HDR_H PANEL_W (- SH HDR_H))
    (draw_p_text (side_label) P_LAB 236 240 248)
    (if (== busy 1)
        {
          (Gfx.fill_rect (+ PANEL_X (u 2)) BZ_Y (- PANEL_W (* 2 (u 2))) BZ_H 30 44 58)
          (draw_p_text "AI 思考中" (+ BZ_Y (u 2)) 240 224 120)
          (draw_p_text (String.concat "α-β 深度 " (String.atom_to_string depth))
                       (+ (+ BZ_Y (u 2)) P_ROW) 150 176 200)
        }
        {
          (draw_p_text (String.concat "用时"
                                      (String.concat (String.atom_to_string thinkms) "ms"))
                       P_I0 176 184 200)
          (draw_p_text (String.concat "节点" (String.atom_to_string thinkn))
                       P_I1 176 184 200)
          (draw_p_text (String.concat "评估" (String.atom_to_string evalv))
                       P_I2 176 184 200)
        })
    ;; 按钮：新局 / 悔棋 / 热图 / 强度
    (draw_btn BTN_Y0 "新局" 0)
    (draw_btn (+ BTN_Y0 BTN_DY) "悔棋" 0)
    (draw_btn (+ BTN_Y0 (* 2 BTN_DY))
              (if (== showheat 1) "热图:开" "热图:关")
              (if (== showheat 1) 1 0))
    (draw_btn (+ BTN_Y0 (* 3 BTN_DY))
              (String.concat "强度:" (String.atom_to_string depth)) 0)
    (draw_p_text (String.concat "手数 " (String.atom_to_string nmove))
                 P_F0 150 158 176)
    (draw_p_text "热图=候选分" P_F1 120 128 148)
    (Gfx.reset_clip)))

;; 底部两行提示（棋盘列底部）
(define draw_hints
  (lambda ()
    (Gfx.draw_text_px HNT_F "点交叉点落子" (u 6)
                      (vcen_k HNT_Y1 HNT_LH HNT_INK) 150 158 176)
    (Gfx.draw_text_px HNT_F "A=退出 · 白=AI" (u 6)
                      (vcen_k HNT_Y2 HNT_LH HNT_INK) 110 118 136)))

(define draw_result
  (lambda ()
    (Gfx.fill_rect BR_X BR_Y BR_W BR_H 8 10 16)
    (Gfx.draw_rect BR_X BR_Y BR_W BR_H 120 130 150)
    ;; 极端字号下文案仍可能比横幅宽（fit_px 已收到 8px 下限）：按横幅矩形裁剪
    (Gfx.set_clip BR_X BR_Y BR_W BR_H)
    (dcx BR_F (cond ((== winner 1) "你赢了！")
                    ((== winner 2) "AI 赢了")
                    (else "和棋"))
         (+ BR_X (Math.floor (/ (* 1.0 BR_W) 2.0))) BR_T1 250 250 255)
    (dcx BR_F "点「新局」再来一局"
         (+ BR_X (Math.floor (/ (* 1.0 BR_W) 2.0))) BR_T2 170 178 196)
    (Gfx.reset_clip)))

;; ============================================================================
;; 整帧绘制
;; ============================================================================

(define render
  (lambda ()
    (Gfx.clear)
    (draw_header)
    (Gfx.fill_rect 0 HDR_H BD_W (- SH HDR_H) C_BOARD_R C_BOARD_G C_BOARD_B)
    (draw_heat)
    (draw_grid)
    (draw_stones)
    (draw_last)
    (draw_hints)
    (draw_panel)
    (if (== over 1) (draw_result) #f)
    (EX.draw_button)
    (Gfx.refresh)
    (set! dirty 0)))

;; ============================================================================
;; 版面现算
;; ============================================================================

;; 面板内容所需宽度（最宽的一行文字 / 按钮标签 + 内衬）。layout_init 用它决定
;; 面板宽，并在宽度封顶后逐 px 收小面板字号直到装得下。
(define panel_need_w
  (lambda ()
    (maxi (+ (* 2 PADP)
             (maxi (maxi (maxi (twp PFP "热图=候选分") (twp PFP "用时99999ms"))
                         (maxi (twp PFP "节点9999999") (twp PFP "评估-99999")))
                   (maxi (twp PFP "轮到你") (twp PFP "AI 思考"))))
          (+ (maxi (twp PFP "热图:开") (twp PFP "强度:4")) (u 12)))))

;; 面板内容底边（= panel_geom 里 P_BOT 的公式，但不依赖 PANEL_X/PANEL_W）。
;; layout_init 用它判断「竖向装得下吗」——字号比屏高比例大时（如 320×240 + 中号
;; 24px）面板内容会顶出屏底，必须先把面板字号逐 px 收小，而不是把按钮画到屏幕外。
(define panel_bot_h
  (lambda ()
    (define lh (line_h_of PFP 15))
    (define ink (ink_h_of PFP 11))
    (define row (maxi (+ lh (u 1)) 8))
    (define bh (maxi (rint (* 1.35 (* 1.0 lh))) (+ ink (u 4))))
    (+ (+ (+ (+ (+ (+ HDR_H (u 3)) (+ row (u 1))) (* 3 row)) (u 6))
          (* 4 (+ bh (u 4))))
       (+ (u 2) (+ row lh)))))

;; 面板纵向几何（全部由 PFP / PLH 派生）。设计基准（PFP=12、PLH=15、K=1）：
;; 标签行 27、信息行 44/60/76、忙块 42..94、按钮 98/122/146/170、页脚 196/212。
(define panel_geom
  (lambda ()
    {
      (set! PLH (line_h_of PFP 15))
      (set! PINK (ink_h_of PFP 11))
      (set! P_ROW (maxi (+ PLH (u 1)) 8))
      (set! PADP (u 4))
      (set! BTN_X (+ PANEL_X (u 2)))
      (set! BTN_W (maxi (- PANEL_W (u 6)) 8))
      (set! BTN_H (maxi (rint (* 1.35 (* 1.0 PLH))) (+ PINK (u 4))))
      (set! BTN_DY (+ BTN_H (u 4)))
      (set! P_LAB (+ HDR_H (u 3)))
      (set! P_I0 (+ (+ P_LAB P_ROW) (u 1)))
      (set! P_I1 (+ P_I0 P_ROW))
      (set! P_I2 (+ P_I1 P_ROW))
      (set! BTN_Y0 (+ (+ P_I0 (* 3 P_ROW)) (u 6)))
      (set! P_F0 (+ (+ BTN_Y0 (* 4 BTN_DY)) (u 2)))
      (set! P_F1 (+ P_F0 P_ROW))
      (set! BZ_Y (- P_I0 (u 2)))
      (set! BZ_H (+ (* 3 P_ROW) (u 4)))
      (set! P_BOT (+ P_F1 PLH))
      ;; 按钮标签：2~4 个字，放不下就收字号
      (set! P_BTX (fit_px "热图:开" (- BTN_W (* 2 (u 2))) PFP))
      (set! P_BINK (ink_h_of P_BTX 11))
    }))

;; 诊断行（e2e 探针据此重算版面公式；每次 layout_init 一条）
(define diag_layout
  (lambda ()
    {
      (display "[gomoku] layout screen=") (display SW) (display "x") (display SH)
      (display " k=") (display K)
      (display " sc=") (display SC)
      (display " pm=") (display PM)
      (display " lhm=") (display LHM)
      (display " inkm=") (display INKM)
      (display " lw=") (display LW)
      (display " hdr=") (display HDR_H)
      (display " bot=") (display BOT_H)
      (display " boardcol=") (display BD_W)
      (display " board=") (display BX) (display ",") (display BY) (display ",")
      (display CELL) (display ",") (display SPAN) (display ",") (display SRIM)
      (display ",") (display HS) (display ",") (display LMS)
      (display " panel=") (display PANEL_X) (display ",") (display PANEL_W)
      (display ",") (display PADP)
      (display " btn=") (display BTN_X) (display ",") (display BTN_W) (display ",")
      (display BTN_H) (display ",") (display BTN_Y0) (display ",") (display BTN_DY)
      (display " prow=") (display P_LAB) (display ",") (display P_I0) (display ",")
      (display P_I1) (display ",") (display P_I2) (display ",")
      (display BZ_Y) (display ",") (display BZ_H)
      (display " pfoot=") (display P_F0) (display ",") (display P_F1) (display ",")
      (display P_BOT)
      (display " pfp=") (display PFP) (display ",") (display PLH) (display ",")
      (display PINK) (display ",") (display P_ROW) (display ",") (display P_BTX)
      (display ",") (display P_NEED_W)
      (display " banner=") (display BR_X) (display ",") (display BR_Y) (display ",")
      (display BR_W) (display ",") (display BR_H) (display ",") (display BR_T1)
      (display ",") (display BR_T2) (display ",") (display BR_F)
      (display " hint=") (display HNT_F) (display ",") (display HNT_LH) (display ",")
      (display HNT_INK) (display ",") (display HNT_Y1) (display ",") (display HNT_Y2)
      (display " ex=") (display EX.btn_w) (display ",") (display EX.btn_h) (display ",")
      (display EX.btn_margin) (display ",") (display (EX.bx))
      (newline)
    }))

;; 版面现算（启动一次；从后台/设置页回来时经 (EX.on_resume relayout) 再算一次——
;; 用户可能先去设置里改了字号）。一切屏幕 px 几何都在这里定下来。
(define layout_init
  (lambda ()
    (define pxm 12)
    (define kx 0.0)
    (define ky 0.0)
    (define kf 0.0)
    (define avh 0)
    (define cap 0)
    ;; ---- ① 画布 / 比例 / 有效字号 ----
    (set! SW (maxi (rint (Gfx.width)) 1))
    (set! SH (maxi (rint (Gfx.height)) 1))
    (set! pxm (maxi (rint (Gfx.font_role_px 1)) 8))
    (set! kx (/ (* 1.0 SW) DW_BASE))
    (set! ky (/ (* 1.0 SH) DH_BASE))
    (set! SC (maxi (mini kx ky) 0.01))
    ;; 字号比分辨率档位大时把 K 抬起来（控件跟字一起长），但**不高过屏高比例**
    (set! kf (maxi (/ (* 1.0 pxm) 12.0) 1.0))
    (set! K (mini (maxi (mini kx ky) kf) ky))
    (if (< K 0.35) (set! K 0.35) #f)
    (set! PM (mini pxm 48))
    (set! LHM (line_h_of PM 15))
    (set! INKM (ink_h_of PM 11))
    (set! LW (maxi (rint K) 1))
    ;; ---- ② 顶栏 = round(1.6 × 中号行高)（下限：容得下「退出」按钮）-–
    ;; 先 (EX.set_bar_h 0) 让 exit.scm 用**当前字号**重算自己的按钮几何（拿到 btn_h），
    ;; 再定栏高，最后 (EX.set_bar_h 栏高) 让按钮在栏内垂直居中。
    (EX.set_bar_h 0)
    (set! HDR_H (maxi (rint (* 1.6 (* 1.0 LHM))) EX.btn_h))
    (EX.set_bar_h HDR_H)
    ;; ---- ③ 面板：字号先由「不超宽度上限 + 竖向不顶出屏底」定下来，再定面板宽 ----
    ;; 用户把中号字号调得比屏高比例大时（320×240 + 24px 之类），面板要么宽到放不
    ;; 下、要么高到顶出屏底——一律把**面板字号**逐 px 收小（下限 8px = 宿主最小
    ;; 字号），顶栏/底部提示仍按中号字（它们各自有栏高约束）。
    (set! PFP (mini PM 48))
    (set! PADP (u 4))
    (set! cap (maxi (Math.floor (* 0.55 (* 1.0 SW))) 24))
    (while (and (> PFP 8)
                (or (> (panel_need_w) cap)
                    (> (panel_bot_h) (- SH (u 2)))))
      { (set! PFP (- PFP 1)) })
    (set! PANEL_W (maxi (rint (* 120.0 K)) (panel_need_w)))
    (set! PANEL_W (mini PANEL_W cap))
    (set! PANEL_X (- SW PANEL_W))
    (set! BD_W (maxi (- PANEL_X (u 4)) 32))
    ;; ---- ④ 底部提示：字号放不下棋盘列宽就收小；带宽 = 2 行 + u(4) ----
    (set! HNT_F (fit_px "A=退出 · 白=AI" (- BD_W (* 2 (u 6))) (mini PM 48)))
    (set! HNT_LH (line_h_of HNT_F 15))
    (set! HNT_INK (ink_h_of HNT_F 11))
    (set! BOT_H (+ (* 2 HNT_LH) (u 4)))
    ;; ---- ⑤ 棋盘格距：min(棋盘列宽, 可用高度)/15（14 格 + 两侧各半格）----
    (set! avh (maxi (- (- SH HDR_H) BOT_H) 24))
    (set! CELL (maxi (mini (Math.floor (/ (* 1.0 BD_W) 15.0))
                           (Math.floor (/ (* 1.0 avh) 15.0))) 4))
    (set! SPAN (* 14 CELL))
    (set! BX (Math.floor (/ (* 1.0 (- BD_W SPAN)) 2.0)))
    (set! BY (+ HDR_H (Math.floor (/ (* 1.0 (- avh SPAN)) 2.0))))
    ;; 棋子 / 热图 / 最后一手 / 星位：全部是 CELL 与 K 的定比
    (set! SRIM (maxi (rint (* 0.40 (* 1.0 CELL))) 2))
    (set! SBODY (maxi (- SRIM 1) 1))
    (set! HS (maxi (rint (* 0.85 (* 1.0 CELL))) 3))
    (set! HHO (Math.floor (/ (* 1.0 HS) 2.0)))
    (set! LMS (maxi (rint (* 0.385 (* 1.0 CELL))) 1))
    (set! LMO (Math.floor (/ (* 1.0 LMS) 2.0)))
    (set! STSZ (maxi (u 3) 1))
    (set! SOPT (Math.floor (/ (* 1.0 STSZ) 2.0)))
    ;; ---- ⑥ 面板纵向几何 ----
    (panel_geom)
    (set! P_NEED_W (panel_need_w))
    ;; ---- ⑦ 底部两行提示的盒顶（在提示带内）----
    (set! HNT_Y1 (+ (- SH BOT_H) (u 2)))
    (set! HNT_Y2 (+ HNT_Y1 HNT_LH))
    ;; ---- ⑧ 结果横幅：宽 = 棋盘跨度 − 2×u(6)，高 = 3.73×行高，居中于棋盘 ----
    (set! BR_F (mini PM 48))
    (set! BR_W (maxi (- SPAN (* 2 (u 6))) 32))
    (set! BR_F (fit_px "点「新局」再来一局" (- BR_W (* 2 (u 6))) BR_F))
    (set! BR_LH (line_h_of BR_F 15))
    (set! BR_INK (ink_h_of BR_F 11))
    (set! BR_ROW (maxi (rint (* 1.333 (* 1.0 BR_LH))) (+ BR_INK (u 2))))
    (set! BR_H (maxi (rint (* 3.733 (* 1.0 BR_LH)))
                     (+ (+ BR_INK BR_ROW) (* 2 (u 4)))))
    (set! BR_H (mini BR_H (maxi (- SPAN (* 2 (u 2))) 16)))
    (set! BR_X (+ BX (Math.floor (/ (* 1.0 (- SPAN BR_W)) 2.0))))
    (set! BR_Y (+ BY (Math.floor (/ (* 1.0 (- SPAN BR_H)) 2.0))))
    (set! BR_T1 (+ BR_Y (Math.floor (/ (* 1.0 (- BR_H (+ BR_INK BR_ROW))) 2.0))))
    (set! BR_T2 (+ BR_T1 BR_ROW))
    ;; ---- ⑨ 诊断 ----
    (diag_layout)))

;; 字号/画布变了就重算 + 重绘（从设置页/后台回来时由 exit.scm 调用）
(define relayout
  (lambda ()
    {
      (layout_init)
      (render)
    }))

;; ============================================================================
;; 动作
;; ============================================================================

;; 重算热图：当前轮到的一方的候选点棋形分（终局时保留最后一方的热图）
(define do_heat
  (lambda ()
    (G.heat side)))

;; 落一子并记录历史；返回 1 表示成五
(define place
  (lambda (cx cy pl)
    (define f 0)
    (set! f (G.put cx cy pl))
    (push hist cx) (push hist cy) (push hist pl)
    (set! hlen (+ hlen 3))
    (set! nmove (+ nmove 1))
    f))

;; 撤掉最后一手（内部：从历史里取）
(define unplace_last
  (lambda ()
    (define lx 0)
    (define ly 0)
    (if (> hlen 0)
        {
          (set! lx (get_item hist (- hlen 3)))
          (set! ly (get_item hist (- hlen 2)))
          (G.take lx ly)
          (pop hist) (pop hist) (pop hist)
          (set! hlen (- hlen 3))
          (set! nmove (- nmove 1))
        }
        #f)))

(define new_game
  (lambda ()
    (while (> hlen 0) { (pop hist) (set! hlen (- hlen 3)) })
    (G.reset)
    (set! side human)
    (set! over 0)
    (set! winner 0)
    (set! nmove 0)
    (set! thinkms 0)
    (set! thinkn 0)
    (set! evalv 0)
    (do_heat)
    (set! dirty 1)))

;; 悔棋：退回到你方回合（若最后一手是 AI 的，退两手；否则退一手）
(define undo
  (lambda ()
    (if (> hlen 0)
        {
          (set! over 0)
          (set! winner 0)
          (unplace_last)
          ;; 轮到我方时，最后一手是 AI 的：撤掉它之后再把**我的**上一手也撤掉，
          ;; 这样才是"重下我那一手"（撤两手）。
          (if (> hlen 0)
              (if (== (get_item hist (- hlen 1)) human) (unplace_last) #f)
              #f)
          (set! side human)
          (set! thinkms 0)
          (set! thinkn 0)
          (do_heat)
          (set! dirty 1)
        }
        #f)))

;; AI 走一手：先画"思考中"帧 → 搜索 → 落子 → 更新热图
(define ai_move
  (lambda ()
    (define f 0)
    (define mvg 0)
    (set! busy 1)
    (set! dirty 1)
    (render)                       ; 先把"思考中"推给屏幕
    ;; 搜索期间用户可能又点了屏幕：把触屏边沿丢掉，避免思考结束后误落子
    (Touch.take_press) (Touch.take_release)
    (set! pressed 0)
    (G.search ai depth budget)
    (set! thinkms G.ms)
    (set! thinkn G.nodes)
    (set! mvg 0)
    (if (== (G.cell G.bx G.by) 0)
        { (set! f (place G.bx G.by ai)) (set! mvg 1) }
        #f)
    (set! busy 0)
    (if (== mvg 1)
        {
          (set! evalv G.gtotal)
          (if (== f 1)
              { (set! over 1) (set! winner ai) }
              (if (>= nmove 225)
                  { (set! over 1) (set! winner 3) }
                  (set! side human)))
        }
        {
          (set! evalv G.gtotal)
          (set! side human)
        })
    ;; 搜索后触屏电平可能已变：重新同步（丢弃残留边沿）
    (Touch.take_press) (Touch.take_release)
    (set! pressed 0)
    (do_heat)
    (set! dirty 1)))

;; 人走一手
(define human_move
  (lambda (cx cy)
    (define f 0)
    (set! f (place cx cy human))
    (set! evalv G.gtotal)
    (if (== f 1)
        { (set! over 1) (set! winner human) (set! side human) }
        (if (>= nmove 225)
            { (set! over 1) (set! winner 3) (set! side human) }
            (set! side ai)))
    (if (and (== over 0) (== side ai))
        (ai_move)                  ; 人走完立刻轮到 AI（阻塞至搜索结束）
        { (do_heat) (set! dirty 1) })))

;; ============================================================================
;; 触屏处理
;; ============================================================================

;; 触摸点 → 棋盘交叉点（写 hitx/hity；写 hitc/hitr，越界时 hitc=-1）
(define pick_cell
  (lambda (px py)
    (set! hitc -1)
    (set! tcx (/ (- px BX) CELL))
    (set! tcy (/ (- py BY) CELL))
    (set! hitx (Math.round tcx))
    (set! hity (Math.round tcy))
    (if (and (>= hitx 0) (and (<= hitx 14) (and (>= hity 0) (<= hity 14))))
        (if (and (<= (Math.abs (- tcx hitx)) 0.62)
                 (<= (Math.abs (- tcy hity)) 0.62))
            {
              (set! hitc hitx)
              (set! hitr hity)
            }
            #f)
        #f)))

(define in_btn
  (lambda (px py by0)
    (and (>= px BTN_X)
         (and (< px (+ BTN_X BTN_W))
              (and (>= py by0) (< py (+ by0 BTN_H)))))))

(define handle_tap
  (lambda (px py)
    (cond
      ((in_btn px py BTN_Y0) (new_game))
      ((in_btn px py (+ BTN_Y0 BTN_DY)) (undo))
      ((in_btn px py (+ BTN_Y0 (* 2 BTN_DY)))
       { (set! showheat (- 1 showheat)) (set! dirty 1) })
      ((in_btn px py (+ BTN_Y0 (* 3 BTN_DY)))
       {
         (set! depth (if (== depth 4) 2 (+ depth 1)))
         (set! dirty 1)
       })
      (else
        (if (and (== over 0) (== side human))
            {
              (pick_cell px py)
              (if (and (>= hitc 0) (== (G.cell hitc hitr) 0))
                  (human_move hitc hitr)
                  #f)
            }
            #f)))))

;; ============================================================================
;; 主循环
;; ============================================================================

(define tick
  (lambda ()
    (EX.check)
    (set! tp (if (Touch.take_press) 1 0))
    (set! tr (if (Touch.take_release) 1 0))
    (if (== tp 1)
        {
          (set! px0 (Touch.x))
          (set! py0 (Touch.y))
          (set! pressed 1)
        }
        #f)
    (if (== tr 1)
        (if (== pressed 1)
            {
              (set! pressed 0)
              (handle_tap px0 py0)
            }
            #f)
        #f)
    (if (== dirty 1) (render) #f)))

;; ============================================================================
;; 启动
;; ============================================================================

;; 版面现算必须在第一帧之前（render 依赖全套几何），也要在 (EX.install_with) 之后
;; ——install 内部的 (scale_geom) 按**当前字号**重算「退出」按钮；layout_init 再
;; 用它的 btn_h 定顶栏高、并 (EX.set_bar_h) 让按钮在栏内居中。
(EX.install_with render)
(EX.on_resume relayout)
(layout_init)
(new_game)
(render)
(set! _timer (System.set_interval 33 tick))
