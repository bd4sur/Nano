;@id=g2048
;@title=2048
;@version=2026-12-14
;; ============================================================================
;; 2048 —— 灵机应用程序（4×4 滑动合并 + 撤销 + 自动存档）
;;
;; 玩法：4×4 棋盘，手指在屏幕上朝任意方向滑动 → 全部方块朝该方向靠拢，相同数字
;;       相撞合并成两倍值；每走一步在空位补一枚新方块（90% 是 2、10% 是 4）。
;;       合出 2048 即为赢（可继续挑战更高分），无处可走即终局。
;;       右侧面板：分数 / 最高分 / 新局 / 撤销 / 步数 / 存档状态。
;;
;; 为什么这个 App 特别适合灵机：**纯逻辑、零物理**。没有粒子、没有流场，一秒里
;; 绝大多数的拍什么都不用做（静止时每拍只采样一次触屏电平 ≈ 4 次本地库调用）；
;; 只有"滑动 / 点按"那一下才真正算一步、重绘一屏。棋盘状态是 16 个整数，撤销是
;; 17 个整数一份快照，存档是 19 个整数的一行文本——没有浮点、没有累积误差。
;;
;; 分工（同 app/tetris.scm + app/lib/tetris_core.scm 的惯例）：
;;   · app/lib/g2048_core.scm —— 纯逻辑：棋盘（指数表示）、四方向合并、随机落子、
;;     终局判定、撤销栈、存档文本的序列化/反序列化；可脱离界面单独回归；
;;   · 本文件 —— 布局、绘制、滑动手势、节拍、文件读写。
;;
;; 触屏手势（本文件的重点）：
;;   按下记起点、每拍刷新最近触点、松手时算位移 (dx,dy)：
;;     · max(|dx|,|dy|) ≥ SWIPE_MIN（设计 16px）→ 判定为主轴方向，走一步；
;;     · 否则算作点按 → 只认面板上的按钮与浮层按钮（**不做"点格子"交互**，
;;       2048 的输入只有滑动，避免落点误判）；
;;     · 右上角「退出」按钮的热区（x ≥ 退出按钮左缘 且 y ≤ 顶栏高）里的按下
;;       **不参与手势**，否则点退出会被当成一次滑动。
;;   契合点：手指滑动的物理时长 ≈ 100~300ms，跨 3~9 个 tick（33ms/拍），电平采样
;;   必能采到"按住中"的位置；因此不依赖 touch 边沿锁存，只用电平 + 坐标。
;;
;; 自动存档（持久化）：
;;   · 每次有效移动后置脏；静止 SAVE_IDLE 拍（≈0.7s）后落盘一次（不是每步都写）；
;;   · 退出确认后由 (EX.on_exit) 再补一次（刚走完立刻退出也不丢）；
;;   · 启动时读回：文件不存在/损坏就开新局。
;;   · 浏览器目标：写入经 hal_fs_persist_wasm.c 同步进 IndexedDB（刷新页面仍在）；
;;     桌面/掌机：直接写业务资源根下的 data/2048.txt。
;;
;; 解释器约束（manual.md，逐条遵守）：算术恒二参数、没有一元取负、无 let/list/map、
;; cond 每子句单个表达式、块内不 define、if 的分支数写全、/ 与 mod 恒返回浮点、
;; 运行期不造多余短字符串（HUD 数字走 10 个字模逐位贴）。
;;
;; ---- 分辨率 / 字号适配（2026-12-14）--------------------------------------
;; 早期版本按 **320×240 固定分辨率 + 固定 12px 字模** 写死了全部几何：顶栏 20、
;; 棋盘 196 = 4×44 + 5×4、棋盘左上角 (6,24)、面板 108×196 @x206、面板按钮 104×22
;; @y96/122、面板文字行 28/42/62/76/152/168/188、浮层 208×96 @(56,76)、浮层按钮
;; 90×24、底栏 18、数字步进 DW=7、滑动阈值 16px、退出按钮热区 x≥268&y≤20、
;; 字号靠每帧 (Gfx.set_font 1) 钉死。现在改成 **以 320×240 的版面比例为基准、
;; 由「画布尺寸 + 宿主语义字号」现算**（与 danmaku/evolution/vcodec 等同一口径）：
;;   · 厚度量（外边距 6、格缝 4、上下衬 4/2、内衬 4、描边 1）——
;;     u(n) = max(1, round(n × K))，K = min(max(min(W/320, H/240), 中号px/12), H/240)；
;;   · 竖向「行量」（顶栏、底栏、面板行距、按钮高）跟 **宿主中号字行高**；
;;     **顶栏高 = round(1.6 × 中号行高)**（下限：容得下右上角「退出」按钮），栏内
;;     标题/副标题按**墨迹盒**垂直居中；底栏 = round(1.2 × 行高)（320×240 上仍是 18）
;;     且不低于一行字，栏内提示同样墨迹居中；
;;   · 棋盘边长 = min(竖向可用高度, 横向余量按「棋盘:面板 = 196:108」)，
;;     再量化成 4×TS + 5×GP 的整格；整块（棋盘 + 面板）**水平居中**，棋盘在
;;     [顶栏底, 底栏顶] 内容带里**竖向居中**——480×480 / 960×720 这类非 4:3 画布
;;     才不会一侧空得离谱；
;;   · 面板宽 = 棋盘 × 108/196（夹在「内容所需」与「行宽的一半」之间）；字号放不下
;;     时**面板文字逐 px 收小**（下限 8px = 宿主最小字号），仍放不下就按面板矩形裁剪；
;;   · 方块数字按格子实测收字号（"8888" 装得下即可），数字/文字一律按墨迹盒居中；
;;   · 浮层宽 = 0.65×屏宽（且装得下最宽文案），高 = max(0.4×屏高, 内容高)，
;;     按钮宽 = (浮层宽 − 2×内衬 − 缝)/2，全部按实测字宽居中；
;;   · 文字一律走**显式 px 接口**（draw_text_px / text_width_px / font_info_px /
;;     glyph_metrics），不再依赖 (Gfx.set_font) 的进程级单例，也不再按 7px 步进估宽
;;     （换矢量字体后是比例字体，按字符数推算必然错位）；
;;   · 玩法参数：滑动阈值 = u(16)、动画拍数 = 4 拍（33ms/拍）不变。
;; 见 layout_init（启动一次；从后台/设置页回来时经 (EX.on_resume relayout) 再算一次）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Key)
(native Fs)

(import G "app/lib/g2048_core.scm")
(import EX "app/lib/exit.scm")

;; ---- 设计基准（改造前的固定值，只作为**比例来源**：320×240、中号 12px、
;;      行高 15、墨高 11、顶栏 20、底栏 18） ---------------------------------
(define DW_BASE 320.0)
(define DH_BASE 240.0)

;; ---- 版面（下面的初值 = 320×240 + 中号 12px 那一档的结果；layout_init 现算）----
(define SW 320)                  ; 画布宽
(define SH 240)                  ; 画布高
(define K 1.0)                   ; 设计 px → 屏幕 px 的整体比例（厚度量）
(define SC 1.0)                  ; 纯分辨率比例 min(W/320, H/240)
(define PM 12)                   ; 中号字 px（宿主语义档位 1）
(define LHM 15)                  ; 中号行高
(define INKM 11)                 ; 中号墨迹高（「中」的基线上高 + 下深）
(define HDR_H 24)                ; 顶栏高 = round(1.6 × 中号行高)
(define FT_H 18)                 ; 底栏高 = round(1.2 × 中号行高)
(define MG 6)                    ; 左右外边距
(define GP 4)                    ; 格子缝隙（棋盘内 + 棋盘与面板之间）
(define PT 4)                    ; 棋盘上衬（顶栏之下）
(define PB 2)                    ; 棋盘下衬（底栏之上）
(define PAD 4)                   ; 面板左右内衬
(define BX 6)                    ; 棋盘左上角 x
(define BY 28)                   ; 棋盘左上角 y
(define BS 192)                  ; 棋盘边长
(define TS 43)                   ; 单格边长
(define PX 202)                  ; 面板左上角 x
(define PW 108)                  ; 面板宽
(define BTN_X 206)               ; 面板按钮左缘
(define BTN_W 100)               ; 面板按钮宽
(define BTN_H 22)                ; 面板按钮高
(define BTN_NEW_Y 102)           ; 「新局」按钮 y
(define BTN_UND_Y 128)           ; 「撤销」按钮 y

;; 16 个格子的左上角坐标（常量表：省掉下标除法与取整；layout_init 重写）
(define XS '(10 58 106 154   10 58 106 154   10 58 106 154   10 58 106 154))
(define YS '(32 80 128 176   32 80 128 176   32 80 128 176   32 80 128 176))

;; 浮层（胜利 / 终局）
(define OV_X 56) (define OV_Y 76) (define OV_W 208) (define OV_H 96)
(define OV_B1_X 68) (define OV_B2_X 162) (define OV_BY 138) (define OV_BW 90) (define OV_BH 24)
(define OV_PAD 12) (define OV_GAP 4)
(define OV_LH 15) (define OV_INK 11)
(define OV_TY 88) (define OV_SY 108)
(define OV_TPX 12) (define OV_SPX 12) (define OV_BPX 12) (define OV_BINK 11)
(define OV_TW 0) (define OV_SW2 0)

;; 面板文字（字号 PFP 可小于中号：放不下时逐 px 收小）
(define PFP 12)                  ; 面板文字 px
(define PLH 15)                  ; 面板行高
(define PINK 11)                 ; 面板墨高
(define PSDW 7)                  ; 面板数字步进（实测）
(define P_LAB1 32)               ; 「分数」行
(define P_VAL1 47)               ; 分数值行
(define P_LAB2 67)               ; 「最高」行
(define P_VAL2 82)               ; 最高分值行
(define P_R1 158)                ; 「步数」行
(define P_R2 174)                ; 「撤销」行
(define P_R3 192)                ; 「存档」行
(define P_BOT 0)                 ; 面板内容底边（布局收敛判据）
(define P_NEED_W 0)              ; 面板内容所需宽度（布局收敛判据）
(define P_BTX 12)                ; 按钮标签 px
(define P_BINK 11)               ; 按钮标签墨高

;; 方块数字（格子装不下时收小）
(define PTX 12)
(define TSDW 7)
(define INKT 11)

;; 手势阈值：位移超过它才算滑动（不然就是点按）——设计 16px
(define SWIPE_MIN 16)

;; 动效：一步的滑动用 AN_N 拍走完（33ms/拍 → ≈130ms）
(define AN_N 4)

;; 自动存档
(define SAVE_PATH "data/2048.txt")
(define SAVE_IDLE 20)

;; ---- 配色（经典 2048 的暖色块 + 本机 App 的深色底） ----------------------

(define C_PAGE_R 13) (define C_PAGE_G 15) (define C_PAGE_B 19)
(define C_HDR_R 24) (define C_HDR_G 27) (define C_HDR_B 34)
(define C_PANEL_R 20) (define C_PANEL_G 23) (define C_PANEL_B 29)
(define C_BOARD_R 30) (define C_BOARD_G 33) (define C_BOARD_B 40)
(define C_EMPTY_R 44) (define C_EMPTY_G 48) (define C_EMPTY_B 56)
(define C_BTN_R 48) (define C_BTN_G 52) (define C_BTN_B 64)
(define C_BTN_OFF_R 34) (define C_BTN_OFF_G 37) (define C_BTN_OFF_B 46)

;; ---- 状态 ---------------------------------------------------------------

(define dirty 1)         ; 需要重绘
(define an_t 0)          ; 动效剩余拍数（0 = 没有动效）
(define overlay 0)       ; 0 无 / 1 有浮层
(define ov_kind 1)       ; 1 = 达成 2048 / 2 = 终局
(define save_ok 0)       ; 最近一次落盘是否成功
(define save_dirty 0)    ; 有未落盘的改动
(define save_idle 0)     ; 距上次改动经过的拍数
(define tprev 0)         ; 上一拍的触屏电平
(define gest 0)          ; 1 = 正在跟踪一次可用的手势
(define gsx 0) (define gsy 0)   ; 手势起点
(define glx 0) (define gly 0)   ; 最近触点
(define kc 0)            ; 键盘边沿码
(define _timer 0)

;; 类加载的临时量（避免同名跨调用链串味；每个函数一组前缀）
(define tn 0) (define nd 0)      ; 画数字
(define d_i 0) (define d_ex 0) (define d_s 0)  ; 画方块
(define d_px 0) (define d_py 0) (define d_sx 0) (define d_sy 0)
(define f_dx 0) (define f_dy 0) (define f_adx 0) (define f_ady 0)
(define l_s "")                  ; 读档

;; ---- 数字字模（运行期不造字符串：mlp/callcc 同款做法） -------------------

(define DGS '("0" "1" "2" "3" "4" "5" "6" "7" "8" "9"))

(define ndig
  (lambda (vv)
    {
      (define n 1)
      (define t 10.0)
      (while (>= vv t) { (set! t (* t 10.0)) (set! n (+ n 1)) })
      n
    }))

;; 左对齐画一个非负整数（字号 px + 字模步进 st 都作为参数），返回画掉的宽度
(define draw_int
  (lambda (vv x y st px r g b)
    {
      (define n (ndig vv))
      (define t 1.0)
      (define i 1)
      (define d 0)
      (define rem vv)
      (while (< i n) { (set! t (* t 10.0)) (set! i (+ i 1)) })
      (set! i 0)
      (while (< i n)
        {
          (set! d (Math.floor (/ rem t)))
          (Gfx.draw_text_px px (get_item DGS d) (+ x (* i st)) y r g b)
          (set! rem (- rem (* d t)))
          (set! t (/ t 10.0))
          (set! i (+ i 1))
        })
      (* n st)
    }))

;; 右对齐到 x = right 的位置（面板里的数值列）
(define draw_int_rt
  (lambda (vv right y st px r g b)
    {
      (define n (ndig vv))
      (draw_int vv (- right (* n st)) y st px r g b)
    }))

;; ---- 方块配色 -----------------------------------------------------------

(define tc_r 0) (define tc_g 0) (define tc_b 0)   ; 底
(define tt_r 0) (define tt_g 0) (define tt_b 0)   ; 字

(define tile_color
  (lambda (e)
    (cond
      ((== e 1)  { (set! tc_r 238) (set! tc_g 228) (set! tc_b 218) (set! tt_r 104) (set! tt_g 94) (set! tt_b 84) })
      ((== e 2)  { (set! tc_r 237) (set! tc_g 224) (set! tc_b 200) (set! tt_r 104) (set! tt_g 94) (set! tt_b 84) })
      ((== e 3)  { (set! tc_r 242) (set! tc_g 177) (set! tc_b 121) (set! tt_r 250) (set! tt_g 248) (set! tt_b 244) })
      ((== e 4)  { (set! tc_r 245) (set! tc_g 149) (set! tc_b 99)  (set! tt_r 250) (set! tt_g 248) (set! tt_b 244) })
      ((== e 5)  { (set! tc_r 246) (set! tc_g 124) (set! tc_b 95)  (set! tt_r 250) (set! tt_g 248) (set! tt_b 244) })
      ((== e 6)  { (set! tc_r 246) (set! tc_g 94)  (set! tc_b 59)  (set! tt_r 250) (set! tt_g 248) (set! tt_b 244) })
      ((== e 7)  { (set! tc_r 237) (set! tc_g 207) (set! tc_b 114) (set! tt_r 250) (set! tt_g 248) (set! tt_b 244) })
      ((== e 8)  { (set! tc_r 237) (set! tc_g 204) (set! tc_b 97)  (set! tt_r 250) (set! tt_g 248) (set! tt_b 244) })
      ((== e 9)  { (set! tc_r 237) (set! tc_g 200) (set! tc_b 80)  (set! tt_r 250) (set! tt_g 248) (set! tt_b 244) })
      ((== e 10) { (set! tc_r 237) (set! tc_g 197) (set! tc_b 63)  (set! tt_r 250) (set! tt_g 248) (set! tt_b 244) })
      ((== e 11) { (set! tc_r 237) (set! tc_g 194) (set! tc_b 46)  (set! tt_r 250) (set! tt_g 248) (set! tt_b 244) })
      (else      { (set! tc_r 94)  (set! tc_g 196) (set! tc_b 204) (set! tt_r 14)  (set! tt_g 40)  (set! tt_b 44) }))))

;; ============================================================================
;; 版面工具：设计 px → 屏幕 px、宿主字模度量、墨迹盒居中
;; ============================================================================
;; 解释器没有 min/max/let；算术恒二元。
(define mini (lambda (a b) (if (< a b) a b)))
(define maxi (lambda (a b) (if (> a b) a b)))
(define rint (lambda (x) (Math.round x)))

;; 设计 px → 屏幕 px（厚度/间距/内衬/半径；0 仍为 0，其余下限 1）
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

;; 墨迹在 [y, y+h) 里垂直居中后的**墨迹顶**（draw_text_px 的 y 就是墨迹顶）
(define vcen (lambda (y h) (+ y (Math.floor (/ (- h INKM) 2.0)))))

;; 在矩形里居中画一行字：墨迹盒垂直居中 + 水平居中；比盒子宽就贴左缘。
;; ih 由调用方按该字号预算好传进来（避免每帧重复问宿主）
(define tbox_ik
  (lambda (s x y w h px ih r g b)
    {
      (define ww (twp px s))
      (define tx (if (> ww w) x (+ x (Math.floor (/ (- w ww) 2.0)))))
      (Gfx.draw_text_px px s tx (+ y (Math.floor (/ (- h ih) 2.0))) r g b)
    }))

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
;; 版面现算
;; ============================================================================

;; 面板几何（全部由 PFP 派生）。layout_init 会从 PM 起逐 px 收小重跑本函数。
;; 设计基准（12px 预置字模 = 行高 15 / 墨高 11 + K=1）：按钮 104×22、行 28/42/62/76、
;; 按钮 96/122、步数/撤销/存档 152/168/188——下面的公式在该基准下逐项复现它们（±1px；
;; 换成矢量字体后行高略大，各行按 max(设计间距, 行高+小间距) 自动撑开）。
(define panel_geom
  (lambda ()
    {
      (set! PLH (line_h_of PFP 15))
      (set! PINK (ink_h_of PFP 11))
      (set! PSDW (maxi (rint (twp PFP "0")) 1))
      (set! BTN_X (+ PX PAD))
      (set! BTN_W (maxi (- PW (* 2 PAD)) 8))
      (set! BTN_H (maxi (rint (* 1.4667 (* 1.0 PLH))) (+ PINK (u 4))))
      (set! P_LAB1 (+ BY (u 4)))
      (set! P_VAL1 (+ P_LAB1 (maxi (u 14) PLH)))
      (set! P_LAB2 (+ P_VAL1 (maxi (u 20) (+ PLH (u 5)))))
      (set! P_VAL2 (+ P_LAB2 (maxi (u 14) PLH)))
      (set! BTN_NEW_Y (+ P_VAL2 (maxi (u 20) (+ PLH (u 5)))))
      (set! BTN_UND_Y (+ (+ BTN_NEW_Y BTN_H) (u 4)))
      (set! P_R1 (+ (+ BTN_UND_Y BTN_H) (u 8)))
      (set! P_R2 (+ P_R1 (maxi (u 16) (+ PLH (u 1)))))
      (set! P_R3 (+ P_R1 (maxi (u 36) (+ (* 2 (+ PLH (u 1))) (u 4)))))
      (set! P_BOT (+ P_R3 PINK))
      ;; 按钮标签：2 个汉字，放不下就收字号
      (set! P_BTX (fit_px "新局" (- BTN_W (* 2 (u 2))) PFP))
      (set! P_BINK (ink_h_of P_BTX 11))
      ;; 内容所需宽度：内衬×2 + 最宽标签 + 间隙 + 6 位数字
      (set! P_NEED_W (+ (+ (* 2 PAD) (maxi (maxi (twp PFP "分数") (twp PFP "最高"))
                                          (maxi (twp PFP "步数") (twp PFP "存档"))))
                        (+ (u 4) (* 6 PSDW))))
    }))

;; 浮层几何（胜利 / 终局对话框；确定性态，窗口尺寸变化时才重算）
(define overlay_geom
  (lambda ()
    {
      (set! OV_LH (line_h_of PM 15))
      (set! OV_INK (ink_h_of PM 11))
      (set! OV_PAD (maxi (u 12) 4))
      (set! OV_GAP (u 4))
      (set! OV_BH (maxi (rint (* 1.6 (* 1.0 OV_LH))) (+ OV_INK (u 6))))
      (set! OV_TW (maxi (twp PM "达成 2048！") (twp PM "无路可走")))
      (set! OV_SW2 (maxi (twp PM "继续可以追求更高分") (twp PM "点新局再来一局")))
      ;; 宽：设计 0.65×屏宽；至少装得下最宽的文案；不越屏幕
      (set! OV_W (maxi (rint (* 0.65 (* 1.0 SW))) (+ (maxi OV_TW OV_SW2) (* 2 OV_PAD))))
      (set! OV_W (mini OV_W (maxi (- SW (* 2 (u 4))) 32)))
      ;; 高：设计 0.4×屏高；至少装得下 标题 + 副标题 + 按钮
      (set! OV_H (+ (+ (+ (+ (+ (+ (u 12) OV_LH) (u 5)) OV_LH) (u 15)) OV_BH) (u 10)))
      (set! OV_H (maxi OV_H (rint (* 0.4 (* 1.0 SH)))))
      (set! OV_H (mini OV_H (maxi (- SH (* 2 (u 4))) 24)))
      (set! OV_X (Math.floor (/ (* 1.0 (- SW OV_W)) 2.0)))
      (set! OV_Y (+ (Math.floor (/ (* 1.0 (- SH OV_H)) 2.0)) (u 4)))
      (set! OV_TY (+ OV_Y (u 12)))
      (set! OV_SY (+ (+ OV_TY OV_LH) (u 5)))
      (set! OV_BY (- (- (+ OV_Y OV_H) (u 10)) OV_BH))
      (set! OV_BW (Math.floor (/ (* 1.0 (- (- OV_W (* 2 OV_PAD)) OV_GAP)) 2.0)))
      (set! OV_B1_X (+ OV_X OV_PAD))
      (set! OV_B2_X (+ (+ OV_B1_X OV_BW) OV_GAP))
      ;; 文案/按钮标签字号（放不下就收小）
      (set! OV_TPX (fit_px "达成 2048！" (- OV_W (* 2 OV_PAD)) PM))
      (set! OV_SPX (fit_px "继续可以追求更高分" (- OV_W (* 2 OV_PAD)) PM))
      (set! OV_BPX (fit_px "新局" (- OV_BW (* 2 (u 4))) PM))
      (set! OV_BINK (ink_h_of OV_BPX 11))
    }))

;; 诊断行（e2e 探针据此重算版面公式；每次 layout_init 一条）
(define diag_layout
  (lambda ()
    {
      (display "[g2048] layout screen=") (display SW) (display "x") (display SH)
      (display " k=") (display K)
      (display " sc=") (display SC)
      (display " pm=") (display PM)
      (display " lhm=") (display LHM)
      (display " inkm=") (display INKM)
      (display " hdr=") (display HDR_H)
      (display " ft=") (display FT_H)
      (display " m=") (display MG)
      (display " gp=") (display GP)
      (display " pt=") (display PT)
      (display " pb=") (display PB)
      (display " board=") (display BX) (display ",") (display BY) (display ",")
      (display BS) (display ",") (display TS)
      (display " panel=") (display PX) (display ",") (display PW) (display ",") (display PAD)
      (display " btn=") (display BTN_X) (display ",") (display BTN_W) (display ",")
      (display BTN_H) (display ",") (display BTN_NEW_Y) (display ",") (display BTN_UND_Y)
      (display " prow=") (display P_LAB1) (display ",") (display P_VAL1) (display ",")
      (display P_LAB2) (display ",") (display P_VAL2) (display ",")
      (display P_R1) (display ",") (display P_R2) (display ",") (display P_R3)
      (display " pfp=") (display PFP) (display ",") (display PSDW) (display ",")
      (display P_BOT) (display ",") (display P_BTX)
      (display " tilef=") (display PTX) (display ",") (display TSDW) (display ",") (display INKT)
      (display " ov=") (display OV_X) (display ",") (display OV_Y) (display ",")
      (display OV_W) (display ",") (display OV_H) (display ",") (display OV_TY)
      (display ",") (display OV_SY)
      (display " ovb=") (display OV_B1_X) (display ",") (display OV_B2_X) (display ",")
      (display OV_BY) (display ",") (display OV_BW) (display ",") (display OV_BH)
      (display " ex=") (display EX.btn_w) (display ",") (display EX.btn_h) (display ",")
      (display EX.btn_margin) (display ",") (display (EX.bx))
      (display " swipe=") (display SWIPE_MIN)
      (newline)
    }))

;; 版面现算（启动一次；从后台/设置页回来时经 (EX.on_resume relayout) 再算一次——
;; 用户可能先去设置里改了字号）。一切屏幕 px 几何都在这里定下来。
(define layout_init
  (lambda ()
    {
      (define pxm 12)
      (define kx 0.0)
      (define ky 0.0)
      (define kf 0.0)
      (define av 0)
      (define bsv 0)
      (define bsh 0.0)
      (define i 0)
      (define fitw 0)
      (define prevw 0)
      (define shrink 1)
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
      (set! PM (mini pxm (maxi (rint (* 12.0 K)) 8)))
      (set! LHM (line_h_of PM 15))
      (set! INKM (ink_h_of PM 11))
      ;; ---- ② 两条栏：顶栏 = round(1.6 × 中号行高)（下限：容得下「退出」按钮）-–
      ;; 先 (EX.set_bar_h 0) 让 exit.scm 用**当前字号**重算自己的按钮几何（拿到 btn_h），
      ;; 再定栏高，最后 (EX.set_bar_h 栏高) 让按钮在栏内垂直居中。
      (EX.set_bar_h 0)
      (set! HDR_H (maxi (rint (* 1.6 (* 1.0 LHM))) EX.btn_h))
      (EX.set_bar_h HDR_H)
      (set! FT_H (maxi (rint (* 1.2 (* 1.0 LHM))) (+ LHM (u 2))))
      ;; ---- ③ 边距（设计 px：外边距 6 / 格缝 4 / 上衬 4 / 下衬 2 / 内衬 4）----
      (set! MG (u 6))
      (set! GP (u 4))
      (set! PT (u 4))
      (set! PB (u 2))
      (set! PAD (u 4))
      (set! SWIPE_MIN (maxi (u 16) 8))
      ;; ---- ④ 棋盘边长：先「竖向可用高度」，再「横向余量（棋盘:面板 = 196:108）」----
      (set! av (maxi (- (- SW (* 2 MG)) GP) 32))
      (set! bsv (maxi (- (- (- (- SH FT_H) HDR_H) PT) PB) 32))
      (set! bsh (Math.floor (/ (* 1.0 av) 1.5510)))       ; 1 + 108/196 = 1.551
      (set! BS (mini bsv bsh))
      (if (< BS 24) (set! BS 24) #f)
      ;; 量化成整格：BS = 4·TS + 5·GP
      (set! TS (maxi (Math.floor (/ (* 1.0 (- BS (* 5 GP))) 4.0)) 6))
      (set! BS (+ (* 4 TS) (* 5 GP)))
      ;; ---- ⑤ 面板宽：棋盘 × 108/196，夹在 [下限, 行宽的一半] ----
      (set! PW (maxi (rint (* 0.5510 (* 1.0 BS))) (maxi (u 60) 24)))
      (set! PW (mini PW (maxi (Math.floor (* 0.5 (* 1.0 av))) 16)))
      (if (> (+ BS PW) av)
          { (set! BS (maxi (- av PW) 24))
            (set! TS (maxi (Math.floor (/ (* 1.0 (- BS (* 5 GP))) 4.0)) 6))
            (set! BS (+ (* 4 TS) (* 5 GP))) }
          #f)
      (set! PW (maxi (rint (* 0.5510 (* 1.0 BS))) (maxi (u 60) 24)))
      (set! PW (mini PW (maxi (Math.floor (* 0.5 (* 1.0 av))) 16)))
      (if (> (+ BS PW) av) (set! PW (maxi (- av BS) 16)) #f)
      ;; ---- ⑥ 定位：整块水平居中；棋盘在 [顶栏底, 底栏顶] 之间竖向居中 ----
      (set! BX (+ MG (maxi (Math.floor (/ (* 1.0 (- (- av (+ BS PW)) 0)) 2.0)) 0)))
      (set! BY (+ (+ HDR_H PT) (maxi (Math.floor (/ (* 1.0 (- bsv BS)) 2.0)) 0)))
      (set! PX (+ (+ BX BS) GP))
      ;; ---- ⑦ 16 个格子的坐标表 ----
      (set! i 0)
      (while (< i 16)
        {
          (set_item! XS i (+ (+ BX GP) (* (Math.floor (mod i 4)) (+ TS GP))))
          (set_item! YS i (+ (+ BY GP) (* (Math.floor (/ (* 1.0 i) 4.0)) (+ TS GP))))
          (set! i (+ i 1))
        })
      ;; ---- ⑧ 面板文字字号：从 PM 起逐 px 收小，直到宽/高都装得下 ----
      (set! PFP (mini PM 48))
      (panel_geom)
      (set! shrink 1)
      (set! prevw (+ P_NEED_W P_BOT))
      (while (and (and (== shrink 1) (> PFP 8))
                  (or (> P_NEED_W (- PW (* 2 PAD)))
                      (> P_BOT (maxi (- (+ BY BS) (u 2)) 8))))
        {
          (set! PFP (- PFP 1))
          (panel_geom)
          (if (< (+ P_NEED_W P_BOT) prevw)
              (set! prevw (+ P_NEED_W P_BOT))
              (set! shrink 0))
        })
      ;; ---- ⑨ 方块数字字号：4 位数（设计里最高档 8192）装进格子即可 ----
      (set! PTX (mini PM 48))
      (set! fitw (maxi (- TS (* 2 (u 4))) 8))
      (set! prevw (twp PTX "8888"))
      (set! shrink 1)
      (while (and (and (== shrink 1) (> PTX 8)) (> prevw fitw))
        {
          (set! PTX (- PTX 1))
          (if (< (twp PTX "8888") prevw)
              (set! prevw (twp PTX "8888"))
              (set! shrink 0))
        })
      (set! TSDW (maxi (rint (twp PTX "0")) 1))
      (set! INKT (ink_h_of PTX 11))
      ;; ---- ⑩ 浮层 ----
      (overlay_geom)
      (diag_layout)
    }))

;; 字号/画布变了就重算 + 重绘（从设置页/后台回来时由 exit.scm 调用）
(define relayout
  (lambda ()
    {
      (layout_init)
      (render)
    }))

;; ---- 绘制：方块 ---------------------------------------------------------

(define draw_tile
  (lambda (ex px py)
    {
      (tile_color ex)
      (Gfx.fill_rect px py TS TS tc_r tc_g tc_b)
      (set! tn (get_item G.VALS ex))
      (set! nd (ndig tn))
      (draw_int tn
                (+ px (Math.floor (/ (- TS (* nd TSDW)) 2.0)))
                (+ py (Math.floor (/ (- TS INKT) 2.0)))
                TSDW PTX tt_r tt_g tt_b)
    }))

;; 一个方块（ex）画在格子 i 处 / 或动效中的插值位置
(define draw_tiles
  (lambda ()
    {
      (set! d_i 0)
      (while (< d_i 16)
        {
          (set! d_ex (G.cell d_i))
          (if (> d_ex 0)
              {
                (set! d_px (get_item XS d_i))
                (set! d_py (get_item YS d_i))
                (set! d_s (get_item G.an_src d_i))
                (if (> an_t 0)
                    (if (and (>= d_s 0) (not (== d_s d_i)))
                        {
                          (set! d_sx (get_item XS d_s))
                          (set! d_sy (get_item YS d_s))
                          (set! d_px (+ d_sx (Math.round (* (- (get_item XS d_i) d_sx)
                                                           (/ (- AN_N an_t) AN_N)))))
                          (set! d_py (+ d_sy (Math.round (* (- (get_item YS d_i) d_sy)
                                                           (/ (- AN_N an_t) AN_N)))))
                        }
                        #f)
                    #f)
                (draw_tile d_ex d_px d_py)
              }
              #f)
          (set! d_i (+ d_i 1))
        })
    }))

;; ---- 绘制：面板 / 顶栏 / 底栏 / 浮层 -------------------------------------

(define draw_btn
  (lambda (by0 label on)
    {
      (if (== on 1)
          (Gfx.fill_rect BTN_X by0 BTN_W BTN_H C_BTN_R C_BTN_G C_BTN_B)
          (Gfx.fill_rect BTN_X by0 BTN_W BTN_H C_BTN_OFF_R C_BTN_OFF_G C_BTN_OFF_B))
      (Gfx.draw_rect BTN_X by0 BTN_W BTN_H 92 98 118)
      (tbox_ik label BTN_X by0 BTN_W BTN_H P_BTX P_BINK 226 232 242)
    }))

(define draw_panel
  (lambda ()
    {
      (define rgt 0)
      (define stt "")
      (Gfx.fill_rect PX BY PW BS C_PANEL_R C_PANEL_G C_PANEL_B)
      ;; 极端字号下（面板字号已收到 8px 仍放不下）按面板矩形裁剪，绝不允许糊到外面
      (Gfx.set_clip PX BY PW BS)
      (set! rgt (- (+ PX PW) PAD))
      (Gfx.draw_text_px PFP "分数" (+ PX PAD) P_LAB1 120 130 150)
      (draw_int_rt G.score rgt P_VAL1 PSDW PFP 244 214 130)
      (Gfx.draw_text_px PFP "最高" (+ PX PAD) P_LAB2 120 130 150)
      (draw_int_rt G.best rgt P_VAL2 PSDW PFP 176 214 200)
      (draw_btn BTN_NEW_Y "新局" 1)
      (draw_btn BTN_UND_Y "撤销" (if (> G.und_n 0) 1 0))
      (Gfx.draw_text_px PFP "步数" (+ PX PAD) P_R1 120 130 150)
      (draw_int_rt G.nmove rgt P_R1 PSDW PFP 170 180 198)
      (Gfx.draw_text_px PFP "撤销" (+ PX PAD) P_R2 120 130 150)
      (draw_int_rt G.und_n rgt P_R2 PSDW PFP 170 180 198)
      (Gfx.draw_text_px PFP "存档" (+ PX PAD) P_R3 120 130 150)
      (if (== save_dirty 1)
          { (set! stt "待存")
            (Gfx.draw_text_px PFP stt (- rgt (twp PFP stt)) P_R3 214 176 96) }
          (if (== save_ok 1)
              { (set! stt "已存")
                (Gfx.draw_text_px PFP stt (- rgt (twp PFP stt)) P_R3 120 196 140) }
              { (set! stt "未存")
                (Gfx.draw_text_px PFP stt (- rgt (twp PFP stt)) P_R3 150 120 120) }))
      (Gfx.reset_clip)
    }))

(define draw_header
  (lambda ()
    {
      (define ttl_w 0)
      (define sub_x 0)
      (Gfx.fill_rect 0 0 SW HDR_H C_HDR_R C_HDR_G C_HDR_B)
      (set! ttl_w (twp PM "2048"))
      (Gfx.draw_text_px PM "2048" (u 6) (vcen 0 HDR_H) 240 196 96)
      ;; 副标题：放不下就不画（宁可没有，也不能压到右上角的「退出」按钮）
      (set! sub_x (+ (+ (u 6) ttl_w) (u 8)))
      (if (<= (+ sub_x (twp PM "滑动合并数字")) (- (EX.bx) (u 4)))
          (Gfx.draw_text_px PM "滑动合并数字" sub_x (vcen 0 HDR_H) 120 134 158)
          #f)
    }))

(define draw_footer
  (lambda ()
    {
      (Gfx.fill_rect 0 (- SH FT_H) SW FT_H 20 23 29)
      (Gfx.draw_text_px PM "滑动屏幕移动 · 方向键亦可" (u 6)
                        (+ (- SH FT_H) (vcen 0 FT_H)) 118 128 148)
    }))

(define draw_overlay
  (lambda ()
    {
      (Gfx.fill_rect OV_X OV_Y OV_W OV_H 18 20 26)
      (Gfx.draw_rect OV_X OV_Y OV_W OV_H 122 132 152)
      (Gfx.draw_rect (+ OV_X 1) (+ OV_Y 1) (- OV_W 2) (- OV_H 2) 40 46 58)
      (Gfx.set_clip OV_X OV_Y OV_W OV_H)
      (if (== ov_kind 1)
          {
            (tbox_ik "达成 2048！" OV_X OV_TY OV_W OV_LH OV_TPX OV_INK 244 214 130)
            (tbox_ik "继续可以追求更高分" OV_X OV_SY OV_W OV_LH OV_SPX OV_INK 170 180 200)
          }
          {
            (tbox_ik "无路可走" OV_X OV_TY OV_W OV_LH OV_TPX OV_INK 240 150 140)
            (tbox_ik "点新局再来一局" OV_X OV_SY OV_W OV_LH OV_SPX OV_INK 170 180 200)
          })
      (Gfx.fill_rect OV_B1_X OV_BY OV_BW OV_BH 48 52 64)
      (Gfx.draw_rect OV_B1_X OV_BY OV_BW OV_BH 92 98 118)
      (tbox_ik "新局" OV_B1_X OV_BY OV_BW OV_BH OV_BPX OV_BINK 226 232 242)
      (Gfx.fill_rect OV_B2_X OV_BY OV_BW OV_BH 46 66 54)
      (Gfx.draw_rect OV_B2_X OV_BY OV_BW OV_BH 96 132 104)
      (if (== ov_kind 1)
          (tbox_ik "继续" OV_B2_X OV_BY OV_BW OV_BH OV_BPX OV_BINK 220 240 224)
          (tbox_ik "撤销" OV_B2_X OV_BY OV_BW OV_BH OV_BPX OV_BINK 220 240 224))
      (Gfx.reset_clip)
    }))

;; ---- 整帧绘制 -----------------------------------------------------------

(define render
  (lambda ()
    {
      ;; 文字一律走显式 px 接口（draw_text_px / tbox_ik），**不再**依赖
      ;; (Gfx.set_font) 的进程级单例——它的状态与 App 实例的生命周期不一致
      ;; （别的 App 可能把它切成 16px），而本 App 的字号由 layout_init 现算。
      (Gfx.fill_rect 0 0 SW SH C_PAGE_R C_PAGE_G C_PAGE_B)
      (draw_header)
      ;; 棋盘：先铺深色底，再逐格铺浅色空格
      (Gfx.fill_rect BX BY BS BS C_BOARD_R C_BOARD_G C_BOARD_B)
      (set! d_i 0)
      (while (< d_i 16)
        {
          (Gfx.fill_rect (get_item XS d_i) (get_item YS d_i) TS TS
                         C_EMPTY_R C_EMPTY_G C_EMPTY_B)
          (set! d_i (+ d_i 1))
        })
      ;; 方块（含数字）按棋盘矩形裁剪：极端字号下数字宁可被切，也不许溢到面板
      (Gfx.set_clip BX BY BS BS)
      (draw_tiles)
      (Gfx.reset_clip)
      (draw_panel)
      (draw_footer)
      (if (== overlay 1) (draw_overlay) #f)
      (EX.draw_button)
      (Gfx.refresh)
      (set! dirty 0)
    }))

;; ---- 动作 ---------------------------------------------------------------

(define do_save
  (lambda ()
    (if (Fs.write SAVE_PATH (G.save_text))
        (set! save_ok 1)
        (set! save_ok 0))
    (set! save_dirty 0)
    (set! save_idle 0)
    (set! dirty 1)))

(define new_game
  (lambda ()
    {
      (G.reseed)
      (G.reset)
      (set! overlay 0)
      (set! an_t 0)
      (set! save_dirty 1)
      (set! save_idle 0)
      (set! dirty 1)
    }))

(define do_undo
  (lambda ()
    (if (== (G.undo) 1)
        {
          (set! overlay 0)
          (set! an_t 0)
          (set! save_dirty 1)
          (set! save_idle 0)
          (set! dirty 1)
        }
        #f)))

(define dismiss_win
  (lambda ()
    {
      (G.mark_won)
      (set! overlay 0)
      (set! save_dirty 1)
      (set! save_idle 0)
      (set! dirty 1)
    }))

;; 走一步：dir 0=左 1=右 2=上 3=下。返回 1 = 真的动了。
;; 上一步的滑动动画还没播完就来了新输入 → 直接把动画**钉到终点**再走这一步：
;; 动效只是装饰，不能因为它在播就吞掉玩家的手（连划时尤其明显）。
(define play_move
  (lambda (dir)
    (if (> an_t 0) (set! an_t 0) #f)
    (if (== overlay 0)
        {
          (G.snapshot)
          (if (== (G.move dir) 1)
              {
                (G.spawn)
                (G.score_upd)
                (set! an_t AN_N)
                (set! save_dirty 1)
                (set! save_idle 0)
                (if (and (== G.won 0) (== (G.has_win) 1))
                    { (set! overlay 1) (set! ov_kind 1) }
                    (if (== (G.over) 1)
                        { (set! overlay 1) (set! ov_kind 2) }
                        #f))
                (set! dirty 1)
                1
              }
              {
                (G.unsnapshot)
                0
              })
        }
        0)))

;; ---- 触屏：滑动手势 / 点按 ---------------------------------------------

(define in_rect
  (lambda (px py rx ry rw rh)
    (and (and (>= px rx) (< px (+ rx rw)))
         (and (>= py ry) (< py (+ ry rh))))))

(define handle_tap
  (lambda (px py)
    (cond
      ((in_rect px py BTN_X BTN_NEW_Y BTN_W BTN_H) (new_game))
      ((in_rect px py BTN_X BTN_UND_Y BTN_W BTN_H) (do_undo))
      (else #f))))

(define handle_ov_tap
  (lambda (px py)
    (cond
      ((in_rect px py OV_B1_X OV_BY OV_BW OV_BH) (new_game))
      ((in_rect px py OV_B2_X OV_BY OV_BW OV_BH)
       (if (== ov_kind 1) (dismiss_win) (do_undo)))
      (else #f))))

(define do_swipe
  (lambda (dx dy)
    {
      (set! f_adx (Math.abs dx))
      (set! f_ady (Math.abs dy))
      (if (> f_adx f_ady)
          (if (> dx 0) (play_move 1) (play_move 0))
          (if (> dy 0) (play_move 3) (play_move 2)))
    }))

;; 松手：位移够大就是滑动，否则当作点按
(define finish_gesture
  (lambda ()
    {
      (set! f_dx (- glx gsx))
      (set! f_dy (- gly gsy))
      (if (== overlay 1)
          (handle_ov_tap gsx gsy)
          (if (or (> (Math.abs f_dx) SWIPE_MIN) (> (Math.abs f_dy) SWIPE_MIN))
              (do_swipe f_dx f_dy)
              (handle_tap gsx gsy)))
    }))

;; 每拍采样一次触屏电平（边沿由本 App 自己判：按下记起点、松手结算）
(define sample_touch
  (lambda ()
    {
      (if (Touch.is_pressed)
          {
            (set! glx (Touch.x))
            (set! gly (Touch.y))
            (if (== tprev 0)
                {
                  ;; 按下沿：右上角「退出」按钮热区不参与手势（热区随版面现算）
                  (set! gest 0)
                  (if (in_rect glx gly (EX.bx) 0 (+ EX.btn_w (u 8)) HDR_H)
                      #f
                      {
                        (set! gest 1)
                        (set! gsx glx)
                        (set! gsy gly)
                      })
                }
                #f)
            (set! tprev 1)
          }
          {
            (if (== tprev 1)
                {
                  (if (== gest 1) (finish_gesture) #f)
                  (set! gest 0)
                }
                #f)
            (set! tprev 0)
          })
    }))

;; 方向键（浏览器物理键盘 / 掌机实体键）：1=上 2=下 3=左 4=右
(define drain_keys
  (lambda ()
    {
      (set! kc (Key.take_press))
      (while (not (== kc 0))
        {
          (if (== kc 1)
              (play_move 2)
              (if (== kc 2)
                  (play_move 3)
                  (if (== kc 3)
                      (play_move 0)
                      (if (== kc 4) (play_move 1) #f))))
          (set! kc (Key.take_press))
        })
    }))

;; ---- 读档 ---------------------------------------------------------------

(define load_game
  (lambda ()
    {
      (set! l_s (Fs.read SAVE_PATH))
      (if (== (G.load_text l_s) 1)
          {
            (set! save_ok 1)
            (set! save_dirty 0)
            (if (and (== G.won 0) (== (G.has_win) 1))
                { (set! overlay 1) (set! ov_kind 1) }
                (if (== (G.over) 1)
                    { (set! overlay 1) (set! ov_kind 2) }
                    #f))
          }
          {
            (G.reseed)
            (G.reset)
            (set! save_ok 0)
            (set! save_dirty 1)
          })
    }))

;; ---- 主循环 -------------------------------------------------------------

(define tick
  (lambda ()
    {
      (EX.check)
      (drain_keys)
      (sample_touch)
      ;; 动效推进（每拍减一；到 0 时再画最后一帧，方块正好落在格子上）
      (if (> an_t 0)
          {
            (set! an_t (- an_t 1))
            (set! dirty 1)
          }
          #f)
      ;; 自动存档：改动后静止若干拍再落盘（不是每步都写盘）
      (if (== save_dirty 1)
          {
            (set! save_idle (+ save_idle 1))
            (if (>= save_idle SAVE_IDLE) (do_save) #f)
          }
          (set! save_idle 0))
      (if (== dirty 1) (render) #f)
    }))

;; ---- 启动 ---------------------------------------------------------------

;; 版面现算必须在第一帧之前（render 依赖全套几何），也要在 (EX.install_with) 之前
;; ——install 内部的 (scale_geom) 会按**当前字号**重算「退出」按钮，本文件的顶栏高
;; 又依赖它，所以两边各算一次、输入相同 → 结果一致。
(layout_init)
(load_game)
(EX.on_exit do_save)
(EX.install_with render)
(EX.on_resume relayout)
(render)
(set! _timer (System.set_interval 33 tick))
