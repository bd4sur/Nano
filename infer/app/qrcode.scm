;@id=qrcode
;@title=二维码
;@version=2026-12-15
;; ============================================================================
;; 二维码（QR Code）—— 灵机应用程序 · Ui + Gfx + Fs 本地库
;;
;; 运行环境：灵机（Animac）解释器 + Gfx / Key / Touch / Ui / Fs / System 本地库
;;           + 纯逻辑模块 app/lib/qr_core.scm（ISO/IEC 18004 字节模式编码器）
;;
;; **任意分辨率 / 任意字号**（2026-12-15 改造）：版面原按 **320x240 + 固定 12px 字模**
;;   写死（顶栏 16 / 底栏 16 / 二维码区 232x208 / 面板 88 宽 / 三枚按钮 80x26 @68·100·132 /
;;   规格行 @22·36·50 / 提示行 @168·182）。现全部改成**以 320x240 的版面比例为基准、
;;   由「画布尺寸 + 宿主语义字号」现算的相对尺寸**：一切屏幕 px 几何都在 (layout_init)
;;   里定下来（启动一次；从后台/设置页返回时经 (EX.on_resume) 再算一次——用户可能先在
;;   设置里改了字号），draw_* / 触屏命中只读这些模块级变量。**顶栏与底栏高 = round(1.6 ×
;;   中号行高)**，栏内文字一律按**墨迹盒**垂直居中，右上角「退出」按钮由 (EX.set_bar_h)
;;   一并在栏内居中。量出来的相对比例与验证记录见 doc/AGENTS.md 的 2026-12-15 条目。
;;
;; 做什么：
;;   1) 借宿主的文本输入控件（(Ui.input ...)，鹦鹉笼同款：全键盘拼音 / 16 键九宫格 /
;;      触屏软键盘）取一段文本，编码成二维码并画在屏幕上；
;;   2) 点「保存」把二维码写成**字符画纯文本**（黑点 = U+25CF「●」，白点 = 全角空格
;;      U+3000），文件落在业务资源根的 data/qrcode.txt：
;;        桌面：/home/bd4sur/linglong/data/qrcode.txt
;;        浏览器：MEMFS 同路径，且经 am_native_fs_on_write 同步进 IndexedDB（刷新不丢）
;;        掌机：SD 卡根 /data/qrcode.txt
;;      字符画保留 4 模块静区（标准要求），因此文件本身就是一张可直接扫描的二维码，
;;      也可以用等宽字体打印/贴进聊天窗口。
;;
;; 交互：
;;   · 「输入」按钮 / Enter —— 弹宿主输入框，提交后即生成（自动选最小版本，默认纠错 M）；
;;   · 「保存」按钮        —— 落盘字符画并回报字节数；
;;   · 「纠错 M/…」按钮    —— 纠错等级 L→M→Q→H→L 循环，按新等级重新生成；若新等级
;;                            放不下当前文本，则回退到原等级（面板显示与屏幕上的码
;;                            不脱节）并在状态条说明；
;;   · 还没有二维码时点一下画面 —— 等同「输入」；
;;   · Esc（硬键）—— 由 app/lib/exit.scm 的 (EX.check) 接管：弹全局「是否退出？」确认框；
;;     触屏不再派生返回键（要退出请用右上角的「退出」按钮或网页上的 ESC 按钮）。
;;
;; 节奏：编码在点击后同步进行（8 种掩码 × 罚分择优），期间只上屏一次"正在生成二维码…"
;; 静态提示，进程忙完才回到交互态。wasm 实测纯编码耗时：v1≈40ms、v6≈130ms、
;; v11≈300ms、v17≈570ms；提交→二维码上屏（含两次推帧）约 180~200ms（v1）。
;; 忙等期间**这几次触屏点按会被丢掉**——(native Touch) 是电平差分的，进程没在采样
;; 就看不出按下沿（见 am_native_Touch.h），所以大文本时请等画面出来再操作。
;;
;; 浏览器补充：模态框里若已呼出触屏软键盘，宿主的实体键会被软键盘电平覆盖
;; （既有行为），此时用软键盘右上角的 ENT 键提交即可；软键盘没开时实体 Enter 正常提交。
;;
;; 版面（设计基准 320x240 + 中号 12px / 行高 15 / 墨高 11；下列「旧值 → 新公式」）：
;;   · 顶栏 16 → **round(1.6 × 中号行高)**（下限：装得下一行墨迹、装得下右上角「退出」按钮）；
;;     底栏 16 → 同高，贴屏底；栏内文字一律按**墨迹盒**垂直居中，右上角按钮由
;;     (EX.set_bar_h) 在栏内居中；
;;   · 二维码区 232×208 → **面板以左、两条栏之间**（正方形含 4 模块静区、四周留 u(2)），
;;     （面板的）左边距/上下留白一律 u(n) = max(1, round(n×K))，K = min(W/320, H/240)；
;;   · 面板 88 宽 @x232 → max(u(88), min(内容实测宽, max(按钮需求, 46% 屏宽)))，贴右缘；
;;   · 规格行 @22·36·50、行距 14 → 首行 = 顶栏底 + u(6)，行距 = max(中号行高, 墨高+u(2))；
;;   · 三枚按钮 80×26 @68·100·132（步进 32）→ 宽 max(u(80), 标签实测宽+2u(6))、
;;     高 max(u(26), 墨高+2u(4))、步进 = 高 + u(6)；按钮块在「规格行底」与「提示行顶」
;;     之间**居中**（480x480 这类高屏多出来的高度落在二维码区与按钮块之间）；
;;   · 提示行 @168·182 → 贴面板底（倒数第二/第一行），放不下就不画；
;;   · 顶栏右侧 v…·M 信息右对齐到「退出」按钮左侧（改造前画到 SW-4，被按钮压住）。
;;   退化链（仅极端「字号远大于屏」才触发）：① 字号逐 px 收回（下限 8px）→ ② 按钮间距
;;   u(6)→u(2) → ③ 按钮高收到「墨迹高+2px」→ ④ 规格行 3→2→1→0 行；提示行任何时候都可放弃。
;;   字号与文字宽度全部现问宿主（(Gfx.font_role_px 1) / font_info_px / glyph_metrics /
;;   text_width_px），文字一律 (Gfx.draw_text_px) 显式给 px 绘制。
;;
;; 解释器约束（manual.md，逐条遵守）：
;;   · 算术/比较恒二参数；**没有一元取负**（写 (- 0 x)）；/ 与 mod 恒返回浮点
;;     （下标、像素坐标一律 Math.floor）；没有 min/max；
;;   · 没有 list/append/map；空表用 (cdr '(0)) 现场造；
;;   · define 无过程简写；块内不 define（define 只在 lambda 体顶层）；`set!` 的目标必须已
;;     在模块级 define（模块级变量 = 全局，lambda 体内的 define 是局部临时量）；
;;   · ⚠ 模块级临时量按"谁写谁读"分配（前缀 = 所属函数），跨函数调用链绝不共用
;;     （否则内层函数会悄悄覆盖外层循环变量）。
;; ============================================================================

(native Gfx)
(native Key)
(native Touch)
(native Ui)
(native Fs)
(native String)
(native Math)
(native System)

(import QR "app/lib/qr_core.scm")
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 全局退出确认

;; ---- 版面：设计基准（320x240 + 中号 12px）+ 运行时现算 --------------------

(define DW 320)            ; 设计基准宽
(define DH 240)            ; 设计基准高
(define SW 320)            ; 屏宽（屏幕 px，(layout_init) 现测）
(define SH 240)            ; 屏高（同上）
(define K 1.0)             ; min(SW/320, SH/240)：厚度量（边距/内缩/圆角）的比例

(define PM 12)             ; 有效中号字号（px；极端字号下会被逐 px 收小）
(define PMW 12)            ; 宿主给的中号字号（诊断用；未降档时 = PM）
(define LH 15)             ; 中号行高（px，现问宿主）
(define IH 11)             ; 中号墨高（「中」的基线上高 + 下深，px）

;; 两条栏（顶栏 / 底栏）—— 高度相同 = round(1.6 × 中号行高)
(define BAR_H 24)          ; 栏高
(define BAR_TY 6)          ; 顶栏文字墨迹顶
(define BOT_Y 216)         ; 底栏起始 y（= SH - BAR_H）
(define BOT_TY 222)        ; 底栏文字墨迹顶

;; 二维码区（正方形在其中居中）
(define QR_W 232)          ; 区宽（= 面板左缘 x）
(define QR_H 192)          ; 区高（= SH - 2×栏高）
(define QR_Y0 24)          ; 区顶（= 顶栏底）
(define QR_PAD 2)          ; 二维码四周留白（白底不贴区边/面板）

;; 右侧面板
(define PADX 4)            ; 面板内缩（左右各一份）
(define PANEL_X 232)       ; 面板左缘
(define PANEL_W 88)        ; 面板宽
(define KV_Y 30)           ; 规格行首行行顶
(define KV_P 15)           ; 规格行行距（= 中号行高）
(define KV_N 3)            ; 画几行规格（极端情形下 3→2→1→0）
(define KV_BOT 75)         ; 规格行底（KV_N 行之后）
(define BTN_X 236)         ; 按钮左缘（面板内居中）
(define BTN_W 80)          ; 按钮宽
(define BTN_H 26)          ; 按钮高
(define BTN_Y1 82)         ; 输入
(define BTN_Y2 114)        ; 保存
(define BTN_Y3 146)        ; 纠错
(define HINT_Y1 180)       ; 提示行 1（行顶）
(define HINT_Y2 195)       ; 提示行 2（行顶）
(define HINT_SHOW 1)       ; 提示行是否画得下（退化链第一级：放不下就不画）

;; 顶栏右端：右上角「退出」按钮（exit.scm 画）的左缘，以及标题/信息的可用范围
(define EXL 270)           ; 「退出」按钮左缘
(define TITLE_W 36)        ; 标题实测宽
(define INFO_X 48)         ; 规格信息左缘（留位，实际右对齐到 INFO_R）
(define INFO_R 266)        ; 规格信息右缘

;; ---- 配色 ----------------------------------------------------------------

(define C_BG_R 16)  (define C_BG_G 18)  (define C_BG_B 24)
(define C_HDR_R 28) (define C_HDR_G 34) (define C_HDR_B 46)
(define C_PANEL_R 22) (define C_PANEL_G 26) (define C_PANEL_B 34)
(define C_TXT_R 232) (define C_TXT_G 238) (define C_TXT_B 246)
(define C_MUT_R 132) (define C_MUT_G 142) (define C_MUT_B 160)
(define C_ACC_R 120) (define C_ACC_G 200) (define C_ACC_B 255)
(define C_SAVE_R 40) (define C_SAVE_G 130) (define C_SAVE_B 90)

;; ---- 数据路径 ------------------------------------------------------------

(define QR_PATH "data/qrcode.txt")
(define BLACK "●")         ; U+25CF 黑圆点
(define WHITE "　")        ; U+3000 全角空格（与黑点等宽，字符画才是正方形）

;; ---- 状态 ----------------------------------------------------------------

(define a_text "")         ; 当前文本
(define a_ec 1)            ; 纠错等级索引 0=L 1=M 2=Q 3=H
(define a_has 0)           ; 是否已有二维码
(define a_ver 0)           ; 版本
(define a_n 0)             ; 边长模块数
(define a_mask 0)          ; 掩码
(define a_nbytes 0)        ; 文本 UTF-8 字节数
(define a_mat (cdr '(0)))  ; 扁平模块矩阵
(define a_status "点「输入」或按 Enter 开始")
(define a_ts 0)            ; 定时器编号
(define a_scale 1)         ; 每模块像素
(define a_qx 0)            ; 二维码白底左上角
(define a_qy 0)
(define a_qw 0)

;; ---- 模块级临时量（前缀 = 归属函数）--------------------------------------

;; tw / 文本度量
(define t_w 0)
;; layout_init（l_ 前缀）
(define l_kx 0.0)
(define l_ky 0.0)
(define l_need 0)
(define l_loop 1)
(define l_max 0)
(define l_kvp 0)
(define l_bh 0)
(define l_lim 0)
(define l_blk 0)
(define l_free 0)
(define l_j 0)
(define l_s "")
(define l_region 0)
(define l_gap 6)
(define l_bhmin 12)
;; clip_at / clip_px
(define c_i 0)
(define c_n 0)
(define c_acc "")
(define c_ch "")
;; fit_px
(define f_p 12)
;; draw_header
(define h_s "")
;; draw_qr
(define d_m 0)
(define d_avail 0)
(define d_r 0)
(define d_c 0)
(define d_c2 0)
(define d_px 12)
(define d_px2 12)
(define d_ih 11)
(define d_s "")
(define d_s2 "")
;; draw_button
(define bt_l "")
;; draw_panel / draw_bottom
(define p_s "")
(define b_s "")
;; qart（字符画）
(define qa_r 0)
(define qa_c 0)
(define qa_line "")
(define qa_out "")
;; generate
(define g_rc 0)
;; do_input
(define i_txt "")
(define e_prev 0)
(define e_bad "")
;; on_tick
(define t_k 0)
(define t_tx 0)
(define t_ty 0)
;; do_save
(define s_txt "")
(define s_ok #f)

;; ---- 小工具 --------------------------------------------------------------

(define i2s (lambda (x) (String.atom_to_string x)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))

;; 设计 px → 屏幕 px（尺寸/厚度/间距用；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 (rnd (* n K)) 1))))

;; 文本宽度（px）：交给宿主按**当前字号**实测（不假设 7/12 步进——非基准分辨率下宿主
;; 切到矢量字体 MiSans，ASCII 步进比等宽字模宽 50% 以上，任何"每字定宽"的推算都会错）。
(define tw (lambda (s) (Gfx.text_width_px PM s)))

;; 字模度量（布局期用）：行高 / 墨高（墨高 = CJK「中」的基线上高 + 基线下深）
(define line_h_of
  (lambda (px fb)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 (rnd (get_item fi 2)) 1) fb)))
(define ink_h_of
  (lambda (px fb)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; U+4E2D「中」
    (if (list? gm) (max2 (rnd (+ (get_item gm 1) (get_item gm 2))) 1) fb)))

;; 现算字号度量（PM 变了一定要重算）
(define metrics
  (lambda ()
    (begin
      (set! LH (line_h_of PM 15))
      (set! IH (ink_h_of PM 11)))))

;; 在 [y, y+h) 里按**墨迹盒**垂直居中 → 墨迹顶（draw_text_px 的 y 是墨迹顶；
;; 按行框居中会整体偏上，因为 CJK 行框含降部留白）
(define vcen
  (lambda (y h)
    (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))

;; 按**给定字号**的像素宽裁剪（放得下就原样返回，不分配）
(define clip_at
  (lambda (s maxw px)
    (begin
      (if (<= (Gfx.text_width_px px s) maxw)
          s
          (begin
            (set! c_n (String.length s))
            (set! c_acc "")
            (set! c_i 0)
            (while (< c_i c_n)
              (begin
                (set! c_ch (String.concat c_acc (String.charAt s c_i)))
                (if (<= (Gfx.text_width_px px c_ch) maxw)
                    (set! c_acc c_ch)
                    (set! c_i (+ c_n 1)))
                (set! c_i (+ c_i 1))))
            c_acc)))))

;; 按当前字号裁剪
(define clip_px (lambda (s maxw) (clip_at s maxw PM)))

;; 字号收小到放得下为止（下限 8px）；放得下就原样返回 base
(define fit_px
  (lambda (s maxw base)
    (begin
      (set! f_p base)
      (while (and (> f_p 8) (> (Gfx.text_width_px f_p s) maxw))
        (set! f_p (- f_p 1)))
      f_p)))

;; 右对齐绘制
(define draw_text_right
  (lambda (s x_right y r g b)
    (Gfx.draw_text_px PM s (- x_right (tw s)) y r g b)))

;; "标签 值" 一行：标签用暗色，值用亮色；文字墨迹在 [y, y+KV_P) 里垂直居中
(define draw_kv
  (lambda (label value y)
    (begin
      (Gfx.draw_text_px PM label BTN_X (vcen y KV_P) C_MUT_R C_MUT_G C_MUT_B)
      (Gfx.draw_text_px PM value (+ (+ BTN_X (tw label)) (u 4))
                      (vcen y KV_P) C_TXT_R C_TXT_G C_TXT_B))))

;; 一个按钮（含边框与居中文字）：文字按墨迹盒垂直居中
(define draw_button
  (lambda (label y r g b)
    (begin
      (Gfx.fill_rect BTN_X y BTN_W BTN_H r g b)
      (Gfx.draw_rect BTN_X y BTN_W BTN_H 96 108 132)
      (set! bt_l (clip_px label (- BTN_W (* 2 (u 3)))))
      (Gfx.draw_text_px PM bt_l
        (+ BTN_X (max2 0 (Math.floor (/ (- BTN_W (tw bt_l)) 2.0))))
        (vcen y BTN_H)
        C_TXT_R C_TXT_G C_TXT_B))))

;; ============================================================================
;; 版面现算（启动一次；从后台/设置页返回时经 (EX.on_resume) 再算一次）
;; 一切屏幕 px 几何都在这里定下来，draw_* / in_btn 只读。
;; ============================================================================

(define layout_init
  (lambda ()
    (begin
      ;; ---- ① 画布尺寸 / 比例 K / 宿主字号 ----
      (set! SW (max2 (rnd (Gfx.width)) 1))
      (set! SH (max2 (rnd (Gfx.height)) 1))
      (set! l_kx (/ (* 1.0 SW) (* 1.0 DW)))
      (set! l_ky (/ (* 1.0 SH) (* 1.0 DH)))
      (set! K (max2 (min2 l_kx l_ky) 0.01))
      (set! PMW (max2 (min2 (rnd (Gfx.font_role_px 1)) 48) 8))
      (set! PM PMW)

      ;; 右上角「退出」按钮：先 (EX.set_bar_h 0) 让 exit.scm 用**当前字号**重算几何
      ;; （拿到 btn_h），栏高要装得下它，最后再 (EX.set_bar_h BAR_H) 让按钮在栏内居中。
      (EX.set_bar_h 0)

      ;; ---- ② 栏高 / 字号兜底 ----
      ;; BAR_H = round(1.6 × 中号行高)，下限 = 装得下一行墨迹、也装得下「退出」按钮。
      ;; 只有当「三枚按钮（最小高）」都排不进两条栏之间（小屏 + 超大字号）时，才逐 px
      ;; 收回界面字号——宁可整屏小一号，也不让按钮越出底栏。稳妥布局的收缩交给下面 ②b。
      (set! l_loop 1)
      (while (== l_loop 1)
        (begin
          (metrics)
          (set! BAR_H (max2 (rnd (* 1.6 LH)) (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
          (set! l_kvp (max2 LH (+ IH (u 2))))
          (set! l_bh (max2 (u 26) (+ IH (* 2 (u 4)))))
          (set! l_need (+ (+ (u 6) (* 3 (max2 (+ IH (* 2 (u 1))) (u 10)))) (* 2 (u 2))))
          (if (and (< (- SH (* 2 BAR_H)) l_need) (> PM 8))
              (set! PM (- PM 1))
              (set! l_loop 0))))
      (EX.set_bar_h BAR_H)
      (set! KV_P (max2 LH (+ IH (u 2))))
      (set! BTN_H (max2 (u 26) (+ IH (* 2 (u 4)))))
      (set! BOT_Y (- SH BAR_H))
      (set! BAR_TY (vcen 0 BAR_H))
      (set! BOT_TY (vcen BOT_Y BAR_H))

      ;; ---- ②b 极端情形（字号远大于屏）：按钮与规格行逐级让位 ----
      ;; 顺序（前一级先让，保住后面的）：① 按钮间距 u(6)→u(2)；② 按钮高收到「一行墨迹+2px」；
      ;; ③ 规格行 3→2→1→0 行。正常字号/五档预设字上下面的判据一次都不会触发。
      (set! l_region (- SH (* 2 BAR_H)))
      (set! l_gap (u 6))
      (set! l_bhmin (max2 (+ IH (* 2 (u 1))) (u 10)))
      (set! KV_N 3)
      (set! l_need (+ (+ (u 6) (* KV_N KV_P)) (+ (* 2 l_gap) (* 3 BTN_H))))
      (if (> l_need l_region) (set! l_gap (u 2)) #f)
      (set! l_loop 1)
      (while (== l_loop 1)
        (begin
          (set! l_need (+ (+ (u 6) (* KV_N KV_P)) (+ (* 2 l_gap) (* 3 BTN_H))))
          (if (> l_need l_region)
              (if (> BTN_H l_bhmin)
                  (set! BTN_H (- BTN_H 1))
                  (if (> KV_N 0)
                      (set! KV_N (- KV_N 1))
                      (set! l_loop 0)))
              (set! l_loop 0))))

      ;; ---- ③ 面板宽：按内容实测宽定（按钮 / 规格行 / 提示行），给二维码留够地方 ----
      (set! PADX (u 4))
      (set! l_max (max2 (tw "输入") (tw "保存")))
      (set! l_j 0)
      (while (< l_j 4)
        (begin
          (set! l_s (String.concat "纠错 " (QR.ec_name l_j)))
          (set! l_max (max2 l_max (tw l_s)))
          (set! l_j (+ l_j 1))))
      (set! BTN_W (max2 (u 80) (+ l_max (* 2 (u 6)))))
      ;; 规格行：最宽标签 + 间隔 + 最宽值（4 位数字）。提示行**不参与**面板宽度（它随时可
      ;; 被截断/放弃，不该反过来挤占二维码）；tw 已含当前字号，故矢量字体下不会错位。
      (set! l_max (max2 (+ (max2 (max2 (tw "字节") (tw "上限")) (tw "掩码"))
                          (+ (u 4) (tw "4096")))
                       (+ (tw "文本") (u 4))))
      ;; 面板宽 = max(设计 88, min(内容需求, max(按钮需求, 46% 屏宽)))：
      ;; 二维码才是本 App 的主体，面板再宽也不得吃掉它
      (set! l_need (max2 (+ BTN_W (* 2 PADX)) (+ l_max (* 2 PADX))))
      (set! l_lim (max2 (+ BTN_W (* 2 PADX)) (Math.floor (/ (* SW 46.0) 100.0))))
      (set! PANEL_W (max2 (u 88) (min2 l_need l_lim)))
      (set! PANEL_X (- SW PANEL_W))
      (set! QR_W PANEL_X)
      (set! QR_Y0 BAR_H)
      (set! QR_H (- BOT_Y BAR_H))
      (set! QR_PAD (u 2))
      (set! BTN_X (+ PANEL_X (max2 0 (Math.floor (/ (- PANEL_W BTN_W) 2.0)))))

      ;; ---- ④ 竖排：规格行（贴顶）→ 三枚按钮（在剩余空白里居中）→ 提示行（贴面板底）----
      (set! KV_Y (+ BAR_H (u 6)))
      (set! KV_BOT (+ KV_Y (* KV_N KV_P)))
      (set! HINT_Y2 (- (- BOT_Y (u 6)) KV_P))
      (set! HINT_Y1 (- HINT_Y2 KV_P))
      (set! l_blk (+ (* 3 BTN_H) (* 2 l_gap)))
      (set! HINT_SHOW 1)
      (set! l_lim HINT_Y1)
      (set! l_free (- (- l_lim KV_BOT) l_blk))
      ;; 按钮块与提示行贴太近（或互相压）：放弃提示行（退化链第一级）
      (if (< l_free (u 4))
          (begin
            (set! HINT_SHOW 0)
            (set! l_lim (- BOT_Y (u 6)))
            (set! l_free (- (- l_lim KV_BOT) l_blk)))
          #f)
      (if (< l_free 0) (set! l_free 0) #f)
      (set! BTN_Y1 (+ KV_BOT (Math.floor (/ (* 1.0 l_free) 2.0))))
      (set! BTN_Y2 (+ (+ BTN_Y1 BTN_H) l_gap))
      (set! BTN_Y3 (+ (+ BTN_Y2 BTN_H) l_gap))

      ;; ---- ⑤ 顶栏右端：标题 + 规格信息（右对齐到「退出」按钮左侧）----
      (set! EXL (rnd (EX.bx)))
      (set! TITLE_W (tw "二维码"))
      (set! INFO_X (+ (+ (u 4) TITLE_W) (u 8)))
      (set! INFO_R (- EXL (u 4)))

      (layout_log)
      #t)))

;; 版面诊断行（e2e 探针据此断言，不必自己重算公式）
(define layout_log
  (lambda ()
    (begin
      (display "[qrcode] layout=")
      (display SW) (display "x") (display SH)
      (display " k=") (display (Math.to_fixed K 3))
      (display " pm=") (display PM)
      (display " pmw=") (display PMW)
      (display " lh=") (display LH)
      (display " ih=") (display IH)
      ;; 宿主语义中号的行高（宿主输入控件/软键盘按它排版，与本 App 的降档无关）
      (display " pmwlh=") (display (line_h_of PMW LH))
      (display " bar=") (display BAR_H)
      (display " barty=") (display BAR_TY)
      (display " boty=") (display BOT_Y)
      (display " botty=") (display BOT_TY)
      (display " ex=") (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
      (display " exl=") (display EXL)
      (display " tit=") (display TITLE_W)
      (display " info=") (display INFO_X) (display ",") (display INFO_R)
      (display " panel=") (display PANEL_X) (display ",") (display PANEL_W)
      (display " btn=") (display BTN_X) (display ",") (display BTN_W) (display ",")
                       (display BTN_H) (display ",") (display BTN_Y1) (display ",")
                       (display BTN_Y2) (display ",") (display BTN_Y3)
      (display " kv=") (display KV_Y) (display ",") (display KV_P)
      (display ",") (display KV_N)
      (display " gap=") (display l_gap)
      (display " hint=") (display HINT_Y1) (display ",") (display HINT_Y2)
                        (display ",") (display HINT_SHOW)
      (display " qr=") (display QR_W) (display ",") (display QR_H)
                       (display ",") (display QR_Y0) (display ",") (display QR_PAD)
      (display " pad=") (display PADX)
      (newline))))

;; ---- 绘制：顶栏 ----------------------------------------------------------

(define draw_header
  (lambda ()
    (begin
      (Gfx.fill_rect 0 0 SW BAR_H C_HDR_R C_HDR_G C_HDR_B)
      (Gfx.draw_text_px PM "二维码" (u 4) BAR_TY C_TXT_R C_TXT_G C_TXT_B)
      (if (== a_has 1)
          (set! h_s (String.concat "v" (String.concat (String.atom_to_string a_ver)
                        (String.concat " · " (QR.ec_name a_ec)))))
          (set! h_s "QR"))
      ;; 右对齐到「退出」按钮左侧；标题与按钮之间放不下就按像素宽截断
      (set! h_s (clip_px h_s (- INFO_R INFO_X)))
      (draw_text_right h_s INFO_R BAR_TY C_ACC_R C_ACC_G C_ACC_B))))

;; ---- 绘制：二维码区 ------------------------------------------------------

(define draw_qr
  (lambda ()
    (begin
      (if (== a_has 1)
          (begin
            ;; 边长 = 模块数 + 两侧各 4 格静区
            (set! d_m (+ a_n 8))
            ;; 可用区域：宽 QR_W、高 QR_H（各让出 QR_PAD 留白）；取二者较小者整除
            (set! d_avail (min2 (- QR_W (* 2 QR_PAD)) (- QR_H (* 2 QR_PAD))))
            (set! a_scale (Math.floor (/ (* 1.0 d_avail) (* 1.0 d_m))))
            (if (< a_scale 1) (set! a_scale 1))
            (set! a_qw (* a_scale d_m))
            (set! a_qx (+ QR_PAD (Math.floor (/ (- (- QR_W (* 2 QR_PAD)) a_qw) 2.0))))
            (set! a_qy (+ (+ QR_Y0 QR_PAD)
                          (Math.floor (/ (- (- QR_H (* 2 QR_PAD)) a_qw) 2.0))))
            ;; 极端小区域时白底可能比可用区还大：坐标一律钳到区顶/左缘（Gfx 的坐标是
            ;; 无符号的，负数会变成天文数字）
            (if (< a_qx 0) (set! a_qx 0) #f)
            (if (< a_qy QR_Y0) (set! a_qy QR_Y0) #f)
            ;; 白底（含静区）
            (Gfx.fill_rect a_qx a_qy a_qw a_qw 255 255 255)
            ;; 逐行绘制：把连续黑格合并成一次 fill_rect（v20 也只有约千次调用）
            (set! d_r 0)
            (while (< d_r a_n)
              (begin
                (set! d_c 0)
                (while (< d_c a_n)
                  (begin
                    (if (== (get_item a_mat (+ (* d_r a_n) d_c)) 1)
                        (begin
                          (set! d_c2 d_c)
                          (while (and (< d_c2 a_n)
                                      (== (get_item a_mat (+ (* d_r a_n) d_c2)) 1))
                            (set! d_c2 (+ d_c2 1)))
                          (Gfx.fill_rect (+ a_qx (* (+ d_c 4) a_scale))
                                         (+ a_qy (* (+ d_r 4) a_scale))
                                         (* (- d_c2 d_c) a_scale) a_scale 0 0 0)
                          (set! d_c d_c2))
                        (set! d_c (+ d_c 1)))))
                (set! d_r (+ d_r 1))))
            (qr_log))
          (begin
            ;; 还没有二维码：两行提示在二维码区里居中（放不下就换短文案、再不行缩字号）
            (set! d_s "点画面任意处、或按 Enter")
            (if (> (tw d_s) (- QR_W (* 2 (u 8))))
                (set! d_s "点画面或按 Enter")
                #f)
            (set! d_s2 "输入文本即可生成二维码")
            (set! d_px (fit_px d_s (- QR_W (* 2 (u 6))) PM))
            (set! d_px2 (fit_px d_s2 (- QR_W (* 2 (u 6))) PM))
            (set! d_px (min2 d_px d_px2))
            (set! d_ih (ink_h_of d_px IH))
            (set! d_s (clip_at d_s (- QR_W (* 2 (u 6))) d_px))
            (set! d_s2 (clip_at d_s2 (- QR_W (* 2 (u 6))) d_px))
            (set! d_c (+ QR_Y0 (max2 0 (Math.floor (/ (- QR_H (* 2 KV_P)) 2.0)))))
            (set! d_c (vcen d_c KV_P))
            (Gfx.draw_text_px d_px d_s
              (max2 0 (Math.floor (/ (- QR_W (Gfx.text_width_px d_px d_s)) 2.0)))
              d_c C_MUT_R C_MUT_G C_MUT_B)
            (Gfx.draw_text_px d_px d_s2
              (max2 0 (Math.floor (/ (- QR_W (Gfx.text_width_px d_px d_s2)) 2.0)))
              (+ d_c KV_P) C_MUT_R C_MUT_G C_MUT_B))))))

;; 二维码几何诊断行（探针据此核对白底方块与模块尺寸）
(define qr_log
  (lambda ()
    (begin
      (display "[qrcode] qr n=") (display a_n)
      (display " ver=") (display a_ver)
      (display " scale=") (display a_scale)
      (display " x=") (display a_qx)
      (display " y=") (display a_qy)
      (display " w=") (display a_qw)
      (newline))))

;; ---- 绘制：右侧面板 ------------------------------------------------------

(define draw_panel
  (lambda ()
    (begin
      (Gfx.fill_rect PANEL_X BAR_H PANEL_W (- BOT_Y BAR_H)
                     C_PANEL_R C_PANEL_G C_PANEL_B)
      (Gfx.fill_rect PANEL_X BAR_H 1 (- BOT_Y BAR_H) 44 52 68)
      ;; 规格信息（KV_N 行；极端字号下会少画几行）
      (if (== a_has 1)
          (begin
            (if (> KV_N 0) (draw_kv "字节" (String.atom_to_string a_nbytes) KV_Y) #f)
            (if (> KV_N 1) (draw_kv "上限" (String.atom_to_string (QR.ec_capacity a_ec))
                                    (+ KV_Y KV_P)) #f)
            (if (> KV_N 2) (draw_kv "掩码" (String.atom_to_string a_mask)
                                    (+ KV_Y (* 2 KV_P))) #f))
          (begin
            (if (> KV_N 0) (draw_kv "文本" (String.atom_to_string (String.length a_text)) KV_Y) #f)
            (if (> KV_N 1) (draw_kv "纠错" (QR.ec_name a_ec) (+ KV_Y KV_P)) #f)))
      ;; 按钮
      (draw_button "输入" BTN_Y1 44 56 76)
      (draw_button "保存" BTN_Y2 C_SAVE_R C_SAVE_G C_SAVE_B)
      (set! p_s (String.concat "纠错 " (QR.ec_name a_ec)))
      (draw_button p_s BTN_Y3 44 56 76)
      ;; 底部小提示（放不下就不画；行内文字按墨迹盒居中）
      (if (== HINT_SHOW 1)
          (begin
            (Gfx.draw_text_px PM (clip_px "Enter=输入" (- PANEL_W (* 2 PADX)))
                            BTN_X (vcen HINT_Y1 KV_P) C_MUT_R C_MUT_G C_MUT_B)
            (Gfx.draw_text_px PM (clip_px "右上角=退出" (- PANEL_W (* 2 PADX)))
                            BTN_X (vcen HINT_Y2 KV_P) C_MUT_R C_MUT_G C_MUT_B))
          #f))))

;; ---- 绘制：底栏（状态） --------------------------------------------------

(define draw_bottom
  (lambda ()
    (begin
      (Gfx.fill_rect 0 BOT_Y SW BAR_H 28 34 46)
      (set! b_s (clip_px a_status (- SW (* 2 (u 4)))))
      (Gfx.draw_text_px PM b_s (u 4) BOT_TY 168 178 196))))

;; ---- 整屏重绘 ------------------------------------------------------------

(define draw_all
  (lambda ()
    (begin
      (Gfx.fill_rect 0 0 SW SH C_BG_R C_BG_G C_BG_B)
      (draw_header)
      (draw_qr)
      (draw_panel)
      (draw_bottom)
      (EX.draw_button)
      (Gfx.refresh))))

;; ---- 字符画文本 ----------------------------------------------------------

(define qart
  (lambda ()
    (begin
      (set! qa_out "")
      (set! qa_r 0)
      (while (< qa_r (+ a_n 8))
        (begin
          (set! qa_line "")
          (set! qa_c (- 0 4))
          (while (< qa_c (+ a_n 4))
            (begin
              (if (and (>= qa_r 4) (< qa_r (+ a_n 4)) (>= qa_c 0) (< qa_c a_n))
                  (begin
                    (if (== (get_item a_mat (+ (* (- qa_r 4) a_n) qa_c)) 1)
                        (set! qa_line (String.concat qa_line BLACK))
                        (set! qa_line (String.concat qa_line WHITE))))
                  (set! qa_line (String.concat qa_line WHITE)))
              (set! qa_c (+ qa_c 1))))
          (set! qa_out (String.concat qa_out (String.concat qa_line "\n")))
          (set! qa_r (+ qa_r 1))))
      qa_out)))

;; ---- 生成 ----------------------------------------------------------------

(define generate
  (lambda ()
    (begin
      (if (== (String.length a_text) 0)
          (begin
            (set! a_status "文本为空，未生成")
            (set! g_rc 2)
            (draw_all))
          (begin
            ;; 编码要跨若干帧（wasm 实测：v1 约 40ms、v6 约 130ms、v11 约 300ms、
            ;; v17 约 570ms —— 8 种掩码的最小罚分搜索占大头），先上屏"正在生成"
            (set! a_status "正在生成二维码…")
            (draw_all)
            (set! g_rc (QR.encode a_text a_ec))
            (if (== g_rc 0)
                (begin
                  (set! a_has 1)
                  (set! a_ver (QR.get_version))
                  (set! a_n (QR.get_size))
                  (set! a_mask (QR.get_mask))
                  (set! a_nbytes (QR.get_nbytes))
                  (set! a_mat (QR.get_matrix))
                  (set! a_status (String.concat (String.concat "已生成 v"
                             (String.atom_to_string a_ver))
                             (String.concat " · " (String.concat
                               (String.atom_to_string a_nbytes) " 字节")))))
                (begin
                  ;; 1 = 超过版本 20 的容量；此时保留原二维码不动
                  (set! a_status (String.concat (String.concat "文本过长（上限 "
                             (String.atom_to_string (QR.ec_capacity a_ec))) " 字节）"))))
            (gen_log)
            (draw_all)
            g_rc)))))

;; 生成结果诊断行（探针据此核对版本/模块数/掩码，不必解像素）
(define gen_log
  (lambda ()
    (begin
      (display "[qrcode] gen rc=") (display g_rc)
      (display " has=") (display a_has)
      (display " ver=") (display a_ver)
      (display " n=") (display a_n)
      (display " mask=") (display a_mask)
      (display " ec=") (display a_ec)
      (display " nbytes=") (display a_nbytes)
      (display " status=") (display a_status)
      (newline))))

;; ---- 交互动作 ------------------------------------------------------------

;; 弹宿主输入框（阻塞式：进程挂起，宿主的输入法与软键盘全部可用）；
;; 用户提交的文本直接作为新文本；取消（长按 A / 点按页眉返回）时保留原二维码。
(define do_input
  (lambda ()
    (begin
      (set! i_txt (Ui.input "输入要生成二维码的文本"))
      (if (null? i_txt)
          (begin
            (set! a_status "已取消输入")
            (draw_all))
          (begin
            (set! a_text i_txt)
            (generate))))))

(define do_save
  (lambda ()
    (begin
      (if (== a_has 0)
          (begin
            (set! a_status "还没有二维码可保存")
            (draw_all))
          (begin
            (set! a_status "正在保存字符画…")
            (draw_all)
            (set! s_txt (qart))
            (set! s_ok (Fs.write QR_PATH s_txt))
            (if s_ok
                (set! a_status (String.concat (String.concat "已保存 " QR_PATH) 
                               (String.concat " · "
                                 (String.concat (String.atom_to_string (Fs.size QR_PATH)) " 字节"))))
                (set! a_status (String.concat "保存失败：" QR_PATH)))
            (draw_all))))))

;; 循环切换纠错等级 L→M→Q→H→L。已有二维码时立即按新等级重新生成；
;; 若新等级放不下当前文本（rc=1），回退到原等级并说明——否则面板显示 F 而屏幕上是
;; 上一等级的码，容易误读。
(define do_ec
  (lambda ()
    (begin
      (set! e_prev a_ec)
      (set! a_ec (+ a_ec 1))
      (if (> a_ec 3) (set! a_ec 0))
      (if (== a_has 1)
          (begin
            (if (not (== (generate) 0))
                (begin
                  (set! e_bad (QR.ec_name a_ec))
                  (set! a_ec e_prev)
                  (set! a_status (String.concat (String.concat "文本放不下（纠错 "
                             e_bad) "），已保持原等级"))
                  (draw_all))))
          (begin
            (set! a_status (String.concat "纠错等级 " (QR.ec_name a_ec)))
            (draw_all))))))

;; ---- 触屏命中判定 --------------------------------------------------------

(define in_btn
  (lambda (x y by)
    (and (>= x BTN_X) (< x (+ BTN_X BTN_W)) (>= y by) (< y (+ by BTN_H)))))

;; ---- 节拍 ----------------------------------------------------------------

(define on_tick
  (lambda ()
    (EX.check)
    (begin
      ;; 键盘：Enter = 输入（框内提交用，框外触发新一轮）
      (set! t_k (Key.take_press))
      (if (== t_k 13)
          (do_input)
          (begin
            (if (Touch.take_press)
                (begin
                  (set! t_tx (Touch.x))
                  (set! t_ty (Touch.y))
                  (if (in_btn t_tx t_ty BTN_Y1)
                      (do_input)
                      (if (in_btn t_tx t_ty BTN_Y2)
                          (do_save)
                          (if (in_btn t_tx t_ty BTN_Y3)
                              (do_ec)
                              ;; 还没有二维码时，点画面任意处 = 输入
                              (if (and (== a_has 0) (< t_tx PANEL_X))
                                  (do_input))))))
                0))))))

;; ---- 启动 ----------------------------------------------------------------

;; 从设置页改完字号 / 从后台或别的 App 回来：重排 + 重绘（由 (EX.on_resume) 调用）
(define relayout_resume
  (lambda ()
    (begin
      (layout_init)
      (draw_all))))

(define boot
  (lambda ()
    (begin
      (layout_init)
      (set! a_ts (System.set_interval 60 on_tick))
      (draw_all))))

;; 退出：硬 A/ESC → 宿主全局退出确认框（见 app/lib/exit.scm）
;;  确认 → 宿主本帧末销毁本 App；留下 → 继续运行（并调 draw_all 擦掉对话框残影）
;;
;; 顺序：先 install_with（它按**当前字号**重算「退出」按钮几何），再登记恢复钩子，
;; 最后 boot（layout_init 用 EX.btn_h 定栏高、并用 (EX.set_bar_h) 让按钮在栏内居中，
;; 然后画首帧）——顺序反了首帧就会用旧的按钮位置。
(EX.install_with draw_all)
(EX.on_resume relayout_resume)
(boot)
