;@id=frcnn
;@title=目标检测
;@version=2026-12-18
;; ============================================================================
;; frcnn.scm —— Faster R-CNN 两阶段目标检测的**可视化教学演示**（Nano「灵机应用程序」）
;;
;; 交互（两段）：
;;   ① 绘制：启动就是一张空白 64x64 画板（放大 3 倍显示），手指直接写 1~6 个数字
;;      （允许重叠）；也可以点「示例」现场合成一张（随机数字/个数/位置/大小）。
;;      写完点「开始识别」。
;;   ② 流水线：把两阶段检测拆成 11 步，自动跑一遍，跑完停在「最终检测」。之后可以用
;;      < / > 单步回看（中间结果全部保留、不重算），点左图的框或右栏的列表项都能在
;;      左下角看到它的类别/置信度/坐标。
;;
;; 网络（权重由 tools/train_frcnn_digits.py 离线训练导出，见 app/lib/frcnn_weights.scm）：
;;   【第一阶段】conv1(3x3s2, 8ch) → conv2(3x3s2, 24ch) → conv3(3x3 逐通道 + 1x1, 24ch)
;;              → RPN(1x1 头 + 9 锚框/格) → 提议解码 + NMS
;;   【第二阶段】RoI 池化 4x4 → 分类头(11 类) + 回归头(每类 4 偏移) → 逐类 NMS
;;
;; 解释器约束（manual.md / doc/AGENTS.md，逐条严格遵守）：
;;   · 算术/比较恒二参数；没有一元取负（写 (- 0 x)）；没有 let/list/append/float；
;;   · define 只在 lambda 体顶层（块内只用 set!），且局部 define 的初始化器不引用
;;     同体的其它 define（会崩）；
;;   · `(...)` 是过程调用，`{...}` 才是 begin；
;;   · if 只有 2~3 支——**不能**写 (if c r1 g1 b1 r2 g2 b2) 来选颜色（多出的值留在
;;     操作数栈上，后面某个 call 才炸）；颜色一律先算进 cr/cg/cb；
;;   · / 与 mod 恒返回浮点 → 下标一律 Math.floor/round 收口；mod 符号跟随被除数；
;;   · get_item 越界返回 #undefined，喂给 String.concat 会在 native 里炸；
;;   · 12px 字模里只有 ASCII 与 GB2312 汉字，**箭头只能用 < >**（◀ ▶ ‹ › 会画成 ?）；
;;   · Gfx 坐标是 uint32，负数先钳再画。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Diag)

(import EX "app/lib/exit.scm")
(import BTN "app/lib/button.scm")   ; 通用按钮控件（圆角底/描边/居中标签），与 waterpool 同一套
(import FR "app/lib/frcnn_core.scm")

;; ---- 版面（任意分辨率 / 任意字号；layout_init 现测并现算）------------------
;; 以 320x240 + 中号 12px 的原始版面为设计基准。所有几何在 layout_init 里由
;; 「现测画布尺寸 SW×SH + 宿主语义中号字号」现算；顶栏、底栏高度都 =
;; round(1.6 × 中号字体行高)（下限容下墨高与右上角「退出」按钮），栏内文字
;; 按墨迹盒、按钮按矩形垂直居中。极端字号下逐 px 收小有效 PM（下限 8）。
(define DW 320.0)
(define DH 240.0)
(define SW 320)
(define SH 240)
(define SX 1.0)
(define SY 1.0)
(define SC 1.0)
(define KS 1.0)
(define K 1.0)
(define PMW 12)
(define PM 12)
(define LH 16)
(define IH 12)

;; 顶栏 / 底栏 / 头部
(define BAR_H 26)
(define TOP_H 26)
(define BOT_H 26)
(define BOT_Y 214)
(define PADX 4)
(define EXL 270)
(define EXW 46)
(define EXH 18)
(define TITLE_X 4)
(define TITLE_TY 7)
(define TITLE_MAXW 136)
(define HBTN_X0 144)
(define HBTN_X1 198)
(define HBTN_Y 5)
(define HBTN_W 50)
(define HBTN_H 16)
(define SB_H 16)
(define SB_BTN_Y 26)
(define SB_BTN_H 15)
(define SPREV_X 4)
(define SPREV_W 20)
(define SNEXT_X 26)
(define SNEXT_W 20)
(define SAUTO_X 48)
(define SAUTO_W 44)
(define PROG_X 96)
(define PROG_TY 28)
(define PROG_MAXW 160)
(define SB_TY 28)
(define BUSY_X 266)
(define BUSY_TY 28)
(define BUSY_W 50)

;; 结果页
(define RX 136)
(define RW 180)
(define RY0 44)
(define RYB 213)
(define L14 14)
(define DENSE 12)
(define ROWS 12)
(define IMGX 4)
(define IMGY 44)
(define IMW 116)
(define IMS 1.8125)
(define INFO_Y 162)
(define INFO_W 132)
(define INFO_H 48)
(define INFO_ROW 14)
(define CH_Y 57)
(define CH_H 14)
(define CH_W 18)
(define CHL_X 136)
(define CHR_X 222)
(define CHLBL_CX 188)
(define CHLBL_TY 58)
(define CHLBL_MAXW 64)
(define FM_TOP 73)
(define FMS32 3)
(define FMS16 6)
(define KS_TOP 173)
(define KS_Y 177)
(define KD_X 136)
(define KD_Y 177)
(define KD_S 7)
(define KD_GAP 34)
(define KD_TX 240)
(define KD_TMAXW 76)
(define KD_LBL_Y 200)
(define D5_TOP 60)
(define D5_CELL 5)
(define D5_GRID 80)
(define D5_BAR_TOP 169)
(define D5_BAR_H 30)
(define D5_BAR_BOT 199)
(define D5_LABEL_Y 201)
(define D5_HINT1_Y 143)
(define D5_HINT2_Y 155)
(define D5_HSTEP 12)
(define D5_BSTEP 12)
(define D5_BW 10)
(define D6_ROW_STEP 12)
(define D6_HINT_Y 57)
(define D6_TEXT_Y 69)
(define D6_GE_Y 81)
(define D6_HDR_Y 93)
(define D6_ROWS_Y 105)
(define D6_COL2 152)
(define D6_COL3 192)
(define D6_COL4 232)
(define D6_COL5 272)
(define D7_SUM_Y 56)
(define D7_TOP 68)
(define D7_ROW 12)
(define D7_HL_W 172)
(define D7_HINT_Y 201)
(define D8_TOP 73)
(define D8_CELL 23)
(define D8_STEP 25)
(define D8_GAP 2)
(define D8_HINT1_Y 173)
(define D8_HINT2_Y 187)
(define D8_TXT_Y 201)
(define D9_ROI_Y 56)
(define D9_BAR_TOP 69)
(define D9_BAR_H 82)
(define D9_BAR_BOT 151)
(define D9_LABEL_Y 153)
(define D9_PRED_Y 171)
(define D9_HINT_Y 187)
(define D9_OFF_Y 201)
(define D9_BSTEP 15)
(define D9_BW 13)
(define D9_BAR_X0 138)
(define D9_CONFX 214)
(define D10_CNT_Y 56)
(define D10_TOP 68)
(define D10_ROW 12)
(define D10_HL_W 172)
(define D10_MS_Y 201)
(define D0_Y1 16)
(define D0_Y2 32)
(define D0_Y3 44)
(define D0_Y4 64)
(define D0_Y5 78)
(define D0_Y6 106)
(define D0_Y7 120)
(define D0_Y8 146)

;; 绘制页
(define CVX 4)
(define CVY 30)
(define CVW 180)
(define CVS 2.8125)
(define DCOL 200)
(define D_TOP 30)
(define D_BOT 210)
(define DR_MAXW 112)
(define DR_CX 256)
(define DBTN_PAD 8)
(define DBTN_GAP 8)
(define DBTN_W 52)
(define DBTN_H 24)
(define D_LS 14)
(define DFINE_X 200)
(define DCOAR_X 260)
(define DRUN_X 200)
(define DRUN_Y 86)
(define DRUN_W 112)
(define DRUN_H 32)
(define D_BRUSH_CY 62)
(define D_INSTR1_CY 130)
(define D_INSTR2_CY 144)
(define D_INSTR3_CY 158)
(define D_SEP_Y 172)
(define D_STEP1_Y 178)
(define D_STEP2_Y 192)

;; 底部阶段条
(define PH_PAD 3)
(define PH_GAP 3)
(define PH_W 60)
(define PH_H 18)
(define PH_Y 218)

(define TICK_MS 20)
(define BUDGET '(4096 8000 6000 12000 6000 2400 9000 2400 400 2400 20))

;; ---- 小工具 -------------------------------------------------------------

(define i2s (lambda (x) (String.atom_to_string x)))
(define cat_t 0)
(define cat (lambda (a b) {
  (set! cat_t (String.concat a b))
  cat_t }))
(define maxf (lambda (a b) (if (> a b) a b)))
(define minf (lambda (a b) (if (< a b) a b)))
(define maxi (lambda (a b) (if (> a b) a b)))
(define mini (lambda (a b) (if (< a b) a b)))
(define clx (lambda (v) (maxi 0 (mini (- SW 1) (Math.round v)))))
(define cly (lambda (v) (maxi 0 (mini (- SH 1) (Math.round v)))))
(define rnd (lambda (x) (Math.round x)))
;; 设计 px → 屏幕 px（0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (maxi 1 (rnd (* n K))))))
;; 文本像素宽度（按有效中号字号现测）
(define tw (lambda (s) (rnd (Gfx.text_width_px PM s))))
(define line_h_of
  (lambda (px fb)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (maxi 1 (rnd (get_item fi 2))) fb)))
(define ink_h_of
  (lambda (px fb)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
    (if (list? gm) (maxi 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) fb)))
(define metrics
  (lambda ()
    {
      (set! LH (line_h_of PM 16))
      (set! IH (ink_h_of PM 12))
    }))
;; 在 [y, y+h) 内按墨迹盒垂直居中 → draw_text_px 要的墨迹顶
(define vcen
  (lambda (y h)
    (+ y (maxi 0 (Math.floor (/ (- h IH) 2.0))))))
;; 按像素宽裁剪（放得下原样返回）
(define clip_px
  (lambda (s maxw)
    {
      (define n (String.length s))
      (define i 0)
      (define acc "")
      (define keep 1)
      (if (<= maxw 0)
          ""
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
              }))
    }))
(define ct_s "")
(define ct_w 0)
;; 文字：显式 PM 字号；y 为墨迹顶
(define dtxt (lambda (s x y r g b) (Gfx.draw_text_px PM s x y r g b)))
(define dtxt_clip
  (lambda (s x y maxw r g b)
    (Gfx.draw_text_px PM (clip_px s maxw) x y r g b)))
;; 水平以 cx 居中、墨迹顶 y；超宽按 maxw 裁剪
(define ctext_clip
  (lambda (s cx y maxw r g b) {
    (set! ct_s (clip_px s maxw))
    (set! ct_w (tw ct_s))
    (Gfx.draw_text_px PM ct_s
      (maxi 0 (- (Math.round cx) (Math.floor (/ ct_w 2.0)))) y r g b)
  }))

(define f_v 0)
(define f_neg 0)
(define f_a 0)
(define pad2
  (lambda (v)
    (if (< (Math.round v) 10.0)
        (cat "0" (i2s (Math.round v)))
        (i2s (Math.round v)))))
(define fmt2
  (lambda (x) {
    (set! f_v (Math.round (* x 100.0)))
    (set! f_neg (if (< f_v 0) 1 0))
    (set! f_a (if (== f_neg 1) (- 0 f_v) f_v))
    (cat (if (== f_neg 1) "-" "")
      (cat (i2s (Math.floor (/ f_a 100.0)))
        (cat "." (pad2 (- f_a (* 100.0 (Math.floor (/ f_a 100.0))))))))
  }))
(define fmt1
  (lambda (x) {
    (set! f_v (Math.round (* x 10.0)))
    (set! f_neg (if (< f_v 0) 1 0))
    (set! f_a (if (== f_neg 1) (- 0 f_v) f_v))
    (cat (if (== f_neg 1) "-" "")
      (cat (i2s (Math.floor (/ f_a 10.0)))
        (cat "." (i2s (mod f_a 10.0)))))
  }))
(define fmt_pct
  (lambda (p) {
    (set! f_v (Math.round (* p 1000.0)))
    (cat (i2s (Math.floor (/ f_v 10.0)))
      (cat "." (cat (i2s (mod f_v 10.0)) "%")))
  }))

;; "r,c"
(define gstr (lambda (r c) (cat (i2s r) (cat "," (i2s c)))))

;; 平铺框表第 i 个框 → "x1,y1-x2,y2"（整数，右栏一行放得下）
(define box_str0
  (lambda (lst i)
    (cat (i2s (Math.round (get_item lst (* i 4))))
      (cat "," (cat (i2s (Math.round (get_item lst (+ (* i 4) 1))))
        (cat "-" (cat (i2s (Math.round (get_item lst (+ (* i 4) 2))))
          (cat "," (i2s (Math.round (get_item lst (+ (* i 4) 3))))))))))))

;; 平铺框表第 i 个框 → "x1,y1-x2,y2"（一位小数，左下角信息面板用）
(define box_str
  (lambda (lst i)
    (cat (fmt1 (get_item lst (* i 4)))
      (cat "," (cat (fmt1 (get_item lst (+ (* i 4) 1)))
        (cat "-" (cat (fmt1 (get_item lst (+ (* i 4) 2)))
          (cat "," (fmt1 (get_item lst (+ (* i 4) 3)))))))))))

;; ---- 颜色 ---------------------------------------------------------------

(define CT_R 40)
(define CT_G 44)
(define CT_B 62)
(define CD_R 132)
(define CD_G 140)
(define CD_B 156)
(define CA_R 25)
(define CA_G 95)
(define CA_B 200)
(define CL_R 205)
(define CL_G 210)
(define CL_B 220)
(define CG_R 24)
(define CG_G 150)
(define CG_B 96)

;; ---- 基元 ---------------------------------------------------------------

(define ac_t 0.0)
(define ac_u 0.0)
(define draw_act
  (lambda (x y s v) {
    (set! ac_t (minf 1.0 (maxf 0.0 v)))
    (if (< ac_t 0.5)
        (Gfx.fill_rect x y s s
                       (Math.round (- 252.0 (* 3.0 ac_t)))
                       (Math.round (- 250.0 (* 125.0 ac_t)))
                       (Math.round (- 247.0 (* 382.0 ac_t))))
        {
          (set! ac_u (- (* 2.0 ac_t) 1.0))
          (Gfx.fill_rect x y s s
                         (Math.round (- 255.0 (* 90.0 ac_u)))
                         (Math.round (- 190.0 (* 150.0 ac_u)))
                         (Math.round (- 60.0 (* 20.0 ac_u))))
        })
  }))

(define wc_u 0.0)
(define draw_wt
  (lambda (x y s w) {
    (if (< w 0.0)
        {
          (set! wc_u (minf 1.0 (- 0.0 w)))
          (Gfx.fill_rect x y s s
                         (Math.round (- 255.0 (* 195.0 wc_u)))
                         (Math.round (- 255.0 (* 172.0 wc_u)))
                         255)
        }
        {
          (set! wc_u (minf 1.0 w))
          (Gfx.fill_rect x y s s 255
                         (Math.round (- 255.0 (* 214.0 wc_u)))
                         (Math.round (- 255.0 (* 206.0 wc_u))))
        })
  }))

;; 灰度：v 是亮度（1 = 白纸，0 = 黑墨），与 frcnn_core 里 img 的约定一致
(define gc_l 0)
(define draw_ink
  (lambda (x y s v) {
    (set! gc_l (Math.round (* 255.0 (minf 1.0 (maxf 0.0 v)))))
    (Gfx.fill_rect x y s s gc_l gc_l gc_l)
  }))
(define draw_ink_rect
  (lambda (x y w h v) {
    (set! gc_l (Math.round (* 255.0 (minf 1.0 (maxf 0.0 v)))))
    (Gfx.fill_rect x y w h gc_l gc_l gc_l)
  }))

;; 归一化值（xn = (v/255 - 0.80)/0.21）→ 灰度
(define draw_norm
  (lambda (x y s xn) {
    (draw_ink x y s (+ (* 0.21 xn) 0.80))
  }))

;; ---- 按钮：统一用 app/lib/button.scm 的控件 ----------------------------------
;; 与 waterpool.scm / exit.scm 用的是同一枚控件（BTN 描述表：圆角底板 +
;; 1px 描边 + **居中**标签 + 按下高亮），不再自己拼 fill_rect/draw_rect/draw_text。
;;   · 矩形在启动时一次性设好：各模式**复用同一组槽位**，位置恒定 → 每拍只改标签与
;;     激活态（(BTN.set_label) 只写字段，不分配），命中与绘制永远用同一份矩形；
;;   · 标签由 (Gfx.draw_text_centered) 画在按钮**正中**（水平、垂直都居中）；
;;   · 命中判定用 (BTN.hit)（纯几何），边沿仍由本 App 自己的 _p 判定（画板笔划也要用）。

(define NB 11)
(define BL 0)            ; 按钮池（NB 枚 BTN 描述表）
(define B_ON 0)          ; 每枚按钮的激活标记

(define S_H0 0)          ; 头部：清空 / 重画
(define S_H1 1)          ; 头部：示例
(define S_PREV 2)        ; 结果页 <
(define S_NEXT 3)        ; 结果页 >
(define S_AUTO 4)        ; 结果页 自动/暂停
(define S_CHL 5)         ; 右栏 通道 <
(define S_CHR 6)         ; 右栏 通道 >
(define S_FINE 7)        ; 画板页 细
(define S_COAR 8)        ; 画板页 粗
(define S_RUN 9)         ; 画板页 开始识别

(define bslot (lambda (i) (get_item BL i)))
(define bhit (lambda (i px py) (BTN.hit (bslot i) px py)))
(define bset
  (lambda (i x y w h) {
    (BTN.set_pos (bslot i) x y)
    (BTN.set_size (bslot i) w h)
  }))
;; 每拍：标签 + 激活态（激活 = 蓝底白字）
(define bput
  (lambda (i label on) {
    (BTN.set_label (bslot i) label)
    (set_item! B_ON i on)
    (if (== on 1)
        (BTN.set_text_color (bslot i) 255 255 255)
        (BTN.set_text_color (bslot i) 38 46 68))
  }))
(define bdraw
  (lambda (i) (BTN.draw_state (bslot i) (== (get_item B_ON i) 1))))

(define b_i 0)
(define btn_init
  (lambda () {
    (set! BL (cdr '(0)))
    (set! B_ON (cdr '(0)))
    (set! b_i 0)
    (while (< b_i NB) {
      (set! BL (cons (BTN.new) BL))
      (set! B_ON (cons 0 B_ON))
      (set! b_i (+ b_i 1))
    })
    ;; 统一外观：浅底深字，激活蓝底白字（本 App 是浅色界面）
    (set! b_i 0)
    (while (< b_i NB) {
      (BTN.set_font (get_item BL b_i) 1)
      (BTN.set_bg (get_item BL b_i) 233 237 246)
      (BTN.set_active_bg (get_item BL b_i) 52 116 204)
      (BTN.set_text_color (get_item BL b_i) 38 46 68)
      (BTN.set_border (get_item BL b_i) 170 178 196)
      (BTN.set_radius (get_item BL b_i) 4)
      (set! b_i (+ b_i 1))
    })
    #t
  }))

;; 版面算完后把矩形/字号/圆角写进各按钮（layout_init 末尾调用）
(define apply_buttons
  (lambda () {
    (set! b_i 0)
    (while (< b_i NB) {
      (BTN.set_font (get_item BL b_i) (+ 512 PM))
      (BTN.set_radius (get_item BL b_i) (u 4))
      (set! b_i (+ b_i 1))
    })
    (bset S_H0 HBTN_X0 HBTN_Y HBTN_W HBTN_H)
    (bset S_H1 HBTN_X1 HBTN_Y HBTN_W HBTN_H)
    (bset S_PREV SPREV_X SB_BTN_Y SPREV_W SB_BTN_H)
    (bset S_NEXT SNEXT_X SB_BTN_Y SNEXT_W SB_BTN_H)
    (bset S_AUTO SAUTO_X SB_BTN_Y SAUTO_W SB_BTN_H)
    (bset S_CHL CHL_X CH_Y CH_W CH_H)
    (bset S_CHR CHR_X CH_Y CH_W CH_H)
    (bset S_FINE DFINE_X D_TOP DBTN_W DBTN_H)
    (bset S_COAR DCOAR_X D_TOP DBTN_W DBTN_H)
    (bset S_RUN DRUN_X DRUN_Y DRUN_W DRUN_H)
    #t
  }))

;; 每拍同步标签/激活态（切换模式后立刻生效，不等某次重绘）
(define ui_sync
  (lambda () {
    (if (== mode 0)
        {
          (bput S_H0 "清空" 0)
          (bput S_H1 "示例" 0)
          (bput S_FINE "细" 0)
          (bput S_COAR "粗" 0)
          (bput S_RUN "开始识别" (if (and (== drawn 1) (== busy 0)) 1 0))
        }
        {
          (bput S_H0 "重画" 0)
          (bput S_PREV "<" 0)
          (bput S_NEXT ">" 0)
          (bput S_AUTO (if (== autorun 1) "暂停" "自动") (if (== autorun 1) 1 0))
          (bput S_CHL "<" 0)
          (bput S_CHR ">" 0)
        })
  }))

;; 命中测试必须返回布尔：本解释器里 **0 也是真值**，用 0/1 当真假会让每个按钮
;; 在任何位置都被"命中"（踩过：点画板同时触发了「开始识别」）。
(define in_rect
  (lambda (px py x y w h)
    (and (>= px x) (< px (+ x w)) (>= py y) (< py (+ y h)))))

;; ---- 版面现算（启动 / 从后台恢复时调用）----------------------------------
;; 所有位置/尺寸都从 320x240 设计基准 + 现测画布比例 + 现测中号字号算出。
(define layout_calc
  (lambda ()
    (define ok 1)
    (define t1 0)
    (define t2 0)
    (define t3 0)
    (define phlen 0)
    (define ga 0)
    (define gb 0)
    (define gc 0)
    (define gd 0)
    (define ge 0)
    (define gsum 0)
    (define dres 0)
    (define dstack 0)
    (define dg1 0)
    (define dg2 0)
    (define dg3 0)
    (define dg4 0)
    (define dg5 0)
    (define dg6 0)
    (define dg7 0)
    (define dg8 0)
    (define dsum 0)
    (define dex 0)
    (define davail 0)
    (define dscale 0.0)
    {
      (set! KS (/ (+ 0.0 PM) 12.0))
      (set! K (minf (maxf SC KS) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (metrics)

      ;; 退出按钮（EX 按分辨率/宿主字号自算；bar_h=0 时给其基础高度）
      (set! EXL (rnd (EX.bx)))
      (set! EXW (rnd EX.btn_w))
      (set! EXH (rnd EX.btn_h))

      ;; 顶栏 / 底栏：高度 = round(1.6 × 中号行高)，下限容下墨高与退出按钮
      (set! BAR_H (maxi (rnd (* 1.6 LH))
                        (maxi (+ IH (* 2 (u 2))) EXH)))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- SH BOT_H))
      (set! PADX (u 4))

      ;; 顶栏：标题 + 清空/示例 + 右上角退出（按钮垂直居中）
      (set! HBTN_H (mini BAR_H (maxi (u 16) (+ IH (* 2 (u 2))))))
      (set! HBTN_W (maxi (u 50)
                         (+ (maxi (tw "清空") (tw "示例")) (* 2 (u 6)))))
      (set! HBTN_Y (+ 0 (rnd (/ (- BAR_H HBTN_H) 2.0))))
      (set! HBTN_X1 (- (- EXL (u 22)) HBTN_W))
      (set! HBTN_X0 (- (- HBTN_X1 (u 4)) HBTN_W))
      (set! TITLE_X PADX)
      (set! TITLE_TY (vcen 0 BAR_H))
      (set! TITLE_MAXW (maxi 1 (- (- HBTN_X0 (u 2)) PADX)))

      ;; 结果页第二行：步骤条（< > 自动 + 进度 + 计算中）
      (set! SB_H (maxi (u 16) (+ IH (* 2 (u 2)))))
      (set! SB_BTN_H (mini SB_H (maxi (u 15) (+ IH (* 2 (u 1))))))
      (set! SB_BTN_Y (+ BAR_H (maxi 0 (rnd (/ (- SB_H SB_BTN_H) 2.0)))))
      (set! SB_TY (vcen BAR_H SB_H))
      (set! PROG_TY SB_TY)
      (set! BUSY_TY SB_TY)
      (set! SPREV_W (maxi (u 20) (+ (tw "<") (* 2 (u 4)))))
      (set! SNEXT_W (maxi (u 20) (+ (tw ">") (* 2 (u 4)))))
      (set! SAUTO_W (maxi (u 44)
                          (+ (maxi (tw "自动") (tw "暂停")) (* 2 (u 8)))))
      (set! SPREV_X PADX)
      (set! SNEXT_X (+ (+ SPREV_X SPREV_W) (u 2)))
      (set! SAUTO_X (+ (+ SNEXT_X SNEXT_W) (u 2)))
      (set! PROG_X (+ (+ SAUTO_X SAUTO_W) (u 4)))
      (set! BUSY_W (tw "计算中..."))
      (set! BUSY_X (- (- SW PADX) BUSY_W))
      (set! PROG_MAXW (maxi 1 (- (- BUSY_X (u 4)) PROG_X)))

      ;; 结果页：左右分栏
      (set! RX (rnd (* 136.0 SX)))
      (set! RW (maxi 1 (- (- SW RX) PADX)))
      (set! RY0 (+ (+ BAR_H SB_H) (u 2)))
      (set! RYB (- BOT_Y (u 1)))
      (set! L14 (maxi (+ IH (u 2)) (u 14)))
      (set! DENSE (maxi IH (u 11)))
      (set! ROWS (maxi (+ IH (u 1)) (u 12)))

      ;; 左列：结果图（64x64 等比）+ 左下信息面板
      (set! IMGX PADX)
      (set! IMGY RY0)
      (set! INFO_W (maxi 1 (- RX PADX)))
      (set! INFO_ROW (maxi (+ IH (u 2)) (u 13)))
      (set! INFO_H (maxi (u 48) (+ (+ (* 2 INFO_ROW) IH) (* 2 (u 4)))))
      (set! INFO_Y (- (- BOT_Y (u 4)) INFO_H))
      (set! t1 (maxi 1 (- (- RX IMGX) (u 4))))
      (set! t2 (maxi 1 (- (- INFO_Y IMGY) (u 2))))
      (set! IMW (mini t1 t2))
      (if (< IMW 24) (set! IMW 24) #f)
      (set! IMS (/ (+ 0.0 IMW) 64.0))

      ;; 右栏：通道按钮与特征图
      (set! CH_H (maxi (u 14) (+ IH (* 2 (u 1)))))
      (set! CH_W (maxi (u 18) (+ (tw "<") (* 2 (u 4)))))
      (set! CH_Y (+ (+ RY0 IH) (u 1)))
      (set! CHL_X RX)
      (set! CHR_X (+ RX (u 86)))
      (set! CHLBL_CX (+ RX (u 52)))
      (set! CHLBL_TY (vcen CH_Y CH_H))
      (set! CHLBL_MAXW (maxi 1 (- (- CHR_X (+ CHL_X CH_W)) (u 4))))
      (set! FM_TOP (+ (+ CH_Y CH_H) (u 2)))
      (set! KD_X RX)
      (set! KD_S (u 7))
      (set! KD_GAP (u 34))
      ;; 底部“入/核/积 + 净和/输出”块与右侧三行结果对齐到 RYB 之上
      (set! t1 (maxi (+ (* 2 L14) IH) (+ (+ (* 3 KD_S) (u 2)) IH)))
      (set! t2 (+ (+ (* 3 KD_S) (u 2)) IH))
      (set! KS_TOP (- RYB t1))
      (set! KS_Y (+ KS_TOP (maxi 0 (mini (u 4) (- t1 t2)))))
      (set! KD_Y KS_Y)
      (set! KD_LBL_Y (+ (+ KS_Y (* 3 KD_S)) (u 2)))
      (set! KD_TX (+ RX (u 104)))
      (set! KD_TMAXW (maxi 1 (- (- SW PADX) KD_TX)))
      ;; 特征图网格按 FM_TOP..KS_Y 的可用高度收放（默认 96px）
      (set! t3 (- (- KS_Y FM_TOP) (u 8)))
      (if (< t3 1) (set! t3 1) #f)
      (set! FMS32 (maxi 1 (Math.floor (/ (+ 0.0 t3) 32.0))))
      (set! FMS16 (maxi 1 (Math.floor (/ (+ 0.0 t3) 16.0))))

      ;; 第 5 步（RPN 分类）：16x16 网格 + 9 根柱，自下而上排
      (set! D5_TOP (+ (+ RY0 IH) (u 4)))
      (set! D5_BAR_H (u 30))
      (set! D5_LABEL_Y (- RYB IH))
      (set! D5_BAR_BOT (- D5_LABEL_Y (u 2)))
      (set! D5_BAR_TOP (- D5_BAR_BOT D5_BAR_H))
      (set! D5_HINT2_Y (- (- D5_BAR_TOP (u 2)) IH))
      (set! D5_HSTEP (maxi IH (u 12)))
      (set! D5_HINT1_Y (- D5_HINT2_Y D5_HSTEP))
      (set! D5_CELL (maxi 1 (Math.floor (/ (+ 0.0 (- (- D5_HINT1_Y (u 2)) D5_TOP)) 16.0))))
      (set! D5_GRID (* D5_CELL 16))
      (set! D5_BSTEP (u 12))
      (set! D5_BW (maxi 1 (rnd (* 10.0 K))))

      ;; 第 6 步（RPN 回归）：9 行偏移表，自下而上排
      (set! D6_ROW_STEP (maxi IH (u 11)))
      (set! D6_ROWS_Y (- RYB (+ (* 8 D6_ROW_STEP) IH)))
      (set! D6_HDR_Y (- D6_ROWS_Y D6_ROW_STEP))
      (set! D6_GE_Y (- D6_HDR_Y D6_ROW_STEP))
      (set! D6_TEXT_Y (- D6_GE_Y D6_ROW_STEP))
      (set! D6_HINT_Y (- D6_TEXT_Y D6_ROW_STEP))
      (set! D6_COL2 (+ RX (u 16)))
      (set! D6_COL3 (+ RX (u 56)))
      (set! D6_COL4 (+ RX (u 96)))
      (set! D6_COL5 (+ RX (u 136)))

      ;; 第 7 步（RoI 列表）与第 10 步（最终检测列表）
      (set! D7_ROW (maxi IH (u 11)))
      (set! D7_SUM_Y (+ RY0 IH))
      (set! D7_TOP (+ D7_SUM_Y (maxi IH (u 12))))
      (set! D7_HL_W (mini RW (u 172)))
      (set! D7_HINT_Y (- RYB IH))
      (set! D10_ROW (maxi IH (u 11)))
      (set! D10_CNT_Y (+ RY0 IH))
      (set! D10_TOP (+ D10_CNT_Y (maxi IH (u 12))))
      (set! D10_HL_W (mini RW (u 172)))
      (set! D10_MS_Y (- RYB IH))

      ;; 第 8 步（RoI 池化）：4x4 大格
      (set! D8_TOP FM_TOP)
      (set! D8_GAP (u 2))
      (set! D8_TXT_Y (- RYB IH))
      (set! D8_HINT2_Y (- D8_TXT_Y L14))
      (set! D8_HINT1_Y (- D8_HINT2_Y L14))
      (set! t1 (- (- (- D8_HINT1_Y (u 2)) D8_TOP) (* 3 D8_GAP)))
      (set! D8_CELL (maxi 1 (Math.floor (/ (+ 0.0 t1) 4.0))))
      (set! D8_STEP (+ D8_CELL D8_GAP))

      ;; 第 9 步（分类头/回归头）：11 根柱 + 预测 + 提示 + 偏移
      (set! D9_ROI_Y (+ RY0 (u 12)))
      (set! D9_BAR_H (u 82))
      (set! D9_OFF_Y (- RYB IH))
      (set! D9_HINT_Y (- D9_OFF_Y L14))
      (set! D9_PRED_Y (- D9_HINT_Y (u 16)))
      (set! D9_LABEL_Y (- D9_PRED_Y (u 18)))
      (set! D9_BAR_BOT (- D9_LABEL_Y (u 2)))
      (set! D9_BAR_TOP (- D9_BAR_BOT D9_BAR_H))
      (set! D9_BSTEP (u 15))
      (set! D9_BW (u 13))
      (set! D9_BAR_X0 (+ RX (u 2)))
      (set! D9_CONFX (+ RX (u 78)))
      (set! t1 (- D9_BAR_BOT (+ (+ D9_ROI_Y IH) (u 1))))
      (set! D9_BAR_H (mini (u 82) (maxi 1 t1)))
      (if (> D9_BAR_H (u 82)) (set! D9_BAR_H (u 82)) #f)
      (set! D9_BAR_TOP (- D9_BAR_BOT D9_BAR_H))

      ;; 第 0 步的 9 行说明：按可用竖向空间等比收紧（行距不小于墨高，避免重叠）
      (set! dg1 (u 16)) (set! dg2 (u 16)) (set! dg3 (u 12)) (set! dg4 (u 20))
      (set! dg5 (u 14)) (set! dg6 (u 28)) (set! dg7 (u 14)) (set! dg8 (u 26))
      (set! dsum (+ dg1 (+ dg2 (+ dg3 (+ dg4 (+ dg5 (+ dg6 (+ dg7 dg8))))))))
      (set! davail (- (- RYB RY0) IH))
      (set! dex (- dsum (* 8 IH)))
      (set! t1 (- davail (* 8 IH)))
      (if (> dsum davail)
          {
            (if (<= t1 0)
                (set! dscale 0.0)
                (if (> dex 0)
                    (set! dscale (/ (+ 0.0 t1) (+ 0.0 dex)))
                    (set! dscale 0.0)))
            (set! dg1 (maxi IH (+ IH (Math.floor (* (- dg1 IH) dscale)))))
            (set! dg2 (maxi IH (+ IH (Math.floor (* (- dg2 IH) dscale)))))
            (set! dg3 (maxi IH (+ IH (Math.floor (* (- dg3 IH) dscale)))))
            (set! dg4 (maxi IH (+ IH (Math.floor (* (- dg4 IH) dscale)))))
            (set! dg5 (maxi IH (+ IH (Math.floor (* (- dg5 IH) dscale)))))
            (set! dg6 (maxi IH (+ IH (Math.floor (* (- dg6 IH) dscale)))))
            (set! dg7 (maxi IH (+ IH (Math.floor (* (- dg7 IH) dscale)))))
            (set! dg8 (maxi IH (+ IH (Math.floor (* (- dg8 IH) dscale)))))
          }
          #f)
      (set! D0_Y1 dg1)
      (set! D0_Y2 (+ D0_Y1 dg2))
      (set! D0_Y3 (+ D0_Y2 dg3))
      (set! D0_Y4 (+ D0_Y3 dg4))
      (set! D0_Y5 (+ D0_Y4 dg5))
      (set! D0_Y6 (+ D0_Y5 dg6))
      (set! D0_Y7 (+ D0_Y6 dg7))
      (set! D0_Y8 (+ D0_Y7 dg8))

      ;; 绘制页：画板 + 右栏工具（纵向顺序排布；大字号/栏高变大时按比例收紧间隙）
      (set! D_TOP (+ BAR_H (u 4)))
      (set! D_BOT (- BOT_Y (u 1)))
      (set! DCOL (rnd (* 200.0 SX)))
      (set! DR_MAXW (maxi 1 (- (- SW DCOL) (u 8))))
      (set! DR_CX (+ DCOL (Math.floor (/ (+ 0.0 DR_MAXW) 2.0))))
      (set! DBTN_PAD (u 8))
      (set! DBTN_GAP (u 8))
      (set! DBTN_W (maxi 1 (Math.floor (/ (+ 0.0 (- (- SW DCOL) (+ DBTN_PAD DBTN_GAP))) 2.0))))
      (set! DBTN_H (maxi (u 24) (+ IH (* 2 (u 4)))))
      (set! DRUN_W (+ (* 2 DBTN_W) DBTN_GAP))
      (set! DRUN_H (maxi (u 32) (+ IH (* 2 (u 4)))))
      (set! t1 (maxi 1 (- (- DCOL PADX) (u 4))))
      (set! t2 (maxi 1 (- D_BOT D_TOP)))
      (set! CVW (mini t1 t2))
      (set! CVX PADX)
      (set! CVY D_TOP)
      (set! CVS (/ (+ 0.0 CVW) 64.0))
      (set! DFINE_X DCOL)
      (set! DCOAR_X (+ (+ DCOL DBTN_W) DBTN_GAP))
      (set! DRUN_X DCOL)
      (set! D_LS (+ IH (u 2)))
      ;; 固定内容高度（行高 + 按钮 + 分隔线）：BH + IH + RH + (2LS+IH) + 1 + (LS+IH)
      (set! dstack (+ (+ (+ (+ (+ DBTN_H IH) DRUN_H)
                              (+ (* 2 D_LS) IH)) 1) (+ D_LS IH)))
      (set! dres (- (- (- D_BOT D_TOP) dstack) 0))
      (set! ga (u 2))
      (set! gb (u 18))
      (set! gc (u 6))
      (set! gd (u 8))
      (set! ge (u 5))
      (set! gsum (+ ga (+ gb (+ gc (+ gd ge)))))
      (if (< dres 0)
          {
            (set! ga 0) (set! gb 0) (set! gc 0) (set! gd 0) (set! ge 0)
          }
          (if (< dres gsum)
              {
                (set! ga (Math.floor (/ (* ga dres) (+ 0.0 gsum))))
                (set! gb (Math.floor (/ (* gb dres) (+ 0.0 gsum))))
                (set! gc (Math.floor (/ (* gc dres) (+ 0.0 gsum))))
                (set! gd (Math.floor (/ (* gd dres) (+ 0.0 gsum))))
                (set! ge (Math.floor (/ (* ge dres) (+ 0.0 gsum))))
              }
              #f))
      (set! D_BRUSH_CY (+ (+ (+ D_TOP DBTN_H) ga) (Math.floor (/ IH 2.0))))
      (set! DRUN_Y (+ (+ (+ D_TOP DBTN_H) ga) (+ IH gb)))
      (set! D_INSTR1_CY (+ (+ (+ (+ DRUN_Y DRUN_H) gc) 0) (Math.floor (/ IH 2.0))))
      (set! D_INSTR2_CY (+ D_INSTR1_CY D_LS))
      (set! D_INSTR3_CY (+ D_INSTR2_CY D_LS))
      (set! D_SEP_Y (+ (+ (- D_INSTR3_CY (Math.floor (/ IH 2.0))) IH) gd))
      (set! D_STEP1_Y (+ (+ D_SEP_Y 1) ge))
      (set! D_STEP2_Y (+ D_STEP1_Y D_LS))

      ;; 底栏：5 个阶段按钮
      (set! PH_PAD (u 3))
      (set! PH_GAP (u 3))
      (set! PH_W (maxi 1 (Math.floor (/ (+ 0.0 (- (- SW (* 2 PH_PAD)) (* 4 PH_GAP))) 5.0))))
      (set! PH_H (mini BAR_H (maxi (u 18) (+ IH (* 2 (u 2))))))
      (set! PH_Y (+ BOT_Y (maxi 0 (rnd (/ (- BAR_H PH_H) 2.0)))))

      ;; ---- 放得下吗？放不下就逐 px 收小有效字号（下限 8）----
      (if (> (* 2 BAR_H) SH) (set! ok 0) #f)
      (if (< HBTN_X0 (+ PADX (u 2))) (set! ok 0) #f)
      (if (> (tw "两阶段目标检测算法演示") TITLE_MAXW) (set! ok 0) #f)
      (if (> (+ (+ SAUTO_X SAUTO_W) (u 4)) SW) (set! ok 0) #f)
      (if (> (tw "10/10 最终检测") PROG_MAXW) (set! ok 0) #f)
      (if (> (+ CH_Y CH_H) (+ FM_TOP (u 1))) (set! ok 0) #f)
      (if (< IMW 24) (set! ok 0) #f)
      (if (< CVW 32) (set! ok 0) #f)

      (set! t1 (maxi (tw "conv3 3x3逐通道 + 1x1") (tw "RPN 中间层 1x1 24->24")))
      (set! t2 (maxi (tw "RPN 分类: 每格 9 个锚框") (tw "RPN 回归: 9 锚框 x 4 偏移")))
      (set! t3 (maxi (tw "提议解码 -> NMS -> RoI") (tw "逐类 NMS -> 最终检测")))
      (set! t1 (maxi t1 (maxi t2 t3)))
      (if (> t1 RW) (set! ok 0) #f)
      (set! t1 (maxi (tw "「自动」会一路跑完 11 步") (tw "x' = (x - 0.80) / 0.21")))
      (if (> t1 RW) (set! ok 0) #f)

      (if (> (+ (+ D6_COL5 (tw "-0.00")) 0) (+ SW (- PADX 0))) (set! ok 0) #f)
      (if (< D6_HINT_Y (+ RY0 IH)) (set! ok 0) #f)
      (if (> (+ D7_TOP (* 11 D7_ROW)) (- D7_HINT_Y (u 1))) (set! ok 0) #f)
      (if (> (+ D10_TOP (* 11 D10_ROW)) (- D10_MS_Y (u 1))) (set! ok 0) #f)
      (if (< D5_CELL 2) (set! ok 0) #f)
      (if (> (+ D5_TOP D5_GRID) (- D5_HINT1_Y (u 1))) (set! ok 0) #f)
      (if (> (+ (+ (+ RX (* 8 D5_BSTEP)) D5_BW) 0) (- SW PADX)) (set! ok 0) #f)
      (if (> (+ (+ KS_Y (* 3 KD_S)) (+ (u 2) IH)) RYB) (set! ok 0) #f)
      (if (> (+ (+ KS_TOP (* 2 L14)) IH) RYB) (set! ok 0) #f)
      (if (> (+ FM_TOP (* 16 FMS16)) KS_Y) (set! ok 0) #f)
      (if (> (+ D8_TOP (+ (* 3 D8_STEP) D8_CELL)) (- D8_HINT1_Y (u 1))) (set! ok 0) #f)
      (if (> (+ (* 4 D8_CELL) (* 3 D8_GAP)) (- (- D8_HINT1_Y (u 2)) D8_TOP)) (set! ok 0) #f)
      (if (< D9_BAR_TOP (+ D9_ROI_Y IH)) (set! ok 0) #f)
      (if (< D9_BAR_H 8) (set! ok 0) #f)
      (if (> (+ (+ (+ D9_BAR_X0 (* 10 D9_BSTEP)) D9_BW) 0) (- SW PADX)) (set! ok 0) #f)
      (if (> (+ (- D9_CONFX RX) (tw "预测 背景")) RW) (set! ok 0) #f)
      (if (> (+ (tw "预测 背景") (u 8)) (- D9_CONFX RX)) (set! ok 0) #f)
      (if (> (tw "置信 100.0%") (- RW (- D9_CONFX RX))) (set! ok 0) #f)
      (if (> (+ (+ RY0 D0_Y8) IH) RYB) (set! ok 0) #f)
      (if (< davail (* 8 IH)) (set! ok 0) #f)

      (set! t1 (maxi (tw "1) 骨干 找候选框")
                     (maxi (tw "2) RoI 分类微调")
                           (maxi (tw "写 1~6 个数字") (tw "每个约 2~3 格高")))))
      (if (> t1 DR_MAXW) (set! ok 0) #f)
      (if (> (tw "开始识别") (- DRUN_W (* 2 (u 4)))) (set! ok 0) #f)
      (if (< (- (- D_BOT D_TOP) dstack) 0) (set! ok 0) #f)
      (if (> (+ IH (u 1)) (u 14)) (set! ok 0) #f)
      (if (< (- D_BRUSH_CY (Math.floor (/ IH 2.0))) (+ D_TOP DBTN_H))
          (set! ok 0) #f)
      (if (> (+ D_BRUSH_CY (Math.floor (/ IH 2.0))) DRUN_Y) (set! ok 0) #f)
      (if (> (+ DRUN_Y DRUN_H) (- D_INSTR1_CY (Math.floor (/ IH 2.0)))) (set! ok 0) #f)
      (if (> (+ D_STEP2_Y IH) D_BOT) (set! ok 0) #f)
      (set! phlen (tw "RoI池化"))
      (if (> phlen (- PH_W (* 2 (u 4)))) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda ()
    {
      (display "[frcnn] layout screen=") (display SW) (display "x") (display SH)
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
      (display ",") (display EXW) (display ",") (display EXH)
      (display " title=") (display TITLE_X) (display ",") (display TITLE_TY)
      (display ",") (display (tw (clip_px "两阶段目标检测算法演示" TITLE_MAXW)))
      (display ",") (display TITLE_MAXW)
      (display " hbtn=") (display HBTN_X0) (display ",") (display HBTN_X1)
      (display ",") (display HBTN_Y) (display ",") (display HBTN_W)
      (display ",") (display HBTN_H)
      (display " sbar=") (display BAR_H) (display ",") (display SB_H)
      (display ",") (display SB_BTN_Y) (display ",") (display SB_BTN_H)
      (display " sbprev=") (display SPREV_X) (display ",") (display SPREV_W)
      (display " sbnext=") (display SNEXT_X) (display ",") (display SNEXT_W)
      (display " sbauto=") (display SAUTO_X) (display ",") (display SAUTO_W)
      (display " prog=") (display PROG_X) (display ",") (display PROG_TY)
      (display ",") (display PROG_MAXW)
      (display " busy=") (display BUSY_X) (display ",") (display BUSY_TY)
      (display ",") (display BUSY_W)
      (display " r=") (display RX) (display ",") (display RW)
      (display ",") (display RY0) (display ",") (display RYB)
      (display " img=") (display IMGX) (display ",") (display IMGY)
      (display ",") (display IMW) (display ",") (display (Math.to_fixed IMS 3))
      (display " info=") (display INFO_Y) (display ",") (display INFO_W)
      (display ",") (display INFO_H) (display ",") (display INFO_ROW)
      (display " ch=") (display CH_Y) (display ",") (display CH_H)
      (display ",") (display CH_W) (display ",") (display CHL_X)
      (display ",") (display CHR_X) (display ",") (display CHLBL_CX)
      (display " fm=") (display FM_TOP) (display ",") (display FMS32)
      (display ",") (display FMS16) (display ",") (display KS_Y)
      (display ",") (display KD_S) (display ",") (display KD_GAP)
      (display ",") (display KD_TX)
      (display " d5=") (display D5_TOP) (display ",") (display D5_CELL)
      (display ",") (display D5_BAR_TOP) (display ",") (display D5_BAR_H)
      (display ",") (display D5_LABEL_Y) (display ",") (display D5_HINT1_Y)
      (display ",") (display D5_HINT2_Y)
      (display " d6=") (display D6_HINT_Y) (display ",") (display D6_TEXT_Y)
      (display ",") (display D6_GE_Y) (display ",") (display D6_HDR_Y)
      (display ",") (display D6_ROWS_Y) (display ",") (display D6_ROW_STEP)
      (display ",") (display D6_COL2) (display ",") (display D6_COL3)
      (display ",") (display D6_COL4) (display ",") (display D6_COL5)
      (display " d7=") (display D7_SUM_Y) (display ",") (display D7_TOP)
      (display ",") (display D7_ROW) (display ",") (display D7_HL_W)
      (display ",") (display D7_HINT_Y)
      (display " d8=") (display D8_TOP) (display ",") (display D8_CELL)
      (display ",") (display D8_STEP) (display ",") (display D8_HINT1_Y)
      (display ",") (display D8_HINT2_Y) (display ",") (display D8_TXT_Y)
      (display " d9=") (display D9_ROI_Y) (display ",") (display D9_BAR_TOP)
      (display ",") (display D9_BAR_H) (display ",") (display D9_LABEL_Y)
      (display ",") (display D9_PRED_Y) (display ",") (display D9_HINT_Y)
      (display ",") (display D9_OFF_Y) (display ",") (display D9_BSTEP)
      (display ",") (display D9_BW) (display ",") (display D9_BAR_X0)
      (display ",") (display D9_CONFX)
      (display " d10=") (display D10_CNT_Y) (display ",") (display D10_TOP)
      (display ",") (display D10_ROW) (display ",") (display D10_HL_W)
      (display ",") (display D10_MS_Y)
      (display " draw=") (display DCOL) (display ",") (display D_TOP)
      (display ",") (display D_BOT) (display ",") (display CVX)
      (display ",") (display CVY) (display ",") (display CVW)
      (display ",") (display (Math.to_fixed CVS 3)) (display ",")
      (display DR_MAXW) (display ",") (display DR_CX)
      (display " dbtn=") (display DBTN_W) (display ",") (display DBTN_H)
      (display ",") (display DBTN_GAP) (display ",") (display DFINE_X)
      (display ",") (display DCOAR_X) (display ",") (display DRUN_X)
      (display ",") (display DRUN_Y) (display ",") (display DRUN_W)
      (display ",") (display DRUN_H) (display ",") (display D_SEP_Y)
      (display ",") (display D_STEP1_Y) (display ",") (display D_STEP2_Y)
      (display " ph=") (display PH_Y) (display ",") (display PH_H)
      (display ",") (display PH_W) (display ",") (display PH_GAP)
      (display ",") (display PH_PAD)
      (newline)
      #t
    }))

(define layout_init
  (lambda ()
    (define done 0)
    {
      (set! SW (maxi 1 (rnd (Gfx.width))))
      (set! SH (maxi 1 (rnd (Gfx.height))))
      (set! SX (/ (+ 0.0 SW) DW))
      (set! SY (/ (+ 0.0 SH) DH))
      (set! SC (maxi 0.01 (minf SX SY)))
      (set! PMW (maxi 8 (mini 48 (rnd (Gfx.font_role_px 1)))))
      (set! PM PMW)
      (EX.set_bar_h 0)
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
      (EX.set_bar_h BAR_H)
      (if (not (null? BL)) (apply_buttons) #f)
      (diag_layout)
      #t
    }))

;; 结果页图像坐标 → 屏幕（按当前 64x64 显示尺寸等比映射）
(define sx_of (lambda (v) (+ IMGX (* v IMS))))
(define sy_of (lambda (v) (+ IMGY (* v IMS))))
(define draw_box
  (lambda (x1 y1 x2 y2 r g b) {
    (Gfx.draw_rect (clx (sx_of x1)) (cly (sy_of y1))
                   (maxi 2 (Math.round (* (- x2 x1) IMS)))
                   (maxi 2 (Math.round (* (- y2 y1) IMS)))
                   r g b)
  }))
(define draw_box2
  (lambda (x1 y1 x2 y2 r g b) {
    (Gfx.draw_rect (clx (sx_of x1)) (cly (sy_of y1))
                   (maxi 3 (Math.round (* (- x2 x1) IMS)))
                   (maxi 3 (Math.round (* (- y2 y1) IMS)))
                   r g b)
    (Gfx.draw_rect (clx (+ (sx_of x1) 1)) (cly (+ (sy_of y1) 1))
                   (maxi 1 (- (Math.round (* (- x2 x1) IMS)) 2))
                   (maxi 1 (- (Math.round (* (- y2 y1) IMS)) 2)) r g b)
  }))

;; ---- 状态 ---------------------------------------------------------------

(define mode 0)          ; 0 = 绘制（空白画板）/ 1 = 流水线结果
(define stage 0)         ; 当前显示的最后一步（0..10）
(define max_stage 0)     ; 算到过的最远一步（阶段条按它决定"绿色/可点"）
(define todo 0)
(define busy 0)
(define prog 0.0)
(define autorun 1)
(define auto_wait 0)
(define infer_ms 0)
(define stage_t0 0)
(define drawn 0)         ; 1 = 画板上有墨（决定「开始识别」是否可用）

(define sel_ch 0)
(define sel_cell 0)
(define sel_on 0)
(define sel_roi 0)
(define sel_fin 0)
(define sel_bin 0)
(define pick 0)          ; 左下角信息：0 概览 / 2 RoI / 3 检测

(define pen_down 0)
(define pen_last_x 0.0)
(define pen_last_y 0.0)
(define brush_r 3.6)

(define _p 0)
(define _pp 0)           ; 上一拍的电平：自己算「按下沿」，不依赖 Touch.take_press
(define _t 0)
(define armed 0)         ; 0 = 还没确认「手指已离开屏幕」；拉起本 App 的那一下不能算输入
(define _tx 0)
(define _ty 0)
(define _i 0)

;; ---- 顶部栏 -------------------------------------------------------------


(define stage_names
  '("输入" "conv1" "conv2" "conv3" "RPN 头" "RPN 分类" "RPN 回归"
    "提议+NMS" "RoI 池化" "检测头" "最终检测"))

(define draw_header
  (lambda () {
    (Gfx.fill_rect 0 0 SW BAR_H 248 249 252)
    (dtxt_clip "两阶段目标检测算法演示" TITLE_X TITLE_TY TITLE_MAXW CT_R CT_G CT_B)
    (bdraw S_H0)
    ;; 「示例」只在手写画板页出现（推理过程中不给换图入口）
    (if (== mode 0) (bdraw S_H1) #f)
    (Gfx.fill_rect 0 (- BAR_H 1) SW 1 CL_R CL_G CL_B)
  }))

;; ---- 步骤条（结果页第二行） -------------------------------------------

(define busy_names '("计算中" "计算中." "计算中.." "计算中..."))
(define bd_i 0)
(define draw_stagebar
  (lambda () {
    (Gfx.fill_rect 0 BAR_H SW SB_H 252 253 255)
    (bdraw S_PREV)
    (bdraw S_NEXT)
    (bdraw S_AUTO)
    ;; 进度：10 步的粗粒度进度（"3/10 conv3"），细进度条已去掉（与「计算中」重叠）
    (dtxt_clip (cat (i2s stage) (cat "/10 " (get_item stage_names stage)))
               PROG_X PROG_TY PROG_MAXW CT_R CT_G CT_B)
    ;; 计算中提示：靠右显示，末尾的点做跳动（只靠文字表示"还在算"）
    (if (== busy 1)
        {
          (set! bd_i (Math.floor (mod (Math.floor (/ (System.timestamp) 300)) 4)))
          (dtxt (get_item busy_names bd_i) BUSY_X BUSY_TY CD_R CD_G CD_B)
        }
        #f)
    (Gfx.fill_rect 0 (- (+ BAR_H SB_H) 1) SW 1 CL_R CL_G CL_B)
  }))

;; 阶段 ↔ 步骤：phase_of[step] = 阶段号；phase_last[i] = 该阶段的**最后一步**
;;（点阶段条就跳到这一步，看到的是这个阶段的产出）。
;;   输入=0  骨干=1..3(conv1/2/3)  RPN=4..7  RoI池化=8  检测头=9..10
(define phase_of '(0 1 1 1 2 2 2 2 3 4 4))
(define phase_last '(0 3 7 8 10))
(define phase_names '("输入" "骨干" "RPN" "RoI池化" "检测头"))

(define ph_r 0)
(define ph_g 0)
(define ph_b 0)
(define ph_st 2)          ; 0 = 当前阶段 / 1 = 已算完 / 2 = 还没算
(define ph_tr 0)
(define ph_tg 0)
(define ph_tb 0)
(define ph_x
  (lambda (i) (+ PH_PAD (* i (+ PH_W PH_GAP)))))
(define ph_tx 0)
(define ph_ty 0)
(define draw_phases
  (lambda () {
    (define cur (get_item phase_of stage))
    (Gfx.fill_rect 0 BOT_Y SW 1 CL_R CL_G CL_B)
    (set! ph_ty (vcen PH_Y PH_H))
    (set! _i 0)
    (while (< _i 5) {
      ;; 三态：当前（蓝）/ 该阶段已经算完（绿）/ 还没算到（灰）
      (set! ph_st 2)
      (if (== _i cur) (set! ph_st 0) #f)
      (if (and (> _i cur) (<= (get_item phase_last _i) max_stage)) (set! ph_st 1) #f)
      (if (and (< _i cur) (== ph_st 2)) (set! ph_st 1) #f)
      (set! ph_r 236) (set! ph_g 238) (set! ph_b 243)
      (set! ph_tr 152) (set! ph_tg 158) (set! ph_tb 172)
      (if (== ph_st 1)
          {
            (set! ph_r 210) (set! ph_g 238) (set! ph_b 214)
            (set! ph_tr 22) (set! ph_tg 104) (set! ph_tb 56)
          }
          #f)
      (if (== ph_st 0)
          {
            (set! ph_r 52) (set! ph_g 116) (set! ph_b 204)
            (set! ph_tr 255) (set! ph_tg 255) (set! ph_tb 255)
          }
          #f)
      (set! ph_tx (ph_x _i))
      (Gfx.fill_rect ph_tx PH_Y PH_W PH_H ph_r ph_g ph_b)
      (if (== ph_st 0)
          (Gfx.fill_rect ph_tx PH_Y PH_W (u 2) 30 80 170)
          #f)
      (if (== ph_st 1)
          (Gfx.fill_rect ph_tx PH_Y PH_W (u 2) 22 104 56)
          #f)
      (ctext_clip (get_item phase_names _i)
                  (+ ph_tx (Math.floor (/ (+ 0.0 PH_W) 2.0)))
                  ph_ty (- PH_W (* 2 (u 3))) ph_tr ph_tg ph_tb)
      (set! _i (+ _i 1))
    })
  }))

;; ---- 图像与特征图 -------------------------------------------------------

(define ri 0)
(define rj 0)
(define im_x0 0)
(define im_x1 0)
(define im_y0 0)
(define im_y1 0)
;; 把 64x64 图按任意显示边长 w（方图）绘制；每格取整到像素边界，无缝隙
(define draw_image_rect
  (lambda (x y w) {
    (set! ri 0)
    (while (< ri 64) {
      (set! im_y0 (+ y (Math.floor (/ (* ri w) 64.0))))
      (set! im_y1 (+ y (Math.floor (/ (* (+ ri 1) w) 64.0))))
      (set! rj 0)
      (while (< rj 64) {
        (set! im_x0 (+ x (Math.floor (/ (* rj w) 64.0))))
        (set! im_x1 (+ x (Math.floor (/ (* (+ rj 1) w) 64.0))))
        (draw_ink_rect im_x0 im_y0 (- im_x1 im_x0) (- im_y1 im_y0)
                       (get_item FR.img (+ (* ri 64) rj)))
        (set! rj (+ rj 1))
      })
      (set! ri (+ ri 1))
    })
  }))

(define fm_i 0)
(define fm_m 1.0)
(define sg_v 0)
(define dbg_bad 0)
;; 取特征图元素（越界返回 0 并报一次，避免把 #undefined 丢进比较运算里直接把进程打死）
(define fget
  (lambda (buf i) {
    (define n (length buf))
    (if (and (>= i 0) (< i n))
        (get_item buf i)
        {
          (if (== dbg_bad 0)
              {
                (display "[frcnn] fget out of range i=") (display i)
                (display " len=") (display n) (newline)
                (set! dbg_bad 1)
              }
              #f)
          0.0
        })
  }))
(define chmax
  (lambda (buf n ch) {
    (set! fm_i 0)
    (set! fm_m 0.0)
    (while (< fm_i (* n n)) {
      (set! sg_v (fget buf (+ (* ch (* n n)) fm_i)))
      (if (> sg_v fm_m) (set! fm_m sg_v) #f)
      (set! fm_i (+ fm_i 1))
    })
    (if (< fm_m 0.05) 0.05 fm_m)
  }))

(define fm_r 0)
(define fm_c 0)
(define fm_b 0)
(define draw_fmap
  (lambda (buf n ch x y s mark) {
    (set! fm_m (chmax buf n ch))
    (set! fm_b (* ch (* n n)))
    (set! fm_r 0)
    (while (< fm_r n) {
      (set! fm_c 0)
      (while (< fm_c n) {
        (draw_act (+ x (* fm_c s)) (+ y (* fm_r s)) s
                  (/ (fget buf (+ fm_b (+ (* fm_r n) fm_c))) fm_m))
        (set! fm_c (+ fm_c 1))
      })
      (set! fm_r (+ fm_r 1))
    })
    (if (>= s 6)
        {
          (set! fm_r 0)
          (while (<= fm_r n) {
            (Gfx.fill_rect (+ x (* fm_r s)) y 1 (* n s) 236 239 245)
            (Gfx.fill_rect x (+ y (* fm_r s)) (* n s) 1 236 239 245)
            (set! fm_r (+ fm_r 1))
          })
        }
        #f)
    (Gfx.draw_rect (- x 1) (- y 1) (+ (* n s) 2) (+ (* n s) 2) 200 206 218)
    (if (>= mark 0)
        (Gfx.draw_rect (- (+ x (* (mod mark n) s)) 2)
                       (- (+ y (* (Math.floor (/ mark n)) s)) 2)
                       (+ s 4) (+ s 4) 20 90 200)
        #f)
  }))

;; 某个缓冲区里「最有内容」的通道（特征图默认显示这个通道，否则常常整张全白）
(define bc_i 0)
(define bc_b 0)
(define bc_m 0.0)
(define bc_v 0.0)
(define best_ch
  (lambda (buf n nch) {
    (set! bc_b 0)
    (set! bc_m -1.0)
    (set! bc_i 0)
    (while (< bc_i nch) {
      (set! bc_v (chmax buf n bc_i))
      (if (> bc_v bc_m)
          {
            (set! bc_m bc_v)
            (set! bc_b bc_i)
          }
          #f)
      (set! bc_i (+ bc_i 1))
    })
    bc_b
  }))

;; 某通道激活最大的格子下标（第 1~4 步默认选中它，感受野才会落在墨迹上）
(define bc_cell 0)
(define bc_cm 0.0)
(define bc_cv 0.0)
(define bc_r 0)
(define bc_cc 0)
;; **跳过最外一圈**：那里输入是补的 0，跟纸面（归一化后约 -3.8）差一大截，
;; 激活反而最大 —— 选到它就等于选了一段"补边"，感受野里全是假的。
(define best_cell
  (lambda (buf n ch) {
    (set! bc_cell 0)
    (set! bc_cm -1.0)
    (set! bc_i 0)
    (while (< bc_i (* n n)) {
      (set! bc_r (Math.floor (/ bc_i n)))
      (set! bc_cc (mod bc_i n))
      (if (and (> bc_r 0) (< bc_r (- n 1)) (> bc_cc 0) (< bc_cc (- n 1)))
          (if (> (get_item buf (+ (* ch (* n n)) bc_i)) bc_cm)
              {
                (set! bc_cm (get_item buf (+ (* ch (* n n)) bc_i)))
                (set! bc_cell bc_i)
              }
              #f)
          #f)
      (set! bc_i (+ bc_i 1))
    })
    bc_cell
  }))

;; RoI 的 argmax 类别（10 = 背景）
(define ra_i 0)
(define ra_b 0)
(define ra_v 0.0)
(define roi_argmax
  (lambda (r) {
    (set! ra_b 0)
    (set! ra_v (get_item FR.clsp (* r 11)))
    (set! ra_i 1)
    (while (< ra_i 11) {
      (if (> (get_item FR.clsp (+ (* r 11) ra_i)) ra_v)
          {
            (set! ra_v (get_item FR.clsp (+ (* r 11) ra_i)))
            (set! ra_b ra_i)
          }
          #f)
      (set! ra_i (+ ra_i 1))
    })
    ra_b
  }))

;; ---- 绘制页 -------------------------------------------------------------

(define gx 0)
(define gy 0)
(define draw_canvas
  (lambda () {
    (draw_image_rect CVX CVY CVW)
    (Gfx.draw_rect (- CVX 1) (- CVY 1) (+ CVW 2) (+ CVW 2) 150 158 172)
    ;; 8x8 参考格
    (set! _i 1)
    (while (< _i 8) {
      (set! gx (+ CVX (rnd (/ (* _i CVW) 8.0))))
      (set! gy (+ CVY (rnd (/ (* _i CVW) 8.0))))
      (Gfx.fill_rect gx CVY 1 CVW 226 230 236)
      (Gfx.fill_rect CVX gy CVW 1 226 230 236)
      (set! _i (+ _i 1))
    })
  }))

(define draw_txt 0)
(define render_draw
  (lambda () {
    (Gfx.fill_white)
    (draw_header)
    (draw_canvas)
    (bdraw S_FINE)
    (bdraw S_COAR)
    (ctext_clip (cat "笔粗 " (fmt1 brush_r)) DR_CX
                (- D_BRUSH_CY (Math.floor (/ IH 2.0))) DR_MAXW CD_R CD_G CD_B)
    (bdraw S_RUN)
    (ctext_clip "写 1~6 个数字" DR_CX
                (- D_INSTR1_CY (Math.floor (/ IH 2.0))) DR_MAXW CT_R CT_G CT_B)
    (ctext_clip "每个约 2~3 格高" DR_CX
                (- D_INSTR2_CY (Math.floor (/ IH 2.0))) DR_MAXW CT_R CT_G CT_B)
    (ctext_clip "（格=8 像素）" DR_CX
                (- D_INSTR3_CY (Math.floor (/ IH 2.0))) DR_MAXW CD_R CD_G CD_B)
    (Gfx.fill_rect DCOL D_SEP_Y DR_MAXW 1 CL_R CL_G CL_B)
    (set! draw_txt (+ DCOL (u 2)))
    (dtxt_clip "1) 骨干 找候选框" draw_txt D_STEP1_Y (- DR_MAXW (u 4)) CD_R CD_G CD_B)
    (dtxt_clip "2) RoI 分类微调" draw_txt D_STEP2_Y (- DR_MAXW (u 4)) CD_R CD_G CD_B)
    ;; 底部提示（底栏内按墨迹盒垂直居中）
    (Gfx.fill_rect 0 BOT_Y SW 1 CL_R CL_G CL_B)
    (ctext_clip
      (if (== drawn 1) "点「开始识别」跑整套检测" "用一根手指在左边画板上写数字")
      (Math.floor (/ (+ 0.0 SW) 2.0)) (vcen BOT_Y BAR_H)
      (- SW (* 2 PADX)) CD_R CD_G CD_B)
    (EX.draw_button)
    (Gfx.refresh)
  }))

;; ---- 结果页：左图叠加 ---------------------------------------------------

(define ov_i 0)
(define draw_rois
  (lambda () {
    (set! ov_i 0)
    (while (< ov_i FR.roi_n) {
      (if (== ov_i sel_roi)
          (draw_box2 (get_item FR.roi_b (* ov_i 4)) (get_item FR.roi_b (+ (* ov_i 4) 1))
                     (get_item FR.roi_b (+ (* ov_i 4) 2)) (get_item FR.roi_b (+ (* ov_i 4) 3))
                     220 60 40)
          (draw_box (get_item FR.roi_b (* ov_i 4)) (get_item FR.roi_b (+ (* ov_i 4) 1))
                    (get_item FR.roi_b (+ (* ov_i 4) 2)) (get_item FR.roi_b (+ (* ov_i 4) 3))
                    70 130 210))
      (set! ov_i (+ ov_i 1))
    })
  }))

(define draw_fins
  (lambda () {
    (set! ov_i 0)
    (while (< ov_i FR.fin_n) {
      (if (== ov_i sel_fin)
          (draw_box2 (get_item FR.fin_b (* ov_i 4)) (get_item FR.fin_b (+ (* ov_i 4) 1))
                     (get_item FR.fin_b (+ (* ov_i 4) 2)) (get_item FR.fin_b (+ (* ov_i 4) 3))
                     200 40 30)
          (draw_box2 (get_item FR.fin_b (* ov_i 4)) (get_item FR.fin_b (+ (* ov_i 4) 1))
                     (get_item FR.fin_b (+ (* ov_i 4) 2)) (get_item FR.fin_b (+ (* ov_i 4) 3))
                     CG_R CG_G CG_B))
      (dtxt (i2s (get_item FR.fin_cls ov_i))
            (clx (+ (sx_of (get_item FR.fin_b (* ov_i 4))) 1))
            (cly (- (sy_of (get_item FR.fin_b (+ (* ov_i 4) 1))) (+ IH (u 1))))
            20 120 80)
      (set! ov_i (+ ov_i 1))
    })
  }))

(define draw_props
  (lambda () {
    (set! ov_i 0)
    (while (and (< ov_i FR.tk_n) (< ov_i 24)) {
      (draw_box (get_item FR.tk_b (* ov_i 4)) (get_item FR.tk_b (+ (* ov_i 4) 1))
                (get_item FR.tk_b (+ (* ov_i 4) 2)) (get_item FR.tk_b (+ (* ov_i 4) 3))
                (+ 150 (Math.round (* 90.0 (/ ov_i 24.0)))) 150 225)
      (set! ov_i (+ ov_i 1))
    })
  }))

(define an_k 0)
(define an_a 0)
(define an_sc 0.0)
(define draw_anchors_cell
  (lambda (gy gx) {
    (set! an_k 0)
    (while (< an_k 9) {
      (set! an_a (+ (* (+ (* gy 16) gx) 9) an_k))
      (set! an_sc (get_item FR.objp (+ (* an_k 256) (+ (* gy 16) gx))))
      (if (> an_sc 0.5)
          (draw_box (get_item FR.anch (* an_a 4)) (get_item FR.anch (+ (* an_a 4) 1))
                    (get_item FR.anch (+ (* an_a 4) 2)) (get_item FR.anch (+ (* an_a 4) 3))
                    214 128 50)
          (draw_box (get_item FR.anch (* an_a 4)) (get_item FR.anch (+ (* an_a 4) 1))
                    (get_item FR.anch (+ (* an_a 4) 2)) (get_item FR.anch (+ (* an_a 4) 3))
                    168 190 222))
      (set! an_k (+ an_k 1))
    })
  }))

;; ---- 第 1~4 步：选中格的「感受野 + 卷积核」--------------------------------
;;   点右栏特征图上的一格 → 左边输入图上框出它的**感受野**，右栏下方给出
;;   「入 3x3 / 核 3x3 / 积 3x3 → 和 → ReLU」这 9 个乘积是怎么合成这一格的。
;;   （第 4 步的 RPN 中间层是 1x1 卷积：24 个通道各出一个数再加权求和，用竖条表示。）
;;
;;   感受野换到输入像素坐标（与 frcnn_core 的取址一致）：
;;     conv1 格(r,c) ← 输入 [2r-1, 2r+1] × [2c-1, 2c+1]   3x3
;;     conv2 格(r,c) ← conv1 [2r, 2r+2] → 输入 4r-1 起 7x7
;;     conv3/RPN 格(r,c) ← conv2 [r-1, r+1] → 输入 4r-5 起 15x15

(define kc_step 1)
(define kc_r 0)
(define kc_c 0)
(define kc_ky 0)
(define kc_kx 0)
(define kc_v 0.0)
(define kc_w 0.0)
(define kc_p 0.0)
(define kc_pm 0.0001)
(define kc_sum 0.0)
(define kc_tot 0.0)
(define kc_out 0.0)
(define kc_raw 0.0)
(define kc_xnp 0.0)
(define kc_i 0)
(define kc_ch 0)
(define rf_x 0)
(define rf_y 0)
(define rf_w 3)
;; kstrip 几何在 layout_calc 里现算（KD_X/KD_Y/KD_S/KD_GAP）
;; 全白像素对应的网络输入值（img=1 → xn=(1/255-0.80)/0.21）
(define XNP (/ (- (/ 1.0 255.0) 0.80) 0.21))

;; 选中格的行列（第 1 步是 32x32 网格，其余 16x16）
(define kc_grid 16)

;; 第 step 步、第 ch 个输入通道、核位置 (ky,kx) 的输入值
(define kpat
  (lambda (step ch ky kx) {
    (set! kc_v 0.0)
    (if (== step 1)
        (set! kc_v (get_item FR.xpad (+ (* (+ (* kc_r 2) ky) 66) (+ (* kc_c 2) kx))))
        #f)
    (if (== step 2)
        (set! kc_v (get_item FR.p1 (+ (* ch 1156)
                      (+ (* (+ (* kc_r 2) ky) 34) (+ (* kc_c 2) kx)))))
        #f)
    (if (>= step 3)
        (set! kc_v (get_item FR.p2 (+ (* ch 324)
                      (+ (* (+ kc_r ky) 18) (+ kc_c kx)))))
        #f)
    kc_v
  }))

;; 第 step 步、第 ch 个输入通道、核位置 (ky,kx) 的权重
(define kwt
  (lambda (step ch ky kx) {
    (set! kc_w 0.0)
    (if (== step 1)
        (set! kc_w (get_item FR.W1 (+ (* sel_ch 9) (+ (* ky 3) kx))))
        #f)
    (if (== step 2)
        (set! kc_w (get_item FR.W2 (+ (* sel_ch 72) (+ (* ch 9) (+ (* ky 3) kx)))))
        #f)
    (if (>= step 3)
        (set! kc_w (get_item FR.DW_W (+ (* sel_ch 9) (+ (* ky 3) kx))))
        #f)
    kc_w
  }))

;; 某个输入通道的 3x3 点积（不含 bias）。
;; kc_sum = 净和（把"全白"这个常数偏移减掉，学生看到的才是墨迹的贡献）；
;; kc_raw = 网络里真正的和（含偏移，供输出值用）。
(define kdot
  (lambda (step ch) {
    (set! kc_sum 0.0)
    (set! kc_raw 0.0)
    (set! kc_ky 0)
    (while (< kc_ky 3) {
      (set! kc_kx 0)
      (while (< kc_kx 3) {
        (set! kc_v (kpat step ch kc_ky kc_kx))
        (set! kc_w (kwt step ch kc_ky kc_kx))
        (set! kc_raw (+ kc_raw (* kc_v kc_w)))
        (set! kc_sum (+ kc_sum (* (- kc_v XNP) kc_w)))
        (set! kc_kx (+ kc_kx 1))
      })
      (set! kc_ky (+ kc_ky 1))
    })
    kc_sum
  }))

;; 所有输入通道的点积之和（第 2 步：8 个；第 3 步逐通道卷积只看自己那条，不走这里）
(define kc_rawall 0.0)
(define kdotsum
  (lambda (step) {
    (set! kc_tot 0.0)
    (set! kc_rawall 0.0)
    (set! kc_i 0)
    (while (< kc_i FR.NCH1)
      {
        (set! kc_tot (+ kc_tot (kdot step kc_i)))
        (set! kc_rawall (+ kc_rawall kc_raw))
        (set! kc_i (+ kc_i 1))
      })
    kc_tot
  }))

;; 第 1 步「入」格子显示**真实像素**（img: 0=墨 1=纸）：网络用的是归一化值，
;; 但它只是像素的正仿射映射，图案一致，用灰度更像"看见感受野里的 9 个点"。
(define km_y 0)
(define km_x 0)
(define km_v 1.0)
(define kimg
  (lambda (ky kx) {
    (set! km_y (+ (- (* kc_r 2) 1) ky))
    (set! km_x (+ (- (* kc_c 2) 1) kx))
    (if (and (>= km_y 0) (< km_y 64) (>= km_x 0) (< km_x 64))
        (set! km_v (get_item FR.img (+ (* km_y 64) km_x)))
        (set! km_v 1.0))
    km_v
  }))

;; 3x3 网格（mode: 0=入 灰度 1=核 红蓝 2=积 红蓝）
(define draw_k3
  (lambda (mode ox oy)
      (define mv 0.0001)
      (define m0 0.0001)
    {
    (set! kc_ky 0)
    (while (< kc_ky 3) {
      (set! kc_kx 0)
      (while (< kc_kx 3) {
        (set! kc_v (kpat kc_step kc_ch kc_ky kc_kx))
        (set! kc_w (kwt kc_step kc_ch kc_ky kc_kx))
        (set! kc_p (* kc_v kc_w))
        (if (> (Math.abs kc_p) mv) (set! mv (Math.abs kc_p)) #f)
        (if (> (kpat kc_step kc_ch kc_ky kc_kx) m0)
            (set! m0 (kpat kc_step kc_ch kc_ky kc_kx))
            #f)
        (set! kc_kx (+ kc_kx 1))
      })
      (set! kc_ky (+ kc_ky 1))
    })
    (set! kc_ky 0)
    (while (< kc_ky 3) {
      (set! kc_kx 0)
      (while (< kc_kx 3) {
        (set! kc_v (kpat kc_step kc_ch kc_ky kc_kx))
        (set! kc_w (kwt kc_step kc_ch kc_ky kc_kx))
        (if (== mode 0)
            (if (== kc_step 1)
                (draw_ink (+ ox (* kc_kx KD_S)) (+ oy (* kc_ky KD_S)) KD_S (kimg kc_ky kc_kx))
                (draw_act (+ ox (* kc_kx KD_S)) (+ oy (* kc_ky KD_S)) KD_S (/ kc_v m0)))
            #f)
        (if (== mode 1)
            (draw_wt (+ ox (* kc_kx KD_S)) (+ oy (* kc_ky KD_S)) KD_S (* kc_w 1.2))
            #f)
        (if (== mode 2)
            (draw_wt (+ ox (* kc_kx KD_S)) (+ oy (* kc_ky KD_S)) KD_S
                     (/ (* kc_v kc_w) mv))
            #f)
        (set! kc_kx (+ kc_kx 1))
      })
      (set! kc_ky (+ kc_ky 1))
    })
    (Gfx.draw_rect (- ox 1) (- oy 1) (+ (* 3 KD_S) 2) (+ (* 3 KD_S) 2) 190 196 210)
  }))

;; 输入图上的感受野方框（第 1~4 步、选中格时画）
(define rf_sx 0)
(define rf_sy 0)
(define rf_px 0)
(define draw_rf_box
  (lambda (step) {
    (set! kc_step step)
    (set! kc_grid (if (== step 1) 32 16))
    (set! kc_r (Math.floor (/ sel_cell kc_grid)))
    (set! kc_c (mod sel_cell kc_grid))
    (set! rf_w (if (== step 1) 3 (if (== step 2) 7 15)))
    (set! rf_y (- (* kc_r (if (== step 1) 2 4))
                  (if (== step 1) 1 (if (== step 2) 1 5))))
    (set! rf_x (- (* kc_c (if (== step 1) 2 4))
                  (if (== step 1) 1 (if (== step 2) 1 5))))
    (if (< rf_x 0) (set! rf_x 0) #f)
    (if (< rf_y 0) (set! rf_y 0) #f)
    (if (> (+ rf_x rf_w) 64) (set! rf_x (- 64 rf_w)) #f)
    (if (> (+ rf_y rf_w) 64) (set! rf_y (- 64 rf_w)) #f)
    (set! rf_sx (Math.round (+ IMGX (* rf_x IMS))))
    (set! rf_sy (Math.round (+ IMGY (* rf_y IMS))))
    (set! rf_px (maxi 1 (Math.round (* rf_w IMS))))
    (Gfx.draw_rect rf_sx rf_sy rf_px rf_px 226 84 40)
    (Gfx.draw_rect (- rf_sx 1) (- rf_sy 1) (+ rf_px 2) (+ rf_px 2) 250 150 90)
  }))

;; 右栏底部：入/核/积 + 和/输出
(define draw_kstrip
  (lambda (step) {
    (set! kc_step step)
    (set! kc_grid (if (== step 1) 32 16))
    (set! kc_r (Math.floor (/ sel_cell kc_grid)))
    (set! kc_c (mod sel_cell kc_grid))
    (set! kc_ch (if (== step 1) 0 sel_ch))
    (if (>= kc_ch FR.NCH1) (set! kc_ch 0) #f)
    (if (== step 4)
        (draw_kstrip1x1 step)
        {
          (draw_k3 0 KD_X KD_Y)
          (draw_k3 1 (+ KD_X KD_GAP) KD_Y)
          (draw_k3 2 (+ KD_X (* 2 KD_GAP)) KD_Y)
          (ctext_clip "入" (+ KD_X (Math.floor (/ (* 3 KD_S) 2.0)))
                      KD_LBL_Y (- KD_GAP (u 2)) 120 126 140)
          (ctext_clip "核" (+ (+ KD_X KD_GAP) (Math.floor (/ (* 3 KD_S) 2.0)))
                      KD_LBL_Y (- KD_GAP (u 2)) 120 126 140)
          (ctext_clip "积" (+ (+ KD_X (* 2 KD_GAP)) (Math.floor (/ (* 3 KD_S) 2.0)))
                      KD_LBL_Y (- KD_GAP (u 2)) 120 126 140)
          (set! kc_sum (kdot step kc_ch))
          (if (== step 1)
              {
                (set! kc_out (+ (get_item FR.B1 sel_ch) kc_raw))
                (dtxt_clip (cat "净和 " (fmt2 kc_sum)) KD_TX KS_TOP KD_TMAXW CT_R CT_G CT_B)
                (dtxt_clip (cat "输出 " (fmt2 (maxf kc_out 0.0))) KD_TX (+ KS_TOP L14) KD_TMAXW 195 70 35)
                (dtxt_clip "9 项相加" KD_TX (+ KS_TOP (* 2 L14)) KD_TMAXW CD_R CD_G CD_B)
              }
              (if (== step 2)
                  {
                    (set! kc_tot (kdotsum step))
                    (set! kc_out (+ (get_item FR.B2 sel_ch) kc_rawall))
                    (dtxt_clip (cat "净和 " (fmt2 kc_sum)) KD_TX KS_TOP KD_TMAXW CD_R CD_G CD_B)
                    (dtxt_clip (cat "8ch " (fmt2 kc_tot)) KD_TX (+ KS_TOP L14) KD_TMAXW CT_R CT_G CT_B)
                    (dtxt_clip (cat "输出 " (fmt2 (maxf kc_out 0.0))) KD_TX (+ KS_TOP (* 2 L14)) KD_TMAXW 195 70 35)
                  }
                  {
                    (set! kc_tot (pw_fuse sel_ch kc_r kc_c))
                    (set! kc_out (+ (get_item FR.PW_B sel_ch) kc_tot))
                    (dtxt_clip (cat "净和 " (fmt2 kc_sum)) KD_TX KS_TOP KD_TMAXW CD_R CD_G CD_B)
                    (dtxt_clip (cat "1x1 " (fmt2 kc_tot)) KD_TX (+ KS_TOP L14) KD_TMAXW CT_R CT_G CT_B)
                    (dtxt_clip (cat "输出 " (fmt2 (maxf kc_out 0.0))) KD_TX (+ KS_TOP (* 2 L14)) KD_TMAXW 195 70 35)
                  }))
        })
  }))

;; conv3 的 1x1 融合部分：Σ_j PW_W[ch][j] * f3dw[j][cell]
(define pw_i 0)
(define pw_s 0.0)
(define pw_fuse
  (lambda (ch r c) {
    (set! pw_s 0.0)
    (set! pw_i 0)
    (while (< pw_i FR.NCH)
      {
        (set! pw_s (+ pw_s (* (get_item FR.PW_W (+ (* ch FR.NCH) pw_i))
                              (get_item FR.f3dw (+ (* pw_i 256) (+ (* r FR.GRID) c))))))
        (set! pw_i (+ pw_i 1))
      })
    pw_s
  }))

;; 第 4 步（RPN 中间层）是 1x1 卷积：24 个通道各出一个数再加权求和
(define dk_i 0)
(define dk_v 0.0)
(define dk_m 0.0001)
(define dk_h 0)
(define draw_kstrip1x1
  (lambda (step) {
    (set! dk_m 0.0001)
    (set! dk_i 0)
    (while (< dk_i FR.NCH)
      {
        (set! dk_v (* (get_item FR.WRH (+ (* sel_ch FR.NCH) dk_i))
                      (get_item FR.f3 (+ (* dk_i 256) sel_cell))))
        (if (> (Math.abs dk_v) dk_m) (set! dk_m (Math.abs dk_v)) #f)
        (set! dk_i (+ dk_i 1))
      })
    (set! kc_tot 0.0)
    (set! dk_i 0)
    (while (< dk_i FR.NCH)
      {
        (set! dk_v (* (get_item FR.WRH (+ (* sel_ch FR.NCH) dk_i))
                      (get_item FR.f3 (+ (* dk_i 256) sel_cell))))
        (set! kc_tot (+ kc_tot dk_v))
        (set! dk_h (Math.round (* (+ 0.0 (u 26)) (/ (Math.abs dk_v) dk_m))))
        (Gfx.fill_rect (+ KD_X (* dk_i (u 4))) (- (+ D10_MS_Y 0) (u 29)) (u 3) (u 28)
                       236 239 245)
        (if (> dk_h 0)
            (Gfx.fill_rect (+ KD_X (* dk_i (u 4)))
                           (- (+ (- (+ D10_MS_Y 0) (u 29)) (u 28)) dk_h)
                           (u 3) dk_h
                           (if (> dk_v 0.0) 210 60) (if (> dk_v 0.0) 110 110)
                           (if (> dk_v 0.0) 60 210))
            #f)
        (set! dk_i (+ dk_i 1))
      })
    (ctext_clip "24 通道 x 1x1" (+ KD_X (Math.floor (/ (+ 0.0 (u 96)) 2.0)))
                (- RYB IH) (u 96) 120 126 140)
    (set! kc_out (+ (get_item FR.BRH sel_ch) kc_tot))
    (dtxt_clip (cat "和 " (fmt2 kc_tot)) KD_TX (- KD_Y (u 1)) KD_TMAXW CT_R CT_G CT_B)
    (dtxt_clip (cat "输出 " (fmt2 (maxf kc_out 0.0))) KD_TX (+ (- KD_Y (u 1)) L14) KD_TMAXW 195 70 35)
  }))

;; ---- 结果页：右栏各步 ---------------------------------------------------

(define rtitle (lambda (s y) (dtxt_clip s RX y RW 55 62 88)))
(define rhint (lambda (s y) (dtxt_clip s RX y RW CD_R CD_G CD_B)))

;; 第 0 步：输入
(define draw_step0
  (lambda () {
    (rtitle "输入 1x64x64 灰度" RY0)
    (rhint "像素 0(黑) ~ 1(白)" (+ RY0 D0_Y1))
    (rhint "归一化后送进网络：" (+ RY0 D0_Y2))
    (dtxt_clip "x' = (x - 0.80) / 0.21" RX (+ RY0 D0_Y3) RW CT_R CT_G CT_B)
    (rhint "这张图来自手写板" (+ RY0 D0_Y4))
    (rhint "（或点「示例」现场合成）" (+ RY0 D0_Y5))
    (rhint "按 > 走一步，" (+ RY0 D0_Y6))
    (rhint "「自动」会一路跑完 11 步" (+ RY0 D0_Y7))
    (rhint "点左图的框看细节" (+ RY0 D0_Y8))
  }))

;; 第 1~4 步：特征图（带通道选择）
(define sc_buf 0)
(define sc_n 0)
(define sc_nch 0)
(define sc_s 0)
(define draw_step_fmap
  (lambda (step) {
    (set! sc_buf FR.f1)
    (set! sc_n 32)
    (set! sc_nch 8)
    (set! sc_s FMS32)
    (if (>= step 2)
        {
          (set! sc_n 16)
          (set! sc_nch 24)
          (set! sc_s FMS16)
        }
        #f)
    (if (== step 2) (set! sc_buf FR.f2) #f)
    (if (== step 3) (set! sc_buf FR.f3) #f)
    (if (== step 4) (set! sc_buf FR.rh) #f)
    ;; 通道数随步变化：从第 2 步（24 通道）退回第 1 步（8 通道）时 sel_ch 可能越界
    (if (>= sel_ch sc_nch) (set! sel_ch 0) #f)
    (if (== step 1)
        (rtitle "conv1 3x3/s2 -> 32x32x8" RY0)
        (if (== step 2)
            (rtitle "conv2 3x3/s2 -> 16x16x24" RY0)
            (if (== step 3)
                (rtitle "conv3 3x3逐通道 + 1x1" RY0)
                (rtitle "RPN 中间层 1x1 24->24" RY0))))
    (bdraw S_CHL)
    (ctext_clip (cat "通道" (cat (i2s sel_ch) (cat "/" (i2s sc_nch))))
                CHLBL_CX CHLBL_TY CHLBL_MAXW CT_R CT_G CT_B)
    (bdraw S_CHR)
    (draw_fmap sc_buf sc_n sel_ch RX FM_TOP sc_s (if (== sel_on 1) sel_cell -1))
    (if (== sel_on 1)
        (draw_kstrip step)
        (if (== step 1)
            (rhint "点格子: 左边框出感受野，下面看核" (- RYB IH))
            (rhint "点格子: 左边框出它的感受野" (- RYB IH))))
  }))

;; 第 5 步：RPN 分类（前景概率图 + 选中格的 9 个锚框分数）
(define d5_r 0)
(define d5_c 0)
(define d5_m 0.0)
(define d5_k 0)
(define d5_x 0)
(define d5_pad 2)
(define draw_step4
  (lambda () {
    (rtitle "RPN 分类: 每格 9 个锚框" RY0)
    (set! d5_r 0)
    (while (< d5_r 16) {
      (set! d5_c 0)
      (while (< d5_c 16) {
        (set! d5_m 0.0)
        (set! d5_k 0)
        (while (< d5_k 9) {
          (set! d5_m (maxf d5_m (get_item FR.objp (+ (* d5_k 256) (+ (* d5_r 16) d5_c)))))
          (set! d5_k (+ d5_k 1))
        })
        (draw_act (+ RX (* d5_c D5_CELL)) (+ D5_TOP (* d5_r D5_CELL)) D5_CELL d5_m)
        (set! d5_c (+ d5_c 1))
      })
      (set! d5_r (+ d5_r 1))
    })
    (Gfx.draw_rect (- RX 1) (- D5_TOP 1) (+ D5_GRID 2) (+ D5_GRID 2) 200 206 218)
    (set! d5_pad (maxi 2 (u 2)))
    (if (== sel_on 1)
        (Gfx.draw_rect (- (+ RX (* (mod sel_cell 16) D5_CELL)) d5_pad)
                       (- (+ D5_TOP (* (Math.floor (/ sel_cell 16)) D5_CELL)) d5_pad)
                       (+ D5_CELL (* 2 d5_pad)) (+ D5_CELL (* 2 d5_pad))
                       20 90 200)
        #f)
    (rhint "亮 = 该格像有数字(前景概率高)" D5_HINT1_Y)
    (if (== sel_on 1)
        {
          (dtxt_clip (cat "格(" (cat (gstr (Math.floor (/ sel_cell 16)) (mod sel_cell 16))
                          ") 的 9 个锚框:")) RX D5_HINT2_Y RW CT_R CT_G CT_B)
          (set! d5_k 0)
          (while (< d5_k 9) {
            (set! d5_x (+ RX (* d5_k D5_BSTEP)))
            (set! d5_m (get_item FR.objp (+ (* d5_k 256) sel_cell)))
            (Gfx.fill_rect d5_x D5_BAR_TOP D5_BW D5_BAR_H 236 239 245)
            (if (> d5_m 0.0)
                (Gfx.fill_rect d5_x (- (+ D5_BAR_TOP D5_BAR_H)
                                       (maxi 1 (Math.round (* (+ 0.0 D5_BAR_H) d5_m)))) D5_BW
                               (maxi 1 (Math.round (* (+ 0.0 D5_BAR_H) d5_m)))
                               (if (> d5_m 0.5) 214 150) (if (> d5_m 0.5) 128 178)
                               (if (> d5_m 0.5) 50 214))
                #f)
            (ctext_clip (i2s d5_k) (+ d5_x (Math.floor (/ (+ 0.0 D5_BW) 2.0)))
                        D5_LABEL_Y D5_BSTEP 110 118 135)
            (set! d5_k (+ d5_k 1))
          })
        }
        (rhint "先点一个格子看它的 9 个锚框" D5_HINT2_Y))
  }))

;; 第 6 步：RPN 回归（选中格的 9 组偏移）
(define draw_step5
  (lambda () {
    (rtitle "RPN 回归: 9 锚框 x 4 偏移" RY0)
    (rhint "偏移是相对锚框的修正量" D6_HINT_Y)
    (dtxt_clip "dx,dy 平移 dw,dh 缩放" RX D6_TEXT_Y RW 110 118 135)
    (if (== sel_on 1)
        {
          (dtxt_clip (cat "格(" (cat (gstr (Math.floor (/ sel_cell 16)) (mod sel_cell 16))
                          ") 的 9 组:")) RX D6_GE_Y RW CT_R CT_G CT_B)
          (dtxt_clip "k    dx    dy    dw    dh" RX D6_HDR_Y RW 150 155 172)
          (set! _i 0)
          (while (< _i 9) {
            (set! d7_y (+ D6_ROWS_Y (* _i D6_ROW_STEP)))
            (dtxt_clip (cat (i2s _i) ":") RX d7_y (- D6_COL2 (u 1)) CT_R CT_G CT_B)
            (dtxt_clip (fmt2 (get_item FR.rreg (+ (* (+ (* _i 4) 0) 256) sel_cell)))
                       D6_COL2 d7_y (- (- D6_COL3 D6_COL2) (u 1)) 70 78 100)
            (dtxt_clip (fmt2 (get_item FR.rreg (+ (* (+ (* _i 4) 1) 256) sel_cell)))
                       D6_COL3 d7_y (- (- D6_COL4 D6_COL3) (u 1)) 70 78 100)
            (dtxt_clip (fmt2 (get_item FR.rreg (+ (* (+ (* _i 4) 2) 256) sel_cell)))
                       D6_COL4 d7_y (- (- D6_COL5 D6_COL4) (u 1)) 70 78 100)
            (dtxt_clip (fmt2 (get_item FR.rreg (+ (* (+ (* _i 4) 3) 256) sel_cell)))
                       D6_COL5 d7_y (- RW (- D6_COL5 RX)) 70 78 100)
            (set! _i (+ _i 1))
          })
        }
        (rhint "先在上一步点一个格子" D6_GE_Y))
  }))

;; 第 7 步：提议解码 + NMS → RoI 列表
(define d7_y 0)
(define draw_step6
  (lambda () {
    (rtitle "提议解码 -> NMS -> RoI" RY0)
    (dtxt_clip (cat "候选 " (cat (i2s FR.tk_n)
                    (cat " -> NMS -> " (cat (i2s FR.roi_n) " 个")))) RX D7_SUM_Y RW CT_R CT_G CT_B)
    (set! _i 0)
    (while (and (< _i 11) (< _i FR.roi_n)) {
      (set! d7_y (+ D7_TOP (* _i D7_ROW)))
      (if (== _i sel_roi)
          (Gfx.fill_rect (maxi 0 (- RX (u 2))) d7_y D7_HL_W D7_ROW 214 232 250)
          #f)
      (dtxt_clip (cat "#" (i2s _i)) RX d7_y (- (u 26) (u 1)) CT_R CT_G CT_B)
      (dtxt_clip (fmt2 (get_item FR.roi_s _i)) (+ RX (u 26)) d7_y (- (u 32) (u 1))
                 (if (> (get_item FR.roi_s _i) 0.7) CA_R CD_R)
                 (if (> (get_item FR.roi_s _i) 0.7) CA_G CD_G)
                 (if (> (get_item FR.roi_s _i) 0.7) CA_B CD_B))
      (dtxt_clip (box_str0 FR.roi_b _i) (+ RX (u 58)) d7_y
                 (- RW (- (u 58) 0)) 110 118 135)
      (set! _i (+ _i 1))
    })
    (if (> FR.roi_n 11)
        (dtxt_clip (cat "… 共 " (cat (i2s FR.roi_n) " 个，列出前 11")) RX D7_HINT_Y RW
                   CD_R CD_G CD_B)
        (rhint "点左图或这里选一个 RoI" D7_HINT_Y))
  }))

;; 第 8 步：RoI 池化（选中 RoI、选中通道的 4x4）
(define d8_i 0)
(define d8_j 0)
(define d8_v 0.0)
(define d8_m 0.001)
(define d8_pad 2)
(define d8_cx 0)
(define d8_cy 0)
(define draw_step7
  (lambda () {
    (rtitle (cat "RoI 池化: RoI #" (i2s sel_roi)) RY0)
    (set! d8_m 0.001)
    (set! d8_i 0)
    (while (< d8_i 16) {
      (set! d8_v (get_item FR.pooled (+ (* sel_roi FR.FDIM) (+ (* sel_ch 16) d8_i))))
      (if (> d8_v d8_m) (set! d8_m d8_v) #f)
      (set! d8_i (+ d8_i 1))
    })
    (set! d8_pad (maxi 2 (u 2)))
    (set! d8_i 0)
    (while (< d8_i 4) {
      (set! d8_j 0)
      (while (< d8_j 4) {
        (set! d8_cx (+ RX (* d8_j D8_STEP)))
        (set! d8_cy (+ D8_TOP (* d8_i D8_STEP)))
        (set! d8_v (get_item FR.pooled (+ (* sel_roi FR.FDIM) (+ (* sel_ch 16) (+ (* d8_i 4) d8_j)))))
        (draw_act d8_cx d8_cy D8_CELL (/ d8_v d8_m))
        (if (== (+ (* d8_i 4) d8_j) sel_bin)
            (Gfx.draw_rect (- d8_cx d8_pad) (- d8_cy d8_pad)
                           (+ D8_CELL (* 2 d8_pad)) (+ D8_CELL (* 2 d8_pad))
                           20 90 200)
            #f)
        (set! d8_j (+ d8_j 1))
      })
      (set! d8_i (+ d8_i 1))
    })
    (Gfx.draw_rect (- RX 1) (- D8_TOP 1)
                   (+ (+ (* 3 D8_STEP) D8_CELL) 2)
                   (+ (+ (* 3 D8_STEP) D8_CELL) 2) 200 206 218)
    (bdraw S_CHL)
    (ctext_clip (cat "通道" (cat (i2s sel_ch) "/23"))
                CHLBL_CX CHLBL_TY CHLBL_MAXW CT_R CT_G CT_B)
    (bdraw S_CHR)
    (rhint "每个 bin = 该块里的最大值" D8_HINT1_Y)
    (rhint "点左图的 RoI 换 RoI" D8_HINT2_Y)
    (dtxt_clip "384 = 24 通道 x 4x4" RX D8_TXT_Y RW CT_R CT_G CT_B)
  }))

;; 第 9 步：分类头 + 回归头
(define d9_c 0)
(define d9_i 0)
(define d9_x 0)
(define d9_h 0)
(define draw_step8
  (lambda () {
    (define r sel_roi)
    (rtitle "分类头 + 回归头" RY0)
    (dtxt_clip (cat "RoI #" (i2s r)) RX D9_ROI_Y RW CT_R CT_G CT_B)
    (set! d9_i 0)
    (while (< d9_i 11) {
      (set! d9_x (+ D9_BAR_X0 (* d9_i D9_BSTEP)))
      (Gfx.fill_rect d9_x D9_BAR_TOP D9_BW D9_BAR_H 236 239 245)
      (set! d9_h (Math.round (* (+ 0.0 D9_BAR_H)
                                (get_item FR.clsp (+ (* r 11) d9_i)))))
      (if (> d9_h 0)
          (if (== d9_i (roi_argmax r))
              (Gfx.fill_rect d9_x (- (+ D9_BAR_TOP D9_BAR_H) d9_h) D9_BW d9_h 30 110 210)
              (if (== d9_i 10)
                  (Gfx.fill_rect d9_x (- (+ D9_BAR_TOP D9_BAR_H) d9_h) D9_BW d9_h 165 172 186)
                  (Gfx.fill_rect d9_x (- (+ D9_BAR_TOP D9_BAR_H) d9_h) D9_BW d9_h 130 160 205)))
          #f)
      (ctext_clip (if (== d9_i 10) "背" (i2s d9_i))
                  (+ d9_x (Math.floor (/ (+ 0.0 D9_BW) 2.0))) D9_LABEL_Y D9_BSTEP
                  (if (== d9_i (roi_argmax r)) CA_R 120)
                  (if (== d9_i (roi_argmax r)) CA_G 128)
                  (if (== d9_i (roi_argmax r)) CA_B 145))
      (set! d9_i (+ d9_i 1))
    })
    (set! d9_c (roi_argmax r))
    (dtxt_clip (cat "预测 " (if (== d9_c 10) "背景" (i2s d9_c)))
               RX D9_PRED_Y (- D9_CONFX RX) CA_R CA_G CA_B)
    (dtxt_clip (cat "置信 " (fmt_pct (get_item FR.clsp (+ (* r 11) d9_c))))
               D9_CONFX D9_PRED_Y (- RW (- D9_CONFX RX)) CA_R CA_G CA_B)
    (rhint "预测类的 4 个细化偏移:" D9_HINT_Y)
    (dtxt_clip (cat (fmt2 (get_item FR.hreg (+ (* r 44) (* d9_c 4))))
                     (cat "," (cat (fmt2 (get_item FR.hreg (+ (* r 44) (+ (* d9_c 4) 1))))
                     (cat "," (cat (fmt2 (get_item FR.hreg (+ (* r 44) (+ (* d9_c 4) 2))))
                     (cat "," (fmt2 (get_item FR.hreg (+ (* r 44) (+ (* d9_c 4) 3))))))))))
               RX D9_OFF_Y RW 70 78 100)
  }))

;; 第 10 步：最终检测列表
(define draw_step9
  (lambda () {
    (rtitle "逐类 NMS -> 最终检测" RY0)
    (dtxt_clip (cat "共 " (cat (i2s FR.fin_n) " 个目标")) RX D10_CNT_Y RW CT_R CT_G CT_B)
    (set! _i 0)
    (while (and (< _i 11) (< _i FR.fin_n)) {
      (set! d7_y (+ D10_TOP (* _i D10_ROW)))
      (if (== _i sel_fin)
          (Gfx.fill_rect (maxi 0 (- RX (u 2))) d7_y D10_HL_W D10_ROW 216 240 224)
          #f)
      (dtxt_clip (cat "类" (i2s (get_item FR.fin_cls _i))) RX d7_y (u 34) CT_R CT_G CT_B)
      (dtxt_clip (fmt_pct (get_item FR.fin_sc _i)) (+ RX (u 34)) d7_y
                 (- (u 88) (u 34)) CA_R CA_G CA_B)
      (dtxt_clip (box_str0 FR.fin_b _i) (+ RX (u 88)) d7_y
                 (- RW (u 88)) 110 118 135)
      (set! _i (+ _i 1))
    })
    (if (== FR.fin_n 0)
        (dtxt_clip "没有检测到目标" RX D10_TOP RW CD_R CD_G CD_B)
        #f)
    (dtxt_clip (cat "整网 " (cat (i2s infer_ms) " ms")) RX D10_MS_Y RW CD_R CD_G CD_B)
  }))

(define draw_right
  (lambda () {
    (cond ((== stage 0) (draw_step0))
          ((== stage 1) (draw_step_fmap 1))
          ((== stage 2) (draw_step_fmap 2))
          ((== stage 3) (draw_step_fmap 3))
          ((== stage 4) (draw_step_fmap 4))
          ((== stage 5) (draw_step4))
          ((== stage 6) (draw_step5))
          ((== stage 7) (draw_step6))
          ((== stage 8) (draw_step7))
          ((== stage 9) (draw_step8))
          (else (draw_step9)))
  }))

;; ---- 结果页：左下角信息（三行，每行不超过 128px） -----------------------

(define ip1 "")
(define ip2 "")
(define ip3 "")
(define info_draw
  (lambda (r1 g1 b1 r2 g2 b2) {
    (Gfx.fill_rect 0 INFO_Y INFO_W INFO_H 250 251 254)
    (Gfx.fill_rect 0 INFO_Y INFO_W 1 CL_R CL_G CL_B)
    (dtxt_clip ip1 PADX (+ INFO_Y (u 4)) (- INFO_W (* 2 PADX)) r1 g1 b1)
    (dtxt_clip ip2 PADX (+ (+ INFO_Y (u 4)) INFO_ROW)
               (- INFO_W (* 2 PADX)) r2 g2 b2)
    (dtxt_clip ip3 PADX (+ (+ INFO_Y (u 4)) (* 2 INFO_ROW))
               (- INFO_W (* 2 PADX)) 110 118 135)
  }))

(define draw_info
  (lambda () {
    (cond
      ((== pick 2) {
        (set! ip1 (cat "RoI #" (cat (i2s sel_roi)
                          (cat " 分 " (fmt2 (get_item FR.roi_s sel_roi))))))
        (set! ip2 (cat "分类: " (if (== (roi_argmax sel_roi) 10) "背景"
                          (cat "数字" (i2s (roi_argmax sel_roi))))))
        (set! ip3 (cat "置信 " (fmt_pct (get_item FR.clsp
                          (+ (* sel_roi 11) (roi_argmax sel_roi))))))
        (info_draw CT_R CT_G CT_B CA_R CA_G CA_B)
      })
      ((== pick 3) {
        (set! ip1 (cat "检测: 数字" (i2s (get_item FR.fin_cls sel_fin))))
        (set! ip2 (cat "置信 " (fmt_pct (get_item FR.fin_sc sel_fin))))
        (set! ip3 (box_str FR.fin_b sel_fin))
        (info_draw CT_R CT_G CT_B CG_R CG_G CG_B)
      })
      (else {
        (set! ip1 (cat "第" (cat (i2s stage) (cat "步 " (get_item stage_names stage)))))
        (set! ip2 (cat "提议" (cat (i2s FR.tk_n) (cat " RoI " (i2s FR.roi_n)))))
        (set! ip3 (cat "检测" (cat (i2s FR.fin_n) " 个 点框看细节")))
        (info_draw CT_R CT_G CT_B CD_R CD_G CD_B)
      })
    )
  }))

;; ---- 结果页渲染 ---------------------------------------------------------

(define render_result
  (lambda () {
    (Gfx.fill_white)
    (draw_header)
    (draw_stagebar)
    (draw_image_rect IMGX IMGY IMW)
    (Gfx.draw_rect (- IMGX 1) (- IMGY 1) (+ IMW 2) (+ IMW 2) 150 158 172)
    (if (and (or (== stage 5) (== stage 6)) (== sel_on 1))
        (draw_anchors_cell (Math.floor (/ sel_cell 16)) (mod sel_cell 16))
        #f)
    (if (and (>= stage 1) (<= stage 4) (== sel_on 1))
        (draw_rf_box stage)
        #f)
    (if (== stage 7) (draw_props) #f)
    (if (or (== stage 8) (== stage 9)) (draw_rois) #f)
    (if (== stage 10) (draw_fins) #f)
    (draw_right)
    (draw_info)
    (draw_phases)
    (EX.draw_button)
    (Gfx.refresh)
  }))

;; ---- 计算推进 -----------------------------------------------------------

(define start_stage
  (lambda (s) {
    (if (>= s 11)
        #f
        (if (== busy 1)
            #f
            {
              (set! todo s)
              (set! busy 1)
              (set! prog 0.0)
              (set! stage_t0 (System.timestamp))
              (FR.begin_stage s)
            }))
  }))

(define fx_nch 24)
(define fx_cells 256)
(define fix_sel
  (lambda () {
    (set! fx_nch 24)
    (set! fx_cells 256)
    (if (== stage 1)
        {
          (set! fx_nch 8)
          (set! fx_cells 1024)
        }
        #f)
    (if (== stage 8)
        {
          (set! fx_nch 24)
          (set! fx_cells 16)
        }
        #f)
    (if (== stage 1) (set! sel_ch (best_ch FR.f1 32 8)) #f)
    (if (== stage 2) (set! sel_ch (best_ch FR.f2 16 24)) #f)
    (if (== stage 3) (set! sel_ch (best_ch FR.f3 16 24)) #f)
    (if (== stage 4) (set! sel_ch (best_ch FR.rh 16 24)) #f)
    ;; 第 1~4 步：默认选中"激活最大的那一格"，右边的感受野/卷积核立刻就有东西看
    (if (== stage 1) (set! sel_cell (best_cell FR.f1 32 sel_ch)) #f)
    (if (== stage 2) (set! sel_cell (best_cell FR.f2 16 sel_ch)) #f)
    (if (== stage 3) (set! sel_cell (best_cell FR.f3 16 sel_ch)) #f)
    (if (== stage 4) (set! sel_cell (best_cell FR.rh 16 sel_ch)) #f)
    (if (and (>= stage 1) (<= stage 4)) (set! sel_on 1) #f)
    (if (>= sel_ch fx_nch) (set! sel_ch 0) #f)
    (if (>= sel_cell fx_cells) (set! sel_cell 0) #f)
    (if (>= sel_roi (maxi 1 FR.roi_n)) (set! sel_roi 0) #f)
    (if (>= sel_fin (maxi 1 FR.fin_n)) (set! sel_fin 0) #f)
  }))

;; ---- 输入：结果页右栏/左图 ---------------------------------------------

(define hit_nch 24)
(define hit_right
  (lambda (px py) {
    (define r 0)
    (define hs 0)
    (define hn 16)
    (cond
      ((and (>= stage 1) (<= stage 4)) {
        (set! hit_nch (if (== stage 1) 8 24))
        (set! hs (if (== stage 1) FMS32 FMS16))
        (set! hn (if (== stage 1) 32 16))
        (if (in_rect px py RX FM_TOP (* hn hs) (* hn hs))
            {
              (set! sel_cell (+ (* (Math.floor (/ (- py FM_TOP) (+ 0.0 hs))) hn)
                                (Math.floor (/ (- px RX) (+ 0.0 hs)))))
              (set! sel_on 1)
              (set! pick 0)
              1
            }
            (if (bhit S_CHL px py)
                {
                  (if (> sel_ch 0) (set! sel_ch (- sel_ch 1)) (set! sel_ch (- hit_nch 1)))
                  1
                }
                (if (bhit S_CHR px py)
                    {
                      (if (< sel_ch (- hit_nch 1)) (set! sel_ch (+ sel_ch 1)) (set! sel_ch 0))
                      1
                    }
                    0)))
      })
      ((== stage 5)
        (if (in_rect px py RX D5_TOP D5_GRID D5_GRID)
            {
              (set! sel_cell (+ (* (Math.floor (/ (- py D5_TOP) (+ 0.0 D5_CELL))) 16)
                                (Math.floor (/ (- px RX) (+ 0.0 D5_CELL)))))
              (set! sel_on 1)
              (set! pick 0)
              1
            }
            0))
      ((== stage 7)
        (if (in_rect px py RX D7_TOP D7_HL_W (* 11 D7_ROW))
            {
              (set! r (Math.floor (/ (- py D7_TOP) (+ 0.0 D7_ROW))))
              (if (and (>= r 0) (< r FR.roi_n))
                  {
                    (set! sel_roi r)
                    (set! pick 2)
                    1
                  }
                  0)
            }
            0))
      ((== stage 8) {
        (if (in_rect px py RX D8_TOP (+ (* 3 D8_STEP) D8_CELL) (+ (* 3 D8_STEP) D8_CELL))
            {
              (set! sel_bin (+ (* (Math.floor (/ (- py D8_TOP) (+ 0.0 D8_STEP))) 4)
                               (Math.floor (/ (- px RX) (+ 0.0 D8_STEP)))))
              1
            }
            (if (bhit S_CHL px py)
                {
                  (if (> sel_ch 0) (set! sel_ch (- sel_ch 1)) (set! sel_ch 23))
                  1
                }
                (if (bhit S_CHR px py)
                    {
                      (if (< sel_ch 23) (set! sel_ch (+ sel_ch 1)) (set! sel_ch 0))
                      1
                    }
                    0)))
      })
      ((== stage 10)
        (if (in_rect px py RX D10_TOP D10_HL_W (* 11 D10_ROW))
            {
              (set! r (Math.floor (/ (- py D10_TOP) (+ 0.0 D10_ROW))))
              (if (and (>= r 0) (< r FR.fin_n))
                  {
                    (set! sel_fin r)
                    (set! pick 3)
                    1
                  }
                  0)
            }
            0))
      (else 0))}))

(define hi_best 0)
(define hi_area 0.0)
(define hi_besta 1e9)
(define hi_x1 0.0)
(define hi_y1 0.0)
(define hi_x2 0.0)
(define hi_y2 0.0)
(define hi_any 0)

;; 点到了哪个 RoI（选最小的那个框），返回 1 表示命中，hi_best 给下标
(define hit_roi_at
  (lambda (px py) {
    (set! hi_any 0)
    (set! hi_best 0)
    (set! hi_besta 1e9)
    (set! _i 0)
    (while (< _i FR.roi_n) {
      (set! hi_x1 (sx_of (get_item FR.roi_b (* _i 4))))
      (set! hi_y1 (sy_of (get_item FR.roi_b (+ (* _i 4) 1))))
      (set! hi_x2 (sx_of (get_item FR.roi_b (+ (* _i 4) 2))))
      (set! hi_y2 (sy_of (get_item FR.roi_b (+ (* _i 4) 3))))
      (if (and (>= px hi_x1) (<= px hi_x2) (>= py hi_y1) (<= py hi_y2))
          {
            (set! hi_area (* (- hi_x2 hi_x1) (- hi_y2 hi_y1)))
            (if (< hi_area hi_besta)
                {
                  (set! hi_besta hi_area)
                  (set! hi_best _i)
                  (set! hi_any 1)
                }
                #f)
          }
          #f)
      (set! _i (+ _i 1))
    })
    hi_any
  }))

;; 点到了哪个最终检测
(define hit_fin_at
  (lambda (px py) {
    (set! hi_any 0)
    (set! hi_best 0)
    (set! hi_besta 1e9)
    (set! _i 0)
    (while (< _i FR.fin_n) {
      (set! hi_x1 (sx_of (get_item FR.fin_b (* _i 4))))
      (set! hi_y1 (sy_of (get_item FR.fin_b (+ (* _i 4) 1))))
      (set! hi_x2 (sx_of (get_item FR.fin_b (+ (* _i 4) 2))))
      (set! hi_y2 (sy_of (get_item FR.fin_b (+ (* _i 4) 3))))
      (if (and (>= px hi_x1) (<= px hi_x2) (>= py hi_y1) (<= py hi_y2))
          {
            (set! hi_area (* (- hi_x2 hi_x1) (- hi_y2 hi_y1)))
            (if (< hi_area hi_besta)
                {
                  (set! hi_besta hi_area)
                  (set! hi_best _i)
                  (set! hi_any 1)
                }
                #f)
          }
          #f)
      (set! _i (+ _i 1))
    })
    hi_any
  }))

;; 结果页左图点击：最终检测优先（第 10 步），否则选 RoI（第 7~9 步）
(define dh_hit 0)
(define draw_img_hit
  (lambda (px py) {
    (set! dh_hit 1)
    (if (< px IMGX) (set! dh_hit 0) #f)
    (if (>= px (+ IMGX IMW)) (set! dh_hit 0) #f)
    (if (< py IMGY) (set! dh_hit 0) #f)
    (if (>= py (+ IMGY IMW)) (set! dh_hit 0) #f)
    (if (== dh_hit 1)
        {
          (if (== stage 10)
              (if (== (hit_fin_at px py) 1)
                  {
                    (set! sel_fin hi_best)
                    (set! pick 3)
                  }
                  #f)
              #f)
          (if (or (== stage 7) (== stage 8) (== stage 9))
              (if (== (hit_roi_at px py) 1)
                  {
                    (set! sel_roi hi_best)
                    (set! pick 2)
                  }
                  #f)
              #f)
        }
        #f)
    dh_hit
  }))

;; 开始识别：清掉上一轮结果，从第 0 步自动跑到底
(define run_all
  (lambda () {
    (set! busy 0)
    (set! sel_on 0)
    (set! sel_roi 0)
    (set! sel_fin 0)
    (set! pick 0)
    (set! infer_ms 0)
    (set! mode 1)
    (set! stage 0)
    (set! max_stage 0)
    (set! autorun 1)
    (FR.reset_results)
    (start_stage 0)
  }))

;; 往画板里放一张随机合成的示例图（只在手写画板页用；写完用户自己点「开始识别」）
(define load_next_sample
  (lambda () {
    (FR.synth_random)
    (set! drawn 1)
  }))

(define clear_board
  (lambda () {
    (FR.clear_image)
    (FR.reset_results)
    (set! drawn 0)
    (set! busy 0)
    (set! stage 0)
    (set! max_stage 0)
    (set! infer_ms 0)
  }))

;; ---- 笔划 ---------------------------------------------------------------

(define ln_n 0)
(define ln_i 1)
(define ln_dx 0.0)
(define ln_dy 0.0)
(define stroke_to
  (lambda (gx gy) {
    (set! ln_dx (- gx pen_last_x))
    (set! ln_dy (- gy pen_last_y))
    (set! ln_n (Math.ceil (/ (Math.sqrt (+ (* ln_dx ln_dx) (* ln_dy ln_dy))) 0.6)))
    (if (< ln_n 1) (set! ln_n 1) #f)
    (set! ln_i 1)
    (while (<= ln_i ln_n) {
      (FR.stamp (+ pen_last_x (/ (* ln_dx ln_i) ln_n))
                (+ pen_last_y (/ (* ln_dy ln_i) ln_n))
                brush_r 1.0)
      (set! ln_i (+ ln_i 1))
    })
    (set! pen_last_x gx)
    (set! pen_last_y gy)
    (set! drawn 1)
  }))

;; ---- 每拍 ---------------------------------------------------------------

(define tick
  (lambda () {
    ;; 按下沿用宿主**锁存**的 take_press（读后清零）：快速点按不会漏。代价是它与
    ;; (EX.check) 里的按钮控件争同一个沿——所以 EX.check 挪到本拍所有输入处理**之后**
    ;; 再调（EX 自己的按钮在右上角，和本 App 的按钮不重叠）。
    (set! _p (if (Touch.take_press) 1 0))
    (set! _tx (Touch.x))
    (set! _ty (Touch.y))
    ;; 拉起本 App 的那一次点按（应用列表里的图标）会残留一个按下电平与一次"松开"沿，
    ;; 直接当输入用就会在画板上凭空多一笔、甚至误触「开始识别」。这里等到**第一次看到
    ;; 手指离开屏幕**之后才武装输入（与宿主 am_native_Touch_drop_inflight 同一语义）。
    (if (== armed 0)
        (if (Touch.is_pressed)
            {
              (set! _p 0)
              (set! pen_down 0)
            }
            (set! armed 1))
        #f)
    (if (== armed 0) (set! _p 0) #f)
    (if (and (== armed 0) (== pen_down 1)) (set! pen_down 0) #f)

    ;; 本拍按钮的文案与激活态（切换模式后立刻生效；只写字段，不分配）
    (ui_sync)

    ;; ---- 顶部按钮（清空/重画、示例；两种模式复用同一对槽位）----
    (if (== _p 1)
        {
          (if (bhit S_H0 _tx _ty)
              {
                (clear_board)
                (set! mode 0)
              }
              #f)
          (if (and (== mode 0) (bhit S_H1 _tx _ty)) (load_next_sample) #f)
        }
        #f)

    ;; ---- 绘制页：画板 / 工具 ----
    (if (== mode 0)
        {
          (if (== _p 1)
              {
                (if (bhit S_FINE _tx _ty)
                    (set! brush_r (maxf 0.8 (- brush_r 0.3)))
                    #f)
                (if (bhit S_COAR _tx _ty)
                    (set! brush_r (minf 3.6 (+ brush_r 0.3)))
                    #f)
                (if (bhit S_RUN _tx _ty)
                    (if (== drawn 1) (run_all) #f)
                    #f)
                (if (in_rect _tx _ty CVX CVY CVW CVW)
                    {
                      (set! pen_down 1)
                      (set! pen_last_x (/ (- _tx CVX) CVS))
                      (set! pen_last_y (/ (- _ty CVY) CVS))
                      (FR.stamp pen_last_x pen_last_y brush_r 1.0)
                      (set! drawn 1)
                    }
                    #f)
              }
              #f)
          (if (== pen_down 1)
              (if (Touch.is_pressed)
                  (stroke_to (maxf 0.0 (minf 63.0 (/ (- _tx CVX) CVS)))
                             (maxf 0.0 (minf 63.0 (/ (- _ty CVY) CVS))))
                  (set! pen_down 0))
              #f)
        }
        #f)

    ;; ---- 结果页：步骤条 / 右栏 / 左图 ----
    (if (== mode 1)
        {
          (if (== _p 1)
              {
                (if (bhit S_PREV _tx _ty)
                    (if (== busy 0)
                        {
                          (set! autorun 0)
                          (if (> stage 0) (set! stage (- stage 1)) #f)
                        }
                        #f)
                    #f)
                (if (bhit S_NEXT _tx _ty)
                    (if (== busy 0)
                        {
                          (set! autorun 0)
                          (if (< stage 10) (start_stage (+ stage 1)) #f)
                        }
                        #f)
                    #f)
                (if (bhit S_AUTO _tx _ty)
                    {
                      (set! autorun (if (== autorun 1) 0 1))
                      (if (== autorun 1) (set! auto_wait 0) #f)
                    }
                    #f)
              }
              #f)
          ;; 阶段条：点一下跳到该阶段的最后一步（只跳"已经算完"的阶段）
          (if (and (== _p 1) (== busy 0))
              {
                (set! _i 0)
                (while (< _i 5) {
                  (if (in_rect _tx _ty (ph_x _i) BOT_Y PH_W BAR_H)
                      (if (<= (get_item phase_last _i) max_stage)
                          {
                            (set! autorun 0)
                            (set! stage (get_item phase_last _i))
                            (set! pick 0)
                          }
                          #f)
                      #f)
                  (set! _i (+ _i 1))
                })
              }
              #f)
          (if (and (== _p 1) (== busy 0) (< _ty PH_Y))
              (if (== (hit_right _tx _ty) 0) (draw_img_hit _tx _ty) #f)
              #f)
        }
        #f)

    ;; ---- 推进计算 ----
    (if (== busy 1)
        {
          (set! prog (FR.step_stage todo (get_item BUDGET todo)))
          (if (>= prog 1.0)
              {
                (set! stage todo)
                (if (> stage max_stage) (set! max_stage stage) #f)
                (set! busy 0)
                (set! prog 0.0)
                (set! infer_ms (+ infer_ms (- (System.timestamp) stage_t0)))
                (set! auto_wait (+ (System.timestamp) 420))
                (fix_sel)
                (display "[frcnn] stage=") (display stage)
                (display " rois=") (display FR.roi_n)
                (display " dets=") (display FR.fin_n)
                (display " ms=") (display infer_ms) (newline)
              }
              #f)
        }
        #f)

    ;; ---- 自动模式（只在结果页推进） ----
    (if (and (== autorun 1) (== busy 0) (== mode 1) (< stage 10))
        (if (>= (System.timestamp) auto_wait)
            (start_stage (+ stage 1))
            #f)
        #f)

    ;; ---- 退出按钮/返回请求（放在输入处理之后，免得抢走本拍的按下沿）----
    (EX.check)

    ;; ---- 渲染 ----
    (if (== mode 0) (render_draw) (render_result))
  }))

;; 统一重绘（EX 退出确认框关掉后擦残影）
(define render_any
  (lambda () {
    (if (== mode 0) (render_draw) (render_result))
  }))

;; 从后台/设置页恢复：字号可能变过 → 重算版面再整屏重绘
(define relayout
  (lambda () {
    (layout_init)
    (render_any)
    #t
  }))

;; ---- 启动：空白画板，等用户写 ----

(btn_init)
(layout_init)
(FR.init)
(FR.clear_image)
(set! mode 0)
(set! drawn 0)
(render_draw)
(set! _t (System.set_interval TICK_MS tick))

(EX.install_with render_any)
(EX.on_resume relayout)
