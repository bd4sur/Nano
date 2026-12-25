;@id=exercisesnack
;@title=运动零食
;@version=2026-12-24
;; ============================================================================
;; 运动零食（Exercise Snack）—— 灵机应用程序
;;
;; 用音游的节奏轨道指导碎片化运动：三种颜色的下落长条分别代表「发力」「放下/放松」
;; 「组间休息」，落到下方判定线时开始对应阶段，并在判定线处随剩余时间收缩（长按音符）。
;; 顶部有圆形阶段倒计时与当前动作提示，下方有整体完成进度条；所有时间以墙钟
;; (System.timestamp) 为准，不依赖帧率/定时器回调次数，也不受运行时时间片设置影响。
;;
;; 所有倒计时秒数（预备倒计时、抬起/放下或收紧/放松、组间休息）均可在「设置」页自主调节，
;; 通过 +/- 步进（每秒 1 档）并持久化到 data/exercisesnack.cfg；默认值：
;;   坐姿提踵：预备 5 秒；抬起保持 5 秒 → 慢慢放下 3 秒；组间休息 30 秒；3 组 × 10 次；共 5:30
;;   提肛    ：预备 5 秒；收紧保持 5 秒 → 放松 5 秒；组间休息 30 秒；3 组 × 10 次；共 6:30
;;
;; 界面：
;;   选择页：两张运动卡片（点击或数字键 1/2 进入准备页）；右上「设置」进入倒计时设置
;;   设置页：左列坐姿提踵 / 右列提肛，各 4 项倒计时（预备/发力/放松/休息）配 −/+ 调节；
;;           底部「恢复默认」「完成」（S 快捷进入，Backspace/Enter 完成）
;;   准备页：准备姿势与节奏说明；「返回」/「开始训练」（Enter 或空格开始）
;;   训练页：音游轨道（3 条轨道：发力 / 放松 / 休息）+ 圆形倒计时 + 完成进度条；
;;           底部「暂停/继续」「重来」「选择」；空格暂停，R 重来，M 返回选择页
;;   完成页：「再来一次」/「选择运动」
;;   右上角「退出」与硬 A/ESC 走 app/lib/exit.scm 的全局退出确认框
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数；无一元取负；无 let/map/
;; apply/list；`/` 与 `mod` 恒返回浮点；cond 每子句单表达式；块内不 define；空表用
;; (cdr '(0)) 现造；'() 字面量只用作只读静态表。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Key)
(native App)
(native Fs)
(import EX "app/lib/exit.scm")

;; ---------------------------------------------------------------- 基础工具
(define elist (lambda () (cdr '(0))))
(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
(define rint (lambda (x) (Math.round x)))
(define flr (lambda (x) (Math.floor x)))
(define cat (lambda (a b) (String.concat a b)))

;; ---------------------------------------------------------------- 静态文案与配色
(define EX_TITLE '("坐姿提踵" "提肛"))
(define CARD_NO '("01" "02"))
(define EX_ACT_TITLE '("抬起保持" "收紧上提"))
(define EX_REL_TITLE '("慢慢放下" "放松盆底"))
(define EX_ACT_DESC '("脚后跟抬到最高点，感受小腿收紧"
                      "向上收紧盆底肌，保持自然呼吸"))
(define EX_REL_DESC '("慢慢放下脚跟，全脚掌落回地面"
                      "放松盆底肌，保持自然呼吸"))
(define EX_LANE0 '("抬起" "收紧"))
(define EX_LANE1 '("放下" "放松"))
(define EX_TIP '("餐后1小时更佳" "自然呼吸不憋气"))
(define EX_DONE_LINE '("坐姿提踵 · 3组 × 10次"
                       "提肛 · 3组 × 10次"))
;; 由当前倒计时配置动态生成的文案（refresh_texts 更新；初始化为可变空表）
(define CARD_L1 (elist))
(define CARD_L2 (elist))
(define EX_SUMMARY (elist))
(define EX_RHYTHM (elist))
(define EX_DONE_TIME (elist))
(push CARD_L1 "") (push CARD_L1 "")
(push CARD_L2 "") (push CARD_L2 "")
(push EX_SUMMARY "") (push EX_SUMMARY "")
(push EX_RHYTHM "") (push EX_RHYTHM "")
(push EX_DONE_TIME "") (push EX_DONE_TIME "")

;; 可调倒计时配置：按 [ex(0/1) * 4 + row] 平铺 8 个数（单位：秒）
;; row: 0=预备倒计时 / 1=发力保持 / 2=放松(放下) / 3=组间休息
(define CFG_PATH "data/exercisesnack.cfg")
(define CFG_DEFAULT '(5 5 3 30  5 5 5 30))
(define CFG (elist))
(define SET_LABELS0 '("预备" "抬起" "放下" "休息"))
(define SET_LABELS1 '("预备" "收紧" "放松" "休息"))

;; 准备姿势（每项 4 行，宽度按 320×240 中号字排好；极端字号由裁剪矩形兜底）
(define PREP0
  '("· 坐在椅子上，腰背自然挺直，不要靠椅背"
    "· 双脚与髋同宽，全脚掌平踩地面，脚尖朝前"
    "· 膝盖弯曲约90度，与脚尖方向一致"
    "· 餐后1小时进行效果更佳（此时血糖水平较高）"))
(define PREP1
  '("· 选择舒适姿势（坐、卧、站均可），全身放松"
    "· 收紧盆底肌并向上提，保持自然呼吸不憋气"
    "· 放松时完全松开，感受肌肉回落"
    "· 每次按设定秒数收紧与放松，保持自然呼吸"))

;; 每项三色：0=强调色 1=发力色 2=放松色 3=休息色；每色 3 个分量连续平铺
(define PAL_ACCENT '(255 170 72  84 224 186))
(define PAL_ACT    '(255 142 48  64 214 176))
(define PAL_REL    '(62 200 190  96 150 255))
(define PAL_REST   '(116 138 214  142 120 224))
(define pal_r (lambda (p ex) (get_item p (* ex 3))))
(define pal_g (lambda (p ex) (get_item p (+ (* ex 3) 1))))
(define pal_b (lambda (p ex) (get_item p (+ (* ex 3) 2))))

;; ---------------------------------------------------------------- 画布与版面（任意分辨率/字号）
(define SW 320)
(define SH 240)
(define K 1.0)
(define PM 12)
(define LH 15)
(define IH 11)
(define TPX 16)
(define TLH 19)
(define TIH 15)
(define CD_PX 24)
(define CD_IH 19)
(define DPX 28)
(define D_IH 24)

(define MARGIN 6)
(define GAP 4)
(define TOP_H 24)
(define HUD_Y 24)
(define HUD_H 44)
(define PROG_Y 68)
(define PROG_H 21)
(define PLAY_Y 91)
(define PLAY_BOT 207)
(define HIT_Y 192)
(define LANE_H 101)
(define LANE_LBL_H 15)
(define BOT_H 31)
(define BOT_Y 209)
(define BTN_Y 213)
(define BOT_BTN_H 23)
(define BTN_RAD 5)

(define CD_R 18)
(define CD_CX 28)
(define CD_CY 46)
(define HUD_X 54)

(define PLAY_X 6)
(define PLAY_W 308)
(define LANE_GAP 3)
(define LANE_W 100)
(define TRACK_X 7)
(define TRACK_W 306)
(define NOTE_SPEED 0.0168)
(define LOOK_MS 6000)

(define MENU_Y 30)
(define MENU_BOT 218)
(define CARD_X 6)
(define CARD_W 308)
(define CARD_GAP 8)
(define CARD_H 90)
(define CARD_Y0 30)
(define CARD_Y1 128)

(define PREP_Y 28)
(define PREP_BOT 205)

(define BTN2_A_X 6)
(define BTN2_A_W 120)
(define BTN2_B_X 130)
(define BTN2_B_W 184)
(define BTN3_W 100)
(define BTN3_X0 6)
(define BTN3_X1 110)
(define BTN3_X2 214)

;; 右上「设置」小按钮与设置页两列/行几何（layout_core 现算）
(define SET_BTN_W 38)
(define SET_BTN_H 17)
(define SET_BTN_X 224)
(define SET_BTN_Y 4)
(define SET_COL_GAP 8)
(define SET_COL_W 150)
(define SET_PADX 6)
(define SET_ROW_H 26)
(define SET_BTN 22)
(define SET_Y0 62)

(define font_lh
  (lambda (px)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (Math.round (get_item fi 2))) (+ px 3))))
(define font_ink
  (lambda (px)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
    (if (list? gm) (max2 1 (Math.round (+ (get_item gm 1) (get_item gm 2)))) px)))
(define u (lambda (n) (max2 1 (Math.round (* n K)))))

(define layout_fits
  (lambda ()
    (define min_lane (max2 (u 64) (* 2 IH)))
    (define prep_y (+ TOP_H (u 4)))
    (define prep_bot (- BOT_Y (u 4)))
    (define prep_need (+ TLH (+ (* 7 LH) (+ (* 4 (u 2)) (* 4 (u 8))))))
    (define menu_y (+ TOP_H (u 6)))
    (define menu_bot (- SH (u 22)))
    (define card_need (+ TLH (+ (* 2 LH) (* 2 (u 10)))))
    (define set_need (+ SET_Y0 (* 4 SET_ROW_H)))
    (if (and (>= LANE_H min_lane)
             (and (>= (- prep_bot prep_y) prep_need)
                  (and (>= CARD_H card_need)
                       (>= (- prep_bot (u 6)) set_need))))
        #t #f)))

(define layout_core
  (lambda ()
    {
      (set! MARGIN (u 6))
      (set! GAP (max2 2 (u 4)))
      (set! TOP_H (max2 (rint (* 1.6 LH))
                        (max2 (rint EX.btn_h) (+ IH (* 2 (u 2))))))
      (set! BOT_BTN_H (max2 (rint (* 1.5 LH))
                            (max2 (+ IH (* 2 (u 3))) (u 18))))
      (set! BOT_H (+ BOT_BTN_H (* 2 (u 4))))
      (set! BOT_Y (- SH BOT_H))
      (set! BTN_Y (+ BOT_Y (u 4)))
      (set! BTN_RAD (max2 2 (u 5)))
      (set! HUD_H (max2 (+ CD_PX (* 2 (u 4)))
                        (max2 (* 2 LH) (u 44))))
      (set! HUD_Y TOP_H)
      (set! PROG_H (+ LH (u 6)))
      (set! PROG_Y (+ TOP_H HUD_H))
      (set! PLAY_Y (+ (+ PROG_Y PROG_H) (u 2)))
      (set! PLAY_BOT (- BOT_Y (u 2)))
      (set! LANE_LBL_H (max2 LH (u 14)))
      (set! HIT_Y (- PLAY_BOT LANE_LBL_H))
      (set! LANE_H (- HIT_Y PLAY_Y))
      (set! PLAY_X MARGIN)
      (set! PLAY_W (- SW (* 2 MARGIN)))
      (set! LANE_GAP (max2 2 (u 3)))
      (set! LANE_W (flr (/ (- PLAY_W (* 2 LANE_GAP)) 3.0)))
      (set! TRACK_W (+ (* 3 LANE_W) (* 2 LANE_GAP)))
      (set! TRACK_X (flr (/ (- SW TRACK_W) 2.0)))
      (set! NOTE_SPEED (/ (+ 0.0 LANE_H) (+ 0.0 LOOK_MS)))
      (set! CD_R (min2 (flr (/ (- HUD_H (* 2 (u 4))) 2.0))
                       (max2 (u 16) (rint (* CD_PX 0.8)))))
      (set! CD_CX (+ (+ MARGIN (u 4)) CD_R))
      (set! CD_CY (+ HUD_Y (flr (/ HUD_H 2.0))))
      (set! HUD_X (+ (+ CD_CX CD_R) (u 8)))
      (set! MENU_Y (+ TOP_H (u 6)))
      (set! MENU_BOT (- SH (u 22)))
      (set! CARD_X MARGIN)
      (set! CARD_W (- SW (* 2 MARGIN)))
      (set! CARD_GAP (u 8))
      (set! CARD_H (flr (/ (- (- MENU_BOT MENU_Y) CARD_GAP) 2.0)))
      (set! CARD_Y0 MENU_Y)
      (set! CARD_Y1 (+ (+ MENU_Y CARD_H) CARD_GAP))
      (set! PREP_Y (+ TOP_H (u 4)))
      (set! PREP_BOT (- BOT_Y (u 4)))
      (set! BTN2_A_X MARGIN)
      (set! BTN2_B_W (- (- SW (* 2 MARGIN)) GAP))
      (set! BTN2_A_W (flr (* BTN2_B_W 0.40)))
      (set! BTN2_B_W (- BTN2_B_W BTN2_A_W))
      (set! BTN2_B_X (+ (+ BTN2_A_X BTN2_A_W) GAP))
      (set! BTN3_W (flr (/ (- (- SW (* 2 MARGIN)) (* 2 GAP)) 3.0)))
      (set! BTN3_X0 MARGIN)
      (set! BTN3_X1 (+ (+ BTN3_X0 BTN3_W) GAP))
      (set! BTN3_X2 (+ (+ BTN3_X1 BTN3_W) GAP))
      (set! SET_BTN_W (max2 (u 36) (+ (Gfx.text_width_px PM "设置") (u 14))))
      (set! SET_BTN_H (max2 (u 17) (+ IH (u 5))))
      (if (> SET_BTN_H (- TOP_H 2)) (set! SET_BTN_H (- TOP_H 2)) #f)
      (set! SET_BTN_X (- (- (- (- SW MARGIN) (rint EX.btn_w)) GAP) SET_BTN_W))
      (set! SET_BTN_Y (flr (/ (- TOP_H SET_BTN_H) 2.0)))
      (set! SET_COL_GAP (u 8))
      (set! SET_COL_W (flr (/ (- (- SW (* 2 MARGIN)) SET_COL_GAP) 2.0)))
      (set! SET_PADX (u 6))
      (set! SET_ROW_H (max2 (u 26) (+ LH (u 8))))
      (set! SET_BTN (max2 (u 18) (- SET_ROW_H (u 4))))
      (set! SET_Y0 (+ (+ PREP_Y (+ (u 8) TLH)) (u 4)))
      (EX.set_bar_h TOP_H)
      #t
    }))

(define layout_init
  (lambda ()
    (define pm 12)
    (define ok 0)
    (define guard 0)
    {
      (set! SW (max2 1 (Gfx.width)))
      (set! SH (max2 1 (Gfx.height)))
      (set! K (min2 (/ (* 1.0 SW) 320.0) (/ (* 1.0 SH) 240.0)))
      (if (< K 0.1) (set! K 0.1) #f)
      (set! pm (clampv (rint (Gfx.font_role_px 1)) 8 48))
      (while (and (== ok 0) (< guard 48))
        {
          (set! PM pm)
          (set! LH (font_lh PM))
          (set! IH (font_ink PM))
          (set! TPX (clampv (rint (max2 (* 15.0 K) (* 1.3 PM))) 12 48))
          (set! TLH (font_lh TPX))
          (set! TIH (font_ink TPX))
          (set! CD_PX (clampv (rint (max2 (* 24.0 K) (* 1.6 PM))) 16 48))
          (set! CD_IH (font_ink CD_PX))
          (set! DPX (clampv (rint (max2 (* 28.0 K) (* 2.0 PM))) 18 48))
          (set! D_IH (font_ink DPX))
          (layout_core)
          (if (layout_fits)
              (set! ok 1)
              (if (> pm 8)
                  (set! pm (- pm 1))
                  (set! ok 1)))
          (set! guard (+ guard 1))
        })
      (display "[snack] layout screen=") (display SW) (display "x") (display SH)
      (display " k=") (display (Math.to_fixed K 3))
      (display " pm=") (display (rint PM))
      (display " top=") (display (rint TOP_H))
      (display " hud=") (display (rint HUD_H))
      (display " play_y=") (display (rint PLAY_Y))
      (display " hit_y=") (display (rint HIT_Y))
      (display " lane_h=") (display (rint LANE_H))
      (display " card_h=") (display (rint CARD_H))
      (display " set_y0=") (display (rint SET_Y0))
      (display " set_rh=") (display (rint SET_ROW_H))
      (newline)
      #t
    }))

;; ---------------------------------------------------------------- 时间与格式化
(define pad2
  (lambda (n)
    (if (< n 10)
        (cat "0" (String.atom_to_string n))
        (String.atom_to_string n))))

;; 剩余毫秒 → 向上取整秒数字符串（倒计时读数）
(define fmt_secs
  (lambda (rem)
    (define ms (if (< rem 0) 0 rem))
    (String.atom_to_string (Math.ceil (/ (+ 0.0 ms) 1000.0)))))

;; 毫秒 → M:SS（向上取整到秒，用于总剩余时间）
(define fmt_clock
  (lambda (ms0)
    (define ms (if (< ms0 0) 0 ms0))
    (define sec (Math.ceil (/ (+ 0.0 ms) 1000.0)))
    (define mm (flr (/ sec 60.0)))
    (define ss (- sec (* mm 60.0)))
    (cat (String.atom_to_string mm) (cat ":" (pad2 ss)))))

;; 秒数 → "5分30秒" / "5分"（卡片时长文案）
(define fmt_cn_dur
  (lambda (sec)
    (define mm (flr (/ sec 60.0)))
    (define ss (- sec (* mm 60.0)))
    (if (== ss 0)
        (cat (String.atom_to_string mm) "分")
        (cat (String.atom_to_string mm)
             (cat "分" (cat (String.atom_to_string ss) "秒"))))))

;; ---------------------------------------------------------------- 可调倒计时配置
(define cfg_max
  (lambda (row)
    (if (== row 0) 30 (if (== row 3) 180 60))))

(define cfg_get
  (lambda (ex row)
    (get_item CFG (+ (* ex 4) row))))

(define cfg_set
  (lambda (ex row v)
    (set_item! CFG (+ (* ex 4) row) (clampv (rint v) 1 (cfg_max row)))
    #t))

(define calc_total_sec
  (lambda (ex)
    (define act (cfg_get ex 1))
    (define rel (cfg_get ex 2))
    (define rest (cfg_get ex 3))
    (define rep (+ act rel))
    (define grp (+ (* 10 rep) rest))
    (* 3 grp)))

(define refresh_texts
  (lambda ()
    (define ex 0)
    (define act 0)
    (define rel 0)
    (define rest 0)
    (define ts 0)
    (define as "")
    (define rs "")
    (define rst "")
    (define actw "")
    (define relw "")
    {
      (set! ex 0)
      (while (< ex 2)
        {
          (set! act (cfg_get ex 1))
          (set! rel (cfg_get ex 2))
          (set! rest (cfg_get ex 3))
          (set! ts (calc_total_sec ex))
          (set! as (String.atom_to_string act))
          (set! rs (String.atom_to_string rel))
          (set! rst (String.atom_to_string rest))
          (set! actw (get_item EX_LANE0 ex))
          (set! relw (get_item EX_LANE1 ex))
          (set_item! CARD_L1 ex
            (cat "3组 × 10次 · "
                 (cat as (cat "秒" (cat actw
                   (cat " / " (cat rs (cat "秒" relw))))))))
          (set_item! CARD_L2 ex
            (cat "约 " (cat (fmt_cn_dur ts)
              (cat " · " (get_item EX_TIP ex)))))
          (set_item! EX_SUMMARY ex
            (cat "3组×10次 · 休息" (cat rst
              (cat "秒 · 共 " (fmt_clock (* ts 1000))))))
          (set_item! EX_RHYTHM ex
            (cat "节奏：" (cat as (cat "秒" (cat actw
              (cat " → " (cat rs (cat "秒" (cat relw " · 每组10次")))))))))
          (set_item! EX_DONE_TIME ex
            (cat "总用时 " (cat (fmt_clock (* ts 1000)) " · 全部动作完成")))
          (set! ex (+ ex 1))
        })
      #t
    }))

(define cfg_defaults
  (lambda ()
    (define i 0)
    {
      (set! CFG (elist))
      (set! i 0)
      (while (< i 8)
        {
          (push CFG (get_item CFG_DEFAULT i))
          (set! i (+ i 1))
        })
      #t
    }))

(define is_sep_char
  (lambda (c)
    (define k (String.charCodeAt 0 c))
    (if (or (== k 32) (== k 9)) #t (if (== k 10) #t (== k 13)))))

(define parse_cfg
  (lambda (str)
    (define n (String.length str))
    (define i 0)
    (define k 0)
    (define tok "")
    (define v 0)
    {
      (set! i 0)
      (set! k 0)
      (while (and (< k 8) (< i n))
        {
          (while (and (< i n) (is_sep_char (String.charAt str i)))
            (set! i (+ i 1)))
          (set! tok "")
          (while (and (< i n) (not (is_sep_char (String.charAt str i))))
            {
              (set! tok (cat tok (String.charAt str i)))
              (set! i (+ i 1))
            })
          (if (> (String.length tok) 0)
              {
                (set! v (String.parseNumber tok))
                (if (number? v)
                    {
                      (set! v (rint v))
                      (set! v (clampv v 1
                        (if (== (mod k 4) 0) 30
                            (if (== (mod k 4) 3) 180 60))))
                      (set_item! CFG k v)
                      (set! k (+ k 1))
                    }
                    #f)
              }
              #f)
        })
      #t
    }))

(define save_cfg
  (lambda ()
    (define i 0)
    (define str "")
    {
      (set! i 0)
      (set! str "")
      (while (< i 8)
        {
          (set! str (cat str (String.atom_to_string (get_item CFG i))))
          (if (< i 7)
              (set! str (cat str " "))
              (set! str (cat str "\n")))
          (set! i (+ i 1))
        })
      (Fs.write CFG_PATH str)
      #t
    }))

(define load_cfg
  (lambda ()
    (define str #null)
    {
      (cfg_defaults)
      (if (Fs.exists CFG_PATH)
          {
            (set! str (Fs.read CFG_PATH))
            (if (null? str) #f (parse_cfg str))
          }
          #f)
      #t
    }))

(define init_cfg
  (lambda ()
    {
      (load_cfg)
      (refresh_texts)
      (display "[snack] cfg ex=0 lead=") (display (cfg_get 0 0))
      (display " act=") (display (cfg_get 0 1))
      (display " rel=") (display (cfg_get 0 2))
      (display " rest=") (display (cfg_get 0 3))
      (newline)
      (display "[snack] cfg ex=1 lead=") (display (cfg_get 1 0))
      (display " act=") (display (cfg_get 1 1))
      (display " rel=") (display (cfg_get 1 2))
      (display " rest=") (display (cfg_get 1 3))
      (newline)
      #t
    }))

;; 设置页几何访问器（绘制与命中判定共用同一组公式）
(define set_col_x
  (lambda (col)
    (+ MARGIN (* col (+ SET_COL_W SET_COL_GAP)))))

(define set_row_y
  (lambda (row)
    (+ SET_Y0 (* row SET_ROW_H))))

(define set_plus_x
  (lambda (col)
    (- (- (+ (set_col_x col) SET_COL_W) SET_PADX) SET_BTN)))

(define set_minus_x
  (lambda (col)
    (- (- (set_plus_x col) (u 3)) SET_BTN)))

(define set_btn_y
  (lambda (row)
    (+ (set_row_y row) (flr (/ (- SET_ROW_H SET_BTN) 2.0)))))

;; ---------------------------------------------------------------- 运动流程数据
;; 阶段表：扁平并行列表（63 个阶段：每组 10 次 × 2 阶段 + 组间休息；秒数取自 CFG）
(define ph_lane (elist))
(define ph_start (elist))
(define ph_end (elist))
(define ph_dur (elist))
(define ph_grp (elist))
(define ph_rep (elist))
(define ph_count 0)

(define add_phase
  (lambda (lane start end dur grp rep)
    {
      (push ph_lane lane)
      (push ph_start start)
      (push ph_end end)
      (push ph_dur dur)
      (push ph_grp grp)
      (push ph_rep rep)
      #t
    }))

(define build_phases
  (lambda (ex)
    (define t 0)
    (define act 0)
    (define rel 0)
    (define rest 0)
    (define g 0)
    (define r 0)
    {
      (set! ph_lane (elist))
      (set! ph_start (elist))
      (set! ph_end (elist))
      (set! ph_dur (elist))
      (set! ph_grp (elist))
      (set! ph_rep (elist))
      (set! act (* (cfg_get ex 1) 1000))
      (set! rel (* (cfg_get ex 2) 1000))
      (set! rest (* (cfg_get ex 3) 1000))
      (set! t 0)
      (set! g 0)
      (while (< g 3)
        {
          (set! r 0)
          (while (< r 10)
            {
              (add_phase 0 t (+ t act) act g r)
              (set! t (+ t act))
              (add_phase 1 t (+ t rel) rel g r)
              (set! t (+ t rel))
              (set! r (+ r 1))
            })
          (add_phase 2 t (+ t rest) rest g 0)
          (set! t (+ t rest))
          (set! g (+ g 1))
        })
      (set! ph_count (length ph_lane))
      (set! total_ms t)
      #t
    }))

;; ---------------------------------------------------------------- 状态
(define SCR_MENU 0)
(define SCR_PREP 1)
(define SCR_PLAY 2)
(define SCR_DONE 3)
(define SCR_SETTINGS 4)
(define screen SCR_MENU)
(define settings_from SCR_MENU)
(define sel 0)
(define ex_current 0)
(define paused 0)
(define lead_ms 5000)
(define elapsed 0)
(define total_ms 330000)
(define cur_idx 0)
(define last_ts 0)
(define frame_dt 0)
(define _timer 0)
(define TPREV 0)
(define last_diag_idx -1)
(define session_seq 0)

;; 当前阶段视图缓存
(define cv_lane 0)
(define cv_start 0)
(define cv_end 0)
(define cv_dur 0)
(define cv_grp 0)
(define cv_rep 0)
(define cv_rem 0)
(define cv_frac 0.0)

;; ---------------------------------------------------------------- 通用绘制辅助
(define text_c
  (lambda (px bold ih s cx cy r g b)
    (define w 0)
    (define x 0)
    (define y 0)
    {
      (if (> bold 0)
          (set! w (Gfx.text_width_px_w px 1 s))
          (set! w (Gfx.text_width_px px s)))
      (set! x (Math.floor (- cx (/ w 2.0))))
      (set! y (Math.floor (- cy (/ ih 2.0))))
      (if (> bold 0)
          (Gfx.draw_text_px_w px 1 s x y r g b)
          (Gfx.draw_text_px px s x y r g b))
      #t
    }))

(define draw_button
  (lambda (x y w h label primary cr cg cb)
    (define rad 0)
    (define tw 0)
    (define tx 0)
    (define ty 0)
    {
      (set! rad (max2 2 (min2 BTN_RAD (flr (/ h 2.0)))))
      (if primary
          {
            (Gfx.rounded_rect x y w h rad rad rad rad cr cg cb 1)
            (set! tw (Gfx.text_width_px_w PM 1 label))
            (set! tx (Math.floor (- (+ x (/ w 2.0)) (/ tw 2.0))))
            (set! ty (Math.floor (- (+ y (/ h 2.0)) (/ IH 2.0))))
            (Gfx.draw_text_px_w PM 1 label tx ty 10 16 28)
          }
          {
            (Gfx.rounded_rect x y w h rad rad rad rad 58 76 112 1)
            (Gfx.rounded_rect (+ x 1) (+ y 1) (- w 2) (- h 2)
                              (max2 1 (- rad 1)) (max2 1 (- rad 1))
                              (max2 1 (- rad 1)) (max2 1 (- rad 1))
                              24 32 54 1)
            (set! tw (Gfx.text_width_px PM label))
            (set! tx (Math.floor (- (+ x (/ w 2.0)) (/ tw 2.0))))
            (set! ty (Math.floor (- (+ y (/ h 2.0)) (/ IH 2.0))))
            (Gfx.draw_text_px PM label tx ty 220 230 246)
          })
      #t
    }))

(define draw_header
  (lambda (title ex)
    (define tx 0)
    (define ty 0)
    (define pill_h 0)
    (define clip_w 0)
    (define cr 0)
    (define cg 0)
    (define cb 0)
    {
      (set! cr (pal_r PAL_ACCENT ex))
      (set! cg (pal_g PAL_ACCENT ex))
      (set! cb (pal_b PAL_ACCENT ex))
      (set! pill_h (max2 4 (u 10)))
      (Gfx.fill_rect 0 0 SW TOP_H 15 21 38)
      (Gfx.fill_rect 0 (- TOP_H 1) SW 1 32 44 72)
      (Gfx.rounded_rect MARGIN (flr (/ (- TOP_H pill_h) 2.0))
                        (max2 2 (u 4)) pill_h
                        (max2 1 (u 2)) (max2 1 (u 2))
                        (max2 1 (u 2)) (max2 1 (u 2))
                        cr cg cb 1)
      (set! tx (+ MARGIN (u 10)))
      (set! ty (flr (- (/ TOP_H 2.0) (/ IH 2.0))))
      (set! clip_w (- (- (- (- SW MARGIN) (rint EX.btn_w)) (u 8)) tx))
      (if (< clip_w 1) (set! clip_w 1) #f)
      (Gfx.set_clip tx 0 clip_w TOP_H)
      (Gfx.draw_text_px_w PM 1 title tx ty 236 242 252)
      (Gfx.reset_clip)
      #t
    }))

;; ---------------------------------------------------------------- 选择页
(define draw_menu_card
  (lambda (ex x y w h)
    (define acr 0)
    (define acg 0)
    (define acb 0)
    (define rad 0)
    (define bx 0)
    (define by 0)
    (define ty 0)
    (define block_h 0)
    (define tx 0)
    (define l1y 0)
    (define l2y 0)
    {
      (set! acr (pal_r PAL_ACCENT ex))
      (set! acg (pal_g PAL_ACCENT ex))
      (set! acb (pal_b PAL_ACCENT ex))
      (set! rad (max2 4 (u 8)))
      (Gfx.rounded_rect x y w h rad rad rad rad 56 74 110 1)
      (Gfx.rounded_rect (+ x 1) (+ y 1) (- w 2) (- h 2)
                        (max2 1 (- rad 1)) (max2 1 (- rad 1))
                        (max2 1 (- rad 1)) (max2 1 (- rad 1))
                        22 29 48 1)
      (set! bx (+ x (u 28)))
      (set! by (+ y (flr (/ h 2.0))))
      (Gfx.fill_circle_aa bx by (u 16) acr acg acb 1)
      (text_c TPX 1 TIH (get_item CARD_NO ex) bx by 10 15 26)
      (set! block_h (+ TLH (+ (* 2 LH) (u 4))))
      (set! ty (+ y (flr (/ (- h block_h) 2.0))))
      (set! tx (+ x (u 52)))
      (set! l1y (+ ty (+ TLH (u 2))))
      (set! l2y (+ l1y (+ LH (u 1))))
      (Gfx.set_clip tx y (max2 1 (- w (u 78))) h)
      (Gfx.draw_text_px_w TPX 1 (get_item EX_TITLE ex) tx ty 242 247 255)
      (Gfx.draw_text_px PM (get_item CARD_L1 ex) tx l1y 186 202 226)
      (Gfx.draw_text_px PM (get_item CARD_L2 ex) tx l2y 126 148 182)
      (Gfx.reset_clip)
      (Gfx.draw_triangle
        (- (+ x w) (u 22)) (- by (u 5))
        (- (+ x w) (u 14)) by
        (- (+ x w) (u 22)) (+ by (u 5))
        0 acr acg acb 1)
      #t
    }))

(define draw_settings_button
  (lambda ()
    {
      (draw_button SET_BTN_X SET_BTN_Y SET_BTN_W SET_BTN_H "设置" #f 0 0 0)
      #t
    }))

(define draw_menu
  (lambda ()
    {
      (draw_header "运动零食" sel)
      (draw_settings_button)
      (draw_menu_card 0 CARD_X CARD_Y0 CARD_W CARD_H)
      (draw_menu_card 1 CARD_X CARD_Y1 CARD_W CARD_H)
      (text_c PM 0 IH "点按卡片选择 · S 设置倒计时" (/ SW 2.0) (- SH (u 14)) 120 140 172)
      #t
    }))

;; ---------------------------------------------------------------- 准备页
(define draw_prep
  (lambda ()
    (define ex sel)
    (define py 0)
    (define px 0)
    (define pw 0)
    (define ph 0)
    (define pad 0)
    (define lines (elist))
    (define i 0)
    (define yy 0)
    (define lh2 0)
    (define content_h 0)
    (define acr 0)
    (define acg 0)
    (define acb 0)
    {
      (set! py (+ TOP_H (u 4)))
      (set! px MARGIN)
      (set! pw (- SW (* 2 MARGIN)))
      (set! ph (- (- BOT_Y (u 4)) py))
      (set! pad (u 8))
      (set! lines (if (== ex 0) PREP0 PREP1))
      (set! acr (pal_r PAL_ACCENT ex))
      (set! acg (pal_g PAL_ACCENT ex))
      (set! acb (pal_b PAL_ACCENT ex))
      (set! lh2 (+ LH (u 2)))
      (draw_header "运动零食" ex)
      (draw_settings_button)
      (Gfx.rounded_rect px py pw ph (max2 4 (u 8)) (max2 4 (u 8))
                        (max2 4 (u 8)) (max2 4 (u 8)) 56 74 110 1)
      (Gfx.rounded_rect (+ px 1) (+ py 1) (- pw 2) (- ph 2)
                        (max2 3 (- (u 8) 1)) (max2 3 (- (u 8) 1))
                        (max2 3 (- (u 8) 1)) (max2 3 (- (u 8) 1))
                        20 27 46 1)
      ;; 内容块在卡片内垂直居中（高屏多出来的高度上下均分，不堆在底部）
      (set! content_h TLH)
      (set! content_h (+ content_h (+ (u 2) LH)))
      (set! content_h (+ content_h (+ (u 4) (+ 1 (+ (u 4) LH)))))
      (set! content_h (+ content_h (+ (u 2) (* (length lines) lh2))))
      (set! content_h (+ content_h (+ (u 2) LH)))
      (Gfx.set_clip (+ px pad) (+ py pad) (max2 1 (- pw (* 2 pad))) (max2 1 (- ph (* 2 pad))))
      (set! yy (+ py (max2 pad (flr (/ (- ph content_h) 2.0)))))
      (Gfx.draw_text_px_w TPX 1 (get_item EX_TITLE ex) (+ px pad) yy 242 247 255)
      (set! yy (+ yy (+ TLH (u 2))))
      (Gfx.draw_text_px PM (get_item EX_SUMMARY ex) (+ px pad) yy 176 194 222)
      (set! yy (+ yy (+ LH (u 4))))
      (Gfx.fill_rect (+ px pad) yy (max2 1 (- pw (* 2 pad))) 1 44 58 90)
      (set! yy (+ yy (u 4)))
      (Gfx.draw_text_px_w PM 1 "准备姿势" (+ px pad) yy acr acg acb)
      (set! yy (+ yy (+ LH (u 2))))
      (set! i 0)
      (while (< i (length lines))
        {
          (Gfx.draw_text_px PM (get_item lines i) (+ px pad) yy 220 230 246)
          (set! yy (+ yy lh2))
          (set! i (+ i 1))
        })
      (set! yy (+ yy (u 2)))
      (Gfx.draw_text_px PM (get_item EX_RHYTHM ex) (+ px pad) yy 128 208 190)
      (Gfx.reset_clip)
      (draw_button BTN2_A_X BTN_Y BTN2_A_W BOT_BTN_H "返回" #f 0 0 0)
      (draw_button BTN2_B_X BTN_Y BTN2_B_W BOT_BTN_H "开始训练" #t acr acg acb)
      #t
    }))

;; ---------------------------------------------------------------- 倒计时设置页
(define draw_settings_col
  (lambda (ex col)
    (define cx 0)
    (define cy 0)
    (define cw 0)
    (define ch 0)
    (define acr 0)
    (define acg 0)
    (define acb 0)
    (define labels (elist))
    (define i 0)
    (define ry 0)
    (define ty 0)
    (define vstr "")
    (define vw 0)
    (define vx 0)
    (define mx 0)
    (define px 0)
    (define by 0)
    {
      (set! cx (set_col_x col))
      (set! cy PREP_Y)
      (set! cw SET_COL_W)
      (set! ch (- PREP_BOT PREP_Y))
      (set! acr (pal_r PAL_ACCENT ex))
      (set! acg (pal_g PAL_ACCENT ex))
      (set! acb (pal_b PAL_ACCENT ex))
      (set! labels (if (== ex 0) SET_LABELS0 SET_LABELS1))
      (Gfx.rounded_rect cx cy cw ch (max2 4 (u 8)) (max2 4 (u 8))
                        (max2 4 (u 8)) (max2 4 (u 8)) 56 74 110 1)
      (Gfx.rounded_rect (+ cx 1) (+ cy 1) (- cw 2) (- ch 2)
                        (max2 3 (- (u 8) 1)) (max2 3 (- (u 8) 1))
                        (max2 3 (- (u 8) 1)) (max2 3 (- (u 8) 1))
                        20 27 46 1)
      (Gfx.draw_text_px_w TPX 1 (get_item EX_TITLE ex)
                          (+ cx (u 8)) (+ cy (u 8)) acr acg acb)
      (set! i 0)
      (while (< i 4)
        {
          (set! ry (set_row_y i))
          (Gfx.rounded_rect (+ cx (u 2)) (+ ry (u 1)) (- cw (u 4)) (- SET_ROW_H (u 2))
                            (max2 2 (u 4)) (max2 2 (u 4))
                            (max2 2 (u 4)) (max2 2 (u 4))
                            25 33 55 1)
          (set! ty (+ ry (flr (/ (- SET_ROW_H IH) 2.0))))
          (Gfx.draw_text_px PM (get_item labels i) (+ cx SET_PADX) ty 212 224 244)
          (set! mx (set_minus_x col))
          (set! px (set_plus_x col))
          (set! by (set_btn_y i))
          (set! vstr (cat (String.atom_to_string (cfg_get ex i)) "秒"))
          (set! vw (Gfx.text_width_px PM vstr))
          (set! vx (- (- mx (u 4)) vw))
          (Gfx.draw_text_px PM vstr vx ty acr acg acb)
          (draw_button mx by SET_BTN SET_BTN "-" #f 0 0 0)
          (draw_button px by SET_BTN SET_BTN "+" #f 0 0 0)
          (set! i (+ i 1))
        })
      #t
    }))

(define draw_settings
  (lambda ()
    (define acr 0)
    (define acg 0)
    (define acb 0)
    {
      (set! acr (pal_r PAL_ACCENT sel))
      (set! acg (pal_g PAL_ACCENT sel))
      (set! acb (pal_b PAL_ACCENT sel))
      (draw_header "倒计时设置" sel)
      (draw_settings_col 0 0)
      (draw_settings_col 1 1)
      (draw_button BTN2_A_X BTN_Y BTN2_A_W BOT_BTN_H "恢复默认" #f 0 0 0)
      (draw_button BTN2_B_X BTN_Y BTN2_B_W BOT_BTN_H "完成" #t acr acg acb)
      #t
    }))

;; ---------------------------------------------------------------- 训练页
(define draw_countdown_gauge
  (lambda ()
    (define ex ex_current)
    (define lr 0)
    (define lg 0)
    (define lb 0)
    (define i 0)
    (define ang 0.0)
    (define gx 0.0)
    (define gy 0.0)
    (define frac 0.0)
    (define rem 0)
    {
      (if (< elapsed 0)
          {
            (set! lr (pal_r PAL_ACCENT ex))
            (set! lg (pal_g PAL_ACCENT ex))
            (set! lb (pal_b PAL_ACCENT ex))
            (set! rem (- 0 elapsed))
            (set! frac (/ (+ 0.0 (+ elapsed lead_ms)) (+ 0.0 lead_ms)))
          }
          {
            (if (== cv_lane 0)
                { (set! lr (pal_r PAL_ACT ex)) (set! lg (pal_g PAL_ACT ex)) (set! lb (pal_b PAL_ACT ex)) }
                (if (== cv_lane 1)
                    { (set! lr (pal_r PAL_REL ex)) (set! lg (pal_g PAL_REL ex)) (set! lb (pal_b PAL_REL ex)) }
                    { (set! lr (pal_r PAL_REST ex)) (set! lg (pal_g PAL_REST ex)) (set! lb (pal_b PAL_REST ex)) }))
            (set! rem cv_rem)
            (set! frac cv_frac)
          })
      (if (< frac 0.0) (set! frac 0.0) #f)
      (if (> frac 1.0) (set! frac 1.0) #f)
      (Gfx.fill_circle_aa CD_CX CD_CY (+ CD_R (u 2)) 18 25 42 1)
      (Gfx.draw_circle CD_CX CD_CY CD_R 54 70 104)
      (set! i 0)
      (while (< i 18)
        {
          (if (< (/ (+ i 0.5) 18.0) frac)
              {
                (set! ang (+ (- 0 (/ (Math.PI) 2.0))
                             (* (/ (* 2.0 (Math.PI)) 18.0) i)))
                (set! gx (+ CD_CX (* (Math.cos ang) CD_R)))
                (set! gy (+ CD_CY (* (Math.sin ang) CD_R)))
                (Gfx.fill_dot_aa_mode gx gy (max2 1.5 (* 1.5 K)) lr lg lb 1)
              }
              #f)
          (set! i (+ i 1))
        })
      (text_c CD_PX 1 CD_IH (fmt_secs rem) CD_CX CD_CY 244 248 255)
      #t
    }))

(define draw_phase_prompt
  (lambda ()
    (define ex ex_current)
    (define tx HUD_X)
    (define ty 0)
    (define title "")
    (define desc "")
    (define cr 0)
    (define cg 0)
    (define cb 0)
    (define block_h 0)
    {
      (if (< elapsed 0)
          {
            (set! title "准备开始")
            (set! desc "调整姿势，倒计时结束开始")
            (set! cr (pal_r PAL_ACCENT ex))
            (set! cg (pal_g PAL_ACCENT ex))
            (set! cb (pal_b PAL_ACCENT ex))
          }
          (if (== cv_lane 0)
              {
                (set! title (get_item EX_ACT_TITLE ex))
                (set! desc (get_item EX_ACT_DESC ex))
                (set! cr (pal_r PAL_ACT ex))
                (set! cg (pal_g PAL_ACT ex))
                (set! cb (pal_b PAL_ACT ex))
              }
              (if (== cv_lane 1)
                  {
                    (set! title (get_item EX_REL_TITLE ex))
                    (set! desc (get_item EX_REL_DESC ex))
                    (set! cr (pal_r PAL_REL ex))
                    (set! cg (pal_g PAL_REL ex))
                    (set! cb (pal_b PAL_REL ex))
                  }
                  {
                    (set! title "组间休息")
                    (if (== cv_grp 2)
                        (set! desc "全部动作完成，稍作休息")
                        (set! desc "放松一下，准备下一组"))
                    (set! cr (pal_r PAL_REST ex))
                    (set! cg (pal_g PAL_REST ex))
                    (set! cb (pal_b PAL_REST ex))
                  })))
      (set! block_h (+ TLH LH))
      (set! ty (+ HUD_Y (flr (/ (- HUD_H block_h) 2.0))))
      (Gfx.set_clip tx HUD_Y (max2 1 (- (- SW MARGIN) tx)) HUD_H)
      (Gfx.draw_text_px_w TPX 1 title tx ty cr cg cb)
      (Gfx.draw_text_px PM desc tx (+ ty TLH) 196 212 236)
      (Gfx.reset_clip)
      #t
    }))

(define draw_progress_row
  (lambda ()
    (define pct 0)
    (define rem 0)
    (define el 0)
    (define gs "")
    (define rs "")
    (define left_s "")
    (define right_s "")
    (define rw 0)
    (define ty 0)
    (define left_w 0)
    (define bar_y 0)
    (define bar_h 0)
    (define bar_w 0)
    (define fill_w 0)
    (define ex ex_current)
    (define acr 0)
    (define acg 0)
    (define acb 0)
    {
      (set! el (max2 0 elapsed))
      (set! pct (flr (/ (* 100.0 el) (+ 0.0 total_ms))))
      (if (< pct 0) (set! pct 0) #f)
      (if (> pct 100) (set! pct 100) #f)
      (set! rem (- total_ms el))
      (if (< rem 0) (set! rem 0) #f)
      (set! left_s (cat "完成进度 "
                    (cat (String.atom_to_string pct)
                      (cat "% · 剩余 " (fmt_clock rem)))))
      (if (< elapsed 0)
          (set! right_s "第1/3组 · 准备")
          {
            (set! gs (String.atom_to_string (+ cv_grp 1)))
            (if (== cv_lane 2)
                (set! right_s (cat "第" (cat gs "/3组 · 休息")))
                {
                  (set! rs (String.atom_to_string (+ cv_rep 1)))
                  (set! right_s (cat "第" (cat gs (cat "/3组 · 第" (cat rs "/10次")))))
                })
          })
      (set! rw (Gfx.text_width_px PM right_s))
      (set! ty (+ PROG_Y (flr (/ (- LH IH) 2.0))))
      (set! left_w (- (- (- SW (* 2 MARGIN)) rw) (u 6)))
      (if (< left_w 1) (set! left_w 1) #f)
      (Gfx.set_clip MARGIN ty left_w (+ LH 2))
      (Gfx.draw_text_px PM left_s MARGIN ty 170 188 216)
      (Gfx.reset_clip)
      (Gfx.draw_text_px PM right_s (- (- SW MARGIN) rw) ty 126 148 182)
      (set! bar_y (+ (+ PROG_Y LH) (u 1)))
      (set! bar_h (max2 2 (u 4)))
      (set! bar_w (- SW (* 2 MARGIN)))
      (set! fill_w (flr (* (+ 0.0 bar_w) (/ (+ 0.0 el) (+ 0.0 total_ms)))))
      (if (< fill_w 0) (set! fill_w 0) #f)
      (if (> fill_w bar_w) (set! fill_w bar_w) #f)
      (Gfx.rounded_rect MARGIN bar_y bar_w bar_h
                        (max2 1 (flr (/ bar_h 2.0))) (max2 1 (flr (/ bar_h 2.0)))
                        (max2 1 (flr (/ bar_h 2.0))) (max2 1 (flr (/ bar_h 2.0)))
                        30 40 64 1)
      (if (> fill_w 0)
          {
            (set! acr (pal_r PAL_ACCENT ex))
            (set! acg (pal_g PAL_ACCENT ex))
            (set! acb (pal_b PAL_ACCENT ex))
            (Gfx.rounded_rect MARGIN bar_y fill_w bar_h
                              (max2 1 (min2 (flr (/ bar_h 2.0)) (flr (/ fill_w 2.0))))
                              (max2 1 (min2 (flr (/ bar_h 2.0)) (flr (/ fill_w 2.0))))
                              (max2 1 (min2 (flr (/ bar_h 2.0)) (flr (/ fill_w 2.0))))
                              (max2 1 (min2 (flr (/ bar_h 2.0)) (flr (/ fill_w 2.0))))
                              acr acg acb 1)
          }
          #f)
      (Gfx.fill_rect (+ MARGIN (flr (/ bar_w 3.0))) bar_y 1 bar_h 16 22 40)
      (Gfx.fill_rect (+ MARGIN (flr (/ (* 2.0 bar_w) 3.0))) bar_y 1 bar_h 16 22 40)
      #t
    }))

(define draw_lane_bgs
  (lambda ()
    (define i 0)
    (define lx 0)
    {
      (set! i 0)
      (while (< i 3)
        {
          (set! lx (+ TRACK_X (* i (+ LANE_W LANE_GAP))))
          (Gfx.rounded_rect lx PLAY_Y LANE_W LANE_H
                            (max2 3 (u 5)) (max2 3 (u 5))
                            (max2 3 (u 5)) (max2 3 (u 5))
                            16 22 40 1)
          (set! i (+ i 1))
        })
      #t
    }))

(define draw_beat_lines
  (lambda ()
    (define bi 0)
    (define k 0)
    (define by 0.0)
    (define yr 0)
    {
      (set! bi (flr (/ elapsed 1000.0)))
      (set! k bi)
      (while (<= k (+ bi 6))
        {
          (set! by (- HIT_Y (* (- (* k 1000.0) elapsed) NOTE_SPEED)))
          (if (and (> by (+ PLAY_Y 1)) (< by (- HIT_Y 1)))
              {
                (set! yr (rint by))
                (if (== (mod k 5) 0)
                    (Gfx.draw_line TRACK_X yr (+ TRACK_X TRACK_W) yr 42 58 92)
                    (Gfx.draw_line TRACK_X yr (+ TRACK_X TRACK_W) yr 28 39 64))
              }
              #f)
          (set! k (+ k 1))
        })
      #t
    }))

(define draw_notes
  (lambda ()
    (define i 0)
    (define lane 0)
    (define st 0)
    (define du 0)
    (define bottom 0.0)
    (define top 0.0)
    (define y0 0.0)
    (define y1 0.0)
    (define lx 0)
    (define nx 0)
    (define nw 0)
    (define hh 0.0)
    (define rad 0)
    (define cr 0)
    (define cg 0)
    (define cb 0)
    (define act 0)
    (define mode 0)
    (define ex ex_current)
    {
      (set! i cur_idx)
      (while (and (< i ph_count) (< (- (get_item ph_start i) elapsed) LOOK_MS))
        {
          (set! lane (get_item ph_lane i))
          (set! st (get_item ph_start i))
          (set! du (get_item ph_dur i))
          (set! bottom (+ HIT_Y (* (- elapsed st) NOTE_SPEED)))
          (set! top (- bottom (* du NOTE_SPEED)))
          (set! y0 (max2 top PLAY_Y))
          (set! y1 (min2 bottom HIT_Y))
          (if (> (- y1 y0) 0.5)
              {
                (set! lx (+ TRACK_X (* lane (+ LANE_W LANE_GAP))))
                (set! nx (+ lx (u 4)))
                (set! nw (- LANE_W (* 2 (u 4))))
                (if (< nw 2) (set! nw 2) #f)
                (set! hh (- y1 y0))
                (set! rad (min2 (max2 2 (u 4)) (flr (/ hh 2.0))))
                (if (< rad 1) (set! rad 1) #f)
                (set! act (if (and (== i cur_idx) (>= elapsed 0)) 1 0))
                (if (== lane 0)
                    { (set! cr (pal_r PAL_ACT ex)) (set! cg (pal_g PAL_ACT ex)) (set! cb (pal_b PAL_ACT ex)) }
                    (if (== lane 1)
                        { (set! cr (pal_r PAL_REL ex)) (set! cg (pal_g PAL_REL ex)) (set! cb (pal_b PAL_REL ex)) }
                        { (set! cr (pal_r PAL_REST ex)) (set! cg (pal_g PAL_REST ex)) (set! cb (pal_b PAL_REST ex)) }))
                (if (== act 1)
                    {
                      (set! mode 1)
                      (Gfx.fill_glow_aa_add (+ lx (/ LANE_W 2.0)) HIT_Y (u 18) cr cg cb 0.30)
                    }
                    (set! mode 190))
                (Gfx.rounded_rect nx y0 nw hh rad rad rad rad cr cg cb mode)
              }
              #f)
          (set! i (+ i 1))
        })
      #t
    }))

(define draw_hitline
  (lambda ()
    (define ex ex_current)
    (define lx 0)
    (define cr 0)
    (define cg 0)
    (define cb 0)
    (define frac 0.0)
    (define rr 0.0)
    (define gain 0.0)
    {
      (if (and (< cur_idx ph_count) (>= elapsed 0))
          {
            (set! lx (+ TRACK_X (* cv_lane (+ LANE_W LANE_GAP))))
            (if (== cv_lane 0)
                { (set! cr (pal_r PAL_ACT ex)) (set! cg (pal_g PAL_ACT ex)) (set! cb (pal_b PAL_ACT ex)) }
                (if (== cv_lane 1)
                    { (set! cr (pal_r PAL_REL ex)) (set! cg (pal_g PAL_REL ex)) (set! cb (pal_b PAL_REL ex)) }
                    { (set! cr (pal_r PAL_REST ex)) (set! cg (pal_g PAL_REST ex)) (set! cb (pal_b PAL_REST ex)) }))
            (Gfx.draw_rect lx PLAY_Y LANE_W LANE_H cr cg cb)
            (set! frac (/ (+ 0.0 (- elapsed cv_start)) 320.0))
            (if (< frac 1.0)
                {
                  (set! gain (* (- 1.0 frac) 0.8))
                  (set! rr (+ (u 10) (* frac (u 20))))
                  (Gfx.fill_glow_aa_add (+ lx (/ LANE_W 2.0)) HIT_Y rr cr cg cb gain)
                }
                #f)
          }
          #f)
      (Gfx.fill_rect TRACK_X (- HIT_Y (u 1)) TRACK_W (max2 2 (u 2)) 60 84 130)
      (Gfx.fill_rect TRACK_X HIT_Y TRACK_W (max2 1 (u 1)) 224 238 255)
      #t
    }))

(define draw_lane_labels
  (lambda ()
    (define ex ex_current)
    (define i 0)
    (define lx 0)
    (define lbl "")
    (define cr 0)
    (define cg 0)
    (define cb 0)
    {
      (set! i 0)
      (while (< i 3)
        {
          (set! lx (+ TRACK_X (* i (+ LANE_W LANE_GAP))))
          (if (== i 0)
              (set! lbl (get_item EX_LANE0 ex))
              (if (== i 1)
                  (set! lbl (get_item EX_LANE1 ex))
                  (set! lbl "休息")))
          (if (== i 0)
              { (set! cr (pal_r PAL_ACT ex)) (set! cg (pal_g PAL_ACT ex)) (set! cb (pal_b PAL_ACT ex)) }
              (if (== i 1)
                  { (set! cr (pal_r PAL_REL ex)) (set! cg (pal_g PAL_REL ex)) (set! cb (pal_b PAL_REL ex)) }
                  { (set! cr (pal_r PAL_REST ex)) (set! cg (pal_g PAL_REST ex)) (set! cb (pal_b PAL_REST ex)) }))
          (if (and (== i cv_lane) (>= elapsed 0))
              #f
              { (set! cr 108) (set! cg 126) (set! cb 158) })
          (text_c PM 0 IH lbl (+ lx (/ LANE_W 2.0))
                    (+ HIT_Y (/ LANE_LBL_H 2.0)) cr cg cb)
          (set! i (+ i 1))
        })
      #t
    }))

(define draw_pause_overlay
  (lambda ()
    {
      (if (== paused 1)
          {
            (Gfx.rounded_rect MARGIN PLAY_Y (- SW (* 2 MARGIN)) (- PLAY_BOT PLAY_Y)
                              (max2 4 (u 6)) (max2 4 (u 6))
                              (max2 4 (u 6)) (max2 4 (u 6)) 4 8 18 178)
            (text_c CD_PX 1 CD_IH "已暂停" (/ SW 2.0)
                    (+ PLAY_Y (* (- HIT_Y PLAY_Y) 0.42)) 244 248 255)
            (text_c PM 0 IH "点击继续或按空格恢复" (/ SW 2.0)
                    (+ PLAY_Y (* (- HIT_Y PLAY_Y) 0.62)) 180 198 224)
          }
          #f)
      #t
    }))

(define draw_play_buttons
  (lambda ()
    (define ex ex_current)
    (define acr 0)
    (define acg 0)
    (define acb 0)
    {
      (set! acr (pal_r PAL_ACCENT ex))
      (set! acg (pal_g PAL_ACCENT ex))
      (set! acb (pal_b PAL_ACCENT ex))
      (if (== paused 1)
          (draw_button BTN3_X0 BTN_Y BTN3_W BOT_BTN_H "继续" #t acr acg acb)
          (draw_button BTN3_X0 BTN_Y BTN3_W BOT_BTN_H "暂停" #f 0 0 0))
      (draw_button BTN3_X1 BTN_Y BTN3_W BOT_BTN_H "重来" #f 0 0 0)
      (draw_button BTN3_X2 BTN_Y BTN3_W BOT_BTN_H "选择" #f 0 0 0)
      #t
    }))

(define draw_play
  (lambda ()
    {
      (draw_header (get_item EX_TITLE ex_current) ex_current)
      (draw_countdown_gauge)
      (draw_phase_prompt)
      (draw_progress_row)
      (draw_lane_bgs)
      (draw_beat_lines)
      (draw_notes)
      (draw_hitline)
      (draw_lane_labels)
      (draw_pause_overlay)
      (draw_play_buttons)
      #t
    }))

;; ---------------------------------------------------------------- 完成页
(define draw_done
  (lambda ()
    (define ex ex_current)
    (define px 0)
    (define py 0)
    (define pw 0)
    (define ph 0)
    (define cx 0.0)
    (define cy 0.0)
    (define rr 0.0)
    (define ty 0.0)
    (define acr 0)
    (define acg 0)
    (define acb 0)
    (define pad 0)
    (define content_h 0)
    (define top_y 0)
    {
      (set! px MARGIN)
      (set! py (+ TOP_H (u 4)))
      (set! pw (- SW (* 2 MARGIN)))
      (set! ph (- (- BOT_Y (u 4)) py))
      (set! pad (u 8))
      (set! acr (pal_r PAL_ACCENT ex))
      (set! acg (pal_g PAL_ACCENT ex))
      (set! acb (pal_b PAL_ACCENT ex))
      (draw_header "运动零食" ex)
      (Gfx.rounded_rect px py pw ph (max2 4 (u 8)) (max2 4 (u 8))
                        (max2 4 (u 8)) (max2 4 (u 8)) 56 74 110 1)
      (Gfx.rounded_rect (+ px 1) (+ py 1) (- pw 2) (- ph 2)
                        (max2 3 (- (u 8) 1)) (max2 3 (- (u 8) 1))
                        (max2 3 (- (u 8) 1)) (max2 3 (- (u 8) 1))
                        20 27 46 1)
      (Gfx.set_clip (+ px pad) (+ py pad) (max2 1 (- pw (* 2 pad))) (max2 1 (- ph (* 2 pad))))
      (set! cx (/ SW 2.0))
      (set! rr (max2 (u 16) (u 22)))
      (set! content_h (+ (* 2 rr)
                         (+ (u 16)
                            (+ D_IH (+ (u 14)
                                       (+ IH (+ (u 6)
                                                (+ IH (+ (u 10) IH)))))))))
      (set! top_y (+ py (max2 pad (flr (/ (- ph content_h) 2.0)))))
      (set! cy (+ top_y rr))
      (Gfx.fill_circle_aa (rint cx) (rint cy) (rint rr) acr acg acb 1)
      (Gfx.draw_line_aa_mode
        (- cx (* rr 0.42)) (+ cy (* rr 0.02))
        (- cx (* rr 0.10)) (+ cy (* rr 0.34))
        (max2 2 (u 3)) 10 16 28 1)
      (Gfx.draw_line_aa_mode
        (- cx (* rr 0.10)) (+ cy (* rr 0.34))
        (+ cx (* rr 0.45)) (- cy (* rr 0.32))
        (max2 2 (u 3)) 10 16 28 1)
      (set! ty (+ (+ (+ cy rr) (u 16)) (/ D_IH 2.0)))
      (text_c DPX 1 D_IH "完成！" cx ty 244 248 255)
      (set! ty (+ (+ (+ ty (/ D_IH 2.0)) (u 14)) (/ IH 2.0)))
      (text_c PM 0 IH (get_item EX_DONE_LINE ex) cx ty 232 240 252)
      (set! ty (+ (+ ty IH) (u 6)))
      (text_c PM 0 IH (get_item EX_DONE_TIME ex) cx ty 168 186 214)
      (set! ty (+ (+ ty IH) (u 10)))
      (text_c PM 0 IH "碎片化运动，坚持就是胜利" cx ty acr acg acb)
      (Gfx.reset_clip)
      (draw_button BTN2_A_X BTN_Y BTN2_A_W BOT_BTN_H "选择运动" #f 0 0 0)
      (draw_button BTN2_B_X BTN_Y BTN2_B_W BOT_BTN_H "再来一次" #t acr acg acb)
      #t
    }))


;; ---------------------------------------------------------------- 状态切换与输入
(define go_menu
  (lambda ()
    {
      (set! screen SCR_MENU)
      (set! paused 0)
      (display "[snack] menu") (newline)
      #t
    }))

(define open_settings
  (lambda ()
    (if (or (== screen SCR_MENU) (== screen SCR_PREP))
        {
          (set! settings_from screen)
          (set! screen SCR_SETTINGS)
          (display "[snack] settings open") (newline)
        }
        #f)))

(define close_settings
  (lambda ()
    {
      (set! screen settings_from)
      (display "[snack] settings close") (newline)
      #t
    }))

(define reset_cfg
  (lambda ()
    {
      (cfg_defaults)
      (refresh_texts)
      (save_cfg)
      (display "[snack] cfg reset") (newline)
      #t
    }))

(define settings_adjust
  (lambda (col row delta)
    (define ex col)
    (define old 0)
    (define nv 0)
    {
      (set! old (cfg_get ex row))
      (set! nv (clampv (+ old delta) 1 (cfg_max row)))
      (if (not (== nv old))
          {
            (set_item! CFG (+ (* ex 4) row) nv)
            (refresh_texts)
            (save_cfg)
            (display "[snack] cfg ex=") (display ex)
            (display " row=") (display row)
            (display " sec=") (display nv)
            (newline)
          }
          #f)
      #t
    }))

(define enter_prep
  (lambda (ex)
    {
      (set! sel ex)
      (set! screen SCR_PREP)
      (set! paused 0)
      (display "[snack] prep ex=") (display ex) (newline)
      #t
    }))

(define toggle_pause
  (lambda ()
    (if (== screen SCR_PLAY)
        {
          (set! paused (if (== paused 0) 1 0))
          (display "[snack] pause=") (display paused)
          (display " elapsed=") (display elapsed) (newline)
        }
        #f)))

(define sync_view
  (lambda ()
    (if (< cur_idx ph_count)
        {
          (set! cv_lane (get_item ph_lane cur_idx))
          (set! cv_start (get_item ph_start cur_idx))
          (set! cv_end (get_item ph_end cur_idx))
          (set! cv_dur (get_item ph_dur cur_idx))
          (set! cv_grp (get_item ph_grp cur_idx))
          (set! cv_rep (get_item ph_rep cur_idx))
          (set! cv_rem (- cv_end elapsed))
          (if (< cv_rem 0) (set! cv_rem 0) #f)
          (if (<= cv_dur 0)
              (set! cv_frac 1.0)
              (set! cv_frac (/ (+ 0.0 (- elapsed cv_start)) (+ 0.0 cv_dur))))
          (if (< cv_frac 0.0) (set! cv_frac 0.0) #f)
          (if (> cv_frac 1.0) (set! cv_frac 1.0) #f)
        }
        #f)))

(define diag_phase
  (lambda ()
    (if (and (== screen SCR_PLAY)
             (>= elapsed 0)
             (< cur_idx ph_count)
             (not (== cur_idx last_diag_idx)))
        {
          (set! last_diag_idx cur_idx)
          (display "[snack] phase idx=") (display cur_idx)
          (display " lane=") (display cv_lane)
          (display " g=") (display (+ cv_grp 1))
          (display " r=") (display (if (== cv_lane 2) 0 (+ cv_rep 1)))
          (display " elapsed=") (display elapsed)
          (display " dur=") (display cv_dur)
          (newline)
        }
        #f)))

(define update_phase
  (lambda ()
    (while (and (< cur_idx ph_count)
                (>= elapsed (get_item ph_end cur_idx)))
      (set! cur_idx (+ cur_idx 1)))
    #t))

(define complete_session
  (lambda ()
    {
      (set! screen SCR_DONE)
      (set! paused 0)
      (display "[snack] done ex=") (display ex_current)
      (display " elapsed=") (display elapsed)
      (display " total=") (display total_ms) (newline)
      #t
    }))

(define start_session
  (lambda (ex)
    {
      (set! ex_current ex)
      (set! sel ex)
      (set! lead_ms (* (cfg_get ex 0) 1000))
      (build_phases ex)
      (set! elapsed (- 0 lead_ms))
      (set! cur_idx 0)
      (set! paused 0)
      (set! last_diag_idx -1)
      (set! screen SCR_PLAY)
      (set! last_ts (System.timestamp))
      (sync_view)
      (set! session_seq (+ session_seq 1))
      (display "[snack] start ex=") (display ex)
      (display " total=") (display total_ms)
      (display " session=") (display session_seq) (newline)
      (display "[snack] lead=") (display lead_ms)
      (display " ex=") (display ex) (newline)
      (display "[snack] cfg ex=") (display ex)
      (display " lead=") (display (cfg_get ex 0))
      (display " act=") (display (cfg_get ex 1))
      (display " rel=") (display (cfg_get ex 2))
      (display " rest=") (display (cfg_get ex 3))
      (newline)
      #t
    }))

(define restart_session
  (lambda ()
    (start_session ex_current)))

;; 墙钟推进：每拍取 System.timestamp，做差后累加（wasm32 27 位回绕补偿）。
;; 关键在「累加每拍差值」而不是存绝对时刻：2^27 ms ≈ 37.3 小时一次回绕，
;; 会话期间若恰好跨过回绕边界差值仍连续；定时器回调被时间片拖后也会如实补齐。
(define sample_clock
  (lambda ()
    (define now 0)
    (define d 0)
    {
      (set! now (System.timestamp))
      (set! d (- now last_ts))
      (if (< d 0) (set! d (+ d 134217728)) #f)
      (if (< d 0) (set! d 0) #f)
      (set! last_ts now)
      (set! frame_dt d)
      #t
    }))

(define update_play
  (lambda ()
    (if (and (== screen SCR_PLAY) (== paused 0))
        {
          (set! elapsed (+ elapsed frame_dt))
          (if (>= elapsed total_ms)
              {
                (set! elapsed total_ms)
                (set! cur_idx ph_count)
                (complete_session)
              }
              {
                (update_phase)
                (sync_view)
                (diag_phase)
              })
        }
        #f)))

(define hit_rect
  (lambda (tx ty x y w h)
    (and (>= tx x) (< tx (+ x w)) (and (>= ty y) (< ty (+ y h))))))

(define settings_tap
  (lambda (tx ty)
    (define col 0)
    (define row 0)
    {
      (if (hit_rect tx ty BTN2_A_X BTN_Y BTN2_A_W BOT_BTN_H)
          (reset_cfg)
          (if (hit_rect tx ty BTN2_B_X BTN_Y BTN2_B_W BOT_BTN_H)
              (close_settings)
              {
                (set! col 0)
                (while (< col 2)
                  {
                    (set! row 0)
                    (while (< row 4)
                      {
                        (if (hit_rect tx ty (set_minus_x col) (set_btn_y row) SET_BTN SET_BTN)
                            (settings_adjust col row -1)
                            #f)
                        (if (hit_rect tx ty (set_plus_x col) (set_btn_y row) SET_BTN SET_BTN)
                            (settings_adjust col row 1)
                            #f)
                        (set! row (+ row 1))
                      })
                    (set! col (+ col 1))
                  })
              }))
      #t
    }))

(define on_tap
  (lambda (tx ty)
    (define scr screen)
    {
      (if (== scr SCR_MENU)
          (if (hit_rect tx ty SET_BTN_X SET_BTN_Y SET_BTN_W SET_BTN_H)
              (open_settings)
              (if (hit_rect tx ty CARD_X CARD_Y0 CARD_W CARD_H)
                  (enter_prep 0)
                  (if (hit_rect tx ty CARD_X CARD_Y1 CARD_W CARD_H)
                      (enter_prep 1)
                      #f)))
          #f)
      (if (== scr SCR_PREP)
          (if (hit_rect tx ty SET_BTN_X SET_BTN_Y SET_BTN_W SET_BTN_H)
              (open_settings)
              (if (hit_rect tx ty BTN2_A_X BTN_Y BTN2_A_W BOT_BTN_H)
                  (go_menu)
                  (if (hit_rect tx ty BTN2_B_X BTN_Y BTN2_B_W BOT_BTN_H)
                      (start_session sel)
                      #f)))
          #f)
      (if (== scr SCR_SETTINGS)
          (settings_tap tx ty)
          #f)
      (if (== scr SCR_PLAY)
          (if (hit_rect tx ty BTN3_X0 BTN_Y BTN3_W BOT_BTN_H)
              (toggle_pause)
              (if (hit_rect tx ty BTN3_X1 BTN_Y BTN3_W BOT_BTN_H)
                  (restart_session)
                  (if (hit_rect tx ty BTN3_X2 BTN_Y BTN3_W BOT_BTN_H)
                      (go_menu)
                      #f)))
          #f)
      (if (== scr SCR_DONE)
          (if (hit_rect tx ty BTN2_A_X BTN_Y BTN2_A_W BOT_BTN_H)
              (go_menu)
              (if (hit_rect tx ty BTN2_B_X BTN_Y BTN2_B_W BOT_BTN_H)
                  (start_session ex_current)
                  #f))
          #f)
      #t
    }))

(define handle_touch
  (lambda ()
    (define lvl 0)
    (define pe #f)
    (define tx 0)
    (define ty 0)
    (define edge #f)
    {
      (set! lvl (Touch.is_pressed))
      (set! pe (Touch.take_press))
      (Touch.take_release)
      (set! tx (Touch.x))
      (set! ty (Touch.y))
      (set! edge (or pe (and lvl (== TPREV 0))))
      (if edge (on_tap tx ty) #f)
      (set! TPREV (if lvl 1 0))
      #t
    }))

(define handle_key
  (lambda (k)
    (define scr screen)
    {
      (if (== scr SCR_MENU)
          (if (or (== k 115) (== k 83))
              (open_settings)
              (if (or (== k 13) (== k 32))
                  (enter_prep sel)
                  (if (== k 49) (enter_prep 0)
                      (if (== k 50) (enter_prep 1) #f))))
          #f)
      (if (== scr SCR_PREP)
          (if (or (== k 115) (== k 83))
              (open_settings)
              (if (or (== k 13) (== k 32))
                  (start_session sel)
                  (if (== k 49) (set! sel 0)
                      (if (== k 50) (set! sel 1)
                          (if (== k 8) (go_menu) #f)))))
          #f)
      (if (== scr SCR_SETTINGS)
          (if (or (== k 8) (== k 13) (== k 32))
              (close_settings)
              (if (or (== k 114) (== k 82)) (reset_cfg) #f))
          #f)
      (if (== scr SCR_PLAY)
          (if (== k 32) (toggle_pause)
              (if (or (== k 114) (== k 82)) (restart_session)
                  (if (or (== k 109) (== k 77)) (go_menu) #f)))
          #f)
      (if (== scr SCR_DONE)
          (if (or (== k 13) (== k 32))
              (start_session ex_current)
              (if (or (== k 109) (== k 77) (== k 8)) (go_menu) #f))
          #f)
      #t
    }))

(define handle_keys
  (lambda ()
    (define k 0)
    {
      (set! k (Key.take_press))
      (while (> k 0)
        {
          (handle_key k)
          (set! k (Key.take_press))
        })
      #t
    }))

;; ---------------------------------------------------------------- 渲染与主循环
(define render
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW SH 9 13 24)
      (if (== screen SCR_MENU)
          (draw_menu)
          (if (== screen SCR_PREP)
              (draw_prep)
              (if (== screen SCR_PLAY)
                  (draw_play)
                  (if (== screen SCR_SETTINGS)
                      (draw_settings)
                      (draw_done)))))
      #t
    }))

(define draw_all
  (lambda ()
    {
      (render)
      (EX.draw_button)
      (Gfx.refresh)
      #t
    }))

(define tick
  (lambda ()
    {
      (EX.check)
      (sample_clock)
      (update_play)
      (handle_keys)
      (handle_touch)
      (render)
      (EX.draw_button)
      (Gfx.refresh)
      #t
    }))

;; ---------------------------------------------------------------- 启动
(EX.install_with draw_all)
(EX.set_style '(24 32 54) '(64 84 122) '(228 236 250) '(255 170 72))
(layout_init)
(init_cfg)
(set! screen SCR_MENU)
(set! sel 0)
(set! ex_current 0)
(set! last_ts (System.timestamp))
(draw_all)
(display "[snack] boot") (newline)
(set! _timer (System.set_interval 33 tick))
0
