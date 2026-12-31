;; ============================================================================
;; 海岸时钟核心库（clock_shore）—— 由原 app/shoreclock.scm 降格为共享库
;; 供 app/clock.scm（统一时钟 App）使用：实时海岸场景 + 数字时钟 / 公历 / 农历
;;
;; 背景来自共享库 app/lib/shore.scm（原 app/shore.scm 提炼为背景渲染库；其视觉
;; 效果移植自 ShoreUI：https://github.com/terry65536/ShoreUI）：
;;   · 海岸的模拟时间与系统实时时间对齐（读取 Time.utc_days/utc_sod，按项目
;;     惯例 UTC+8 换算本地民用时）：场景的昼夜、色板、太阳/月亮轨迹、潮汐都由
;;     当前本地时刻的分钟数决定（0..1439）；
;;   · 动画相位每 125ms 步进 1（与原 shore-scene.html 的 PHASE_MS 一致）。
;;
;; 叠加的信息（左上角直接叠在海岸天空上、带轻微暗色投影，避开右上角「退出」按钮与海面主体）：
;;   · 大号粗体时间 HH:MM:SS（24 小时制）
;;   · 公历日期 + 星期（YYYY年M月D日 星期X）
;;   · 农历日期（干支年 + 闰月标记 + 农历月日）
;;   · 当前海岸地点与切换入口（白屿湾 / 松岬港 / 月牙岛，点按地点文字循环切换）
;;
;; 多分辨率 / 任意字号适配：启动与恢复时读取 Gfx.width/height 与宿主语义字号
;; （小/中/大三档），按画布比例现算边距/内边距与版面位置。时间字号以 320×240
;; 的 26px 为基准按屏幕比例缩放（钳位到系统最大字号 48px）；日期/农历用宿主
;; 小号语义字号。若文本块超出可用宽高（避开右上角退出按钮与屏幕边界），自动
;; 逐级收小字号。文本宽度与行高全部实测（Gfx.text_width_px_w / font_info_px_w /
;; glyph_metrics），文字按墨迹盒垂直居中。时间和日期字符串只在秒/日期变化时
;; 重建，避免每帧制造字符串垃圾。
;;
;; 解释器约束：算术/比较恒二参数；无 let/list/map/append；取负写 (- 0 x)；
;; 块内不 define；cond 每子句单个表达式；/ 与 mod 恒浮点；'() 是静态单例，
;; 需要空表时用 (cdr '(0)) 现造。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native Time)
(native System)
(native Touch)

(import SH "app/lib/shore.scm")
(import AL "app/lib/almanac.scm")
(import EX "app/lib/exit.scm")

;; ---- 时区（与其它 App 一致：北京时间 UTC+8）--------------------------------
(define TZ_SEC 28800)

;; ---- 常量表 ---------------------------------------------------------------
(define MONTH_CN '("正" "二" "三" "四" "五" "六" "七" "八" "九" "十" "冬" "腊"))
(define DAY_P '("初" "十" "廿" "三"))
(define NUM_CN '("一" "二" "三" "四" "五" "六" "七" "八" "九" "十"))
(define WEEK_CN '("日" "一" "二" "三" "四" "五" "六"))

;; ---- 版面（layout_init 现算）----------------------------------------------
(define SW 320)
(define SH 240)
(define SC 1.0)

(define PAN_X 16) (define PAN_Y 16)
(define PAN_W 180) (define PAN_H 96)
(define PAN_RAD 8)
(define TXT_X 16)
(define FT 26) (define FD 10) (define FL 10) (define FB 10)
(define Y_TIME 14) (define Y_DATE 48) (define Y_LUNAR 65) (define Y_BAY 80)
(define LH_TIME 33) (define LH_DATE 15) (define LH_LUNAR 15) (define LH_BAY 15)
(define BAY_HIT_X 16) (define BAY_HIT_Y 76)
(define BAY_HIT_W 80) (define BAY_HIT_H 14)
(define BAY_IDX 0)
(define BAY_ARMED 0)

;; ---- 运行时状态 -----------------------------------------------------------
(define NOW_Y 2026) (define NOW_M 1) (define NOW_D 1)
(define NOW_H 0) (define NOW_MIN 0) (define NOW_SEC 0)
(define NOW_MIN_OF_DAY 0)
(define LAST_SECKEY -1)
(define LAST_DATEKEY -1)

(define PHASE 0)
(define _timer 0)
(define FRAME_N 0)
(define T0 0)
(define DT 0)

(define S_TIME "00:00:00")
(define S_DATE "")
(define S_LUNAR "")
(define S_BAY "地点 白屿湾 >")

;; ---- 小工具 ---------------------------------------------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
(define u
  (lambda (n)
    (if (<= n 0) 0 (max2 1 (rnd (* (* 1.0 n) SC))))))
(define cat2 (lambda (a b) (String.concat a b)))

(define pad2
  (lambda (n)
    (define v (Math.floor n))
    (if (< v 10)
        (String.concat "0" (String.atom_to_string v))
        (String.atom_to_string v))))

(define lunar_month_name
  (lambda (m)
    (if (or (< m 1) (> m 12))
        ""
        (cat2 (get_item MONTH_CN (- m 1)) "月"))))

(define lunar_day_name
  (lambda (d)
    (define p (get_item DAY_P 0))
    (define nc (get_item NUM_CN (AL.imod (- d 1) 10)))
    (if (>= d 11) (set! p (get_item DAY_P 1)) #f)
    (if (>= d 21) (set! p (get_item DAY_P 2)) #f)
    (if (== d 30)
        {
          (set! p (get_item DAY_P 3))
          (set! nc (get_item NUM_CN 9))
        }
        #f)
    (cat2 p nc)))

;; ---- 字体度量 / 墨迹垂直居中 ----------------------------------------------

(define font_id_px
  (lambda (px weight)
    (if (== weight 0) (+ 512 px) (+ 1536 px))))

(define line_h_px
  (lambda (px weight)
    (define fi (Gfx.font_info_px_w px weight))
    (if (list? fi)
        (max2 1 (rnd (get_item fi 2)))
        (max2 1 (rnd (* (* 1.0 px) 1.32))))))

(define text_w_px
  (lambda (px weight s)
    (max2 0 (rnd (Gfx.text_width_px_w px weight s)))))

;; 取字符串在指定字号/字重下的实际墨迹度量：
;; 返回 (字形最大基线上高 最大基线下降 该字模「中」字基线上高)。
(define glyph_span
  (lambda (px weight s)
    (define fid (font_id_px px weight))
    (define gmc (Gfx.glyph_metrics fid 20013))
    (define ascC 0.0)
    (define descC 0.0)
    (define ma 0.0)
    (define md 0.0)
    (define found #f)
    (define n (String.length s))
    (define i 0)
    (define cp 0)
    (define gm #null)
    (define aa 0.0)
    (define dd 0.0)
    (if (list? gmc)
        {
          (set! ascC (max2 0.0 (get_item gmc 1)))
          (set! descC (max2 0.0 (get_item gmc 2)))
        }
        {
          (set! ascC (* 0.8 px))
          (set! descC (* 0.2 px))
        })
    (set! i 0)
    (while (< i n) {
      (set! cp (String.charCodeAt i s))
      (set! gm (Gfx.glyph_metrics fid cp))
      (if (list? gm)
          (if (> (get_item gm 3) 0)
              {
                (set! aa (max2 0.0 (get_item gm 1)))
                (set! dd (max2 0.0 (get_item gm 2)))
                (if (== found #f)
                    {
                      (set! ma aa)
                      (set! md dd)
                      (set! found #t)
                    }
                    {
                      (if (> aa ma) (set! ma aa) #f)
                      (if (> dd md) (set! md dd) #f)
                    })
              }
              #f)
          #f)
      (set! i (+ i 1))
    })
    (if (== found #f)
        {
          (set! ma ascC)
          (set! md descC)
        }
        #f)
    (cons ma (cons md (cons ascC (cdr '(0)))))))

;; 让字符串实际墨迹顶落在 ink_top 时，draw_text_px_w 应传入的 y
(define ink_y_at
  (lambda (px weight s ink_top)
    (define sp (glyph_span px weight s))
    (rnd (+ ink_top (- (get_item sp 0) (get_item sp 2))))))

(define ink_h_at
  (lambda (px weight s)
    (define sp (glyph_span px weight s))
    (max2 1 (rnd (+ (get_item sp 0) (get_item sp 1))))))

;; ---- 版面计算 -------------------------------------------------------------

(define layout_init
  (lambda ()
    (define w 0) (define h 0) (define scv 1.0)
    (define mg 8) (define padx 9) (define pady 7) (define rad 8)
    (define gap1 2) (define gap2 2) (define gap3 2)
    (define pmw 12) (define psw 10)
    (define bft 26) (define bfd 10) (define bfl 10) (define bfb 10)
    (define ft 26) (define fd 10) (define fl 10) (define fb 10)
    (define s_time "88:88:88")
    (define s_date "8888年88月88日 星期五")
    (define s_lunar "农历 甲子年 闰正月廿八")
    (define s_bay "地点 白屿湾 >")
    (define wt 0) (define wd 0) (define wl 0) (define wbay 0)
    (define lht 0) (define lhd 0) (define lhl 0) (define lhb 0)
    (define iht 0) (define ihd 0) (define ihl 0) (define ihb 0)
    (define pw 0) (define ph 0)
    (define maxpw 0) (define maxph 0)
    (define reserve 0) (define ks 1.0) (define bw 0) (define mbw 0)
    (define fit 0)
    (define tops 0)
    (define topy 8)

    (set! w (max2 1 (rnd (Gfx.width))))
    (set! h (max2 1 (rnd (Gfx.height))))
    (set! SW w) (set! SH h)
    (set! scv (min2 (/ (* 1.0 w) 320.0) (/ (* 1.0 h) 240.0)))
    (set! SC (max2 0.01 scv))

    (set! mg (u 16))
    (set! padx (u 4))
    (set! pady (u 4))
    (set! rad (u 8))
    (set! gap1 (u 7))
    (set! gap2 (u 5))
    (set! gap3 (u 5))

    (set! pmw (clampv (rnd (Gfx.font_role_px 1)) 8 48))
    (set! psw (clampv (rnd (Gfx.font_role_px 0)) 8 48))
    ;; 时间字号以 320×240 的 26px 为基准，随屏幕比例缩放，上限为系统最大字号 48
    (set! bft (clampv (rnd (* 26.0 scv)) 8 48))
    (set! bfd (clampv psw 8 48))
    (set! bfl (clampv psw 8 48))
    (set! bfb (clampv psw 8 48))

    ;; 面板可用区域：左右留边，右侧避开右上角「退出」按钮，高度不超过屏高 60%
    (set! ks (max2 1.0 scv))
    (set! bw (max2 (rnd (* 46.0 ks))
                   (+ (rnd (Gfx.text_width_px_w pmw 0 "退出")) (rnd (* 8.0 ks)))))
    ;; 右上角同时有「模式切换」按钮（外壳 app/clock.scm 绘制，宽与退出按钮同量级），
    ;; 叠加面板必须把两枚按钮 + 间距都让出来，避免文字被按钮压住。
    (set! mbw (max2 (rnd (* 46.0 ks))
                    (+ (rnd (Gfx.text_width_px_w pmw 0 "海岸")) (rnd (* 8.0 ks)))))
    (set! reserve (+ (+ bw mbw) (rnd (* 8.0 ks))))
    (set! maxpw (max2 40 (- (- w (* 2 mg)) reserve)))
    (set! maxph (max2 30 (Math.floor (* (* 1.0 h) 0.60))))

    (set! ft bft) (set! fd bfd) (set! fl bfl) (set! fb bfb)
    (set! fit 0)
    (while (== fit 0) {
      (set! lht (line_h_px ft 1))
      (set! lhd (line_h_px fd 0))
      (set! lhl (line_h_px fl 0))
      (set! lhb (line_h_px fb 0))
      (set! iht (ink_h_at ft 1 s_time))
      (set! ihd (ink_h_at fd 0 s_date))
      (set! ihl (ink_h_at fl 0 s_lunar))
      (set! ihb (ink_h_at fb 0 s_bay))
      (set! wt (text_w_px ft 1 s_time))
      (set! wd (text_w_px fd 0 s_date))
      (set! wl (text_w_px fl 0 s_lunar))
      (set! wbay (text_w_px fb 0 s_bay))
      (set! pw (+ (max2 (max2 wt wd) (max2 wl wbay)) (* 2 padx)))
      (set! ph (+ (* 2 pady)
                  (+ iht (+ gap1 (+ ihd (+ gap2 (+ ihl (+ gap3 ihb))))))))
      (if (and (<= pw maxpw) (<= ph maxph))
          (set! fit 1)
          (if (and (<= ft 8) (<= fd 8) (<= fl 8) (<= fb 8))
              (set! fit 1)
              {
                (if (> ft 8) (set! ft (- ft 1)) #f)
                (if (> fd 8) (set! fd (- fd 1)) #f)
                (if (> fl 8) (set! fl (- fl 1)) #f)
                (if (> fb 8) (set! fb (- fb 1)) #f)
              }))
    })

    ;; 极端大字号下即使收到最小 8px，叠加块仍可能宽过「退出 + 模式」两枚按钮留下的
    ;; 横向空间：此时把面板整体移到顶栏按钮下方，横向放宽到整屏（不压按钮）。
    (set! topy mg)
    (if (> pw maxpw)
        {
          (set! topy (max2 mg (+ (+ (rnd EX.btn_y) (rnd EX.btn_h)) (u 4))))
          (set! maxpw (max2 40 (- w (* 2 mg))))
        }
        #f)
    (set! PAN_X mg) (set! PAN_Y topy)
    (set! PAN_W pw) (set! PAN_H ph)
    (set! PAN_RAD rad)
    (set! TXT_X (+ PAN_X padx))
    (set! FT ft) (set! FD fd) (set! FL fl) (set! FB fb)
    (set! LH_TIME lht) (set! LH_DATE lhd)
    (set! LH_LUNAR lhl) (set! LH_BAY lhb)
    ;; 文字整体下移：第一行实际墨迹顶与左侧墨迹边距对齐（约 TXT_X + 1 设计 px），
    ;; 之后按实际墨迹高度与视觉间距依次排日期、农历（不再用含行框留白的行高）。
    (set! tops (+ (+ PAN_Y padx) (u 1)))
    (set! Y_TIME (ink_y_at ft 1 s_time tops))
    (set! tops (+ tops iht))
    (set! tops (+ tops gap1))
    (set! Y_DATE (ink_y_at fd 0 s_date tops))
    (set! tops (+ tops ihd))
    (set! tops (+ tops gap2))
    (set! Y_LUNAR (ink_y_at fl 0 s_lunar tops))
    (set! tops (+ tops ihl))
    (set! tops (+ tops gap3))
    (set! Y_BAY (ink_y_at fb 0 s_bay tops))
    (set! BAY_HIT_X (- TXT_X (u 2)))
    (set! BAY_HIT_Y (- tops (u 2)))
    (set! BAY_HIT_W (+ wbay (u 4)))
    (set! BAY_HIT_H (+ ihb (u 4)))

    (display "[shoreclock] layout screen=") (display w) (display "x") (display h)
    (display " panel=") (display PAN_X) (display ",") (display PAN_Y)
    (display ",") (display PAN_W) (display ",") (display PAN_H)
    (display " font=") (display FT) (display ",") (display FD)
    (display ",") (display FL) (display ",") (display FB)
    (display " bayhit=") (display BAY_HIT_X) (display ",") (display BAY_HIT_Y)
    (display ",") (display BAY_HIT_W) (display ",") (display BAY_HIT_H)
    (display "\n")
    #t))

;; ---- 时间与文案（秒变化 / 日期变化时才重建字符串）-------------------------

(define update_date_texts
  (lambda ()
    (define d 0)
    (define wd 0)
    (define LD #f)
    (define ly 0) (define lm 0) (define ld 0) (define leap 0)
    (define gz "")
    (define lstr "")

    ;; 本地民用日序号（1970-01-01 起；UTC+8 跨日修正）
    (set! d (Time.utc_days))
    (if (>= (+ (Time.utc_sod) TZ_SEC) 86400)
        (set! d (+ d 1))
        #f)
    (set! wd (AL.imod (+ d 4) 7))     ;; 0=周日 .. 6=周六（1970-01-01 周四）

    (set! S_DATE (String.concat (String.atom_to_string NOW_Y)
                  (String.concat "年"
                    (String.concat (String.atom_to_string NOW_M)
                      (String.concat "月"
                        (String.concat (String.atom_to_string NOW_D)
                          (String.concat "日 星期"
                            (get_item WEEK_CN wd))))))))

    ;; 农历
    (if (and (>= NOW_Y 1901) (<= NOW_Y 2100))
        (set! LD (AL.lunar_date NOW_Y NOW_M NOW_D))
        #f)
    (if (and (not (== LD #f)) (list? LD))
        {
          (set! ly (get_item LD 0))
          (set! lm (get_item LD 1))
          (set! ld (get_item LD 2))
          (set! leap (get_item LD 3))
          (set! gz (AL.g60_at (AL.imod (- ly 4) 60)))
          (set! lstr (String.concat "农历 "
                       (String.concat gz
                         (String.concat "年 "
                           (String.concat (if (== leap 1) "闰" "")
                             (String.concat (lunar_month_name lm)
                               (lunar_day_name ld)))))))
          (set! S_LUNAR lstr)
        }
        (set! S_LUNAR "农历 —"))

    #undefined))

(define update_clock
  (lambda ()
    (define ud 0) (define us 0)
    (define d 0) (define s 0)
    (define z 0) (define era 0) (define doe 0) (define t1 0) (define t2 0)
    (define yoe 0) (define yy 0) (define doy 0) (define mp 0) (define mo 0)
    (define hh 0) (define mi 0) (define ss 0)
    (define seckey 0) (define datekey 0)

    (set! ud (Time.utc_days))
    (set! us (+ (Time.utc_sod) TZ_SEC))
    (set! d ud) (set! s us)
    (if (>= s 86400)
        {
          (set! s (- s 86400))
          (set! d (+ d 1))
        }
        #f)
    ;; Howard Hinnant 民用历反算（与 app/calendar.scm 同算法；整数除法用 AL.idiv）
    (set! z (+ d 719468))
    (set! era (AL.idiv z 146097))
    (set! doe (- z (* era 146097)))
    (set! t1 (- doe (AL.idiv doe 1460)))
    (set! t2 (+ t1 (AL.idiv doe 36524)))
    (set! t1 (- t2 (AL.idiv doe 146096)))
    (set! yoe (AL.idiv t1 365))
    (set! yy (+ yoe (* era 400)))
    (set! t1 (+ (* 365 yoe) (AL.idiv yoe 4)))
    (set! t2 (- t1 (AL.idiv yoe 100)))
    (set! doy (- doe t2))
    (set! mp (AL.idiv (+ (* 5 doy) 2) 153))
    (set! NOW_D (+ (- doy (AL.idiv (+ (* 153 mp) 2) 5)) 1))
    (set! mo (if (< mp 10) (+ mp 3) (- mp 9)))
    (if (<= mo 2) (set! yy (+ yy 1)) #f)
    (set! NOW_Y yy) (set! NOW_M mo)
    (set! hh (AL.idiv s 3600))
    (set! mi (AL.idiv (- s (* hh 3600)) 60))
    (set! ss (- s (+ (* hh 3600) (* mi 60))))
    (set! NOW_H hh) (set! NOW_MIN mi) (set! NOW_SEC ss)
    (set! NOW_MIN_OF_DAY (+ (* hh 60) mi))

    (set! seckey (+ (* hh 3600) (+ (* mi 60) ss)))
    (if (not (== seckey LAST_SECKEY))
        {
          (set! LAST_SECKEY seckey)
          (set! S_TIME (String.concat (pad2 hh)
                          (String.concat ":"
                            (String.concat (pad2 mi)
                              (String.concat ":" (pad2 ss))))))
        }
        #f)
    (set! datekey (+ (* NOW_Y 10000) (+ (* NOW_M 100) NOW_D)))
    (if (not (== datekey LAST_DATEKEY))
        {
          (set! LAST_DATEKEY datekey)
          (update_date_texts)
        }
        #f)
    #undefined))

;; ---- 地点切换 -------------------------------------------------------------
(define update_bay_text
  (lambda ()
    (set! S_BAY (String.concat "地点 "
                  (String.concat (SH.bay_name BAY_IDX) " >")))
    #undefined))

(define in_rect
  (lambda (px py x y w h)
    (and (>= px x) (< px (+ x w)) (>= py y) (< py (+ y h)))))

(define handle_touch
  (lambda ()
    (if (Touch.take_press)
        {
          (if (in_rect (Touch.x) (Touch.y) BAY_HIT_X BAY_HIT_Y BAY_HIT_W BAY_HIT_H)
              (set! BAY_ARMED 1)
              (set! BAY_ARMED 0))
        }
        #f)
    (if (Touch.take_release)
        {
          (if (and (== BAY_ARMED 1)
                   (in_rect (Touch.x) (Touch.y) BAY_HIT_X BAY_HIT_Y BAY_HIT_W BAY_HIT_H))
              {
                (set! BAY_IDX (mod (+ BAY_IDX 1) 3))
                (SH.set_bay BAY_IDX)
                (update_bay_text)
              }
              #f)
          (set! BAY_ARMED 0)
        }
        #f)
    #undefined))

;; ---- 绘制叠加层（无底板：文字直接叠在海岸画面上，带轻微投影保可读性）------

(define draw_shadow_text
  (lambda (px weight s x y r g b)
    (define off (u 1))
    (Gfx.draw_text_px_w px weight s (+ x off) (+ y off) 8 14 26)
    (Gfx.draw_text_px_w px weight s x y r g b)))

(define draw_overlay
  (lambda ()
    (draw_shadow_text FT 1 S_TIME TXT_X Y_TIME 255 247 232)
    (draw_shadow_text FD 0 S_DATE TXT_X Y_DATE 240 244 250)
    (draw_shadow_text FL 0 S_LUNAR TXT_X Y_LUNAR 255 216 160)
    (if (== BAY_ARMED 1)
        (draw_shadow_text FB 0 S_BAY TXT_X Y_BAY 255 255 255)
        (draw_shadow_text FB 0 S_BAY TXT_X Y_BAY 204 226 246))
    #undefined))

;; ---- 重绘与节拍 -----------------------------------------------------------

(define redraw_now
  (lambda ()
    {
      (SH.render NOW_MIN_OF_DAY PHASE)
      (draw_overlay)
      #t
    }))

(define relayout
  (lambda ()
    {
      (layout_init)
      (update_clock)
      (update_bay_text)
      (SH.relayout)
      #t
    }))

(define tick
  (lambda ()
    {
      (handle_touch)
      (update_clock)
      (set! PHASE (+ PHASE 1))
      (set! T0 (System.timestamp))
      (SH.render NOW_MIN_OF_DAY PHASE)
      (draw_overlay)
      (set! DT (- (System.timestamp) T0))
      (set! FRAME_N (+ FRAME_N 1))
      (if (== (mod FRAME_N 16) 0)
          {
            (display "[shoreclock] ")
            (display S_TIME)
            (display " ms=") (display DT)
            (display "\n")
          }
          #f)
    }))

;; ---- 库入口（由外壳 app/clock.scm 调用）----------------------------------
;; init     启动时一次：版面/海岸表初始化、同步地点与时间（不画屏不推屏）
;; relayout 从后台/挂起恢复或字号变化时重排
;; redraw_now 用当前时间与相位重画静止一帧（不推进相位、不推屏）
;; tick     每拍（外壳按 ~125ms 节流调用）：推进相位并重绘（不画退出/模式按钮、不推屏）
(define on_show
  (lambda ()
    {
      ;; 切回海岸模式时取消未完成的地点按钮手势（触摸边沿已由外壳按钮吞掉）。
      (set! BAY_ARMED 0)
      #t
    }))

(define init
  (lambda ()
    {
      (layout_init)
      (set! BAY_IDX (SH.get_bay))
      (update_bay_text)
      (update_clock)
      (SH.setup)
      #t
    }))
