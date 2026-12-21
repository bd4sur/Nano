;@id=text_view
;@title=文本显示控件
;@version=2026-12-20
;; ============================================================================
;; text_view.scm —— 通用**长文本显示**控件（Text View）
;;
;; 参照 infer/ui.c 的通用文本控件（Widget_Textarea_State 的显示/折行/滚动条/拖动
;; 部分）做成纯 Scheme 可复用组件：**不含顶栏和底栏**，只负责中间文本显示区域：
;;   · 折行：显式换行（\n）+ 软折行（按像素宽度或半角单位宽度）；控制字符清理
;;     （\t→4 空格、\r/其它控制符丢弃）与 app/lib/chat_text.scm 同一口径；
;;   · 显示：逐行绘制（每行可带独立颜色），视口裁剪（Gfx.set_clip/reset_clip），
;;     支持像素级连续滚动（顶部/底部可露出半行，不会踩到视口外）；
;;   · 滚动条：内容超过视口时显示，位置/滑块长度按像素比例计算；可配置贴边位置、
;;     宽度、轨道/滑块/描边颜色、圆角或直角样式、最小滑块长度；
;;   · 触屏拖动：按下落在视口内开始跟踪，位移超过半行才算拖动（避免误触滚动）；
;;     跟手 1:1 像素滚动（手指下滑看到更早内容）、松手惯性（速度 EMA + 线性减速
;;     2000px/s²、低速不走惯性、任意新触摸立即刹停），轻点（未拖动）返回 2 供
;;     调用方做点击（如记事本点正文进入编辑）；
;;   · 滚轮通道：由调用方把 (Touch.wheel) 交进来（(TV.wheel v dy)），直接按像素滚动；
;;   · 自动贴底：开启后，若内容更新前停在底部，则更新后继续贴底（对话流式输出），
;;     用户上翻后不会被新内容强行拉回。
;;
;; 用法：
;;   (import TV "app/lib/text_view.scm")
;;   (define view (TV.new))
;;   (TV.set_geom view x y w h)
;;   (TV.set_font view 12 15)          ; 字号 px / 行高 px
;;   (TV.set_color view 230 236 244)   ; 默认文字色
;;   (TV.set_auto_bottom view #t)      ; 可选：流式文本贴底
;;   ...
;;   (TV.set_text view s maxw)         ; 按当前折行模式折行并设置内容
;;   或 (TV.set_lines view lines)      ; 直接给已折行列表，每项 =(文本 r g b)
;;   ...
;;   ;; 每拍（在绘制前）：
;;   (if (== (TV.track view) 1) (set! dirty #t) #f)
;;   (if (TV.wheel view (Touch.wheel)) (set! dirty #t) #f)
;;   ;; 绘制：
;;   (TV.draw view)
;;
;; 折行模式（(TV.set_wrap_mode view mode)，mode=0 像素 / 1 半角单位）：
;;   · 像素模式：默认按当前字号的 (半角步进/全角步进) 估算，也可用
;;     (TV.set_measure view 函数) 注入 (码点 → 像素宽)（如 FSX.char_w / 宿主实测）；
;;   · 单位模式：全角 2、半角 1（与 GUI 12px 字模及 chat_text 一致）。
;;   两个纯函数也可单独调用： (TV.wrap_units s maxu) / (TV.wrap_px s maxw 度量函数)。
;;
;; 接口一览：
;;   (TV.new)                                    新建控件（描述表）
;;   (TV.set_geom v x y w h)                     视口矩形（文本区域；滚动条可另配）
;;   (TV.set_font v px line_h)                   字号与行高
;;   (TV.set_text_dy v dy)                       行顶 → 墨迹顶偏移（默认 0）
;;   (TV.set_color v r g b)                      默认文字色
;;   (TV.set_bg v r g b) / (TV.set_bg_none v)    是否先填充视口底色
;;   (TV.set_auto_bottom v on)                   内容增长时自动贴底
;;   (TV.set_wrap_mode v mode)                   0=像素折行 / 1=半角单位折行
;;   (TV.set_measure v fn)                       像素折行的 (cp→宽) 回调
;;   (TV.set_scrollbar v on)                     是否显示滚动条
;;   (TV.set_scrollbar_geom v x w)               滚动条左缘/宽（x<0 = 贴视口右缘）
;;   (TV.set_scrollbar_colors v tr tg tb fr fg fb) 轨道色 / 滑块色
;;   (TV.set_scrollbar_border v on r g b)         滑块 1px 描边（直角样式）
;;   (TV.set_scrollbar_style v round inset_y min_len)
;;                                               圆角/上下内缩/最小滑块长度
;;   (TV.set_text v s maxw)                      设纯文本（按当前折行模式折行）
;;   (TV.set_lines v lines)                      设已折行列表（项可为文本或 (文本 r g b)）
;;   (TV.make_line text r g b)                   构造一行带色记录
;;   (TV.clear v)                                清空内容
;;   (TV.line_count v) / (TV.visible_lines v)    行数 / 视口整行数
;;   (TV.scroll v) / (TV.max_scroll v) / (TV.content_h v)
;;   (TV.scroll_to v px) / (TV.scroll_by v dx)   绝对/相对像素滚动（返回是否变化）
;;   (TV.scroll_lines v n) / (TV.page v dir)
;;   (TV.scroll_home v) / (TV.scroll_end v)
;;   (TV.wheel v dy)                             滚轮/触控板增量（正=看后面）
;;   (TV.track v)                                每拍触屏跟踪：0 未处理 / 1 已消费 / 2 轻点
;;   (TV.reset v)                                清空触摸/惯性状态（切页时调用）
;;   (TV.draw v)                                 绘制文本 + 滚动条
;;   (TV.wrap_units s maxu) / (TV.wrap_px s maxw measure)  纯折行函数
;;   (TV.char_width v cp)                        当前字号下字符实际步进（带缓存）
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数；无一元取负；无 let/map/
;;   apply；define 一律写在 lambda 体顶层；cond 每子句单表达式；空表一律现造；
;;   0 在条件判断里也是真值，故布尔判定用 #t/#f 或显式 (== x 1) 比较。
;; ============================================================================

(native Gfx)
(native Touch)
(native Math)
(native String)
(native System)
(native Table)

;; ---- 描述表字段下标 -------------------------------------------------------
(define F_LINES 0)      ;; 行记录列表，每条 (文本 r g b)
(define F_X 1)
(define F_Y 2)
(define F_W 3)
(define F_H 4)
(define F_FPX 5)        ;; 字号 px
(define F_LH 6)         ;; 行高 px
(define F_DY 7)         ;; 行顶 → 墨迹顶偏移
(define F_CR 8)         ;; 默认文字色
(define F_CG 9)
(define F_CB 10)
(define F_BG 11)        ;; #f 或 (r g b)
(define F_SB 12)        ;; 滚动条开关 #t/#f
(define F_SBX 13)       ;; 滚动条左缘（<0 = 贴视口右缘）
(define F_SBW 14)       ;; 滚动条宽
(define F_SBTR 15)      ;; 轨道色
(define F_SBTG 16)
(define F_SBTB 17)
(define F_SBFR 18)      ;; 滑块色
(define F_SBFG 19)
(define F_SBFB 20)
(define F_SBBD 21)      ;; 滑块描边 #f 或 (r g b)
(define F_SBROUND 22)   ;; 圆角样式 #t/#f
(define F_SBINY 23)     ;; 滚动条上下内缩
(define F_SBMIN 24)     ;; 滑块最小长度 px
(define F_SCROLL 25)    ;; 当前滚动位置 px（0=顶部）
(define F_AUTO 26)      ;; 自动贴底 #t/#f
(define F_MEASURE 27)   ;; 像素折行度量回调 #f 或 (cp→宽)
(define F_WMODE 28)     ;; 折行模式 0=px / 1=units
(define F_TACT 29)      ;; 触摸跟踪中 1/0
(define F_TDRAG 30)     ;; 本次触摸已构成拖动 1/0
(define F_TSY 31)       ;; 触摸起点 y
(define F_TANCHOR 32)   ;; 按下时的滚动锚点
(define F_TTSCROLL 33)  ;; 上一次采样的滚动位置（算速度用）
(define F_TTTS 34)      ;; 上一次采样时间 ms
(define F_TTVEL 35)     ;; 平滑速度 px/s
(define F_PREVDOWN 36)  ;; 上一拍触屏电平 1/0
(define F_FLV 37)       ;; 惯性速度 px/s
(define F_FLPOS 38)     ;; 惯性滚动浮点位置
(define F_FLTS 39)      ;; 惯性上一帧时间 ms
(define F_CACHE 40)     ;; 字形步进缓存（Table: 码点 → 宽度）
(define F_CACHE_PX 41)  ;; 缓存对应的字号 px
(define F_COUNT 42)

;; ---- 小工具 ---------------------------------------------------------------
(define elist (lambda () (cdr '(0))))
(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define is_on (lambda (v) (if (== v #f) #f (if (== v 0) #f #t))))

(define put
  (lambda (v i val)
    (set_item! v i val)
    #t))

;; 新建控件（默认：12px 字 / 行高 15 / 深色墨迹 / 滚动条直角贴视口右缘）
(define new
  (lambda ()
    (define v (elist))
    (define i 0)
    (while (< i F_COUNT) {
      (push v 0)
      (set! i (+ i 1))
    })
    (put v F_LINES (elist))
    (put v F_X 0)
    (put v F_Y 0)
    (put v F_W 320)
    (put v F_H 200)
    (put v F_FPX 12)
    (put v F_LH 15)
    (put v F_DY 0)
    (put v F_CR 230)
    (put v F_CG 236)
    (put v F_CB 244)
    (put v F_BG #f)
    (put v F_SB #t)
    (put v F_SBX -1)
    (put v F_SBW 3)
    (put v F_SBTR 52)
    (put v F_SBTG 63)
    (put v F_SBTB 79)
    (put v F_SBFR 102)
    (put v F_SBFG 204)
    (put v F_SBFB 255)
    (put v F_SBBD #f)
    (put v F_SBROUND #t)
    (put v F_SBINY 0)
    (put v F_SBMIN 8)
    (put v F_SCROLL 0)
    (put v F_AUTO #f)
    (put v F_MEASURE #f)
    (put v F_WMODE 0)
    (put v F_TACT 0)
    (put v F_TDRAG 0)
    (put v F_TSY 0.0)
    (put v F_TANCHOR 0)
    (put v F_TTSCROLL 0)
    (put v F_TTTS 0)
    (put v F_TTVEL 0.0)
    (put v F_PREVDOWN 0)
    (put v F_FLV 0.0)
    (put v F_FLPOS 0.0)
    (put v F_FLTS 0)
    (put v F_CACHE (Table.make))
    (put v F_CACHE_PX -1)
    v))

;; ---- 折行纯函数（与 app/lib/chat_text.scm 同口径 + 像素宽度版）------------

;; 半角/全角判定（>= 0x2000 视作全角；与 chat_text/12px 字模一致）
(define is_wide
  (lambda (code)
    (if (>= code 12288) #t
        (if (>= code 8192) #t
            (if (>= code 8592) (<= code 8703) #f)))))

;; 控制字符清理：'\t' → 4 空格、'\r' 丢弃、其余 <32（'\n' 除外）丢弃
(define clean
  (lambda (s)
    (define n (String.length s))
    (define i 0)
    (define c 0)
    (define need #f)
    (define out "")
    (while (< i n) {
      (set! c (String.charCodeAt i s))
      (if (== c 9) (set! need #t) #f)
      (if (== c 13) (set! need #t) #f)
      (if (< c 32)
          (if (not (== c 9))
              (if (not (== c 10)) (set! need #t) #f)
              #f)
          #f)
      (set! i (+ i 1))
    })
    (if need
        {
          (set! i 0)
          (while (< i n) {
            (set! c (String.charCodeAt i s))
            (cond ((== c 9) (set! out (String.concat out "    ")))
                  ((== c 13) #f)
                  ((< c 32) #f)
                  (else (set! out (String.concat out (String.slice s i (+ i 1))))))
            (set! i (+ i 1))
          })
          out
        }
        s)))

;; 按 '\n' 切硬行（空行保留；结尾换行不额外产空行）
(define hard_lines
  (lambda (s)
    (define n (String.length s))
    (define i 0)
    (define start 0)
    (define out (elist))
    (while (< i n) {
      (if (== (String.charCodeAt i s) 10)
          {
            (push out (String.slice s start i))
            (set! start (+ i 1))
          }
          #f)
      (set! i (+ i 1))
    })
    (if (< start n) (push out (String.slice s start n)) #f)
    out))

;; 单位宽度软折行（全角 2 / 半角 1）
(define wrap_one_units
  (lambda (line maxu out)
    (define n (String.length line))
    (define i 0)
    (define u 0)
    (define start 0)
    (define code 0)
    (define w 1)
    (while (< i n) {
      (set! code (String.charCodeAt i line))
      (set! w (if (is_wide code) 2 1))
      (if (and (> (+ u w) maxu) (> i start))
          {
            (push out (String.slice line start i))
            (set! start i)
            (set! u 0)
          }
          #f)
      (set! u (+ u w))
      (set! i (+ i 1))
    })
    (if (< start n) (push out (String.slice line start n)) #f)
    (if (== n 0) (push out "") #f)
    out))

(define wrap_units
  (lambda (s maxu)
    (define mu (if (< maxu 1) 1 maxu))
    (define hs (hard_lines (clean s)))
    (define n (length hs))
    (define i 0)
    (define out (elist))
    (while (< i n) {
      (wrap_one_units (get_item hs i) mu out)
      (set! i (+ i 1))
    })
    out))

;; 像素宽度软折行：measure 是 (码点 → 像素宽) 函数
(define wrap_one_px
  (lambda (line maxw measure out)
    (define n (String.length line))
    (define i 0)
    (define start 0)
    (define w 0.0)
    (define cw 0.0)
    (define cp 0)
    (while (< i n) {
      (set! cp (String.charCodeAt i line))
      (set! cw (* 1.0 (measure cp)))
      (if (and (> (+ w cw) maxw) (> i start))
          {
            (push out (String.slice line start i))
            (set! start i)
            (set! w 0.0)
          }
          #f)
      (set! w (+ w cw))
      (set! i (+ i 1))
    })
    (if (< start n) (push out (String.slice line start n)) #f)
    (if (== n 0) (push out "") #f)
    out))

(define wrap_px
  (lambda (s maxw measure)
    (define mw (if (< maxw 1) 1 maxw))
    (define hs (hard_lines (clean s)))
    (define n (length hs))
    (define i 0)
    (define out (elist))
    (while (< i n) {
      (wrap_one_px (get_item hs i) mw measure out)
      (set! i (+ i 1))
    })
    out))

;; ---- 行记录 ---------------------------------------------------------------
(define make_line
  (lambda (text r g b)
    (cons text (cons r (cons g (cons b (elist)))))))

(define line_text (lambda (ln) (get_item ln 0)))
(define line_r (lambda (ln) (get_item ln 1)))
(define line_g (lambda (ln) (get_item ln 2)))
(define line_b (lambda (ln) (get_item ln 3)))

;; ---- 几何与滚动 -----------------------------------------------------------

(define content_h
  (lambda (v)
    (* (length (get_item v F_LINES)) (get_item v F_LH))))

(define max_scroll
  (lambda (v)
    (define m (- (content_h v) (get_item v F_H)))
    (if (< m 0) 0 m)))

(define visible_lines
  (lambda (v)
    (define lh (get_item v F_LH))
    (if (< lh 1) 1
        (max2 1 (Math.floor (/ (get_item v F_H) lh))))))

(define line_count
  (lambda (v) (length (get_item v F_LINES))))

(define scroll
  (lambda (v) (get_item v F_SCROLL)))

(define clamp_px
  (lambda (v px)
    (define p (Math.floor px))
    (define mx (max_scroll v))
    (if (< p 0) 0 (if (> p mx) mx p))))

;; 设置视口矩形（保持滚动位置；自动贴底时若原本在底部则继续贴底）
(define set_geom
  (lambda (v x y w h)
    (define oldmax (max_scroll v))
    (define oldscroll (get_item v F_SCROLL))
    (define wasbot #f)
    (define nw (if (< w 1) 1 w))
    (define nh (if (< h 1) 1 h))
    (define newmax 0)
    (define ns 0)
    (if (and (== x (get_item v F_X))
             (== y (get_item v F_Y))
             (== w (get_item v F_W))
             (== h (get_item v F_H)))
        #t
        {
          (set! wasbot (if (>= oldscroll oldmax) #t #f))
          (put v F_X x)
          (put v F_Y y)
          (put v F_W nw)
          (put v F_H nh)
          (set! newmax (max_scroll v))
          (if (and (is_on (get_item v F_AUTO)) wasbot)
              (set! ns newmax)
              (set! ns (if (< oldscroll 0) 0 (if (> oldscroll newmax) newmax oldscroll))))
          (put v F_SCROLL ns)
          #t })))

;; 设置字号/行高（内容高度随之变化；同样保持自动贴底）
(define set_font
  (lambda (v px lh)
    (define oldmax (max_scroll v))
    (define oldscroll (get_item v F_SCROLL))
    (define wasbot (if (>= oldscroll oldmax) #t #f))
    (define npx (if (< px 1) 1 px))
    (define nlh (if (< lh 1) 1 lh))
    (define newmax 0)
    (define ns 0)
    (if (and (== npx (get_item v F_FPX)) (== nlh (get_item v F_LH)))
        #t
        {
          (put v F_FPX npx)
          (put v F_LH nlh)
          (set! newmax (max_scroll v))
          (if (and (is_on (get_item v F_AUTO)) wasbot)
              (set! ns newmax)
              (set! ns (if (< oldscroll 0) 0 (if (> oldscroll newmax) newmax oldscroll))))
          (put v F_SCROLL ns)
          #t })))

(define set_text_dy (lambda (v dy) (put v F_DY dy) #t))
(define set_color (lambda (v r g b) (put v F_CR r) (put v F_CG g) (put v F_CB b) #t))
(define set_bg (lambda (v r g b) (put v F_BG (cons r (cons g (cons b (elist))))) #t))
(define set_bg_none (lambda (v) (put v F_BG #f) #t))
(define set_auto_bottom (lambda (v on) (put v F_AUTO (if on #t #f)) #t))
(define set_wrap_mode (lambda (v mode) (put v F_WMODE (if (== mode 1) 1 0)) #t))
(define set_measure (lambda (v fn) (put v F_MEASURE fn) #t))

(define set_scrollbar (lambda (v on) (put v F_SB (if on #t #f)) #t))
(define set_scrollbar_geom
  (lambda (v x w)
    (put v F_SBX x)
    (put v F_SBW (if (< w 1) 1 w))
    #t))
(define set_scrollbar_colors
  (lambda (v tr tg tb fr fg fb)
    (put v F_SBTR tr) (put v F_SBTG tg) (put v F_SBTB tb)
    (put v F_SBFR fr) (put v F_SBFG fg) (put v F_SBFB fb)
    #t))
(define set_scrollbar_border
  (lambda (v on r g b)
    (if on
        (put v F_SBBD (cons r (cons g (cons b (elist)))))
        (put v F_SBBD #f))
    #t))
(define set_scrollbar_style
  (lambda (v round inset_y min_len)
    (put v F_SBROUND (if round #t #f))
    (put v F_SBINY (if (< inset_y 0) 0 inset_y))
    (put v F_SBMIN (if (< min_len 1) 1 min_len))
    #t))

;; ---- 内容设置 -------------------------------------------------------------

;; 内部：替换行表并处理滚动位置
(define apply_lines
  (lambda (v lines)
    (define oldmax (max_scroll v))
    (define oldscroll (get_item v F_SCROLL))
    (define wasbot (if (>= oldscroll oldmax) #t #f))
    (define newmax 0)
    (define ns 0)
    (put v F_LINES lines)
    (set! newmax (max_scroll v))
    (if (and (is_on (get_item v F_AUTO)) wasbot)
        (set! ns newmax)
        (set! ns (if (< oldscroll 0) 0 (if (> oldscroll newmax) newmax oldscroll))))
    (put v F_SCROLL ns)
    #t))

;; 取单字符在当前字号下的实际步进宽度（带缓存；字号变化时自动失效）
(define char_width
  (lambda (v cp)
    (define fpx (get_item v F_FPX))
    (define cache #f)
    (define w #f)
    (if (not (== fpx (get_item v F_CACHE_PX)))
        {
          (put v F_CACHE (Table.make))
          (put v F_CACHE_PX fpx)
        }
        #f)
    (set! cache (get_item v F_CACHE))
    (set! w (Table.get cache cp))
    (if (undefined? w)
        {
          (set! w (Gfx.text_width_px fpx (String.fromCharCode cp)))
          (Table.set cache cp w)
        }
        #f)
    w))

;; 按当前折行模式把纯文本 s 折成行并设置（maxw：像素模式为像素宽，单位模式为单位数）
(define set_text
  (lambda (v s maxw)
    (define mode (get_item v F_WMODE))
    (define measure (get_item v F_MEASURE))
    (define dfn #f)
    (define raw (elist))
    (define out (elist))
    (define n 0)
    (define i 0)
    (define s1 "")
    (define r (get_item v F_CR))
    (define g (get_item v F_CG))
    (define b (get_item v F_CB))
    (if (== mode 1)
        (set! raw (wrap_units s maxw))
        {
          (if measure
              (set! raw (wrap_px s maxw measure))
              {
                ;; 默认逐字符向宿主问**实际字形步进**（与 Gfx.draw_text_px 同源），
                ;; 不能用「半角/全角固定步进」估算——矢量字体各字符宽度不同，估算会
                ;; 偏小并导致折行后一行实际超出版心宽度。
                (set! dfn (lambda (cp) (char_width v cp)))
                (set! raw (wrap_px s maxw dfn))
              })
        })
    (set! n (length raw))
    (while (< i n) {
      (set! s1 (get_item raw i))
      (push out (make_line s1 r g b))
      (set! i (+ i 1))
    })
    (apply_lines v out)))

;; 设置已折行的行列表：项可为字符串（用默认色）或 (文本 r g b)
(define set_lines
  (lambda (v lines)
    (define src (if (null? lines) (elist) lines))
    (define n (length src))
    (define i 0)
    (define it #f)
    (define out (elist))
    (define r (get_item v F_CR))
    (define g (get_item v F_CG))
    (define b (get_item v F_CB))
    (while (< i n) {
      (set! it (get_item src i))
      (if (list? it)
          (push out it)
          (push out (make_line it r g b)))
      (set! i (+ i 1))
    })
    (apply_lines v out)))

(define clear
  (lambda (v)
    (apply_lines v (elist))
    (reset v)
    #t))

;; ---- 滚动接口 -------------------------------------------------------------
(define scroll_to
  (lambda (v px)
    (define old (get_item v F_SCROLL))
    (define ns (clamp_px v px))
    (put v F_FLV 0.0)
    (put v F_SCROLL ns)
    (if (not (== ns old)) 1 0)))

(define scroll_by
  (lambda (v dx)
    (scroll_to v (+ (get_item v F_SCROLL) dx))))

(define scroll_lines
  (lambda (v n)
    (scroll_by v (* n (get_item v F_LH)))))

(define scroll_home (lambda (v) (scroll_to v 0)))
(define scroll_end (lambda (v) (scroll_to v (max_scroll v))))

(define page
  (lambda (v dir)
    (define step (max2 1 (- (visible_lines v) 1)))
    (scroll_lines v (* dir step))))

;; 滚轮：dy > 0 = 内容上滚/看后面的行（与 (Touch.wheel) 同号）
(define wheel
  (lambda (v dy)
    (define old (get_item v F_SCROLL))
    (define ns 0)
    (if (== dy 0)
        0
        (if (== (get_item v F_TACT) 1)
            0
            {
              (put v F_FLV 0.0)
              (set! ns (clamp_px v (+ old dy)))
              (put v F_SCROLL ns)
              (if (not (== ns old)) 1 0)
            }))))

;; 清交互状态（不叫 reset 以外的关键字；供 clear/调用方切页用）
(define reset
  (lambda (v)
    (put v F_TACT 0)
    (put v F_TDRAG 0)
    (put v F_TSY 0.0)
    (put v F_TANCHOR 0)
    (put v F_TTSCROLL 0)
    (put v F_TTTS 0)
    (put v F_TTVEL 0.0)
    (put v F_PREVDOWN 0)
    (put v F_FLV 0.0)
    (put v F_FLPOS 0.0)
    (put v F_FLTS 0)
    #t))

;; ---- 触屏跟踪 + 惯性 ------------------------------------------------------
;; 返回：0 未处理；1 已消费（按下/拖动/惯性滚动/松手）；2 轻点（未拖动）
(define track
  (lambda (v)
    (define now (System.timestamp))
    (define down (if (Touch.is_pressed) 1 0))
    (define changed 0)
    (define res 0)
    (define mx (max_scroll v))
    (define flv (get_item v F_FLV))
    (define dtms 0)
    (define dts 0.0)
    (define fpos 0.0)
    (define nfpos 0.0)
    (define decel 0.0)
    (define nflv 0.0)
    (define nscroll 0)
    (define dy 0.0)
    (define newpos 0.0)
    (define newi 0)
    (define dtm 0)
    (define vinst 0.0)
    (define tvel 0.0)
    (define tx 0.0)
    (define ty 0.0)
    (define v0 0.0)

    ;; 1) 惯性滚动：任意新触摸立即刹停；否则按线性减速推进
    (if (not (== flv 0.0))
        (if (== down 1)
            (put v F_FLV 0.0)
            {
              (set! fpos (get_item v F_FLPOS))
              (set! dtms (- now (get_item v F_FLTS)))
              (set! dts (/ dtms 1000.0))
              (if (> dts 0.05) (set! dts 0.05) #f)
              (if (> dts 0.0)
                  {
                    (set! nfpos (+ fpos (* flv dts)))
                    (set! decel (* 2000.0 dts))
                    (if (> flv 0.0)
                        {
                          (set! nflv (- flv decel))
                          (if (< nflv 0.0) (set! nflv 0.0) #f)
                        }
                        {
                          (set! nflv (+ flv decel))
                          (if (> nflv 0.0) (set! nflv 0.0) #f)
                        })
                    (if (<= nfpos 0.0)
                        {
                          (set! nfpos 0.0)
                          (set! nflv 0.0)
                        }
                        #f)
                    (if (>= nfpos (* 1.0 mx))
                        {
                          (set! nfpos (* 1.0 mx))
                          (set! nflv 0.0)
                        }
                        #f)
                    (put v F_FLPOS nfpos)
                    (put v F_FLV nflv)
                    (put v F_FLTS now)
                    (set! nscroll (Math.floor nfpos))
                    (if (< nscroll 0) (set! nscroll 0) #f)
                    (if (> nscroll mx) (set! nscroll mx) #f)
                    (if (not (== nscroll (get_item v F_SCROLL)))
                        {
                          (put v F_SCROLL nscroll)
                          (set! changed 1)
                        }
                        #f)
                  }
                  #f)
            })
        #f)

    ;; 2) 触摸状态机（电平 + 内部边沿）
    (if (== (get_item v F_TACT) 1)
        (if (== down 1)
            {
              ;; 拖动跟踪：一维 y 差；超过半行才算拖动
              (set! ty (Touch.y))
              (set! dy (- ty (get_item v F_TSY)))
              (if (if (== (get_item v F_TDRAG) 0)
                      (if (or (> dy (* 0.5 (get_item v F_LH)))
                              (< dy (* -0.5 (get_item v F_LH))))
                          (put v F_TDRAG 1)
                          #f)
                      #f)
                  #f)
              (if (and (== (get_item v F_TDRAG) 1) (> mx 0))
                  {
                    (set! newpos (- (get_item v F_TANCHOR) dy))
                    (if (< newpos 0.0) (set! newpos 0.0) #f)
                    (if (> newpos (* 1.0 mx)) (set! newpos (* 1.0 mx)) #f)
                    (set! newi (Math.floor newpos))
                    (if (not (== newi (get_item v F_SCROLL)))
                        {
                          (put v F_SCROLL newi)
                          (set! changed 1)
                        }
                        #f)
                    (set! dtm (- now (get_item v F_TTTS)))
                    (if (> dtm 0)
                        {
                          (set! vinst (/ (* (- newi (get_item v F_TTSCROLL)) 1000.0)
                                         (* 1.0 dtm)))
                          (set! tvel (+ (* (get_item v F_TTVEL) 0.6)
                                        (* vinst 0.4)))
                          (put v F_TTVEL tvel)
                          (put v F_TTSCROLL newi)
                          (put v F_TTTS now)
                        }
                        #f)
                  }
                  #f)
              (set! res 1)
            }
            {
              ;; 松手：拖动则按速度启动惯性，否则视为轻点
              (put v F_TACT 0)
              (if (== (get_item v F_TDRAG) 1)
                  {
                    (set! v0 0.0)
                    (if (<= (- now (get_item v F_TTTS)) 100)
                        (set! v0 (get_item v F_TTVEL))
                        #f)
                    (if (> v0 4000.0) (set! v0 4000.0) #f)
                    (if (< v0 -4000.0) (set! v0 -4000.0) #f)
                    (if (or (> v0 50.0) (< v0 -50.0))
                        {
                          (put v F_FLV v0)
                          (put v F_FLPOS (* 1.0 (get_item v F_SCROLL)))
                          (put v F_FLTS now)
                        }
                        #f)
                    (put v F_TDRAG 0)
                    (set! res 1)
                  }
                  {
                    (put v F_TDRAG 0)
                    (set! res 2)
                  })
            })
        (if (if (== down 1) (== (get_item v F_PREVDOWN) 0) #f)
            {
              (set! tx (Touch.x))
              (set! ty (Touch.y))
              (if (and (>= tx (get_item v F_X))
                       (< tx (+ (get_item v F_X) (get_item v F_W)))
                       (>= ty (get_item v F_Y))
                       (< ty (+ (get_item v F_Y) (get_item v F_H))))
                  {
                    (put v F_TACT 1)
                    (put v F_TDRAG 0)
                    (put v F_TSY ty)
                    (put v F_TANCHOR (get_item v F_SCROLL))
                    (put v F_TTSCROLL (get_item v F_SCROLL))
                    (put v F_TTTS now)
                    (put v F_TTVEL 0.0)
                    (put v F_FLV 0.0)
                    (set! res 1)
                  }
                  #f)
            }
            #f))

    (put v F_PREVDOWN down)
    (if (== res 2)
        2
        (if (if (== changed 1) #t (== res 1)) 1 0))))

;; ---- 绘制 ---------------------------------------------------------------
(define draw
  (lambda (v)
    (define x (get_item v F_X))
    (define y (get_item v F_Y))
    (define w (get_item v F_W))
    (define h (get_item v F_H))
    (define fpx (get_item v F_FPX))
    (define lh (get_item v F_LH))
    (define dy (get_item v F_DY))
    (define lines (get_item v F_LINES))
    (define n (length lines))
    (define sc (get_item v F_SCROLL))
    (define mx (max_scroll v))
    (define i 0)
    (define rem 0)
    (define ytop 0)
    (define ln #f)
    (define bg #f)
    (define content 0)
    (define sbx 0)
    (define sby 0)
    (define sbh 0)
    (define sbw 0)
    (define thumbh 0)
    (define thumby 0)
    (define minlen 0)
    (define travel 0)
    (define rr 1)
    (define bd #f)
    (if (> sc mx) (set! sc mx) #f)
    (if (< sc 0) (set! sc 0) #f)
    (if (not (== sc (get_item v F_SCROLL))) (put v F_SCROLL sc) #f)

    ;; 可选底色
    (set! bg (get_item v F_BG))
    (if bg
        (Gfx.fill_rect x y w h (get_item bg 0) (get_item bg 1) (get_item bg 2))
        #f)

    ;; 文本（裁剪在视口内，顶部/底部半行自然裁掉）
    (Gfx.set_clip x y w h)
    (set! i (Math.floor (/ sc lh)))
    (if (< i 0) (set! i 0) #f)
    (set! rem (- sc (* i lh)))
    (set! ytop (- y rem))
    (while (and (< i n) (< ytop (+ y h))) {
      (set! ln (get_item lines i))
      (if (> (String.length (get_item ln 0)) 0)
          (Gfx.draw_text_px fpx (get_item ln 0) x (+ ytop dy)
                            (get_item ln 1) (get_item ln 2) (get_item ln 3))
          #f)
      (set! ytop (+ ytop lh))
      (set! i (+ i 1))
    })
    (Gfx.reset_clip)

    ;; 滚动条（内容超过视口时才画）
    (if (is_on (get_item v F_SB))
        {
          (set! content (* n lh))
          (if (and (> content h) (> h 0))
              {
                (set! sbw (max2 1 (get_item v F_SBW)))
                (set! sbx (get_item v F_SBX))
                (if (< sbx 0) (set! sbx (- (+ x w) sbw)) #f)
                (set! sby (+ y (get_item v F_SBINY)))
                (set! sbh (- h (* 2 (get_item v F_SBINY))))
                (if (> sbh 0)
                    {
                      (set! thumbh (Math.floor (/ (* sbh h) (* 1.0 content))))
                      (set! minlen (get_item v F_SBMIN))
                      (if (< thumbh minlen) (set! thumbh minlen) #f)
                      (if (> thumbh sbh) (set! thumbh sbh) #f)
                      (set! travel (- sbh thumbh))
                      (set! thumby sby)
                      (if (and (> mx 0) (> travel 0))
                          (set! thumby (+ sby (Math.floor (/ (* travel sc) (* 1.0 mx)))))
                          #f)
                      (if (is_on (get_item v F_SBROUND))
                          {
                            (set! rr (max2 1 (Math.floor (/ sbw 2.0))))
                            (Gfx.rounded_rect sbx sby sbw sbh rr rr rr rr
                                              (get_item v F_SBTR)
                                              (get_item v F_SBTG)
                                              (get_item v F_SBTB) 1)
                            (Gfx.rounded_rect sbx thumby sbw thumbh rr rr rr rr
                                              (get_item v F_SBFR)
                                              (get_item v F_SBFG)
                                              (get_item v F_SBFB) 1)
                          }
                          {
                            (Gfx.fill_rect sbx sby sbw sbh
                                           (get_item v F_SBTR)
                                           (get_item v F_SBTG)
                                           (get_item v F_SBTB))
                            (Gfx.fill_rect sbx thumby sbw thumbh
                                           (get_item v F_SBFR)
                                           (get_item v F_SBFG)
                                           (get_item v F_SBFB))
                            (set! bd (get_item v F_SBBD))
                            (if bd
                                (Gfx.draw_rect sbx thumby sbw thumbh
                                               (get_item bd 0)
                                               (get_item bd 1)
                                               (get_item bd 2))
                                #f)
                          })
                    }
                    #f)
              }
              #f)
        }
        #f)
    #t))
