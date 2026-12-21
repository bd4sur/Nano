;@id=text_view
;@title=文本显示控件
;@version=2026-12-20
;; ============================================================================
;; text_view.scm —— 通用**长文本显示**控件（Text View）
;;
;; 参照 infer/ui.c 的通用文本控件（Widget_Textarea_State 的显示/折行/滚动条/拖动
;; 部分）做成纯 Scheme 可复用组件：**不含顶栏和底栏**，只负责中间文本显示区域。
;;
;; 设计原则：**折行归属控件**。下游不再需要掌握字宽度量、折行宽度、行表构造：
;;   · 下游只提交「内容块」：纯文本 (TV.set_text) 或带颜色块列表 (TV.set_blocks)；
;;   · 折行宽度 = 控件自己的视口宽度（由 set_geom 决定），不需要也不允许调用方传
;;     maxw；字号/几何/避头点策略变化时控件自动重排；
;;   · 字符步进由控件内部通过宿主实际字形度量（与 Gfx.draw_text_px 同源）并缓存，
;;     因此“折行后的行宽 <= 控件宽度”由控件自身保证；
;;   · 每块单独折行（保留块间顺序/空行/颜色），硬换行 '\n'、控制字符清理、软折行、
;;     可选中文避头点（标点不落行首，且不超宽）都在控件内部完成；
;;   · 显示、像素级连续滚动、滚动条、触屏拖动/惯性、滚轮、自动贴底均在控件内部。
;;
;; 用法：
;;   (import TV "app/lib/text_view.scm")
;;   (define view (TV.new))
;;   (TV.set_geom view x y w h)        ; 视口矩形（文本区域；折行宽度就是 w）
;;   (TV.set_font view 12 15)          ; 字号 px / 行高 px
;;   (TV.set_color view 230 236 244)   ; 默认文字色
;;   (TV.set_auto_bottom view #t)      ; 可选：流式文本贴底
;;   ...
;;   (TV.set_text view s)              ; 纯文本（自动折行）
;;   或 (TV.set_blocks view blocks)    ; 带色块列表：每项为字符串或 (文本 r g b)
;;   ...
;;   ;; 每拍（在绘制前）：
;;   (if (== (TV.track view) 1) (set! dirty #t) #f)
;;   (if (TV.wheel view (Touch.wheel)) (set! dirty #t) #f)
;;   ;; 绘制：
;;   (TV.draw view)
;;
;; 接口一览：
;;   (TV.new)                                    新建控件（描述表）
;;   (TV.set_geom v x y w h)                     视口矩形（文本区域；w 即折行宽度）
;;   (TV.set_font v px line_h)                   字号与行高
;;   (TV.set_text_dy v dy)                       行顶 → 墨迹顶偏移（默认 0）
;;   (TV.set_color v r g b)                      默认文字色
;;   (TV.set_bg v r g b) / (TV.set_bg_none v)    是否先填充视口底色
;;   (TV.set_auto_bottom v on)                   内容增长时自动贴底
;;   (TV.set_kinsoku v on)                       中文避头点折行策略（标点不落行首）
;;   (TV.set_scrollbar v on)                     是否显示滚动条
;;   (TV.set_scrollbar_geom v x w)               滚动条左缘/宽（x<0 = 贴视口右缘）
;;   (TV.set_scrollbar_colors v tr tg tb fr fg fb) 轨道色 / 滑块色
;;   (TV.set_scrollbar_border v on r g b)         滑块 1px 描边（直角样式）
;;   (TV.set_scrollbar_style v round inset_y min_len)
;;                                               圆角/上下内缩/最小滑块长度
;;   (TV.set_text v s)                           设纯文本（控件自动按当前宽度折行）
;;   (TV.set_blocks v blocks)                    设带色块列表（每块独立折行）
;;   (TV.make_line text r g b)                   构造一块带色内容
;;   (TV.clear v)                                清空内容
;;   (TV.line_count v) / (TV.visible_lines v)    折行后行数 / 视口整行数
;;   (TV.scroll v) / (TV.max_scroll v) / (TV.content_h v)
;;   (TV.scroll_to v px) / (TV.scroll_by v dx)   绝对/相对像素滚动（返回是否变化）
;;   (TV.scroll_lines v n) / (TV.page v dir)
;;   (TV.scroll_home v) / (TV.scroll_end v)
;;   (TV.wheel v dy)                             滚轮/触控板增量（正=看后面）
;;   (TV.track v)                                每拍触屏跟踪：0 未处理 / 1 已消费 / 2 轻点
;;   (TV.reset v)                                清空触摸/惯性状态（切页时调用）
;;   (TV.draw v)                                 绘制文本 + 滚动条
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
(define F_BLOCKS 0)     ;; 内容块列表，每块 (文本 r g b)
(define F_LINES 1)      ;; 折行后的显示行列表，每行 (文本 r g b)
(define F_DIRTY 2)      ;; 1=内容/几何/字号/策略变化，待重排
(define F_OLDMAX 3)     ;; 重排前的最大滚动位置（自动贴底判定）
(define F_OLDSCROLL 4)  ;; 重排前的滚动位置
(define F_PLAIN 5)      ;; 1=内容来自 set_text 纯文本（同串去重）
(define F_SRCTXT 6)     ;; 上次 set_text 的源串
(define F_X 7)
(define F_Y 8)
(define F_W 9)
(define F_H 10)
(define F_FPX 11)       ;; 字号 px
(define F_LH 12)        ;; 行高 px
(define F_DY 13)        ;; 行顶 → 墨迹顶偏移
(define F_CR 14)        ;; 默认文字色
(define F_CG 15)
(define F_CB 16)
(define F_BG 17)        ;; #f 或 (r g b)
(define F_SB 18)        ;; 滚动条开关 #t/#f
(define F_SBX 19)       ;; 滚动条左缘（<0 = 贴视口右缘）
(define F_SBW 20)       ;; 滚动条宽
(define F_SBTR 21)      ;; 轨道色
(define F_SBTG 22)
(define F_SBTB 23)
(define F_SBFR 24)      ;; 滑块色
(define F_SBFG 25)
(define F_SBFB 26)
(define F_SBBD 27)      ;; 滑块描边 #f 或 (r g b)
(define F_SBROUND 28)   ;; 圆角样式 #t/#f
(define F_SBINY 29)     ;; 滚动条上下内缩
(define F_SBMIN 30)     ;; 滑块最小长度 px
(define F_SCROLL 31)    ;; 当前滚动位置 px（0=顶部）
(define F_AUTO 32)      ;; 自动贴底 #t/#f
(define F_KIN 33)       ;; 中文避头点策略 #t/#f
(define F_TACT 34)      ;; 触摸跟踪中 1/0
(define F_TDRAG 35)     ;; 本次触摸已构成拖动 1/0
(define F_TSY 36)       ;; 触摸起点 y
(define F_TANCHOR 37)   ;; 按下时的滚动锚点
(define F_TTSCROLL 38)  ;; 上一次采样的滚动位置（算速度用）
(define F_TTTS 39)      ;; 上一次采样时间 ms
(define F_TTVEL 40)     ;; 平滑速度 px/s
(define F_PREVDOWN 41)  ;; 上一拍触屏电平 1/0
(define F_FLV 42)       ;; 惯性速度 px/s
(define F_FLPOS 43)     ;; 惯性滚动浮点位置
(define F_FLTS 44)      ;; 惯性上一帧时间 ms
(define F_CACHE 45)     ;; 字形步进缓存（Table: 码点 → 宽度）
(define F_CACHE_PX 46)  ;; 缓存对应的字号 px
(define F_COUNT 47)

;; ---- 小工具 ---------------------------------------------------------------
(define elist (lambda () (cdr '(0))))
(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define is_on (lambda (v) (if (== v #f) #f (if (== v 0) #f #t))))

(define put
  (lambda (v i val)
    (set_item! v i val)
    #t))

;; 新建控件（默认：12px 字 / 行高 15 / 深色墨迹 / 滚动条圆角贴视口右缘）
(define new
  (lambda ()
    (define v (elist))
    (define i 0)
    (while (< i F_COUNT) {
      (push v 0)
      (set! i (+ i 1))
    })
    (put v F_BLOCKS (elist))
    (put v F_LINES (elist))
    (put v F_DIRTY 0)
    (put v F_OLDMAX 0)
    (put v F_OLDSCROLL 0)
    (put v F_PLAIN 0)
    (put v F_SRCTXT "")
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
    (put v F_KIN #f)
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

;; ---- 折行（控件内部职责；纯函数仅作内部实现）-----------------------------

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

;; 不能出现在行首的收尾标点（避头点）
(define is_tail
  (lambda (c)
    (cond ((== c 41) #t)     ; )
          ((== c 93) #t)     ; ]
          ((== c 125) #t)    ; }
          ((== c 44) #t)     ; ,
          ((== c 46) #t)     ; .
          ((== c 59) #t)     ; ;
          ((== c 58) #t)     ; :
          ((== c 33) #t)     ; !
          ((== c 63) #t)     ; ?
          ((== c 12289) #t)  ; 、
          ((== c 12290) #t)  ; 。
          ((== c 65292) #t)  ; ，
          ((== c 65294) #t)  ; ．
          ((== c 65307) #t)  ; ；
          ((== c 65306) #t)  ; ：
          ((== c 65281) #t)  ; ！
          ((== c 65311) #t)  ; ？
          ((== c 65289) #t)  ; ）
          ((== c 12301) #t)  ; 」
          ((== c 12299) #t)  ; 〉
          ((== c 12309) #t)  ; 】
          ((== c 8250) #t)   ; ›
          ((== c 8217) #t)   ; ’
          ((== c 8221) #t)   ; ”
          (else #f))))

;; 单行按像素宽度折行；kinsoku=#t 时避头点（必要时把前一字符一起带到下一行，
;; 且保证移动后仍不超过 maxw；若仍放不下则直接在标点前断行——绝不超宽）
(define wrap_one_px
  (lambda (line maxw measure kinsoku out)
    (define n (String.length line))
    (define i 0)
    (define start 0)
    (define w 0.0)
    (define cw 0.0)
    (define prevw 0.0)
    (define cp 0)
    (define prevcp 0)
    (define bp 0)
    (while (< i n) {
      (set! cp (String.charCodeAt i line))
      (set! cw (* 1.0 (measure cp)))
      (if (and (> (+ w cw) maxw) (> i start))
          {
            (set! bp i)
            (if (if kinsoku (is_tail cp) #f)
                (if (> (- i 1) start)
                    {
                      (set! prevcp (String.charCodeAt (- i 1) line))
                      (set! prevw (* 1.0 (measure prevcp)))
                      (if (<= (+ prevw cw) maxw)
                          (set! bp (- i 1))
                          #f)
                    }
                    #f)
                #f)
            (push out (String.slice line start bp))
            (set! start bp)
            (set! w 0.0)
            (set! i start)
          }
          {
            (set! w (+ w cw))
            (set! i (+ i 1))
          })
    })
    (if (< start n) (push out (String.slice line start n)) #f)
    (if (== n 0) (push out "") #f)
    out))

(define wrap_px
  (lambda (s maxw measure kinsoku)
    (define mw (if (< maxw 1) 1 maxw))
    (define hs (hard_lines (clean s)))
    (define n (length hs))
    (define i 0)
    (define out (elist))
    (while (< i n) {
      (wrap_one_px (get_item hs i) mw measure kinsoku out)
      (set! i (+ i 1))
    })
    out))

;; ---- 行记录 ---------------------------------------------------------------
(define make_line
  (lambda (text r g b)
    (cons text (cons r (cons g (cons b (elist)))))))

;; ---- 字形步进（控件内部统一度量，带缓存；字号变化自动失效）-----------------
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

;; ---- 重排（内容/宽度/字号/策略变化后由控件自己完成）----------------------

;; 未经重排的当前行表最大滚动位置
(define raw_max_scroll
  (lambda (v)
    (define m (- (* (length (get_item v F_LINES)) (get_item v F_LH))
                 (get_item v F_H)))
    (if (< m 0) 0 m)))

;; 标记需要重排：保留重排前的最大滚动位置与滚动位置（用于自动贴底/钳制）
(define mark_dirty
  (lambda (v)
    (if (== (get_item v F_DIRTY) 1)
        #t
        {
          (put v F_DIRTY 1)
          (put v F_OLDMAX (raw_max_scroll v))
          (put v F_OLDSCROLL (get_item v F_SCROLL))
          #t })))

;; 按当前块表与视口宽度重新折行，并据此校正滚动位置
(define ensure_layout
  (lambda (v)
    (define blocks #f)
    (define nb 0)
    (define bi 0)
    (define blk #f)
    (define text "")
    (define r 0)
    (define g 0)
    (define b 0)
    (define out #f)
    (define w 0)
    (define measure #f)
    (define kin #f)
    (define ls #f)
    (define ln 0)
    (define li 0)
    (define s1 "")
    (define newmax 0)
    (define oldmax 0)
    (define oldscroll 0)
    (define ns 0)
    (if (== (get_item v F_DIRTY) 1)
        {
          (set! blocks (get_item v F_BLOCKS))
          (set! nb (length blocks))
          (set! out (elist))
          (set! w (get_item v F_W))
          (set! kin (is_on (get_item v F_KIN)))
          (set! measure (lambda (cp) (char_width v cp)))
          (set! bi 0)
          (while (< bi nb) {
            (set! blk (get_item blocks bi))
            (set! text (get_item blk 0))
            (set! r (get_item blk 1))
            (set! g (get_item blk 2))
            (set! b (get_item blk 3))
            (if (== (String.length text) 0)
                (push out (make_line "" r g b))
                {
                  (set! ls (wrap_px text w measure kin))
                  (set! ln (length ls))
                  (set! li 0)
                  (while (< li ln) {
                    (set! s1 (get_item ls li))
                    (push out (make_line s1 r g b))
                    (set! li (+ li 1))
                  })
                })
            (set! bi (+ bi 1))
          })
          (put v F_LINES out)
          (set! newmax (raw_max_scroll v))
          (set! oldmax (get_item v F_OLDMAX))
          (set! oldscroll (get_item v F_OLDSCROLL))
          (if (and (is_on (get_item v F_AUTO)) (>= oldscroll oldmax))
              (set! ns newmax)
              (set! ns (if (< oldscroll 0) 0
                           (if (> oldscroll newmax) newmax oldscroll))))
          (put v F_SCROLL ns)
          (put v F_DIRTY 0)
        }
        #f)
    #t))

;; ---- 几何、样式与滚动配置 -------------------------------------------------

(define content_h
  (lambda (v)
    (ensure_layout v)
    (* (length (get_item v F_LINES)) (get_item v F_LH))))

(define max_scroll
  (lambda (v)
    (ensure_layout v)
    (raw_max_scroll v)))

(define visible_lines
  (lambda (v)
    (define lh (get_item v F_LH))
    (if (< lh 1) 1
        (max2 1 (Math.floor (/ (get_item v F_H) lh))))))

(define line_count
  (lambda (v)
    (ensure_layout v)
    (length (get_item v F_LINES))))

(define scroll
  (lambda (v)
    (ensure_layout v)
    (get_item v F_SCROLL)))

(define clamp_px
  (lambda (v px)
    (define p (Math.floor px))
    (define mx (max_scroll v))
    (if (< p 0) 0 (if (> p mx) mx p))))

;; 设置视口矩形（控件据此自动重排；保持滚动位置，自动贴底时若原在底部则继续贴底）
(define set_geom
  (lambda (v x y w h)
    (define nw (if (< w 1) 1 w))
    (define nh (if (< h 1) 1 h))
    (if (and (== x (get_item v F_X))
             (== y (get_item v F_Y))
             (== nw (get_item v F_W))
             (== nh (get_item v F_H)))
        #t
        {
          (mark_dirty v)
          (put v F_X x)
          (put v F_Y y)
          (put v F_W nw)
          (put v F_H nh)
          (ensure_layout v)
          #t })))

;; 设置字号/行高（内容按新字号度量重排）
(define set_font
  (lambda (v px lh)
    (define npx (if (< px 1) 1 px))
    (define nlh (if (< lh 1) 1 lh))
    (if (and (== npx (get_item v F_FPX)) (== nlh (get_item v F_LH)))
        #t
        {
          (mark_dirty v)
          (put v F_FPX npx)
          (put v F_LH nlh)
          (put v F_CACHE_PX -1)
          (ensure_layout v)
          #t })))

(define set_text_dy (lambda (v dy) (put v F_DY dy) #t))

(define set_color
  (lambda (v r g b)
    (if (if (== r (get_item v F_CR))
            (if (== g (get_item v F_CG)) (== b (get_item v F_CB)) #f)
            #f)
        #t
        {
          (mark_dirty v)
          (put v F_CR r)
          (put v F_CG g)
          (put v F_CB b)
          ;; 纯文本内容跟随默认文字色变化
          (if (if (== (get_item v F_PLAIN) 1)
                  (> (length (get_item v F_BLOCKS)) 0)
                  #f)
              {
                (set_item! (get_item (get_item v F_BLOCKS) 0) 1 r)
                (set_item! (get_item (get_item v F_BLOCKS) 0) 2 g)
                (set_item! (get_item (get_item v F_BLOCKS) 0) 3 b)
              }
              #f)
          (ensure_layout v)
          #t })))

(define set_bg (lambda (v r g b) (put v F_BG (cons r (cons g (cons b (elist))))) #t))
(define set_bg_none (lambda (v) (put v F_BG #f) #t))
(define set_auto_bottom (lambda (v on) (put v F_AUTO (if on #t #f)) #t))

(define set_kinsoku
  (lambda (v on)
    (define want (if on #t #f))
    (if (if (== want (get_item v F_KIN)) #t #f)
        #t
        {
          (mark_dirty v)
          (put v F_KIN want)
          (ensure_layout v)
          #t })))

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

;; ---- 内容设置（下游只提交内容，折行由控件负责）---------------------------

;; 设置纯文本 s（按当前视口宽度与字号自动折行；同串且布局未变时跳过重排）
(define set_text
  (lambda (v s)
    (if (if (== (get_item v F_PLAIN) 1)
            (if (== (get_item v F_DIRTY) 0)
                (String.equals s (get_item v F_SRCTXT))
                #f)
            #f)
        #t
        {
          (mark_dirty v)
          (put v F_BLOCKS
               (cons (make_line s (get_item v F_CR) (get_item v F_CG) (get_item v F_CB))
                     (elist)))
          (put v F_PLAIN 1)
          (put v F_SRCTXT s)
          (ensure_layout v)
          #t })))

;; 设置内容块列表：每项可为字符串（用默认色）或 (文本 r g b)
;; 每块独立自动折行（块内 '\n' 仍按硬换行处理）
(define set_blocks
  (lambda (v blocks)
    (define src (if (null? blocks) (elist) blocks))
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
    (mark_dirty v)
    (put v F_BLOCKS out)
    (put v F_PLAIN 0)
    (put v F_SRCTXT "")
    (ensure_layout v)
    #t))

(define clear
  (lambda (v)
    (mark_dirty v)
    (put v F_BLOCKS (elist))
    (put v F_PLAIN 0)
    (put v F_SRCTXT "")
    (ensure_layout v)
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

;; 清交互状态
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
    (define lines #f)
    (define n 0)
    (define sc 0)
    (define mx 0)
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
    (ensure_layout v)
    (set! lines (get_item v F_LINES))
    (set! n (length lines))
    (set! sc (get_item v F_SCROLL))
    (set! mx (raw_max_scroll v))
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
