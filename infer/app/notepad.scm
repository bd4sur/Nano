;@id=notepad
;@title=记事本
;@version=2026-12-10
;; ============================================================================
;; 记事本（Notepad）——灵机应用程序 · 基于宿主 C 文本编辑控件的纯文本编辑工具
;;
;; 定位：一个能真的打开、修改、保存任意文本文件的轻量便签/记事本。编辑动作不是
;; 在 Scheme 里重画光标与输入法，而是调用宿主现成的 C 文本输入控件：
;;
;;     (Ui.input_ascii 标题 初值)  : String | #null
;;
;; 它与鹦鹉笼/文件管理器用的 (Ui.input_with ...) 是同一种 INPUT 模态框（全键盘拼音、
;; 16 键九宫格、触屏软键盘、候选字、光标移动、滚动全部免费），额外把物理键盘的
;; 可打印 ASCII 直接送进缓冲区。输入框天然支持多行：
;;   · 短按 Enter 提交（九键组字时进入选字、全键盘组字时由拼音输入法消费）；
;;   · Ctrl+Enter 插入换行；
;;   · 长按 A/Esc 取消，页眉右侧「返回」放弃编辑。
;; 控件以阻塞方式借给 Scheme：编辑期间 App 的定时器暂停，宿主事件循环照常，
;; 提交/取消后 (Ui.input_ascii) 返回，App 的下一拍重绘自己的阅读页。
;;
;; 文件链路全部走 (native Fs)：
;;   · 「打开」= app/lib/filepicker.scm（不限扩展名；目录排前、点按进入/选取）；
;;   · 打开前先 (Fs.size) 判断，超过 FILE_MAX（8 KB）拒绝并提示；
;;   · 「保存」写回当前路径；没有路径时自动转「另存为」；
;;   · 「另存为」用 (Ui.input_ascii ...) 输入路径（默认 data/note.txt），父目录由
;;     Fs.write 自动创建；不强制扩展名，所以 .txt/.log/.md/.json 都能存。
;;     （input_ascii 与 input_with 是同一个 C 控件，区别只是物理键盘的可打印 ASCII
;;       直接上屏——浏览器里用 input_with 打不进字母，路径只能靠软键盘。）
;;
;; 交互：
;;   · 底部五枚按钮：打开 / 编辑 / 新建 / 保存 / 另存；
;;   · 点按正文 = 直接进入编辑器；上下拖动正文 = 逐像素滚动（鼠标滚轮也支持）；
;;   · 右上角「退出」与硬 A/ESC 走 app/lib/exit.scm 的统一确认框；
;;     退出前若当前有路径且有未保存修改，会静默落盘一次（没有路径则只能靠用户保存）。
;;
;; 限制：单文件 8 KB。C 控件文本缓冲区在 WASM/桌面为 16384 个 wchar_t，8 KB 的
;; UTF-8 文本（含中文）离上限还有充足余量。二进制文件不拦——按文本读入，画不出来的
;; 字符显示为缺字，但不会崩；保存时仍是同一份 UTF-8 字符串。
;;
;; 解释器约束（manual.md，逐条遵守）：
;;   · 算术/比较恒二参数，没有一元取负（写 (- 0 x)）；
;;   · / 与 mod 返回浮点，下标一律 Math.floor；
;;   · 无 let/list/cond 多表达式；define 一律 (define f (lambda ...))；
;;   · '() 是模块级静态槽，空表一律用 (cdr '(0)) 现造；
;;   · 只有 #f 为假（0 是真值），布尔判断不要写 (== x 1) 去当条件。
;; ============================================================================

(native Gfx)
(native Touch)
(native Fs)
(native String)
(native Math)
(native System)
(native Ui)
(import EX "app/lib/exit.scm")
(import FP "app/lib/filepicker.scm")
(import FSX "app/lib/fsx.scm")
(import BTN "app/lib/button.scm")

;; ---- 版面（boot 里按实际帧缓冲重算）--------------------------------------

(define SW 320)
(define SH 240)
(define HEAD_H 18)       ;; 页眉
(define STATUS_Y 20)     ;; 文件名/状态行（12px）
(define BODY_Y 34)       ;; 正文区顶
(define PAD_X 4)
(define LINE_H 15)       ;; 12px 抗锯齿字模行高
(define BODY_BOT 214)    ;; 正文区底（按钮条顶上方 4px）
(define BODY_H 180)
(define BODY_W 308)      ;; 正文折行宽（右边留出滚动条 4px）
(define BTN_Y 218)
(define BTN_H 18)
(define BTN_W 59)
(define BTN_GAP 4)
(define TICK_MS 60)
(define FILE_MAX 8192)   ;; 打开上限（字节）：8 KB

;; ---- 状态 ----------------------------------------------------------------

(define text "")             ;; 当前文档全文
(define lines (cdr '(0)))    ;; 折行后的显示行（relayout 重建）
(define layout_dirty 1)
(define cur_path "")         ;; 当前文件（资源根相对路径；"" = 新建未命名）
(define dirty 0)             ;; 有未保存修改
(define status "新建文档 · 点「编辑」开始输入")
(define ts 0)                ;; 定时器编号

;; 视口滚动（像素级；0 = 文档顶部）
(define scroll_px 0)
(define wheel_dy 0)
(define WHEEL_OK 0)

;; 触屏电平跟踪（正文拖动）
(define touch_prev 0)
(define drag_active 0)
(define drag_anchor 0)
(define press_y 0)
(define drag_moved 0)

;; 文件选择器结果
(define picked "")
(define pick_r 0)

;; ---- 折行/滚动小工具 -----------------------------------------------------

(define new_list (lambda () (cdr '(0))))
(define max0 (lambda (v) (if (< v 0) 0 v)))

(define max_scroll
  (lambda ()
    (max0 (- (* (length lines) LINE_H) BODY_H))))

(define clamp_scroll
  (lambda ()
    (if (< scroll_px 0) (set! scroll_px 0) #f)
    (if (> scroll_px (max_scroll)) (set! scroll_px (max_scroll)) #f)
    #t))

;; 把整篇文本按 BODY_W 折成显示行；显式换行单独成行。
;; 与旧便签同一算法，只把判宽换成 FSX.char_w（12px 半角 7 / 全角 12）。
(define relayout
  (lambda ()
    (define i 0)
    (define n 0)
    (define cp 0)
    (define cw 0)
    (define wrap_cur "")
    (define wrap_w 0)
    (set! lines (new_list))
    (set! wrap_cur "")
    (set! wrap_w 0)
    (set! i 0)
    (set! n (String.length text))
    (while (< i n)
      { (set! cp (String.charCodeAt i text))
        (if (== cp 10)
            { (push lines wrap_cur)
              (set! wrap_cur "")
              (set! wrap_w 0) }
            { (set! cw (FSX.char_w cp))
              (if (> (+ wrap_w cw) BODY_W)
                  { (push lines wrap_cur)
                    (set! wrap_cur "")
                    (set! wrap_w 0) }
                  #f)
              (set! wrap_cur (String.concat wrap_cur (String.charAt text i)))
              (set! wrap_w (+ wrap_w cw)) })
        (set! i (+ i 1)) })
    (push lines wrap_cur)
    (set! layout_dirty 0)
    (clamp_scroll)
    #t))

;; ---- 文件动作 ------------------------------------------------------------

(define set_dirty_status
  (lambda ()
    (set! dirty 1)
    (set! status "已修改 · 点「保存」或「另存」")))

(define write_to
  (lambda (p)
    (if (Fs.write p text)
        { (set! cur_path p)
          (set! dirty 0)
          (set! status (String.concat "已保存 " (FSX.leaf p)))
          (display "[notepad] save path=") (display p)
          (display " len=") (display (String.length text))
          (display " ok=1") (newline)
          #t }
        { (set! status (String.concat "保存失败 " (FSX.leaf p)))
          (display "[notepad] save path=") (display p)
          (display " ok=0") (newline)
          #f })))

(define do_save_as
  (lambda ()
    (define def (if (String.equals cur_path "") "data/note.txt" cur_path))
    (define p (Ui.input_ascii "另存为（输入路径）" def))
    (if (null? p)
        { (set! status "已取消另存为") }
        (if (== (String.length p) 0)
            { (set! status "路径为空，未保存") }
            (write_to p)))
    (draw_all)))

(define do_save
  (lambda ()
    (if (String.equals cur_path "")
        (do_save_as)
        { (write_to cur_path)
          (draw_all) })))

(define do_new
  (lambda ()
    (if (and (== dirty 1)
             (not (Ui.confirm "新建文档（放弃未保存的修改）" "")))
        { (set! status "已取消新建")
          (draw_all) }
        { (set! text "")
          (set! cur_path "")
          (set! dirty 0)
          (set! scroll_px 0)
          (set! layout_dirty 1)
          (relayout)
          (set! status "新建文档 · 点「编辑」开始输入")
          (draw_all) })))

(define open_path
  (lambda (p)
    (define sz 0)
    (define loaded "")
    (if (and (== dirty 1)
             (not (Ui.confirm "打开其它文件（放弃未保存的修改）" "")))
        { (set! status "已取消打开")
          (draw_all) }
        { (set! sz (Fs.size p))
          (if (null? sz)
              { (set! status (String.concat "打不开 " (FSX.leaf p)))
                (draw_all) }
              (if (> sz FILE_MAX)
                  { (set! status
                           (String.concat "文件过大（"
                             (String.concat (FSX.human_size sz)
                               (String.concat "）：上限 " (FSX.human_size FILE_MAX)))))
                    (display "[notepad] open path=") (display p)
                    (display " size=") (display sz)
                    (display " ok=0 reason=size") (newline)
                    (draw_all) }
                  { (set! loaded (Fs.read p))
                    (if (null? loaded)
                        { (set! status (String.concat "读取失败 " (FSX.leaf p)))
                          (draw_all) }
                        { (set! text loaded)
                          (set! cur_path p)
                          (set! dirty 0)
                          (set! scroll_px 0)
                          (set! layout_dirty 1)
                          (relayout)
                          (set! status
                                 (String.concat "已打开 "
                                   (String.concat (FSX.leaf p)
                                     (String.concat "（"
                                       (String.concat (FSX.human_size sz) "）")))))
                          (display "[notepad] open path=") (display p)
                          (display " size=") (display sz)
                          (display " ok=1") (newline)
                          (draw_all) }) })) })))

;; 宿主 C 文本输入控件：Enter 提交、Ctrl+Enter 换行、长按 Esc 取消。
(define do_edit
  (lambda ()
    (define title (if (String.equals cur_path "")
                      "编辑新文本"
                      (String.concat "编辑 " (FSX.leaf cur_path))))
    (define r (Ui.input_ascii title text))
    (if (null? r)
        { (set! status "已取消编辑")
          (display "[notepad] edit cancel") (newline) }
        (if (String.equals r text)
            { (set! status "内容未改变")
              (display "[notepad] edit same len=") (display (String.length r)) (newline) }
            { (set! text r)
              (set! layout_dirty 1)
              (set_dirty_status)
              (relayout)
              (display "[notepad] edit submit len=") (display (String.length r)) (newline) }))
    (draw_all)))

(define save_on_exit
  (lambda ()
    (if (and (== dirty 1) (> (String.length cur_path) 0))
        (Fs.write cur_path text)
        #f)))

;; ---- 文件选择器 ----------------------------------------------------------

(define start_picker
  (lambda ()
    { (FP.start "打开文件" "")
      (set_tick (FP.tick_ms))
      (set! status "选择要打开的文件…") }))

(define tick_picker
  (lambda ()
    (set! pick_r (FP.step))
    (if (== pick_r 1)
        { (set! picked (FP.result))
          (FP.reset)
          (set_tick TICK_MS)
          (open_path picked) }
        #f)
    (if (== pick_r 2)
        { (FP.reset)
          (set_tick TICK_MS)
          (set! status "已取消打开")
          (draw_all) }
        #f)
    #t))

;; ---- 绘制 ----------------------------------------------------------------

(define draw_status
  (lambda ()
    (define s (FSX.clip_text status (- SW 8)))
    (if (== dirty 1)
        (Gfx.draw_text s PAD_X STATUS_Y 232 196 126)
        (Gfx.draw_text s PAD_X STATUS_Y 150 162 178))
    #t))

(define draw_body
  (lambda ()
    (define first 0)
    (define y 0)
    (define i 0)
    (define track_h BODY_H)
    (define thumb_h BODY_H)
    (define thumb_y BODY_Y)
    (Gfx.set_clip PAD_X BODY_Y BODY_W BODY_H)
    (if (== (String.length text) 0)
        { (Gfx.draw_text "点「编辑」输入文字" PAD_X (+ BODY_Y 8) 120 132 148)
          (Gfx.draw_text "点「打开」选择文件（≤ 8 KB）" PAD_X (+ BODY_Y 28) 120 132 148) }
        { (set! first (Math.floor (/ scroll_px LINE_H)))
          (set! y (- BODY_Y (- scroll_px (* first LINE_H))))
          (set! i first)
          (while (and (< i (length lines)) (< y BODY_BOT))
            { (Gfx.draw_text (get_item lines i) PAD_X y 210 218 232)
              (set! y (+ y LINE_H))
              (set! i (+ i 1)) }) })
    (Gfx.reset_clip)
    ;; 滚动条（内容超过一屏时）
    (if (> (max_scroll) 0)
        { (set! thumb_h (Math.floor (/ (* BODY_H BODY_H)
                                      (* (length lines) LINE_H))))
          (if (< thumb_h 8) (set! thumb_h 8) #f)
          (set! thumb_y (+ BODY_Y
                           (Math.floor (/ (* scroll_px (- track_h thumb_h))
                                         (max_scroll)))))
          (Gfx.fill_rect (- SW 6) BODY_Y 2 BODY_H 30 36 46)
          (Gfx.fill_rect (- SW 6) thumb_y 2 thumb_h 96 120 154) }
        #f)
    #t))

(define draw_buttons
  (lambda ()
    (BTN.draw_state b_open (BTN.armed b_open))
    (BTN.draw_state b_edit (BTN.armed b_edit))
    (BTN.draw_state b_new (BTN.armed b_new))
    (BTN.draw_state b_save (BTN.armed b_save))
    (BTN.draw_state b_saveas (BTN.armed b_saveas))
    #t))

(define draw_all
  (lambda ()
    (if (== layout_dirty 1) (relayout) #f)
    (Gfx.fill_rect 0 0 SW SH 14 17 22)
    (Gfx.fill_rect 0 0 SW HEAD_H 30 38 52)
    (Gfx.draw_text (if (== dirty 1) "记事本 *" "记事本") PAD_X 3 235 240 245)
    (draw_status)
    (draw_body)
    (draw_buttons)
    (EX.draw_button)
    (Gfx.refresh)
    #t))

;; ---- 按钮与触屏 ----------------------------------------------------------

(define b_open (BTN.make "打开" 4 218 59 18))
(define b_edit (BTN.make "编辑" 67 218 59 18))
(define b_new (BTN.make "新建" 130 218 59 18))
(define b_save (BTN.make "保存" 193 218 59 18))
(define b_saveas (BTN.make "另存" 256 218 59 18))

(define style_btn
  (lambda (b)
    { (BTN.set_radius b 4)
      (BTN.set_bg b 34 46 62)
      (BTN.set_active_bg b 62 104 168)
      (BTN.set_text_color b 226 232 242)
      (BTN.set_border b 72 86 106)
      #t }))

(define layout
  (lambda ()
    (set! SW (Gfx.width))
    (set! SH (Gfx.height))
    (set! BODY_BOT (- (- SH 22) 4))
    (set! BODY_H (- BODY_BOT BODY_Y))
    (set! BODY_W (- SW 12))
    (set! BTN_Y (- SH 22))
    (set! BTN_W (Math.floor (/ (- (- SW 8) (* BTN_GAP 4)) 5)))
    (BTN.set_rect b_open PAD_X BTN_Y BTN_W BTN_H)
    (BTN.set_rect b_edit (+ PAD_X (+ BTN_W BTN_GAP)) BTN_Y BTN_W BTN_H)
    (BTN.set_rect b_new (+ PAD_X (* 2 (+ BTN_W BTN_GAP))) BTN_Y BTN_W BTN_H)
    (BTN.set_rect b_save (+ PAD_X (* 3 (+ BTN_W BTN_GAP))) BTN_Y BTN_W BTN_H)
    (BTN.set_rect b_saveas (+ PAD_X (* 4 (+ BTN_W BTN_GAP))) BTN_Y BTN_W BTN_H)
    (style_btn b_open)
    (style_btn b_edit)
    (style_btn b_new)
    (style_btn b_save)
    (style_btn b_saveas)
    #t))

(define handle_buttons
  (lambda ()
    (if (BTN.track b_open) (start_picker) #f)
    (if (BTN.track b_edit) (do_edit) #f)
    (if (BTN.track b_new) (do_new) #f)
    (if (BTN.track b_save) (do_save) #f)
    (if (BTN.track b_saveas) (do_save_as) #f)
    #t))

(define handle_touch
  (lambda ()
    (define down (if (Touch.is_pressed) 1 0))
    (define ty (Touch.y))
    (define d 0)
    (if (and (== down 1) (== touch_prev 0))
        { (set! press_y ty)
          (set! drag_moved 0)
          (if (and (>= ty BODY_Y) (< ty BODY_BOT))
              { (set! drag_active 1)
                (set! drag_anchor scroll_px) }
              (set! drag_active 0)) }
        #f)
    (if (and (== down 1) (== drag_active 1))
        { (set! d (Math.abs (- press_y ty)))
          (if (> d drag_moved) (set! drag_moved d) #f)
          (set! scroll_px (+ drag_anchor (- press_y ty)))
          (clamp_scroll) }
        #f)
    (if (and (== down 0) (== touch_prev 1))
        { (set! touch_prev 0)
          (if (and (== drag_active 1) (< drag_moved 8))
              (do_edit)
              #f)
          (set! drag_active 0) }
        (set! touch_prev down))
    #t))

(define handle_wheel
  (lambda ()
    (if (== WHEEL_OK 1)
        { (Touch.wheel_enable)
          (set! wheel_dy (Touch.wheel))
          (if (not (== wheel_dy 0))
              { (set! scroll_px (+ scroll_px wheel_dy))
                (clamp_scroll) }
              #f) }
        #f)
    #t))

;; ---- 主循环 --------------------------------------------------------------

(define set_tick
  (lambda (ms)
    (if (> ts 0) (System.clear_interval ts) #f)
    (set! ts (System.set_interval ms on_tick))
    #t))

(define on_tick
  (lambda ()
    (if (FP.active)
        { (if (== WHEEL_OK 1) (FP.set_wheel (Touch.wheel)) #f)
          (tick_picker) }
        { (EX.check)
          (handle_wheel)
          (handle_buttons)
          (handle_touch)
          (if (== layout_dirty 1) (relayout) #f)
          (draw_all) })
    #t))

;; ---- 启动 ----------------------------------------------------------------

(define boot
  (lambda ()
    { (Gfx.set_font 1)
      (layout)
      (relayout)
      (set! WHEEL_OK (if (Touch.wheel_available) 1 0))
      (if (== WHEEL_OK 1) (Touch.wheel_enable) #f)
      (display "[notepad] boot ") (display SW) (display "x") (display SH)
      (display " file_max=") (display FILE_MAX)
      (display " wheel=") (display WHEEL_OK) (newline)
      (EX.on_exit save_on_exit)
      (EX.install_with draw_all)
      (draw_all)
      (set! ts (System.set_interval TICK_MS on_tick)) }))

(boot)
