;@id=album
;@title=相册
;@version=2026-12-22
;; ============================================================================
;; 相册（Album）—— 灵机应用程序：图片浏览 / 相册
;;
;; 参考实现：infer/ui_app.c 的 STATE_ALBUM（C 版「相册」，键盘浏览 PLATFORM_ROOT_DIR/
;; image 下的图片）。本 App 是同一功能的 Scheme 重做，只针对 **WASM-GUI 目标**
;; （infer/build_wasm_gui.sh → infer/webgui/），并补齐触屏交互。
;;
;; 与 C 版的对应关系：
;;   · 目录         image/（相对业务资源根；(native Fs)/(native Gfx) 的同一套路径规则）
;;                  —— 被别的 App 拉起时改成「参数所指定图片所在的那个目录」，见 launch_open
;;   · 排序         枚举顺序（hal_fs 的 list_files 按名字升序；C 版 sort_strings 同序）
;;   · 键位         1=自动放映开关；2/4/5/7/8/←/0=上一张；3/6/Shift/9/Ctrl/→/Enter=下一张
;;                  （C 版的 NANO_KEY_* 逻辑键值，浏览器物理键盘经 (native Key) 忠实送达）
;;   · 自动放映     6000ms 一张，底部 2px 进度条（颜色同 C 版 0,170,255）
;;   · 退出         硬 A/ESC 与右上角「退出」按钮 → 宿主全局确认框（app/lib/exit.scm）
;;
;; 相对 C 版的改进（都写在这里，便于回看为什么不一样）：
;;   ① **等比缩放、居中留黑边**。C 版把图直接解到 SCREEN_WIDTH×SCREEN_HEIGHT
;;      （stbir_resize 拉伸到满屏，宽高比失真）；本版按 min(宽比, 高比) 缩放后居中，
;;      竖拍/超宽图不再被压扁。
;;   ② **触屏**：100% 时左右滑动切图；轻点画面左/右 1/4 切图、中间切换「沉浸模式」
;;      （隐藏上下工具条，照片满屏；再点一下恢复）。底栏自左向右：自动 / 缩小 / 放大 /
;;      100% / 实际尺寸，按下高亮、在同一按钮上松手才生效（拖出取消）。放大超过 100%
;;      后可用触屏拖动查看图片局部（平移，边界自动钳制）；双击放大/复位，
;;      点按后快速再按下并拖动（上拖放大、下拖缩小）为点拖缩放（时间阈值按物理时间）。
;;   ③ **不睡 3 秒列目录**。C 版进相册先画文件清单再 sleep_in_ms(3000)，是调试期产物；
;;      本版直接显示第一张，文件名/序号/原始分辨率常驻顶栏。
;;   ④ **空目录/坏图不再是死路**：目录为空时自动重扫（前 30 秒每 0.5 秒——WASM 的
;;      image/ 属 manifest 的 p2 后台挂载层，App 可能先于资源就绪启动；之后降到 2 秒）；
;;      单张图读不出来时画占位提示，仍可用上/下一张跳过。非空目录在前 30 秒每 5 秒
;;      静默比对一次条目数，后台挂载陆续到位时列表自增。
;;   ⑤ **像素不进解释器堆**：解码/缩放/缓存全在宿主侧（Gfx.draw_image 的 LRU，
;;      键 = 路径 + 目标尺寸）；Scheme 只拿到 image_size 的两个整数做排版。
;;   ⑥ **任意逻辑分辨率**：版面数值全部写在 320×240 设计坐标系里，运行时按
;;      RS = min(W/320, H/240) 等比映射到实际画布（详见下方「画布」注释）。
;;      320×240 上 RS = 1，版面与改动前逐像素一致。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数；`/` 与 `mod` 恒返回浮点
;; （下标一律 Math.floor）；无 let/list/map/append；cond 每子句只接受单个表达式；
;; 块内不 define；'() 是模块级静态槽（空表一律用 (cdr '(0)) 现造）。
;; ============================================================================

(native Gfx)
(native Fs)
(native App)
(native Key)
(native Touch)
(native String)
(native Math)
(native System)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC / 右上角按钮 → 全局退出确认

;; ---- 常量 ------------------------------------------------------------------

(define IMG_DIR "image")     ; 图片目录（相对业务资源根）
(define TICK_MS 33)          ; 空闲拍间隔（≈30Hz；静态查看省电）
(define FAST_TICK_MS 16)     ; 交互/动画拍间隔（≈60Hz，跟手与动效更顺滑）
(define AUTO_MS 6000)        ; 自动放映间隔（与 C 版一致）
(define ANIM_MS 200)         ; 横向翻页动效时长（ms，约 6 拍）
(define ZOOM_STEP 1.5)       ; 放大/缩小一档的倍率（相对 100% 适应尺寸）
(define ZOOM_MIN 0.05)       ; 缩放下限（相对 100%）
(define ZOOM_MAX 16.0)       ; 缩放上限（相对 100%）
(define DOUBLE_ZOOM 2.0)     ; 双击放大到的倍率（相对 100%）
(define ZOOM_DRAG_PX 120.0)  ; 点拖缩放：纵向拖动 120 设计 px 改变 2 倍
;; 手势时间阈值一律锚定物理时间（System.timestamp 毫秒），与 TICK_MS / 帧率无关。
(define TAP_WINDOW_MS 220)   ; 首次点按松手 → 第二次按下的最长间隔（双击/点拖窗口）
(define TAP_HOLD_MS 320)     ; 单次点按/双击第二下允许的最长按住时间
(define DOUBLE_TAP_DIST 44.0) ; 双击/点拖两次落点的最大间距（设计 px）
(define TAP2_DRAG_MIN 8.0)   ; 第二按后移动超过此值即判为点拖（不是双击）

;; ---- 画布：**任意逻辑分辨率适配**（320×240 设计坐标系 + 单一半等比缩放）------
;; 全部版面数值（工具条高度、按钮矩形、文字落点、手势阈值）都写在 **320×240 设计
;; 坐标系**里；启动时 (layout_init) 算一次映射并缓存在模块变量：
;;     PW/PH = 屏幕像素 = (Gfx.width)/(Gfx.height)
;;     RS    = min(PW/320, PH/240)
;;     SW/SH = 设计坐标下的屏宽/屏高 = PW/RS、PH/RS（4:3 上恒为 320×240）
;; 绘制一律走 sxi/syi/ssz/frect/dtxt 这些助手（吃设计坐标，内部换算屏幕像素），触摸
;; 坐标一律先除以 RS。于是：
;;   · **只做等比缩放**：按钮/圆点不会被拉扁；宽高比不是 4:3 的屏多出来的空间变成
;;     更宽（SW 变大）或更高（SH 变大）的照片区，上下工具条仍贴屏幕上/下沿；
;;   · 字号显式给 px（F12 = 12×RS，钳到字体系统的 8..48），不依赖宿主 (Gfx.set_font)
;;     的单例状态，也不跟随用户在设置里改的字号——照片版面必须跟缩放严格一致；
;;   · RS = 1 时所有助手都是恒等（取整）变换 ⇒ 320×240 上版面与改动前逐像素一致。
(define DW 320.0)            ; 设计基准宽
(define DH 240.0)            ; 设计基准高
(define PW (Gfx.width))      ; 屏幕像素宽
(define PH (Gfx.height))     ; 屏幕像素高
(define RS 1.0)              ; 设计 → 屏幕 等比缩放（layout_init 里算）
(define SW DW)               ; 设计坐标下的屏宽（4:3 上 = 320）
(define SH DH)               ; 设计坐标下的屏高（4:3 上 = 240）
(define F12 12)              ; 正文字号 = 设计 12px × RS
(define F16 16)              ; 大号字 = 设计 16px × RS（空态页大标题）
;; 顶栏 / 底栏高 = 正文字模**行高 × 1.6**（与文件管理器「顶栏 = 1.6 行高」同一口径）。
;; 行高由 (Gfx.font_info_px F12) 现算，再换算成设计 px（见 layout_init）：12px 字模行高
;; 15 → 24 设计 px；高分辨率下行高按 RS 放大、换算回来仍是 ~15 → 25（取整差异）。
;; 内部元素一律在栏内**垂直居中**：顶栏文字行顶 = floor((TOP_H − LH)/2)、心跳点圆心 =
;; 文字行中心、右上角「退出」按钮按 (TOP_H − 按钮高)/2 现算；底栏按钮在「底栏减进度条」
;; 的区域里居中，自动放映进度条仍贴屏底。
(define HEAD_K 1.6)          ; 顶栏/底栏高 = 行高 × HEAD_K
(define LH 15)               ; 正文字模行高（设计 px；layout_init 里按字体现算）
(define TOP_H 24)            ; 顶栏高（设计 px；= round(LH × 1.6)）
(define BAR_H 24)            ; 底栏高（设计 px；同上）
(define BTN_H 16)            ; 按钮高（设计 px）
(define PROG_H 2)            ; 自动放映进度条高（贴屏底）
(define BTN_Y 219)           ; 底栏按钮上沿（栏内垂直居中；layout_init 里算）
(define HEAD_TXT_Y 4)        ; 顶栏文字行顶 = floor((TOP_H − LH)/2)（layout_init 里算）
(define HB_Y 11)             ; 心跳点圆心 y = 顶栏文字行中心（layout_init 里算）

;; 文字下移补偿：本地库把 (Gfx.draw_text_px) 的 y 当「墨迹顶」（见 am_native_Gfx.c 的
;; native_text_top_gap，绘制端已扣掉字模的行顶空隙），而本 App 的标题/提示/按钮文字
;; 是按旧口径（y = 行顶）调的；不补回去，文字会比顶栏/按钮的中线高出一截。
;; 行顶空隙与字号成正比，而字号 ∝ RS，因此换算成**设计 px** 后是常数（12px 补 2、
;; 16px 补 1）。TXT_K = 当前正文字号 ÷ (12 × RS)：基准分辨率上为 1，仅在字号被钳在
;; 48px（RS > 4）时小于 1，此时文字相对版面变窄，字宽估算随之收紧。
(define TXT_K 1.0)
(define TXT_GAP 2)
(define TXT_GAP_L 1)

;; ---- 状态 ------------------------------------------------------------------

(define cur_dir IMG_DIR)     ; 当前浏览的目录（默认 image/；被拉起时 = 参数图片所在目录）
(define want "")             ; 拉起参数指定的文件名（reload 按它定位当前图片，用后清空）
(define names (cdr '(0)))    ; 过滤后的图片文件名表（升序，来自 Fs.list）
(define n 0)                 ; 图片数
(define dir_n -2)            ; 上次枚举的目录条目数（-2 = 尚未枚举；用于静默重扫比对）
(define dir_ok 0)            ; image/ 目录是否可枚举
(define idx 0)               ; 当前图片下标（0..n-1）
(define cur_name "")         ; 当前图片文件名
(define cur_path "")         ; 当前图片完整相对路径
(define cur_ok 0)            ; 当前图片头是否可读（0 = 坏图/非图片）
(define img_w 0)             ; 当前图片原始宽（Gfx.image_size 只读文件头）
(define img_h 0)             ; 当前图片原始高
(define dx 0) (define dy 0)  ; 当前图片在屏幕上的落点/尺寸（等比缩放后，设计 px）
(define dw 0) (define dh 0)
(define p_top 0)             ; 照片区上沿
(define p_h SH)              ; 照片区高度
(define eoff 0)              ; 居中版式（坏图占位/空态页）的竖直偏移（见 layout_photo）
(define MID_BASE 118)        ; 旧版面照片区中线（320×240 设计基准）：eoff 的参考点
(define chrome 1)            ; 1 = 显示上下工具条；0 = 沉浸模式（照片满屏）
(define zoom 1.0)            ; 缩放倍率（相对 100% 适应屏幕尺寸；=1 与原版一致）
(define pan_x 0.0)           ; 放大后的平移量（设计 px，相对居中位置；已钳到边界内）
(define pan_y 0.0)
(define pan_base_x 0.0)      ; 本次触屏拖动开始时的平移量（拖动用相对量）
(define pan_base_y 0.0)
;; 触屏点按/双击/点拖状态机（时间量均为 System.timestamp 物理毫秒）
(define tap_pending 0)       ; 1 = 首次点按已松手，等待窗口内是否来第二按
(define tap_due 0)           ; 单击动作到期时刻（ms）
(define tap_px 0) (define tap_py 0) ; 首次点按落点（判定双击间距 / 延迟单击动作）
(define tap2_active 0)       ; 1 = 第二次按下中（候选双击/点拖）
(define tap2_drag 0)         ; 1 = 第二按已拖动 → 点拖缩放模式
(define tap2_t0 0)           ; 第二次按下物理时刻（ms）
(define tdrag_base_z 1.0)    ; 点拖开始时的缩放倍率
(define tdrag_fx 0.5) (define tdrag_fy 0.5) ; 拖动起点在图像内的归一化位置（锚点）
(define t_press_ms 0)        ; 本次按下物理时刻（ms；判点按时长）
(define auto_on 0)           ; 自动放映（C 版初值也是关）
(define auto_due 0)          ; 下一次自动切图的时刻（ms）
(define dirty 1)             ; 需要整屏重绘（含工具条）
(define photo_dirty 0)       ; 只需要重绘照片区（拖动/缩放/继续动画时复用静态工具条）
(define cur_tick_ms TICK_MS) ; 当前定时器间隔（交互时切 16ms，静止切回 33ms）
(define last_pw -1)          ; 上一次画出的进度条像素宽（-1 = 未画）
;; 横向翻页动效：go 先保存旧页快照，再把当前状态切到新图，随后在 ANIM_MS 内把
;; 旧页与新页按方向并排平移（旧页滑出、新页滑入）。dirty/心跳等静态逻辑不变。
;; 触屏横向拖动是“跟手”模式：手指按住时按位移 1:1 平移当前页并拉入邻页，松手后
;; 越过阈值就从当前偏移继续滑到下一页，未过阈值则从当前偏移回弹回原页。
(define anim_active 0)       ; 1 = 动效进行中
(define anim_kind 1)         ; 1 = 翻页（旧页→当前页），2 = 松手回弹（当前页↔邻页）
(define anim_dir 1)          ; +1 下一张（旧页左滑），-1 上一张（旧页右滑）
(define anim_start 0)        ; 动效开始时刻（ms）
(define anim_p0 0.0)         ; 动效起始进度（0..1；跟手松手后从当前偏移接着走）
(define anim_dur ANIM_MS)    ; 本次动效时长（ms；随剩余距离缩放）
(define anim_old_name "")
(define anim_old_path "")
(define anim_old_ok 0)
(define anim_old_w 0)
(define anim_old_h 0)
(define anim_old_dx 0) (define anim_old_dy 0)
(define anim_old_dw 0) (define anim_old_dh 0)
;; 跟手拖动状态（当前页偏移 + 邻页快照）
(define drag_on 0)           ; 1 = 正在跟手拖动（或回弹动效持有邻页快照）
(define drag_dir 1)          ; +1 下一张，-1 上一张
(define drag_off 0.0)        ; 当前页横向偏移（设计 px，随手指变化）
(define drag_ready 0)        ; 1 = drag_t_* 的邻页快照有效
(define drag_t_name "")
(define drag_t_path "")
(define drag_t_ok 0)
(define drag_t_w 0)
(define drag_t_h 0)
(define drag_t_dx 0) (define drag_t_dy 0)
(define drag_t_dw 0) (define drag_t_dh 0)
;; fit_page 的临时结果（避免为一次版面计算分配列表）
(define fit_dx 0) (define fit_dy 0)
(define fit_dw 0) (define fit_dh 0)
(define t_down 0)            ; 上一拍的触屏电平
(define t_x0 0) (define t_y0 0) ; 本次按下的落点
(define t_start_btn 0)       ; 本次按下是否落在底部按钮上（是则松手不做滑动/轻点）
(define arm_btn -1)          ; 武装中的按钮（-1 无 / 0 自动 / 1 缩小 / 2 放大 / 3 100% / 4 实际尺寸）
(define empty_ctr 0)         ; 空目录重扫计数（15 拍 ≈ 0.5s）
(define rescan_ctr 0)        ; 后台挂载期静默重扫计数（150 拍 ≈ 5s）
(define stat_ctr 0)          ; 诊断行计数（60 拍 ≈ 2s）
(define hb 0)                ; 心跳计数（30 拍 ≈ 1s）
(define hb_on 0)             ; 心跳点的明/暗相
(define boot_ms 0)           ; 启动时刻（ms）
(define ts 0)                ; 定时器编号

;; ---- 小工具 ----------------------------------------------------------------

;; 造一个全新的空表（'() 是模块级静态槽，反复 push 会跨调用累积）
(define new_list (lambda () (cdr '(0))))

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

;; 动态切换主循环节拍：交互/动画期间 16ms（≈60Hz），静止回 33ms（省电）。
;; 用 System.clear_interval + set_interval 重建定时器；同一速率不重复重建。
(define set_tick_rate
  (lambda (ms)
    (if (not (== ms cur_tick_ms))
        { (System.clear_timeout ts)
          (set! cur_tick_ms ms)
          (set! ts (System.set_interval ms tick)) }
        #f)))

;; ---- 设计 → 屏幕 映射 ------------------------------------------------------
;; sxi/syi：取整版（fill_rect/fill_circle 等整型图元）；ssz：长度版，>0 时下限 1
;; 设计 px（否则缩放后 1px 的细节会整条消失），0 保持 0（fill_rect 的 w/h = 0
;; 语义是「不画」）。
(define sxi (lambda (x) (Math.round (* x RS))))
(define syi (lambda (y) (Math.round (* y RS))))
(define ssz (lambda (v) (if (<= v 0.0) 0 (max2 1 (Math.round (* v RS))))))

;; 触摸（屏幕像素）→ 设计坐标
(define tdx (lambda () (/ (+ 0.0 (Touch.x)) RS)))
(define tdy (lambda () (/ (+ 0.0 (Touch.y)) RS)))

;; ---- 绘制助手（一律吃设计坐标）--------------------------------------------
(define frect (lambda (x y w h r g b)
  (Gfx.fill_rect (sxi x) (syi y) (ssz w) (ssz h) r g b)))
(define dcircle (lambda (x y rad r g b)
  (Gfx.fill_circle (sxi x) (syi y) (ssz rad) r g b)))
;; 1 设计 px 描边：基准分辨率走整型 draw_rect（逐像素不变）；高分辨率上按 RS 加粗成
;; 四根细条，否则 960×720 上按钮边框只剩一根发丝宽
(define drect
  (lambda (x y w h r g b)
    (if (< RS 1.5)
        (Gfx.draw_rect (sxi x) (syi y) (ssz w) (ssz h) r g b)
        {
          (frect x y w 1 r g b)
          (frect x (- (+ y h) 1) w 1 r g b)
          (frect x y 1 h r g b)
          (frect (- (+ x w) 1) y 1 h r g b)
        })))
;; 文本：字号显式给 px（不吃 (Gfx.set_font) 的单例状态；px 系列还会自动做上面那条
;; 「墨迹顶」补偿，所以调用方仍按「y = 行顶」给坐标、另加 TXT_GAP）
(define dtxt (lambda (s x y r g b) (Gfx.draw_text_px F12 s (sxi x) (syi y) r g b)))
(define dtxt16 (lambda (s x y r g b) (Gfx.draw_text_px F16 s (sxi x) (syi y) r g b)))

;; 启动时算一次版面（RS / 设计屏尺寸 / 两档字号 / 文字补偿量 / 工具条高度）
(define layout_init
  (lambda ()
    (define fi #null)
    (set! RS (min2 (/ (+ 0.0 PW) DW) (/ (+ 0.0 PH) DH)))
    (if (< RS 0.1) (set! RS 0.1) #f)             ; 防御：退化分辨率也能画
    (set! SW (/ (+ 0.0 PW) RS))
    (set! SH (/ (+ 0.0 PH) RS))
    (set! F12 (clampv (Math.round (* 12.0 RS)) 8 48))
    (set! F16 (clampv (Math.round (* 16.0 RS)) 8 48))
    (set! TXT_K (/ (/ (+ 0.0 F12) 12.0) RS))
    (set! TXT_GAP (Math.round (* 2.0 TXT_K)))
    (set! TXT_GAP_L (Math.round (* 1.0 TXT_K)))
    ;; 行高 → 工具条高度（正文字模的行高，font_info_px 给的是屏幕 px，除以 RS 变设计 px）
    (set! fi (Gfx.font_info_px F12))
    (if (null? fi)
        (set! LH 15.0)                           ; 兜底：字体系统未就绪（12px 字模行高 15）
        (set! LH (/ (+ 0.0 (get_item fi 2)) RS)))
    (if (< LH 1.0) (set! LH 15.0) #f)
    (set! TOP_H (Math.round (* LH HEAD_K)))
    (set! BAR_H TOP_H)
    ;; 防御：底栏至少要装得下按钮 + 进度条 + 上下留白
    (if (< BAR_H (+ BTN_H (+ PROG_H 4))) (set! BAR_H (+ BTN_H (+ PROG_H 4))) #f)
    ;; 按钮在「底栏减去进度条」的区域里**垂直居中**（与顶栏对称；进度条仍贴屏底）
    (set! BTN_Y (- (- (- SH PROG_H) BTN_H)
                   (Math.floor (/ (- (- BAR_H PROG_H) BTN_H) 2))))
    (set! HEAD_TXT_Y (Math.floor (/ (- TOP_H LH) 2)))
    (if (< HEAD_TXT_Y 0) (set! HEAD_TXT_Y 0) #f)
    (set! HB_Y (+ HEAD_TXT_Y (Math.floor (/ LH 2))))
    (display "[album] layout screen=") (display PW) (display "x") (display PH)
    (display " rs=") (display (Math.to_fixed RS 3))
    (display " design=") (display (Math.round SW)) (display "x") (display (Math.round SH))
    (display " font=") (display F12) (display "/") (display F16)
    (display " line_h=") (display (Math.to_fixed LH 2))
    (display " top_h=") (display TOP_H)
    (display " bar_h=") (display BAR_H)
    (display " btn_h=") (display BTN_H) (newline)))

;; ---- 路径小工具（拉起参数是**宿主绝对路径**，不能用 fsx 的相对根口径）------

;; 最后一个 '/' 的下标；没有则 -1
(define last_slash
  (lambda (s)
    (define L (String.length s))
    (define i (- L 1))
    (define cut -1)
    (while (>= i 0)
      { (if (and (< cut 0) (== (String.charCodeAt i s) 47)) (set! cut i) #f)
        (set! i (- i 1)) })
    cut))

;; 所在目录："a/b/c.png" → "a/b"；"/c.png" → "/"（根）；"c.png" → "."（资源根）
(define dir_of
  (lambda (s)
    (define cut (last_slash s))
    (if (< cut 0)
        "."
        (if (== cut 0) "/" (String.slice s 0 cut)))))

;; 末段名字："a/b/c.png" → "c.png"
(define name_of
  (lambda (s)
    (define cut (last_slash s))
    (String.slice s (+ cut 1) (String.length s))))

;; 目录 + 文件名 → 路径（"/" 结尾不再补 '/'）
(define join_dir
  (lambda (d nm)
    (if (String.equals d "/")
        (String.concat "/" nm)
        (if (or (String.equals d ".") (== (String.length d) 0))
            nm
            (String.concat d (String.concat "/" nm))))))

;; 字符步进（12px 设计字模：半角 7px、全角 12px；与 app/lib/menu_list.scm 同口径）。
;; 高分辨率下字号 ∝ RS、1 设计 px = RS 屏幕 px，两者相抵 ⇒ 步进在设计坐标下不变；
;; 只有字号被钳在 48px 上限时才按 TXT_K 收缩（见「画布」注释）。
;; 取 ceil：宁可提前一个字符裁掉，也不让文字渗到右边那一列。
(define char_w (lambda (cp) (Math.ceil (* TXT_K (if (>= cp 11904) 12 7)))))  ; 11904 = 0x2E80

;; 一行文本的像素宽
(define text_w
  (lambda (s)
    (define nn (String.length s))
    (define k 0)
    (define w 0)
    (while (< k nn)
      { (set! w (+ w (char_w (String.charCodeAt k s))))
        (set! k (+ k 1)) })
    w))

;; 居中落点（x 坐标）
(define center_x
  (lambda (s)
    (define w (text_w s))
    (Math.floor (/ (- SW w) 2))))

;; 按像素宽裁剪（超出用 … 代替）——与 menu_list 的同名逻辑同口径
(define clip_text
  (lambda (s maxw)
    (define nn (String.length s))
    (define k 0)
    (define w 0)
    (define cw 0)
    (define stop 0)
    (define cut -1)
    (while (and (< k nn) (== stop 0))
      { (set! cw (char_w (String.charCodeAt k s)))
        (if (> (+ w cw) (- maxw 7))
            { (set! cut k) (set! stop 1) }
            { (set! w (+ w cw)) (set! k (+ k 1)) }) })
    (if (< cut 0) s
        (if (== cut 0) ""
            (String.concat (String.slice s 0 cut) "…")))))

;; 小写化（只用于扩展名判定；无 String.toLowerCase）
(define lower
  (lambda (s)
    (define nn (String.length s))
    (define k 0)
    (define cp 0)
    (define out "")
    (while (< k nn)
      { (set! cp (String.charCodeAt k s))
        (if (and (>= cp 65) (<= cp 90)) (set! cp (+ cp 32)) #f)
        (set! out (String.concat out (String.fromCharCode cp)))
        (set! k (+ k 1)) })
    out))

;; 是否是本 App 支持的图片扩展名（stb_image 能解码的常见格式）
;; 注意取**后 4 个**与**后 5 个**字符分别比对：.png/.jpg/... 是 4 字符、.jpeg 是 5 字符，
;; 只按固定窗口取 5 个字符会把 4 字符扩展名的前一个字符带进来（实测踩过）。
(define ext_ok
  (lambda (name)
    (define L (String.length name))
    (define s4 "")
    (define s5 "")
    (if (< L 4) #f
        { (set! s4 (lower (String.slice name (- L 4) L)))
          (set! s5 (if (< L 5) s4 (lower (String.slice name (- L 5) L))))
          (or (String.equals s4 ".png")
              (String.equals s4 ".jpg")
              (String.equals s4 ".bmp")
              (String.equals s4 ".gif")
              (String.equals s4 ".tga")
              (String.equals s5 ".jpeg")) })))

(define is_hidden (lambda (name) (String.equals (String.charAt name 0) ".")))

;; 顶栏的分辨率文本（坏图时为空）
(define dims_text
  (lambda ()
    (define a "")
    (define b "")
    (if (== cur_ok 1)
        { (set! a (String.atom_to_string img_w))
          (set! b (String.atom_to_string img_h))
          (String.concat a (String.concat "x" b)) }
        "")))

;; 底栏的序号文本（i/N）
(define idx_text
  (lambda ()
    (define a "")
    (define b "")
    (if (> n 0)
        { (set! a (String.atom_to_string (+ idx 1)))
          (set! b (String.atom_to_string n))
          (String.concat a (String.concat "/" b)) }
        "")))

;; ---- 目录枚举 --------------------------------------------------------------

;; 重新枚举**当前目录**（默认 image/；被拉起时是参数图片所在目录）：重建 names/n，
;; 并尽量把「当前文件」保持在原处。
;;   · 有拉起的定位请求（want）→ 优先选中它（不在列表里也挂进去，交给 open_current 试读）；
;;   · 首次调用（cur_name 为空）→ 选中第 0 张；
;;   · 后台挂载陆续到位（文件数变化）→ 当前文件仍在则原地下标不变，否则回第 0 张。
(define reload
  (lambda ()
    (define raw (Fs.list cur_dir))
    (define cnt 0)
    (define k 0)
    (define nm "")
    (define old cur_name)
    (define launched (if (> (String.length want) 0) 1 0))
    (define found -1)
    (set! anim_active 0)
    (set! drag_on 0)
    (set! drag_ready 0)
    (set! drag_off 0.0)
    (set! tap_pending 0)
    (set! tap2_active 0)
    (set! tap2_drag 0)
    (set! names (new_list))
    (set! n 0)
    ;; 注意用 list? 而不是 null? 判“枚举失败”：null? 对空表与 #null 都为真，
    ;; 空目录（合法的空表）会被误判成读不到目录（实测踩过）。
    (if (list? raw)
        { (set! dir_ok 1)
          (set! cnt (length raw))
          (set! dir_n cnt)
          (set! k 0)
          (while (< k cnt)
            { (set! nm (get_item raw k))
              (if (and (ext_ok nm) (not (is_hidden nm)))
                  { (push names nm) (set! n (+ n 1)) }
                  #f)
              (set! k (+ k 1)) }) }
        { (set! dir_ok 0) (set! dir_n -1) })
    ;; 定位当前图片
    (set! found -1)
    (if (== launched 1)
        { (set! k 0)
          (while (< k n)
            { (if (and (< found 0) (String.equals (get_item names k) want))
                  (set! found k)
                  #f)
              (set! k (+ k 1)) })
          ;; 目录枚举不出来 / 扩展名不在白名单 → 也把参数指定的文件挂进列表：
          ;; 由 open_current 去读文件头（读不出来就画坏图占位，仍可上/下一张）
          (if (< found 0)
              { (push names want)
                (set! n (+ n 1))
                (set! found (- n 1)) }
              #f)
          (set! want "") }
        (if (and (> n 0) (not (== (String.length old) 0)))
            { (set! k 0)
              (while (< k n)
                { (if (and (< found 0) (String.equals (get_item names k) old))
                      (set! found k)
                      #f)
                  (set! k (+ k 1)) }) }
            #f))
    (if (>= found 0) (set! idx found) (set! idx 0))
    ;; 当前文件变了 / 从未打开 / 上次是坏图 / 刚被拉起换目录 → 重新读文件头
    (if (> n 0)
        (if (or (== launched 1) (< found 0) (not (== cur_ok 1)))
            (open_current)
            (set! dirty 1))
        { (set! cur_ok 0)
          (set! cur_name "")
          (set! cur_path "")
          ;; 空目录也要算一次版面：eoff（空态页提示块的竖直偏移）与照片区都从它来
          (layout_photo) })
    #t))

;; 重新枚举并把当前图片的落点算一遍（坏图占位页也走这里，保证 chrome 切换正常）
(define open_current
  (lambda ()
    (define dims #null)
    (define nm "")
    (set! nm (get_item names idx))
    (set! cur_name nm)
    (set! cur_path (join_dir cur_dir nm))
    (set! dims (Gfx.image_size cur_path))
    (if (null? dims)
        { (set! cur_ok 0)
          (set! img_w 0)
          (set! img_h 0)
          (display "[album] unreadable ") (display cur_path) (newline) }
        { (set! img_w (get_item dims 0))
          (set! img_h (get_item dims 1))
          (set! cur_ok 1)
          (display "[album] open ") (display cur_path)
          (display " ") (display img_w) (display "x") (display img_h) (newline) })
    ;; 换图回到 100% 适应屏幕、居中（与常见相册一致；避免带着上一张的缩放/平移看新图）
    (set! zoom 1.0)
    (set! pan_x 0.0)
    (set! pan_y 0.0)
    (layout_photo)
    (set! dirty 1)
    (if (== auto_on 1) (set! auto_due (+ (System.timestamp) AUTO_MS)) #f)
    #t))

;; ---- 版式 ------------------------------------------------------------------

;; 按当前照片区把一张 (iw,ih) 的图等比缩放居中，结果放进 fit_*（坏图/空尺寸占满照片区）。
(define fit_page
  (lambda (iw ih)
    (define s 1.0)
    (if (and (> iw 0) (> ih 0))
        { (set! s (/ SW iw))
          (if (< (/ p_h ih) s) (set! s (/ p_h ih)) #f)
          (set! fit_dw (Math.floor (* iw s)))
          (set! fit_dh (Math.floor (* ih s)))
          (set! fit_dw (max2 1 (min2 SW fit_dw)))
          (set! fit_dh (max2 1 (min2 p_h fit_dh)))
          (set! fit_dx (Math.floor (/ (- SW fit_dw) 2)))
          (set! fit_dy (+ p_top (Math.floor (/ (- p_h fit_dh) 2)))) }
        { (set! fit_dx 0) (set! fit_dy p_top)
          (set! fit_dw SW) (set! fit_dh p_h) })
    #t))

;; 按「显示工具条 / 沉浸」计算照片区，再按 min(宽比, 高比) 等比缩放居中。
;; 照片区之外保持纯黑（上下工具条随后覆盖），因此竖拍/超宽图是黑边而非拉伸。
(define layout_photo
  (lambda ()
    (define mx 0.0)
    (define my 0.0)
    (if (== chrome 1)
        { (set! p_top TOP_H) (set! p_h (- (- SH TOP_H) BAR_H)) }
        { (set! p_top 0) (set! p_h SH) })
    ;; 坏图占位页与空态页的几行文字是按「照片区竖直中线」排的（旧版面中线 = 118）：
    ;; 更高的屏（如 480×480 → 设计 320×320）与更高的工具条（1.6 行高）都会挪动这条中线，
    ;; eoff 就是这段位移。
    (set! eoff (- (Math.floor (+ p_top (/ p_h 2))) MID_BASE))
    (if (== cur_ok 1)
        { (fit_page img_w img_h)
          ;; 在适应屏幕（100%）基础上乘缩放倍率；缩放为 1 时与旧版逐像素一致
          (set! dw (max2 1 (Math.floor (* fit_dw zoom))))
          (set! dh (max2 1 (Math.floor (* fit_dh zoom))))
          ;; 平移量按「放大后图片超出照片区的一半」钳位；未超出的轴居中不动
          (set! mx (if (> dw SW) (/ (- (+ 0.0 dw) SW) 2.0) 0.0))
          (set! my (if (> dh p_h) (/ (- (+ 0.0 dh) p_h) 2.0) 0.0))
          (set! pan_x (clampv pan_x (- 0.0 mx) mx))
          (set! pan_y (clampv pan_y (- 0.0 my) my))
          (set! dx (Math.floor (+ (/ (- (+ 0.0 SW) dw) 2.0) pan_x)))
          (set! dy (Math.floor (+ (+ (+ 0.0 p_top) (/ (- (+ 0.0 p_h) dh) 2.0)) pan_y))) }
        { (fit_page 0 0)
          (set! dx fit_dx)
          (set! dy fit_dy)
          (set! dw fit_dw)
          (set! dh fit_dh)
          (set! pan_x 0.0)
          (set! pan_y 0.0) })
    #t))

;; 适应屏幕（100%）时每源像素占多少设计 px（沉浸/工具条切换改变照片区时会变）
(define base_fit_scale
  (lambda ()
    (define s 1.0)
    (if (and (> img_w 0) (> img_h 0))
        { (set! s (/ SW img_w))
          (if (< (/ p_h img_h) s) (set! s (/ p_h img_h)) #f) }
        #f)
    s))

;; 缩放控制：100% = 适应屏幕（与原版一致）；“实际尺寸”= 1 源像素 = 1 屏幕像素
;; （设计坐标下 = 1/RS，因此相对 100% 的倍率 = 1/(RS × base_fit_scale)）。
(define zoom_set
  (lambda (z)
    (if (== cur_ok 1)
        { (set! zoom (clampv (+ 0.0 z) ZOOM_MIN ZOOM_MAX))
          (layout_photo)
          (set! dirty 1)
          (display "[album] zoom=") (display (Math.to_fixed zoom 2)) (newline) }
        #f)))

(define zoom_by
  (lambda (k)
    (if (== cur_ok 1) (zoom_set (* zoom k)) #f)))

(define zoom_100
  (lambda ()
    (if (== cur_ok 1)
        { (set! pan_x 0.0) (set! pan_y 0.0) (zoom_set 1.0) }
        #f)))

(define zoom_actual
  (lambda ()
    (if (and (== cur_ok 1) (> img_w 0) (> img_h 0))
        { (set! pan_x 0.0) (set! pan_y 0.0)
          (zoom_set (/ 1.0 (* RS (base_fit_scale)))) }
        #f)))

;; 以屏幕锚点 (ax,ay) 为中心缩放/平移：锚点对应的图像归一化坐标 (fx,fy) 在缩放后
;; 仍落在屏幕同一点 (ax,ay) 上（边界处由 layout_photo 钳制）。不写日志，供拖动逐帧调用。
(define zoom_apply_anchor
  (lambda (fx fy ax ay nz)
    (define cz 1.0)
    (define ndw 0.0)
    (define ndh 0.0)
    (define ncx 0.0)
    (define ncy 0.0)
    (if (and (== cur_ok 1) (> img_w 0) (> img_h 0))
        { (set! cz (clampv (+ 0.0 nz) ZOOM_MIN ZOOM_MAX))
          (fit_page img_w img_h)
          (set! ndw (max2 1 (Math.floor (* fit_dw cz))))
          (set! ndh (max2 1 (Math.floor (* fit_dh cz))))
          (set! ncx (/ (- (+ 0.0 SW) ndw) 2.0))
          (set! ncy (+ (+ 0.0 p_top) (/ (- (+ 0.0 p_h) ndh) 2.0)))
          (set! pan_x (- (- (+ 0.0 ax) (* fx ndw)) ncx))
          (set! pan_y (- (- (+ 0.0 ay) (* fy ndh)) ncy))
          (set! zoom cz)
          (layout_photo)
          (set! photo_dirty 1)
          #t }
        #f)))

;; 以当前画面中屏幕点 (ax,ay) 下的图像位置为锚点缩放到 nz（双击/按钮用，带日志）
(define zoom_around
  (lambda (ax ay nz)
    (define fx 0.5)
    (define fy 0.5)
    (if (and (== cur_ok 1) (> dw 0) (> dh 0))
        { (set! fx (clampv (/ (- (+ 0.0 ax) (+ 0.0 dx)) (+ 0.0 dw)) 0.0 1.0))
          (set! fy (clampv (/ (- (+ 0.0 ay) (+ 0.0 dy)) (+ 0.0 dh)) 0.0 1.0))
          (if (zoom_apply_anchor fx fy ax ay nz)
              { (display "[album] zoom=") (display (Math.to_fixed zoom 2)) (newline) }
              #f) }
        #f)))

;; 为跟手拖动准备「相邻页」的快照（不改当前下标/状态；只读文件头算排版）。
(define prep_drag
  (lambda (d)
    (define ti (+ idx d))
    (define nm "")
    (define path "")
    (define dims #null)
    (if (< ti 0) (set! ti (- n 1)) #f)
    (if (>= ti n) (set! ti 0) #f)
    (set! nm (get_item names ti))
    (set! path (join_dir cur_dir nm))
    (set! dims (Gfx.image_size path))
    (set! drag_t_name nm)
    (set! drag_t_path path)
    (if (null? dims)
        { (set! drag_t_ok 0)
          (set! drag_t_w 0)
          (set! drag_t_h 0)
          (fit_page 0 0) }
        { (set! drag_t_ok 1)
          (set! drag_t_w (get_item dims 0))
          (set! drag_t_h (get_item dims 1))
          (fit_page drag_t_w drag_t_h) })
    (if (== drag_t_ok 1)
        { (set! drag_t_dw (max2 1 (Math.floor (* fit_dw zoom))))
          (set! drag_t_dh (max2 1 (Math.floor (* fit_dh zoom))))
          (set! drag_t_dx (Math.floor (/ (- (+ 0.0 SW) drag_t_dw) 2.0)))
          (set! drag_t_dy (+ p_top (Math.floor (/ (- (+ 0.0 p_h) drag_t_dh) 2.0)))) }
        { (set! drag_t_dx fit_dx)
          (set! drag_t_dy fit_dy)
          (set! drag_t_dw fit_dw)
          (set! drag_t_dh fit_dh) })
    (set! drag_dir d)
    (set! drag_ready 1)
    #t))

;; ---- 横向翻页动效 ----------------------------------------------------------

;; 坏图占位页（支持横向偏移 off：翻页动效里旧/新页一起平移）
(define draw_broken_at
  (lambda (nm off)
    (define t1 "无法显示此图片")
    (define t2 "")
    (dtxt t1 (+ (center_x t1) off) (+ (+ 98 eoff) TXT_GAP) 255 140 120)
    (set! t2 (clip_text nm (- SW 40)))
    (dtxt t2 (+ (center_x t2) off) (+ (+ 118 eoff) TXT_GAP) 190 190 190)
    (set! t2 "左右滑动跳过")
    (dtxt t2 (+ (center_x t2) off) (+ (+ 148 eoff) TXT_GAP) 150 160 175)
    #t))

;; 在照片区内绘制缩放后的图：draw_image_region 只裁屏幕不裁照片区（工具条），
;; 图片垂直越界时会盖住顶/底栏；部分重绘不重画工具条，所以越界时按可见纵向范围
;; 裁源矩形再画，保证只落在照片区（横向由 draw_image_region 自己裁屏幕）。
(define draw_img_in_photo
  (lambda (path ow oh tx ty tw th)
    (define cy0 0)
    (define cy1 0)
    (define vy0 0)
    (define vy1 0)
    (define sy0 0)
    (define sh 0)
    (set! cy0 (syi p_top))
    (set! cy1 (+ cy0 (ssz p_h)))
    (if (and (>= ty cy0) (<= (+ ty th) cy1))
        (Gfx.draw_image_region path 0 0 ow oh tx ty tw th)
        { (set! vy0 (max2 ty cy0))
          (set! vy1 (min2 (+ ty th) cy1))
          (if (>= vy0 vy1)
              #t
              { (set! sy0 (Math.round (/ (* (- vy0 ty) (+ 0.0 oh)) (+ 0.0 th))))
                (set! sh (max2 1 (Math.round (/ (* (- vy1 vy0) (+ 0.0 oh)) (+ 0.0 th)))))
                (if (> (+ sy0 sh) oh) (set! sy0 (- oh sh)) #f)
                (if (< sy0 0) (set! sy0 0) #f)
                (Gfx.draw_image_region path 0 sy0 ow sh tx vy0 tw (- vy1 vy0)) }) })))

;; 在横向偏移 off（设计 px）处画一页：正常图走照片区裁剪绘制，坏图/读失败画占位页。
(define draw_page_at
  (lambda (nm path ok ow oh px py pw ph off)
    (if (== ok 1)
        (if (not (draw_img_in_photo path ow oh
                                    (sxi (+ px off)) (syi py) (ssz pw) (ssz ph)))
            (draw_broken_at nm off)
            #t)
        (draw_broken_at nm off))))

;; 把当前页（偏移 off_cur）与拖动目标邻页并排画一帧。e 为翻页进度 0..1：
;; 当前页偏移 -dir*e*SW，邻页偏移 dir*(1-e)*SW（与 go 动效的几何完全一致）。
(define draw_pair_e
  (lambda (e)
    (define off_cur (* (- 0 drag_dir) (* e SW)))
    (define off_tgt (* drag_dir (* (- 1.0 e) SW)))
    ;; 只重画照片区：顶栏/底栏保持上一帧（静态），避免每帧重画文字与按钮
    (frect 0 p_top SW p_h 0 0 0)
    (draw_page_at cur_name cur_path cur_ok img_w img_h
                  dx dy dw dh off_cur)
    (draw_page_at drag_t_name drag_t_path drag_t_ok drag_t_w drag_t_h
                  drag_t_dx drag_t_dy drag_t_dw drag_t_dh off_tgt)
    (if (and (== auto_on 1) (== chrome 1)) (draw_progress_bar) #f)
    (Gfx.refresh)
    #t))

;; 手指按住拖动中的一帧：直接按当前 drag_off（1:1 跟手）换算进度绘制。
(define draw_drag_live
  (lambda ()
    (define e (/ (* (- 0 drag_off) drag_dir) SW))
    (if (< e 0) (set! e 0) #f)
    (if (> e 1) (set! e 1) #f)
    (draw_pair_e e)))

;; 动效中的一帧：
;;   kind 1 = 翻页（旧页滑出 + 当前页滑入），从 anim_p0 缓出到 1；
;;   kind 2 = 松手回弹（当前页回中 + 邻页退回另一侧），从 anim_p0 缓出到 0。
;; 缓出三次：factor = 1-(1-u)^3，起手快、临近落位慢。
(define draw_anim
  (lambda ()
    (define el (- (System.timestamp) anim_start))
    (define dur anim_dur)
    (define u 0.0)
    (define q 0.0)
    (define mv 0.0)
    (define e 0.0)
    (define old_off 0.0)
    (define new_off 0.0)
    (if (< el 0) (set! el 0) #f)
    (if (< dur 1) (set! dur 1) #f)
    (if (> el dur) (set! el dur) #f)
    (set! u (/ (+ 0.0 el) dur))
    (set! q (- 1.0 u))
    (set! mv (- 1.0 (* q (* q q))))
    (if (== anim_kind 2)
        { (set! e (* anim_p0 (- 1.0 mv)))
          (draw_pair_e e) }
        { (set! e (+ anim_p0 (* (- 1.0 anim_p0) mv)))
          (set! old_off (* (- 0 anim_dir) (* e SW)))
          (set! new_off (* anim_dir (* (- 1.0 e) SW)))
          (frect 0 p_top SW p_h 0 0 0)
          (draw_page_at anim_old_name anim_old_path anim_old_ok
                        anim_old_w anim_old_h
                        anim_old_dx anim_old_dy anim_old_dw anim_old_dh old_off)
          (draw_page_at cur_name cur_path cur_ok img_w img_h
                        dx dy dw dh new_off)
          (if (and (== auto_on 1) (== chrome 1)) (draw_progress_bar) #f)
          (Gfx.refresh) })
    #t))

;; ---- 图片切换 / 自动放映 ---------------------------------------------------

;; 相对切换（d = ±1；只有上/下一张两处调用，故直接回绕，不用 mod）。
;; 先保存旧页快照，open_current 切到新页后再启动横向滑动动效（只有一张图时不播）。
;; p0 = 起始进度（跟手拖动松手时传入当前偏移比例，从该处继续滑到 1，不跳回起点）。
(define go_from
  (lambda (d p0)
    (if (> n 0)
        { (set! anim_old_name cur_name)
          (set! anim_old_path cur_path)
          (set! anim_old_ok cur_ok)
          (set! anim_old_w img_w)
          (set! anim_old_h img_h)
          (set! anim_old_dx dx)
          (set! anim_old_dy dy)
          (set! anim_old_dw dw)
          (set! anim_old_dh dh)
          (set! idx (+ idx d))
          (if (< idx 0) (set! idx (- n 1)) #f)
          (if (>= idx n) (set! idx 0) #f)
          (open_current)
          (set! drag_on 0)
          (set! drag_ready 0)
          (set! drag_off 0.0)
          (set! tap_pending 0)
          (set! tap2_active 0)
          (set! tap2_drag 0)
          (if (> n 1)
              { (set! anim_kind 1)
                (set! anim_dir d)
                (set! anim_p0 (clampv (+ 0.0 p0) 0.0 1.0))
                (set! anim_dur (max2 70 (Math.round (* ANIM_MS (- 1.0 anim_p0)))))
                (set! anim_start (System.timestamp))
                (set! anim_active 1) }
              (set! anim_active 0))
          (display "[album] idx=") (display (+ idx 1))
          (display "/") (display n) (newline) }
        #f)))

(define go (lambda (d) (go_from d 0.0)))

(define toggle_auto
  (lambda ()
    { (if (== auto_on 1) (set! auto_on 0) (set! auto_on 1))
      (set! auto_due (+ (System.timestamp) AUTO_MS))
      (set! last_pw -1)
      (set! dirty 1)
      (display "[album] auto=") (display auto_on) (newline) }))

;; 沉浸模式开关（隐藏/显示上下工具条）
(define set_chrome
  (lambda (v)
    { (set! anim_active 0)
      (set! drag_on 0)
      (set! drag_ready 0)
      (set! drag_off 0.0)
      (set! tap_pending 0)
      (set! tap2_active 0)
      (set! tap2_drag 0)
      (set! chrome v)
      (layout_photo)
      (set! last_pw -1)
      (set! dirty 1) }))

;; 自动放映到点就下一张（go 内部会重置 auto_due）
(define step_auto
  (lambda ()
    (if (>= (System.timestamp) auto_due)
        (go 1)
        #f)))

;; 进度条像素宽：本张已停留 / AUTO_MS × 屏宽
(define progress_w
  (lambda ()
    (define el 0)
    (define w 0)
    (if (== auto_on 0) 0
        { (set! el (- (System.timestamp) (- auto_due AUTO_MS)))
          (if (< el 0) (set! el 0) #f)
          (if (> el AUTO_MS) (set! el AUTO_MS) #f)
          (set! w (Math.floor (/ (* el SW) AUTO_MS)))
          (max2 0 (min2 SW w)) })))

;; ---- 绘制：基础件 ----------------------------------------------------------

;; 「存活心跳」：标题右侧的小圆点（亮/暗两相，约 1s 交替）。
;; 除了视觉上表示 App 在跑，它还是**静态画面下的周期刷新源**——宿主回归台与
;; 浏览器回归都以「帧缓冲刷新次数」判断 App 是否还活着（纯静态页会被误判为卡死）。
;; 沉浸模式下不画（那时光标区归照片），因此也不产生心跳刷新。
(define paint_hb
  (lambda ()
    (if (== hb_on 1)
        (dcircle 47 HB_Y 2 0 170 255)
        (dcircle 47 HB_Y 2 0 66 100))
    #t))

;; 右上角「退出」按钮：在顶栏内垂直居中（(EX.draw_button) 默认贴顶 y=2，顶栏长高后会偏上）。
;; EX 的几何是屏幕像素（46×16 设计基准 × k），所以这里按屏幕像素算中心。
(define draw_exit_btn
  (lambda ()
    (EX.draw_button_at (EX.bx) (Math.round (/ (- (* TOP_H RS) EX.btn_h) 2)))))

;; 一枚底部按钮（按下态换亮色；arm_btn 命中同一按钮才高亮）
(define draw_btn
  (lambda (x y w h label id)
    (define pressed 0)
    (if (and (== t_down 1) (== arm_btn id)) (set! pressed 1) #f)
    (if (== pressed 1)
        (frect x y w h 62 100 148)
        (frect x y w h 46 55 74))
    (drect x y w h 92 104 130)
    (dtxt label
          (+ x (Math.floor (/ (- w (text_w label)) 2)))
          (+ (+ y 1) TXT_GAP)
          226 232 242)
    #t))

;; 顶栏：标题 / 心跳点 / 当前文件名 / 原始分辨率（退出按钮由 draw_all 统一画）
(define draw_top
  (lambda ()
    (define dt "")
    (define dt_l 0)
    (define dt_x 0)
    (define name_max 0)              ; 文件名可用宽（设计 px；下面的公式在 320×240 上 = 210）
    (define ex_bw 0)
    (frect 0 0 SW TOP_H 30 36 46)
    (dtxt "相册" 6 (+ HEAD_TXT_Y TXT_GAP) 150 210 255)
    (paint_hb)
    ;; 「退出」按钮的几何由 app/lib/exit.scm 按屏幕像素算（46×16 设计基准 × k），
    ;; 这里换算回设计 px 参与右对齐（别写死 40，按钮加宽过——见 doc/AGENTS.md
    ;; 2026-11-15（五））
    (set! ex_bw (/ (+ 0.0 EX.btn_w) RS))
    (set! name_max (- (- (- SW ex_bw) 58) 6))
    (if (== cur_ok 1)
        { (set! dt (dims_text))
          (set! dt_l (text_w dt))
          (set! dt_x (- (- (- SW (+ ex_bw 4)) dt_l) 6))
          (dtxt dt dt_x (+ HEAD_TXT_Y TXT_GAP) 118 136 158)
          (set! name_max (- (- dt_x 58) 8)) }
        #f)
    (if (> name_max 30)
        (dtxt (clip_text cur_name name_max) 58 (+ HEAD_TXT_Y TXT_GAP) 176 192 212)
        #f)
    #t))

;; 底栏：自动（最左）+ 缩小 / 放大 / 100% / 实际尺寸 + 序号 + 自动放映进度条
(define draw_bottom
  (lambda ()
    (define bt "")
    (frect 0 (- SH BAR_H) SW BAR_H 24 28 38)
    (if (== auto_on 1)
        (draw_btn 4 BTN_Y 52 BTN_H "自动 开" 0)
        (draw_btn 4 BTN_Y 52 BTN_H "自动 关" 0))
    (draw_btn 60 BTN_Y 38 BTN_H "缩小" 1)
    (draw_btn 102 BTN_Y 38 BTN_H "放大" 2)
    (draw_btn 144 BTN_Y 40 BTN_H "100%" 3)
    (draw_btn 188 BTN_Y 56 BTN_H "实际尺寸" 4)
    (set! bt (idx_text))
    ;; 序号文本右对齐到屏宽 − 8（320 宽时右缘 = 312）
    (dtxt bt (- (- SW 8) (text_w bt)) (+ BTN_Y TXT_GAP) 150 165 185)
    (if (== auto_on 1) (draw_progress_bar) #f)
    #t))

;; 进度条（底栏最下面 2px；track 深、已过部分青色，颜色同 C 版 0,170,255）
(define draw_progress_bar
  (lambda ()
    (define pw (progress_w))
    (frect 0 (- SH PROG_H) SW PROG_H 20 24 32)
    (if (> pw 0) (frect 0 (- SH PROG_H) pw PROG_H 0 170 255) #f)
    (set! last_pw pw)
    #t))

;; 只重画进度条（自动放映时的逐拍刷新：脏区只有 320x2，代价可忽略）
(define paint_progress
  (lambda ()
    (define pw (progress_w))
    (if (not (== pw last_pw))
        { (frect 0 (- SH PROG_H) SW PROG_H 20 24 32)
          (if (> pw 0) (frect 0 (- SH PROG_H) pw PROG_H 0 170 255) #f)
          (set! last_pw pw)
          (Gfx.refresh) }
        #f)))

;; 坏图占位（文件头都读不出来时；仍可用上/下一张跳过）
(define draw_broken
  (lambda ()
    (draw_broken_at cur_name 0)))

;; 主图绘制：100% 居中时沿用 draw_image（LRU 缩放缓存，与原版一致）；
;; 放大/缩小后改用 draw_image_region（支持负坐标与屏幕裁剪，可平移查看局部）。
(define draw_main_image
  (lambda ()
    (if (== cur_ok 1)
        (if (and (< (Math.abs (- zoom 1.0)) 0.001)
                 (< (Math.abs pan_x) 0.01)
                 (< (Math.abs pan_y) 0.01))
            (Gfx.draw_image cur_path (sxi dx) (syi dy) (ssz dw) (ssz dh))
            (draw_img_in_photo cur_path img_w img_h
                               (sxi dx) (syi dy) (ssz dw) (ssz dh)))
        #f)))

;; 只重绘照片区（平移/点拖缩放等连续交互帧）：工具条、文字、按钮全部复用上一帧
(define draw_photo_only
  (lambda ()
    (frect 0 p_top SW p_h 0 0 0)
    (if (== cur_ok 1)
        (if (not (draw_main_image))
            (draw_broken)
            #f)
        (draw_broken))
    (if (and (== auto_on 1) (== chrome 1)) (draw_progress_bar) #f)
    (Gfx.refresh)
    (set! photo_dirty 0)
    #t))

;; 整屏重绘（照片 + 工具条）；沉浸模式下顺带撤掉宿主的退出按钮热区
(define draw_all
  (lambda ()
    ;; 纯黑打底只覆盖照片区；工具条区域由 draw_top/draw_bottom 整块覆盖
    (frect 0 p_top SW p_h 0 0 0)
    (if (== cur_ok 1)
        (if (not (draw_main_image))
            (draw_broken)
            #f)
        (draw_broken))
    (if (== chrome 1)
        { (draw_top) (draw_bottom) (draw_exit_btn) }
        (App.set_exit_button 0 0 0 0))
    (Gfx.refresh)
    (set! dirty 0)
    (set! photo_dirty 0)
    #t))

;; 空目录 / 目录尚未挂载（WASM 的 image/ 是 p2 后台层，App 可能先启动）
(define draw_empty
  (lambda ()
    (define l1 "")
    (define l2 "")
    (define l3 "正在自动检测…（会自动重试，按 R 立即重扫）")
    (frect 0 0 SW SH 14 17 22)
    (frect 0 0 SW TOP_H 30 36 46)
    (dtxt "相册" 6 (+ HEAD_TXT_Y TXT_GAP) 150 210 255)
    (draw_exit_btn)
    (dtxt16 "相册" (center_x "相册") (+ (+ 62 eoff) TXT_GAP_L) 235 240 245)
    (if (== dir_ok 1)
        (set! l1 "图片目录为空")
        (set! l1 "读不到图片目录（资源可能仍在载入）"))
    ;; 目录名随拉起参数变（默认 image/，被拉起时是图片所在目录）
    (set! l2 (clip_text (String.concat "当前目录：" cur_dir) (- SW 20)))
    (dtxt l1 (center_x l1) (+ (+ 110 eoff) TXT_GAP) 220 226 236)
    (dtxt l2 (center_x l2) (+ (+ 132 eoff) TXT_GAP) 170 182 200)
    (dtxt l3 (center_x l3) (+ (+ 158 eoff) TXT_GAP) 130 144 164)
    (Gfx.refresh)
    #t))

;; ---- 输入：键盘 ------------------------------------------------------------
;; 键码是 hal_key.h 的物理逻辑键值（浏览器里可打印字符 = ASCII）：
;;   '1'=49 自动；'2''4''5''7''8'=50/52/53/55/56、←=3、'0'=48 → 上一张；
;;   '3''6''9'=51/54/57、Shift=7、Ctrl=5、→=4、Enter=13 → 下一张；R=82/114 重扫。

(define is_prev_key
  (lambda (k)
    (or (== k 50) (== k 52) (== k 53) (== k 55) (== k 56) (== k 3) (== k 48))))

(define is_next_key
  (lambda (k)
    (or (== k 51) (== k 54) (== k 7) (== k 57) (== k 5) (== k 4) (== k 13))))

;; 手动重扫（R 键）：目录里换了图 / 外部删了文件时用
(define rescan_now
  (lambda ()
    { (reload)
      (if (> n 0)
          (draw_all)
          (draw_empty))
      (display "[album] rescan n=") (display n) (newline) }))

(define key_action
  (lambda (k)
    (if (> n 0)
        (if (or (== k 82) (== k 114)) (rescan_now)
            (if (== k 49) (toggle_auto)
                (if (is_prev_key k) (go -1)
                    (if (is_next_key k) (go 1) #f))))
        (if (or (== k 82) (== k 114)) (rescan_now) #f))))

;; 取空按下沿队列（一拍内可能积压多个键）
(define drain_keys
  (lambda ()
    (define k 0)
    (set! k (Key.take_press))
    (while (not (== k 0))
      { (key_action k)
        (set! k (Key.take_press)) })))

;; ---- 输入：触屏 ------------------------------------------------------------

;; 底部按钮命中（0=自动 / 1=缩小 / 2=放大 / 3=100% / 4=实际尺寸；未命中 -1）
(define hit_btn
  (lambda (px py)
    (if (== chrome 0) -1
        (if (and (>= py BTN_Y) (< py (+ BTN_Y BTN_H)))
            (if (and (>= px 4) (< px 56)) 0
                (if (and (>= px 60) (< px 98)) 1
                    (if (and (>= px 102) (< px 140)) 2
                        (if (and (>= px 144) (< px 184)) 3
                            (if (and (>= px 188) (< px 244)) 4 -1)))))
            -1))))

;; 触点是否落在照片区（顶栏/底栏不算；沉浸模式下就是全屏）
(define in_photo
  (lambda (px py)
    (and (>= py p_top) (< py (+ p_top p_h)))))

;; 单击动作（延迟到双击窗口结束仍无第二按才执行；左右 1/4 切图、中间切沉浸）
(define do_tap_action
  (lambda (px py)
    (if (in_photo px py)
        (if (== chrome 0)
            (set_chrome 1)
            (if (< px (/ SW 4)) (go -1)
                (if (> px (/ (* SW 3) 4)) (go 1)
                    (set_chrome 0))))
        #f)))

;; 结算挂起的单击（先清标志再执行动作，动作里调用 go/set_chrome 不会再重入）
(define flush_pending_tap
  (lambda ()
    (if (== tap_pending 1)
        { (set! tap_pending 0)
          (do_tap_action tap_px tap_py) }
        #f)))

;; 登记一次待判定的单击（tap_due 锚定物理时间 System.timestamp）
(define arm_pending_tap
  (lambda (px py now)
    { (set! tap_pending 1)
      (set! tap_px px)
      (set! tap_py py)
      (set! tap_due (+ now TAP_WINDOW_MS)) }))

;; 双击：以点击位置为缩放中心，未放大则放大到 DOUBLE_ZOOM，已放大则回到 100%。
(define do_double_tap
  (lambda (px py)
    (if (== cur_ok 1)
        (if (> zoom 1.0001)
            (zoom_around px py 1.0)
            (zoom_around px py DOUBLE_ZOOM))
        #f)))

;; 触屏状态机：按下（武装按钮 / 记落点）→ 按住（拖出按钮即取消）→ 松手（按钮动作 /
;; 横向滑动 / 轻点）。全部用「电平 + 落点」判定，不消费 take_press/take_release，
;; 因此与 (EX.check) 的按钮判定互不干扰。
;; 点按手势扩展：单击动作延迟到双击窗口（物理时间）结束再执行；窗口内快速
;; 第二次按下后若移动则进入「点拖缩放」（上拖放大、下拖缩小），未移动直接松手
;; 则判定为双击放大/复位。时间判定全部使用 System.timestamp，与帧长无关。
(define handle_touch
  (lambda ()
    (define p 0)
    (define x 0)
    (define y 0)
    (define now 0)
    (define ddx 0)
    (define ddy 0)
    (define adx 0)
    (define ady 0)
    (define d 0)
    (define p0 0.0)
    (define b -1)
    (set! p (if (Touch.is_pressed) 1 0))
    ;; 触点先换算到设计坐标：下面所有落点/按钮/手势判定都用设计 px，与版面同一套
    (set! x (Math.round (tdx)))
    (set! y (Math.round (tdy)))
    ;; 所有时间阈值锚定物理时间（ms），不按拍数计数 ⇒ 帧率变化不改手势判定
    (set! now (System.timestamp))
    ;; 挂起的单击到期且没有第二按 → 结算为单击动作
    (if (and (== tap_pending 1) (== tap2_active 0) (== p 0) (>= now tap_due))
        (flush_pending_tap)
        #f)
    ;; 按下沿：新触摸立即接管（取消尚未结束的翻页/回弹动效，从当前页重新开始跟手）
    (if (and (== p 1) (== t_down 0))
        { (set! t_x0 x)
          (set! t_y0 y)
          (set! t_press_ms now)
          (set! pan_base_x pan_x)
          (set! pan_base_y pan_y)
          (set! anim_active 0)
          (set! drag_on 0)
          (set! drag_ready 0)
          (set! drag_off 0.0)
          (if (and (== tap_pending 1)
                   (<= now tap_due)
                   (== cur_ok 1)
                   (in_photo x y)
                   (<= (Math.abs (- x tap_px)) DOUBLE_TAP_DIST)
                   (<= (Math.abs (- y tap_py)) DOUBLE_TAP_DIST))
              ;; 双击/点拖窗口内的第二次按下：先看后续是拖动还是直接松手
              { (set! tap_pending 0)
                (set! tap2_active 1)
                (set! tap2_drag 0)
                (set! tap2_t0 now)
                (set! arm_btn -1)
                (set! t_start_btn 0) }
              { ;; 不是同一位置的第二按：若还有挂起单击立即结算，再开始普通按下
                (if (== tap_pending 1) (flush_pending_tap) #f)
                (set! tap2_active 0)
                (set! tap2_drag 0)
                (set! arm_btn (hit_btn x y))
                (set! t_start_btn (if (>= arm_btn 0) 1 0)) })
          (set! dirty 1) }
        #f)
    ;; 按住：拖出按钮即取消武装；第二按判双击/点拖；放大态拖动平移；否则横向翻页跟手
    (if (and (== p 1) (== t_down 1))
        { (if (== tap2_active 1)
              { (set! ddx (- x t_x0))
                (set! ddy (- y t_y0))
                (set! adx (Math.abs ddx))
                (set! ady (Math.abs ddy))
                (if (== tap2_drag 0)
                    (if (or (> adx TAP2_DRAG_MIN) (> ady TAP2_DRAG_MIN))
                        { (set! tap2_drag 1)
                          (set! tdrag_base_z zoom)
                          ;; 记录拖动开始点 (t_x0,t_y0) 下的图像归一化位置作为缩放锚点
                          (if (and (> dw 0) (> dh 0))
                              { (set! tdrag_fx
                                      (clampv (/ (- (+ 0.0 t_x0) (+ 0.0 dx)) (+ 0.0 dw)) 0.0 1.0))
                                (set! tdrag_fy
                                      (clampv (/ (- (+ 0.0 t_y0) (+ 0.0 dy)) (+ 0.0 dh)) 0.0 1.0)) }
                              { (set! tdrag_fx 0.5)
                                (set! tdrag_fy 0.5) }) }
                        #f)
                    #f)
                (if (== tap2_drag 1)
                    { ;; 点拖缩放：越往上拖（dy<0）越大，越往下拖（dy>0）越小；
                      ;; 缩放中心固定在拖动开始位置 (t_x0,t_y0)
                      (zoom_apply_anchor tdrag_fx tdrag_fy t_x0 t_y0
                        (* tdrag_base_z
                           (Math.pow 2.0 (/ (- 0.0 ddy) ZOOM_DRAG_PX)))) }
                    #f) }
              { (if (>= arm_btn 0)
                    (if (not (== (hit_btn x y) arm_btn))
                        { (set! arm_btn -1) (set! dirty 1) }
                        #f)
                    (if (== t_start_btn 0)
                        { (set! ddx (- x t_x0))
                          (set! ddy (- y t_y0))
                          (set! adx (Math.abs ddx))
                          (set! ady (Math.abs ddy))
                          (if (and (== cur_ok 1) (> zoom 1.0001))
                              ;; 放大态：触点拖动平移查看（layout_photo 内按边界钳制）
                              { (set! pan_x (+ pan_base_x (+ 0.0 ddx)))
                                (set! pan_y (+ pan_base_y (+ 0.0 ddy)))
                                (layout_photo)
                                (set! photo_dirty 1) }
                              (if (and (> n 1) (> adx 8) (> adx ady))
                                  { (set! d (if (< ddx 0) 1 -1))
                                    (if (or (not (== drag_on 1)) (not (== drag_dir d)))
                                        (prep_drag d)
                                        #f)
                                    (set! drag_on 1)
                                    (set! drag_off (clampv (+ 0.0 ddx) (- 0.0 SW) SW))
                                    (set! dirty 1) }
                                  (if (== drag_on 1)
                                      { ;; 已经起拖后继续按当前横向位移更新（回中/轻微纵向抖动不脱手）
                                        (set! drag_off (clampv (+ 0.0 ddx) (- 0.0 SW) SW))
                                        (set! dirty 1) }
                                      #f))) }
                        #f)) }) }
        #f)
    ;; 松开沿
    (if (and (== p 0) (== t_down 1))
        { (if (== tap2_active 1)
              { ;; 第二次按下松手：拖动过 → 点拖缩放收尾；未拖动 → 双击判定
                (if (== tap2_drag 1)
                    { (display "[album] zoom=") (display (Math.to_fixed zoom 2)) (newline) }
                    (if (<= (- now tap2_t0) TAP_HOLD_MS)
                        (do_double_tap t_x0 t_y0)
                        #f))
                (set! tap2_active 0)
                (set! tap2_drag 0) }
              { (set! b (hit_btn x y))
                (if (and (>= arm_btn 0) (== b arm_btn))
                    { (if (== arm_btn 0) (toggle_auto) #f)
                      (if (== arm_btn 1) (zoom_by (/ 1.0 ZOOM_STEP)) #f)
                      (if (== arm_btn 2) (zoom_by ZOOM_STEP) #f)
                      (if (== arm_btn 3) (zoom_100) #f)
                      (if (== arm_btn 4) (zoom_actual) #f) }
                    (if (== t_start_btn 0)
                        { (set! ddx (- x t_x0))
                          (set! ddy (- y t_y0))
                          (set! adx (Math.abs ddx))
                          (set! ady (Math.abs ddy))
                          (if (and (== cur_ok 1) (> zoom 1.0001))
                              ;; 放大态：拖动已用于平移，松手不切页；轻点交给单击/双击判定
                              (if (and (< adx 14) (< ady 14) (in_photo t_x0 t_y0))
                                  (if (<= (- now t_press_ms) TAP_HOLD_MS)
                                      (arm_pending_tap t_x0 t_y0 now)
                                      #f)
                                  #f)
                              (if (and (> adx 36) (> adx ady))
                                  ;; 横向滑动：左滑=下一张，右滑=上一张。
                                  ;; 跟手拖动中松手 → 从当前偏移接着滑到目标页；否则播完整动效。
                                  { (set! d (if (< ddx 0) 1 -1))
                                    (set! p0 (clampv (/ (+ 0.0 adx) SW) 0.0 1.0))
                                    (if (== drag_on 1) (go_from d p0) (go d)) }
                                  (if (== drag_on 1)
                                      ;; 起拖过但没过翻页阈值：从当前偏移回弹回当前页（不触发轻点）
                                      { (set! d (if (< ddx 0) 1 -1))
                                        (set! p0 (clampv (/ (+ 0.0 adx) SW) 0.0 1.0))
                                        (if (and (== d drag_dir) (> p0 0.005))
                                            { (set! anim_kind 2)
                                              (set! anim_active 1)
                                              (set! anim_dir d)
                                              (set! drag_dir d)
                                              (set! anim_p0 p0)
                                              (set! anim_dur (max2 60 (Math.round (* 160.0 p0))))
                                              (set! anim_start (System.timestamp)) }
                                            { (set! drag_on 0)
                                              (set! drag_ready 0)
                                              (set! drag_off 0.0) })
                                        (set! dirty 1) }
                                      (if (and (< adx 14) (< ady 14) (in_photo t_x0 t_y0))
                                          ;; 轻点：延迟到双击窗口结束确认不是双击/点拖再执行
                                          (if (<= (- now t_press_ms) TAP_HOLD_MS)
                                              (arm_pending_tap t_x0 t_y0 now)
                                              #f)
                                          #f)))) }
                        #f)) })
          (set! arm_btn -1)
          (set! t_start_btn 0)
          (set! dirty 1) }
        #f)
    (set! t_down p)
    #t))

;; ---- 启动参数（App → App 拉起） ------------------------------------------
;;
;; 拉起方（app/filemgr.scm 里选中 .png/.jpg/... 后点「进入」）用
;; (App.launch_with "album" 路径) 把控制权交给本 App，并约定参数 = **待打开图片的
;; 宿主绝对路径**（'/' 开头 = 宿主绝对路径，原样交给 (native Fs)/(native Gfx)，
;; 两者路径规则一致——见 am_native_Fs.h 的 Fs.abspath）。
;;
;; 与「浏览 image/ 目录」怎么共存：本 App 的列表就是**一个目录里的图片**，所以
;; 拉起时把浏览目录（cur_dir）换成该文件所在目录，并选中那个文件——于是「打开一张图」
;; 与「相册浏览」是同一套代码：左右滑动/上下一张照样能看同目录的其它图。
;;
;; (App.launch_arg) **取走即清零**（同 (App.back_requested)）：每拍只消费一条。
;; 两个消费点：boot（冷启动被拉起）与 tick 开头（后台实例被再次拉起，换一张图）。
(define launch_open
  (lambda ()
    (define a (App.launch_arg))
    ;; 返回值必须是 #t/#f：本解释器里只有 #f 为假，0 也是真值（见 am_native_App.h 的坑位记录）
    (if (null? a)
        #f
        (if (== (String.length a) 0)
            #f
            { (set! cur_dir (dir_of a))
              (set! want (name_of a))
              ;; 换图 = 换上下文：沉浸模式/自动放映一律回到默认观感，
              ;; 否则拉起后会停在上一张图的沉浸态/自动放映上，看上去像“没打开”
              (set! chrome 1)
              (set! auto_on 0)
              (set! last_pw -1)
              (set! dirty 1)
              (reload)
              (if (> n 0) (draw_all) (draw_empty))
              (display "[album] launch ") (display a)
              (display " dir=") (display cur_dir)
              (display " idx=") (display idx) (newline)
              #t }))))

;; ---- 主循环 ----------------------------------------------------------------

;; 前 30 秒（WASM 后台资源挂载期）每 5 秒静默重扫一次；只在目录条目数变化时重建列表
(define rescan_diff
  (lambda ()
    (define raw (Fs.list cur_dir))
    (define c 0)
    (set! c (if (list? raw) (length raw) -1))
    (if (not (== c dir_n))
        { (reload)
          (if (> n 0) (draw_all) (draw_empty)) }
        #f)))

(define tick
  (lambda ()
    (define fast 0)
    { ;; 后台实例被再次拉起（换一张图）：先把参数消费掉并画新画面
      (launch_open)
      (if (== chrome 1)
          (EX.check)
          ;; 沉浸模式：不跑 EX.check（否则它按自己的矩形把右上角点按判成退出）；
          ;; 硬 A/ESC 在这里只当「唤出工具条」，退出按钮热区已撤掉。
          { (if (App.back_requested) (set_chrome 1) #f)
            (if (App.resumed) (set! dirty 1) #f) })
      (drain_keys)
      (if (> n 0) (handle_touch) #f)
      (if (and (> n 0) (== auto_on 1)) (step_auto) #f)
      (if (> n 0)
          (if (== anim_active 1)
              (if (>= (- (System.timestamp) anim_start) anim_dur)
                  { (set! anim_active 0)
                    (if (== anim_kind 2)
                        { (set! drag_on 0) (set! drag_ready 0) (set! drag_off 0.0) }
                        #f)
                    (set! dirty 1)
                    (draw_all) }
                  (draw_anim))
              (if (and (== drag_on 1) (== t_down 1))
                  (draw_drag_live)
                  (if (== dirty 1)
                      (draw_all)
                      (if (== photo_dirty 1)
                          (draw_photo_only)
                          (if (and (== auto_on 1) (== chrome 1)) (paint_progress) #f)))))
          { (set! empty_ctr (+ empty_ctr 1))
            ;; 前 30 秒 0.5s 一次（WASM 的 p2 资源分批挂载），之后降到 2s 一次：
            ;; 空目录页可能长期停留（用户还没放图），不必每半秒读一次目录。
            (if (>= empty_ctr (if (< (- (System.timestamp) boot_ms) 30000) 15 60))
                { (set! empty_ctr 0)
                  (reload)
                  (if (> n 0) (draw_all) (draw_empty)) }
                #f) })
      ;; 后台挂载期静默重扫 / 心跳 / 诊断行：只在空闲 33ms 拍里计数（避免切到 16ms
      ;; 快拍时这些周期任务被提速；它们是低优先级维护，不需要跟手节奏）。
      (set! fast (if (or (== anim_active 1)
                         (== drag_on 1)
                         (== tap2_active 1)
                         (== tap_pending 1)
                         (== t_down 1))
                      1 0))
      (if (== fast 0)
          { ;; 后台挂载期静默重扫
            (if (and (< (- (System.timestamp) boot_ms) 30000) (> n 0))
                { (set! rescan_ctr (+ rescan_ctr 1))
                  (if (>= rescan_ctr 150)
                      { (set! rescan_ctr 0) (rescan_diff) }
                      #f) }
                #f)
            ;; 心跳（约 1s 一次）：只在「静态查看器」状态下需要（自动放映/空目录页
            ;; 本来就在周期刷新）；画完呼吸点后立即推帧。
            (set! hb (+ hb 1))
            (if (>= hb 30)
                { (set! hb 0)
                  (if (== hb_on 1) (set! hb_on 0) (set! hb_on 1))
                  (if (and (== chrome 1) (== auto_on 0) (== dirty 0) (> n 0))
                      { (paint_hb) (Gfx.refresh) }
                      #f) }
                #f)
            ;; 诊断行（≈2s 一条；e2e 与现场排查用）
            (set! stat_ctr (+ stat_ctr 1))
            (if (>= stat_ctr 60)
                { (set! stat_ctr 0)
                  (display "[album] n=") (display n)
                  (display " idx=") (display idx)
                  (display " ok=") (display cur_ok)
                  (display " auto=") (display auto_on)
                  (display " chrome=") (display chrome)
                  (display " dims=") (display img_w) (display "x") (display img_h)
                  (display " zoom=") (display (Math.to_fixed zoom 2))
                  (display " pan=") (display (Math.round pan_x))
                  (display ",") (display (Math.round pan_y))
                  (newline) }
                #f) }
          #f)
      ;; 交互/动画/挂起单击期间提到 ≈60Hz，静止后回 33ms 省电
      (if (== fast 1)
          (set_tick_rate FAST_TICK_MS)
          (set_tick_rate TICK_MS)) }))

;; ---- 启动 ------------------------------------------------------------------

(define cleanup
  (lambda ()
    { (System.clear_timeout ts)
      (display "[album] bye") (newline) }))

(define boot
  (lambda ()
    { (layout_init)
      (set! boot_ms (System.timestamp))
      (EX.install_with draw_all)
      (EX.on_exit cleanup)
      ;; 拉起方指定了要打开的图片（启动参数）→ 直接看那张（同目录仍是相册）；
      ;; 否则按原样浏览 image/ 目录。
      (if (launch_open)
          #f
          { (reload)
            (if (> n 0)
                (draw_all)
                (draw_empty)) })
      (set! ts (System.set_interval TICK_MS tick))
      (display "[album] boot n=") (display n)
      (display " dir_ok=") (display dir_ok)
      (display " dir=") (display cur_dir) (newline) }))

(boot)
