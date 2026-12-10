;@id=filemgr
;@title=文件管理
;@version=2026-12-10
;; ============================================================================
;; filemgr.scm —— 文件管理器（灵机应用程序 · 完全权限版）
;;
;; 分辨率（2026-12-10）：**任意逻辑分辨率自适应**（不再是固定 320×240 / 固定 12px 字号）。
;;   版面写在 320×240 设计坐标系里，启动时按 RS = min(W/320, H/240) 等比映射到屏幕、
;;   SW/SH = W/RS、H/RS（设计坐标下的屏宽/屏高，4:3 上恒为 320×240）；底栏贴屏底、
;;   顶栏贴屏顶（**顶栏高 = 字体行高 × 1.6**，12px 字模下 24；路径行与列表首行随之下移），
;;   中间全部给列表（480×480 一屏多显示几行）；操作按钮按现宽铺满一行。
;;   字号仍走宿主字模（语义中号，其 px 随逻辑分辨率变），行高 = 字体行高 × 1.6 现算。
;;   详情见“布局”段。验证分辨率：320×240（基准）/ 480×360 / 480×480 / 640×480 / 960×720。
;;
;; 能力（全部经 (native Fs) 真文件链路，桌面 / 浏览器 MEMFS / 掌机 SD 行为一致）：
;;   · 列表查看：当前目录下的**文件与目录**——**目录永远排在文件前面，同类内按名字升序**
;;     （排序在 Scheme 层做，不依赖各平台 readdir 顺序）；目录以「名字/」+ 蓝色区分；
;;   · 列表顶部固定一条 **".."（返回上级目录）** 条目（根目录下变灰，点了只提示）；
;;   · 进入目录 / 返回上级；文件选中后「进入」= **用对应类型的 App 打开**
;;     （映射表见下方 openers；**纯文本/代码/日志/配置类一律 → Markdown 阅读器 App**
;;      （txt md markdown log json py c h cpp scm js … 见 OPENER_TEXT），
;;      png / jpg / jpeg / bmp / gif / tga → 时光集（图片查看器）App，
;;      wav / mp3 → 音乐盒 App，传绝对路径直接开播）；
;;     没有映射的类型仍弹出详情框（路径 / 大小 / 类型）；
;;   · 新建文件：默认 **.txt**，默认文件名为**时间戳**（如 20261020-020000.txt）；
;;   · 新建目录：默认名同样是时间戳；
;;   · 重命名 / 移动：改名时可带 "/" 指定其它目录（同一资源根内移动）；
;;   · 删除：先弹确认框；目录会**递归清空**（先删子树再删自身，因为 Fs.remove
;;     只删空目录——这是 (native Fs) 的既定能力边界）；
;;   · 刷新：外部（其它 App）改了文件时手动重扫。
;;
;; 「完全权限」的范围：业务资源根（PLATFORM_ROOT_DIR）以下的**全部**文件与目录
;; 都可读写/改名/删除——包括 icon/、app/、doc/、data/ 这些系统自己在用的目录。
;; 边界就是资源根本身：根目录不被删除/改名（am_native_Fs.c 的 fs_is_root_path
;; 在原生层再兜一道），也没有 ".." 越界（(native Fs) 的路径规则）。
;;
;; 为复制 / 移动留出的扩展空间（明确的两处，实现时不需要动别的代码）：
;;   ① **操作表**：下面的 build_ops 是唯一的"按钮清单"——每项 =（名称 处理函数
;;      是否可用）。bar 的绘制、命中测试、键盘映射全部按表驱动，因此新增一项
;;      操作 = 表里加一行 + 写一个处理函数；「复制」「移动」两枚按钮已经占位
;;      （enabled=0 时画成灰色、点按提示"预留"），落地时把标志改成 1 并实现
;;      op_copy / op_move 即可。
;;   ② **数据通路**：跨目录复制需要"读字节 → 写字节"或原生层的 copy 原语。
;;      当前 (native Fs) 只有文本整读整写（128KB 上限）：小文件可直接
;;      (Fs.read)+(Fs.write) 组合，大文件/目录树建议在 am_native_Fs.c 里加一个
;;      Fs.copy（hal_fs 已有 platform_read_file_to_buffer/write 可作为基础）。
;;      移动已经可用：它在同一文件系统内就是 (Fs.rename ...)，见 op_rename。
;;
;; 交互：
;;   · 点按列表行 = 选中；再点已选中的行 = 进入目录 / 打开文件 / 返回上级（小屏没有双击，
;;     靠“再点一次”）；
;;   · **拖动列表 = 像素级跟手滚动**（手指移多少内容移多少，不是整行跳），**松手带惯性**
;;     （速度快的划动继续滑一段再停），按住不动即刹车（打断惯性）；位移 < 8px 才算点按；
;;   · 实体键盘 ↑↓ 选择（选中行自动滚进视口），Enter 进入，退格(8) 上级；
;;   · 硬 A/ESC 与右上角「退出」按钮 —— 由 app/lib/exit.scm 统一接管。
;;
;; 命名/文案：新建与重命名走宿主的模态输入框（(Ui.input_with)），因此中文文件名
;; 可以直接用拼音输入法打出来；删除用宿主的两按钮确认框（(Ui.confirm)）。
;;
;; 解释器约束（manual.md，逐条遵守）：算术恒二参数；无 let/list/map/append；
;; '() 是模块级静态槽（空表一律 (cdr '(0)) 现造）；push 返回 #undefined 不可赋值；
;; 循环里不用下标末值当 break，一律用 stop 标志；块内不 define。
;; ============================================================================

(native Gfx)
(native Key)
(native Touch)
(native Fs)
(native String)
(native Math)
(native System)
(native Time)
(native Diag)
(native Ui)
(native App)
(import EX "app/lib/exit.scm")
(import FSX "app/lib/fsx.scm")

;; ---- 布局（320×240 设计坐标系 + 等比缩放） --------------------------------
;;
;; 全部版面数值都写在 **320×240 设计坐标系**里；启动时（layout_init）算一次映射：
;;
;;     PW/PH = (Gfx.width)/(Gfx.height)   实际逻辑画布像素
;;     RS    = min(PW/320, PH/240)        设计 px → 屏幕 px 的等比缩放
;;     SW/SH = PW/RS、PH/RS               **设计坐标**下的屏宽 / 屏高
;;
;; 于是：4:3 屏（320×240 / 480×360 / 640×480 / 960×720）上 SW/SH 恒为 320/240，
;; 每个设计值都乘了 RS ⇒ 版面比例与 320×240 完全一致；更高的屏（480×480，RS=1.5 →
;; SH=320）多出来的 80 设计 px **全部给列表**（一屏多显示几行），顶栏与底栏按钮
;; 仍分别贴屏幕上/下沿；更宽的屏（如 400×240）SW 变大，操作按钮按现宽铺满一行
;; （BTN_W 现算），右侧多出一段列表宽度。
;;
;; 绘制**一律**走下面的助手（吃设计坐标，内部换算屏幕像素），触摸坐标一律先除以 RS
;; （tdx/tdy）。字号不写死：继续用宿主字模（(Gfx.draw_text) 的语义中号，其 px 本身
;; 随逻辑分辨率变：320×240 → 12、480×360 → 18、640×480 → 24、960×720 → 36），
;; 行高 = 字体行高 × ROW_K、一屏行数按可用高度现算（见 relayout）；文字宽度按
;; 「当前字号 px / 12 / RS」缩放后走 FSX.text_w / FSX.clip_text（见 TXT_K）。
;; 基准校验：RS = 1 时 sxi/syi 是恒等（取整）变换、ssz 在 v ≥ 1 时也是恒等
;; ⇒ 320×240 上版面与「固定 320×240」的旧实现逐像素一致。
(define PW (Gfx.width))     ;; 实际逻辑画布宽（像素）
(define PH (Gfx.height))    ;; 实际逻辑画布高（像素）
(define RS 1.0)             ;; 设计 px → 屏幕 px 的等比缩放（layout_init 里算）
(define SW 320)             ;; **设计坐标**下的屏宽（= PW/RS；4:3 上恒为 320）
(define SH 240)             ;; **设计坐标**下的屏高（= PH/RS；4:3 上恒为 240）

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))

;; 设计坐标 → 屏幕像素：整型图元取整；长度下限 1（1 设计 px 的细线在放大后不能整条
;; 消失），v = 0 保持 0（fill_rect 的 0 宽/高语义是"不画"）。
(define sxi (lambda (x) (Math.round (* x RS))))
(define syi (lambda (y) (Math.round (* y RS))))
(define ssz (lambda (v) (if (<= v 0) 0 (max2 1 (Math.round (* v RS))))))

;; 触摸（屏幕像素）→ 设计坐标
(define tdx (lambda () (/ (Touch.x) RS)))
(define tdy (lambda () (/ (Touch.y) RS)))

;; ---- 绘制助手（一律吃设计坐标） ------------------------------------------
(define frect (lambda (x y w h r g b)
  (Gfx.fill_rect (sxi x) (syi y) (ssz w) (ssz h) r g b)))
(define dtxt (lambda (s x y r g b)
  (Gfx.draw_text s (sxi x) (syi y) r g b)))
;; 1 设计 px 描边：基准分辨率走整型 draw_rect（逐像素不变）；高分辨率按 RS 加粗成
;; 四根细条——否则 960×720 上按钮边框只剩一根发丝宽（同 app/bridge.scm 的 drect）。
(define drect
  (lambda (x y w h r g b)
    (if (< RS 1.5)
        (Gfx.draw_rect (sxi x) (syi y) (ssz w) (ssz h) r g b)
        { (frect x y w 1 r g b)
          (frect x (+ y (- h 1)) w 1 r g b)
          (frect x y 1 h r g b)
          (frect (+ x (- w 1)) y 1 h r g b) })))

;; ---- 竖向分区（设计 px；顶栏贴顶、底栏贴底、中间全给列表） ----------------
;; 顶栏高 = **字体行高 × HEAD_K**（= 1.6，与列表行高 ROW_K 同一比例，见 relayout）：
;; 12px 字模（行高 15）下 = 24px。下面的其余项全是 relayout 现算的初值，仅供模块
;; 载入期间引用；真正生效的值在 relayout 里按字际/分辨率算一次。
(define HEAD_K 1.6)     ;; 顶栏高 / 字体行高（与 ROW_K 同比例）
(define HEAD_H 24)      ;; 顶栏高（relayout 现算 = 行高 × 1.6）
(define HEAD_TXT_Y 6)   ;; 顶栏文字（标题）的墨迹顶（relayout 现算：行框在顶栏居中）
(define PATH_Y 25)      ;; 路径行**行框**顶（relayout 现算 = 顶栏底 + 1）
(define LIST_Y 40)      ;; 列表首行 y（relayout 现算 = 路径行行框底）
(define BOT_PAD 6)      ;; 第二排按钮与屏幕下沿的间距
(define BTN_H 16)       ;; 操作按钮高
(define BTN_GAP 4)      ;; 操作按钮间距
(define BTN_W 60)       ;; 操作按钮宽（layout_init 按 SW 现算：5 枚铺满一行）
(define BAR1_Y 198)     ;; 第一排按钮顶（layout_init 贴底现算）
(define BAR2_Y 218)     ;; 第二排按钮顶（layout_init 贴底现算）
(define INFO_Y 182)     ;; 选中项信息 / 操作反馈，一行 12px（layout_init 贴底现算）
(define LIST_AREA_H 139)  ;; 「页眉下 / 信息行上」的列表可用高（relayout 现算）

;; 列表行高 = **字体行高 × 1.6**（触屏点按舒适：18px 行高时一行只剩 3px 行距，手指
;; 容易压到相邻行；1.6 倍是触屏点按的舒适下限，与 app/markdown.scm 菜单项的
;; MENU_ROW_K 同一比例）。12px 抗锯齿字模（320×240 的默认）行高是 15 → 行高 24。
;; LINE_H/ROW_H 都按**当前字模 + 当前分辨率**现算（见下面的 relayout）：字模是宿主
;; 进程级静态量（am_native_Gfx.c 的 s_font_id），从别的 App（例如把字模切到 16px 的
;; Markdown 阅读器）返回时会被继承，那时行高必须跟着字体走，否则「字体高度的 1.6 倍」
;; 就名不副实，16px 字还会被 24px 行框挤成贴顶。
(define ROW_K 1.6)      ;; 行高 / 字体行高（见 relayout 里为何用 round 而不是 floor）
(define LINE_H 15)      ;; 字体行高（**设计 px**；relayout 按 (Gfx.font_info) 现算：15）
(define ROW_H 24)       ;; 列表行高 = LINE_H × ROW_K（设计 px）
(define LIST_ROWS 6)    ;; 一屏行数（按可用高度现算；24px 行高下 6 行 = 144px）
;; 行文字的墨迹顶 = 行框顶 + (行高 − 字体行高)/2 + 墨迹上缘空隙。
;; 空隙的来历：本地库把 (Gfx.draw_text) 的 y 当「墨迹顶」绘制（见 am_native_Gfx.c 的
;; native_text_top_gap：12px 抗锯齿字模的行顶→墨迹上缘 2px），而这一行要摆的是**行框**
;; 在行高里居中，故先按行高差居中（floor((24−15)/2) = 4），再加回这段空隙（= 6）。
(define TEXT_GAP 2)     ;; 墨迹上缘空隙（设计 px；relayout 随字号缩放）
(define ROW_TXT_DY 6)   ;; 行内文字墨迹顶相对行框顶的偏移（relayout 现算）
(define TXT_K 1.0)      ;; 文字宽度缩放：当前字号相对设计 12px，再除掉 RS（见 relayout）
(define VIEW_H 139)     ;; 列表视口高（relayout 现算：铺满列表可用高，底部可露半行）

;; 列表与各行的列位置（设计 px；layout_init 按 SW 现算，宽屏下名字列自动变长）
(define NAME_W 232)     ;; 行内名字的最大宽度（10 左缘 + 名字 + 16 间隙 + 尺寸列）
(define SIZE_X 258)     ;; 行内尺寸列的 x（右列，贴右缘往左 62）
(define DIR_CLIP 236)   ;; 路径行文字最大宽度（右上角留给 EX 的退出按钮）
(define FLASH_W 292)    ;; 反馈文案最大宽度
(define INFO_PATH_W 180);; 信息行路径的最大宽度（右边留出「目录/文件」列）
(define COUNT_X 266)    ;; 路径行「N 项」的 x

;; ---- 滚动手感参数（列表的触屏拖动） --------------------------------------

;; 节拍 16ms = 60Hz。拖动跟手的**上限就是节拍频率**：App 每拍只能采一次触屏电平，
;; 原来 60ms（16fps）的拍子再准也只能一格一格跳；改成 60Hz 后与屏幕刷新同频。
;; 空闲帧不再重绘（见 dirty 标记），所以 60Hz 空转只是几次 native 取值，代价可忽。
(define TICK_MS 16)
(define FLING_FRICTION 0.88)  ;; 惯性每拍衰减系数（16ms/拍）
(define FLING_VMAX 45)        ;; 惯性初速上限（px/拍，≈2800px/s）
(define FLING_VMIN 0.6)       ;; 惯性速度低于它就停（px/拍）
;; 松手是否"甩"：看这次手势的**平均速度**（px/16ms）。取平均而不是"最后两拍瞬时速度"：
;; 后者与时基强耦合（60Hz 与掉帧后的拍长不同，同一个手势算出的速度差几倍），
;; 而且"停住再抬手"必须不甩——平均速度天然把这段停顿算进去。
(define FLING_MIN_V 5)        ;; 平均速度 ≥ 5px/16ms（≈310px/s）才算"甩" 
(define TAP_SLOP 8)           ;; 位移 < 8px 视为点按而不是拖动
(define FLASH_TICKS 90)       ;; 反馈文案显示时长（≈1.4s @60Hz）

;; ---- 滚轮（原生通道，仅 WASM GUI：浏览器里的鼠标滚轮） --------------------
;; 为什么不用页面的“滚轮 → 合成手指”那条默认路（灵机 App 未认领通道时走它）：
;; 合成手势在本 App 的 16ms 拍子下有**三个结构性缺陷**，长列表上表现为“滚不动 /
;; 一抖一抖 / 偶尔跳一下”（详见 am_native_Touch.h 的 (Touch.wheel_enable) 与
;; webgui/index.html 的 ①②③ 说明）：
;;   ① 合成手指走不出画布（一格 28px，中心起手只剩 119px 行程 → 每 4 格要“松手重按”）；
;;   ② 重按的 DOWN 落在上一段 UP 的同一次采样间隔里（本 App 一拍采一次电平）——看不到
;;      松开沿，只看到触点从画布顶“瞬移”回中心，派生出一段**凭空的反向位移**；
;;   ③ 起手点（中心 → 首格）的位移与 DOWN 同一拍，被整段丢掉。
;; 现在与 app/markdown.scm 同一做法：boot 里 (Touch.wheel_enable) **认领原生通道**，
;; 页面于是不再合成手指，而是把像素增量**原样**交过来（一格 100 deltaY = 28 像素，
;; 页面不做平滑），本 App 在自己的 16ms 拍里缓动落位（一格 ≈ 90ms 走完，与宿主 GUI
;; 的滚轮控件同一手感）。滚轮到顶到底直接硬钳（不橡皮筋、无“越界量要先磨回来”的死区）。
;; 掌机/桌面/串口键盘没有滚轮源（wheel_available = #f），WHEEL_OK 恒 0，以下全走空。
(define WHEEL_OK 0)           ;; 1 = 本平台有原生滚轮通道且已认领
(define WHEEL_GAIN 0.45)      ;; 一拍吃掉剩余量的比例（≈ 90ms 走完一格）
(define wheel_total 0)        ;; 本拍取到的滚轮增量（帧缓冲像素，正 = 内容上滚）
(define wheel_rest 0)         ;; 还没落位的剩余量（缓动用；整数值，必然归零）

;; ---- 状态 ----------------------------------------------------------------

(define cur ".")             ;; 当前目录（相对业务资源根；"." = 根）
(define rows (cdr '(0)))     ;; 条目表：(mk3 名字 是否目录 字节数)，已按名字升序
                             ;; （尺寸也在载入时缓存：绘制不再逐帧 stat）
(define sel 0)               ;; 选中下标（0..n-1）
;; 列表滚动：**像素级**偏移（0 = 首行贴住视口顶）。
;; 以前是“窗口首项 first（整行号）”：拖动只能整行跳、每 18px 顿一下，观感是一格一格地顿；
;; 改成像素偏移后手指移多少内容就移多少（1:1 跟手），半行、1/4 行都能停在视口上，
;; 配合 60Hz 节拍 + 松手惯性，连续且顺滑。
(define scroll 0)
(define fling 0)             ;; 松手后的惯性速度（px/拍；正 = 内容继续向上走）
(define sum_dy 0)            ;; 本次手势的累计纵向位移（px，判"甩"用）
(define press_ms 0)          ;; 按下时刻（(Diag.ms)，真实毫秒；手势计时用，与拍长无关）
(define dirty 1)             ;; 需要重绘（tick 里按需 draw：空闲帧零绘制）
(define err 0)               ;; 目录读不出来（Fs.list → #null）
(define flash_text "")       ;; 操作反馈（几拍后自动消失）
(define flash_ttl 0)
(define flash_r 190) (define flash_g 200) (define flash_b 150)

;; 触屏
(define prev_down 0)
(define drag_last 0)
(define drag_max 0)          ;; 本次手势离按下点的最大位移（px，判断点按/拖动）
(define press_x 0)
(define press_y 0)
(define press_in_list 0)     ;; 按下点落在列表视口里（只有它会滚动）
(define press_stop 0)        ;; 按下时在刹车（打断惯性）→ 这一下松手不算点按

(define ts 0)                ;; 定时器编号
(define stopped 0)

;; ---- 小工具 --------------------------------------------------------------

;; 分辨率映射 + 竖向分区（boot 里一次）。SW/SH 是**设计坐标**下的屏宽/屏高：
;; 4:3 上恒为 320×240（= 旧版面的每个数值乘 RS），非 4:3 上沿“贴边”的方向变长
;; （高度多出来的部分全给列表，宽度多出来的部分全给按钮与列表）。
(define layout_init
  (lambda ()
    (set! PW (Gfx.width))
    (set! PH (Gfx.height))
    (if (< PW 1) (set! PW 320) #f)
    (if (< PH 1) (set! PH 240) #f)
    (set! RS (min2 (/ PW 320.0) (/ PH 240.0)))
    (if (< RS 0.1) (set! RS 0.1) #f)          ; 防御：退化分辨率也能画
    (set! SW (/ PW RS))
    (set! SH (/ PH RS))
    ;; 底栏自下而上贴底（320×240 上 = 218 / 198 / 182，与旧版面一字不差）
    (set! BAR2_Y (- (- SH BOT_PAD) BTN_H))
    (set! BAR1_Y (- BAR2_Y (+ BTN_H BTN_GAP)))
    (set! INFO_Y (- BAR1_Y BTN_H))
    ;; 5 枚按钮铺满一行：左右各 2px 边距 + 4 个 BTN_GAP（320 宽 → 恰好 60px）
    (set! BTN_W (Math.floor (/ (- SW 20) 5.0)))
    (if (< BTN_W 24) (set! BTN_W 24) #f)
    ;; 列表各列（宽屏时名字列变长，尺寸列与「N 项」贴右缘）
    (set! SIZE_X (- SW 62))
    (set! NAME_W (- SW 88))
    (set! DIR_CLIP (- SW 84))
    (set! FLASH_W (- SW 28))
    (set! INFO_PATH_W (- SW 140))
    (set! COUNT_X (- SW 54))
    #t))

;; 按**当前字模 + 当前逻辑分辨率**重算字号相关的版面量。
;; 调用点：boot（冷启动）、on_resume（从别的 App 返回——它可能把字模换成了 16px）。
(define relayout
  (lambda ()
    (define fi (Gfx.font_info (Gfx.get_font)))
    (define fp (Gfx.font_px (Gfx.get_font)))
    (define lh 15)
    (if (list? fi) (set! lh (get_item fi 2)) #f)
    (if (< lh 1) (set! lh 15) #f)
    ;; 字体行高换算到**设计坐标**（宿主的中号字模 px 本身已随逻辑分辨率变，故 ÷RS 后
    ;; 设计坐标下的行高仍 ≈ 15 → 行高 ≈ 24，与 320×240 的版面比例一致）
    (set! LINE_H (/ lh RS))
    ;; 文字宽度缩放：当前字号 px 相对设计 12px 的倍率，再除掉分辨率缩放 ⇒
    ;; FSX.text_w / FSX.clip_text 吃的是「设计 px」的宽度。字体 id 0（点阵字模）时
    ;; (Gfx.font_px) 返回 0，退化为按行高比推算（只影响裁剪的保守程度）。
    (if (> fp 0)
        (set! TXT_K (/ (/ fp 12.0) RS))
        (set! TXT_K (/ (/ lh 15.0) RS)))
    (if (< TXT_K 0.2) (set! TXT_K 0.2) #f)
    (FSX.set_wscale TXT_K)
    (set! TEXT_GAP (Math.round (* 2.0 TXT_K)))
    ;; 列表行高 = 行高 × ROW_K。用 round 而不是 floor：32 位宿主（wasm32/MCU）上浮点是
    ;; **截断低 5 位尾数**的表示（am_make_value_of_float），1.6 实际是 1.5999999…，
    ;; 15 × 1.6 = 23.99999…，floor 会得到 23（行高少 1px）。round 得 24。
    (set! ROW_H (Math.round (* LINE_H ROW_K)))
    (set! ROW_TXT_DY (+ (Math.floor (/ (- ROW_H LINE_H) 2)) TEXT_GAP))
    ;; ---- 顶栏与列表的竖向位置（全部随字体行高走）--------------------------
    ;; 顶栏高 = 字体行高 × HEAD_K（= 1.6，与列表行高同一比例；12px 字模下 = 15×1.6 = 24，
    ;; 旧版面是 18）。标题/路径行文字按「行框居中 + 墨迹上缘空隙」定位（同 ROW_TXT_DY 口径）。
    (set! HEAD_H (Math.round (* LINE_H HEAD_K)))
    (set! HEAD_TXT_Y (+ (Math.floor (/ (- HEAD_H LINE_H) 2)) TEXT_GAP))
    (set! PATH_Y (+ HEAD_H 1))            ;; 路径行行框顶：顶栏下 1px
    (set! LIST_Y (+ PATH_Y LINE_H))       ;; 列表首行：紧跟路径行行框
    ;; 列表可用高 = 列表首行到信息带上缘 3px 处（至少一行，防退化分辨率）
    (set! LIST_AREA_H (- (- INFO_Y 3) LIST_Y))
    (if (< LIST_AREA_H ROW_H) (set! LIST_AREA_H ROW_H) #f)
    (set! LIST_ROWS (Math.floor (/ LIST_AREA_H ROW_H)))
    (if (< LIST_ROWS 1) (set! LIST_ROWS 1) #f)
    ;; 视口高 = 整个列表可用高（不死卡在整行倍数上）：底部允许露半行，
    ;; 这样滚动条与列表底色一直铺到信息带上沿，不会在两者之间留一条空档。
    (set! VIEW_H LIST_AREA_H)
    (display "FMLAYOUT screen=") (display PW) (display "x") (display PH)
    (display " rs=") (display (Math.to_fixed RS 3))
    (display " design=") (display (Math.round SW)) (display "x") (display (Math.round SH))
    (display " head_h=") (display HEAD_H)
    (display " list_y=") (display (Math.round LIST_Y))
    (display " line_h=") (display (Math.round LINE_H))
    (display " row_h=") (display ROW_H)
    (display " rows=") (display LIST_ROWS) (newline)
    #t))

(define new_list (lambda () (cdr '(0))))
(define mk2 (lambda (a b) (cons a (cons b (cdr '(0))))))
(define mk3 (lambda (a b c) (cons a (cons b (cons c (cdr '(0)))))))

(define n_rows (lambda () (length rows)))

;; 列表的"显示行" = 1 行固定在最顶上的 ".."（返回上级目录）+ 各条目。
;; 于是下标约定是：显示行 0 = ".."，显示行 d（d>=1）= rows[d-1]。
;; （用户要的就是"列表顶部有一个 .. 条目"；「上级」按钮也还在，两条路都通）
(define n_disp (lambda () (+ (n_rows) 1)))
(define at_root (lambda () (String.equals cur ".")))

(define dir_label
  (lambda ()
    (if (at_root) "/" (String.concat "/" cur))))

;; 当前选中的条目（#f = 选中的是 ".." 行，或列表里没有条目）
(define sel_row
  (lambda ()
    (if (and (> sel 0) (<= sel (n_rows)))
        (get_item rows (- sel 1))
        #f)))

;; 反馈文案（下一拍起显示 FLASH_TICKS 拍）
(define say
  (lambda (msg)
    { (set! flash_r 190) (set! flash_g 200) (set! flash_b 150)
      (set! flash_text msg)
      (set! flash_ttl FLASH_TICKS)
      (set! dirty 1)
      (display "FM ") (display msg) (newline) }))

(define say_warn
  (lambda (msg)
    { (set! flash_r 240) (set! flash_g 150) (set! flash_b 120)
      (set! flash_text msg)
      (set! flash_ttl FLASH_TICKS)
      (set! dirty 1)
      (display "FMW ") (display msg) (newline) }))

;; ---- 滚动：限幅 / 选中项进视口 / 惯性积分 --------------------------------

;; 可滚动的最大偏移（内容高 − 视口高；内容不足一屏时为 0）
(define max_scroll
  (lambda ()
    (define m (- (* (n_disp) ROW_H) VIEW_H))
    (if (< m 0) 0 m)))

(define clamp_scroll
  (lambda ()
    { (if (< scroll 0) (set! scroll 0) #f)
      (if (> scroll (max_scroll)) (set! scroll (max_scroll)) #f)
      #t }))

;; 把选中行滚进视口（键盘上下、点按、新建/改名定位后用）
(define ensure_sel_visible
  (lambda ()
    (define top 0)
    (define bot 0)
    (set! top (* sel ROW_H))
    (set! bot (+ top ROW_H))
    (if (< top scroll) (set! scroll top) #f)
    (if (> bot (+ scroll VIEW_H)) (set! scroll (- bot VIEW_H)) #f)
    (clamp_scroll)
    #t))

;; 惯性初速限幅
(define clamp_fling
  (lambda (v)
    (if (> v FLING_VMAX) FLING_VMAX
        (if (< v (- 0 FLING_VMAX)) (- 0 FLING_VMAX) v))))

;; 每拍推进一歩惯性：位移按速度、速度按摩擦衰减，碰到边界就停
;;（不做回弹：小屏文件列表上“硬边界”比橡皮筋更好控）
(define step_fling
  (lambda ()
    (if (not (== fling 0))
        { (set! scroll (- scroll fling))
          (set! dirty 1)
          (if (or (< scroll 0) (> scroll (max_scroll)))
              { (clamp_scroll) (set! fling 0) }
              (set! fling (* fling FLING_FRICTION)))
          (if (< (Math.abs fling) FLING_VMIN)
              { (set! fling 0)
                (display "FMFLING end=")
                (display (Math.floor scroll)) (newline) }
              #f) }
        #f)
    #t))

;; ---- 滚轮落位（原生通道，见上面的「滚轮」段） ---------------------------

;; 本拍要走多少像素：一拍吃掉剩余量的 WHEEL_GAIN；剩余 ≤2px 时**一次走完**
;; （保证必然归零：否则永远差最后一点点，列表就停在半行上再也对不齐，
;;  而每拍都在重绘 —— 白白烧 CPU）。与 app/markdown.scm 的 wheel_step_px 同一口径。
(define wheel_step_px
  (lambda ()
    (define r wheel_rest)
    (define a (Math.abs r))
    (define s 0)
    (if (<= a 2)
        (set! s r)
        { (set! s (Math.round (* r WHEEL_GAIN)))
          (if (== s 0) (set! s (if (> r 0) 1 -1)) #f) })
    (set! wheel_rest (- r s))
    s))

;; 每拍：先把本拍到达的增量并进剩余量（并**刹车**——滚轮是主动定位，不该接着甩），
;; 再向前走一步。方向：wheel_dy > 0 = 内容上滚 = scroll 增大（与宿主 GUI 一致）。
(define handle_wheel
  (lambda ()
    (define px 0)
    (if (not (== wheel_total 0))
        { (set! fling 0)
          (set! wheel_rest (+ wheel_rest wheel_total))
          (display "FMWHEEL dy=") (display wheel_total) (newline) }
        #f)
    (if (not (== wheel_rest 0))
        { (set! px (wheel_step_px))
          (if (not (== px 0))
              { (set! scroll (+ scroll px))
                (set! dirty 1)
                (clamp_scroll) }
              #f) }
        #f)
    #t))

;; ---- 时间戳（默认文件名）------------------------------------------------
;; 为什么用 Time.utc_days/utc_sod 而不是 System.timestamp：32 位宿主（wasm32）上
;; 毫秒时间戳会被截断成「mod 2^27」（见 am_native_Time.h），无法还原日期；Time 库
;; 把时间拆成"日数 + 日内秒数"两个小整数，float32 下也精确。
;; 结果是 **UTC** 时间（宿主不提供时区信息）——作为文件名的唯一性标识足够。

(define pad2
  (lambda (v)
    (if (< v 10)
        (String.concat "0" (String.atom_to_string v))
        (String.atom_to_string v))))

(define stamp
  (lambda ()
    (define z 0) (define era 0) (define doe 0) (define t1 0) (define t2 0)
    (define yoe 0) (define y 0) (define doy 0) (define mp 0)
    (define dd 0) (define mo 0) (define sod 0)
    (define hh 0) (define mi 0) (define ss 0)
    ;; 民用历反算（Howard Hinnant 的 days → y/m/d 算法，整数运算）
    (set! z (+ (Time.utc_days) 719468))
    (set! era (Math.floor (/ z 146097)))
    (set! doe (- z (* era 146097)))
    (set! t1 (- doe (Math.floor (/ doe 1460))))
    (set! t2 (+ t1 (Math.floor (/ doe 36524))))
    (set! t1 (- t2 (Math.floor (/ doe 146096))))
    (set! yoe (Math.floor (/ t1 365)))
    (set! y (+ yoe (* era 400)))
    (set! t1 (+ (* 365 yoe) (Math.floor (/ yoe 4))))
    (set! t2 (- t1 (Math.floor (/ yoe 100))))
    (set! doy (- doe t2))
    (set! mp (Math.floor (/ (+ (* 5 doy) 2) 153)))
    (set! dd (+ (- doy (Math.floor (/ (+ (* 153 mp) 2) 5))) 1))
    (set! mo (if (< mp 10) (+ mp 3) (- mp 9)))
    (if (<= mo 2) (set! y (+ y 1)) #f)
    ;; 日内时间
    (set! sod (Time.utc_sod))
    (set! hh (Math.floor (/ sod 3600)))
    (set! mi (Math.floor (/ (mod sod 3600) 60)))
    (set! ss (mod sod 60))
    (String.concat (String.atom_to_string y)
      (String.concat (pad2 mo)
        (String.concat (pad2 dd)
          (String.concat "-"
            (String.concat (pad2 hh)
              (String.concat (pad2 mi) (pad2 ss)))))))))

;; ---- 载入当前目录 --------------------------------------------------------

(define clamp_sel
  (lambda ()
    { (if (>= sel (n_disp)) (set! sel (- (n_disp) 1)) #f)
      (if (< sel 0) (set! sel 0) #f)
      (ensure_sel_visible)
      (set! dirty 1)
      #t }))

(define load_dir
  (lambda ()
    ;; 一次枚举取齐「名字/是否目录/字节数」（(Fs.entries)，见 am_native_Fs.h）。
    ;; 以前是 (Fs.list) + 逐项 (Fs.is_dir)（文件再加 (Fs.size)）：掌机上每项两次
    ;; SD.open（毫秒级），一屏 6~9 项就是十几次；现在整个目录只走一次枚举。
    (define raw (Fs.entries cur))
    (define n 0)
    (define i 0)
    (define keep (new_list))
    (set! rows (new_list))
    ;; 注意用 (list? raw) 而不是 (null?) —— null? 对 #null **和空表** 都为真，
    ;; 空目录（'()）会被误判成"读不出来"。（#null = 目录打不开；'() = 空目录）
    (if (list? raw)
        { (set! err 0)
          (set! n (length raw))
          (set! i 0)
          ;; 条目已经是 (名字 是否目录 字节数) 三元表，直接搬进 keep（排序时按前两项比）。
          ;; 字节数由本地库压入：超过 VM 立即数整数范围的大文件是 float（见 fs_push_size）。
          (while (< i n)
            { (push keep (get_item raw i))
              (set! i (+ i 1)) })
          (set! rows (FSX.sort_entries keep)) }
        ;; 读不出来（#null）：置 err → 绘制侧显示「目录无法读取」而不是「空目录」。
        ;; 这是 2026-12 掌机根目录事故的教训：旧实现只在成功分支置 err=0，失败分支什么都不做，
        ;; 于是"目录打不开"和"目录是空的"在界面上长得一模一样，故障被静默隐藏。
        { (set! err 1)
          (display "FMERR dir=") (display cur) (newline) })
    (clamp_sel)
    ;; 诊断行：目录名 + 条目数 + **排序后的条目表**（目录带尾 "/"，首项固定是 ".."）。
    ;; 端到端测试据此断言"目录在前 + 名字升序"，也方便排查"文件没出现/顺序不对"。
    (display "FM dir=") (display cur)
    (display " n=") (display (n_rows)) (newline)
    (display "FM items ../ ")
    (set! i 0)
    (while (< i (n_rows))
      { (display (String.concat (get_item (get_item rows i) 0)
                    (if (== (get_item (get_item rows i) 1) 1) "/" "")))
        (display " ")
        (set! i (+ i 1)) })
    (newline)
    #t))

(define goto
  (lambda (d)
    { (set! cur d)
      (set! sel 1)     ;; 选中第一条真实条目（0 是 ".."；别让"顺手回车"退回上级）
      (set! scroll 0)  ;; 换目录：回到列表顶
      (load_dir) }))

;; 载入后把选中项定位到某个名字（新建/改名后用）
(define select_name
  (lambda (nm)
    (define n (n_rows))
    (define i 0)
    (define r -1)
    (while (and (< i n) (< r 0))
      { (if (String.equals (get_item (get_item rows i) 0) nm) (set! r i) #f)
        (set! i (+ i 1)) })
    (if (>= r 0) (set! sel (+ r 1)) #f)
    (clamp_sel)
    #t))

;; 递归清空并删除目录树（文件返回 1/0；目录返回 1/0）
(define remove_tree
  (lambda (path)
    (define nm (Fs.list path))
    (define n 0)
    (define i 0)
    (define child "")
    (define ok 1)
    ;; 同上：空目录是 '()（可删），读不出来是 #null（也直接试删，删不掉就是失败）
    (if (list? nm)
        { (set! n (length nm))
          (set! i 0)
          (while (< i n)
            { (set! child (FSX.join path (get_item nm i)))
              (if (Fs.is_dir child)
                  (if (== (remove_tree child) 0) (set! ok 0) #f)
                  (if (Fs.remove child) #f (set! ok 0)))
              (set! i (+ i 1)) })
          (if (== ok 1) (if (Fs.remove path) 1 0) 0) }
        (if (Fs.remove path) 1 0))))

;; ---- 操作实现 ------------------------------------------------------------

(define show_info
  (lambda (name)
    (define path (FSX.join cur name))
    (define isd (if (Fs.is_dir path) 1 0))
    (define sz (Fs.size path))
    (define kind "目录")
    (define body "")
    (if (== isd 1)
        #f
        (set! kind (if (== (String.length (FSX.ext_of name)) 0) "文件" (FSX.ext_of name))))
    (set! body (String.concat "路径：" (String.concat path "\n")))
    (if (== isd 0)
        (set! body (String.concat body
                    (String.concat "大小："
                      (String.concat (if (null? sz) "未知" (FSX.human_size sz)) "\n"))))
        #f)
    (Ui.message_titled name
                       (String.concat body (String.concat "类型：" kind)))))

;; ---- 打开即拉起：文件类型 → 灵机 App 映射表 ----------------------------
;;
;; "打开文件"在这里不是本 App 自己实现的事，而是**把控制权交给能看懂它的 App**：
;;   · 表项 = (mk2 扩展名列表 应用名)；扩展名列表不含点、逗号分隔、大小写不敏感
;;     （直接用 FSX.ext_match 的既有语义）；应用名 = app/ 下源码文件名去 .scm
;;     （即「灵机应用程序」列表里的显示名）；
;;   · 拉起时传一个字符串参数 = **待打开文件的宿主绝对路径**（用 (Fs.abspath) 从
;;     资源根相对路径换算；约定见 am_native_App.h 的 (App.launch_with ...)）；
;;   · 宿主把本 App **冻结保留**（列表里带「● 运行中」角标），目标 App 退出后**回到本 App**
;;     （实例级返回链，见 am_native_App.h 的“返回链”；本 App 的目录与选中行原样保留）；
;;   · 新增一个"查看器"只需在这张表里加一行（并保证那个 .scm 在 app/ 下）。
;; 表项顺序即匹配优先级；没有命中的类型照旧弹详情框（行为与以前一致）。
(define openers (cdr '(0)))

;; 「纯文本类」扩展名表（不含点、逗号分隔、**一律写小写**，匹配本身大小写不敏感）：
;; 全部交给 Markdown 阅读器。
;; 分三组便于维护——
;;   ① 文档/笔记：md markdown txt text log rst org tex adoc；
;;   ② 配置/数据/日志：json jsonl csv tsv yml yaml toml ini cfg conf env properties
;;      xml svg diff patch；
;;   ③ 源码/脚本：js mjs cjs ts jsx tsx json5 vue svelte scm ss rkt sld lisp el clj
;;      py pyw rb php pl lua sh bash zsh fish bat cmd ps1 sql asm c h cc cpp cxx
;;      hh hpp hxx ino cs java kt kts go rs swift m mm dart v sv svh vhd vhdl
;;      html htm xhtml css scss sass less styl mk cmake gradle m4 awk
;; 说明：**没有扩展名的文件**（Makefile / README / .gitignore 之类）匹配不上这张表——
;; 它们仍走详情框（要支持得再加"按文件名匹配"的规则，见 (FSX.ext_match) 的语义）。
;; ⚠ (String.concat …) 是**二元**过程（manual §8.2）：多传的参数只是残留在操作数栈上，
;; 结果未规定——实测写成多参数时会把前半截吞掉（"log" 就不在结果里了，.log 打不开）。
;; 因此下面严格两两嵌套。
(define OPENER_TEXT
  (String.concat "md,markdown,txt,text,log,rst,org,tex,adoc,"
    (String.concat "json,jsonl,csv,tsv,yml,yaml,toml,ini,cfg,conf,env,properties,xml,svg,diff,patch,"
      (String.concat "js,mjs,cjs,ts,jsx,tsx,json5,vue,svelte,scm,ss,rkt,sld,lisp,el,clj,"
        (String.concat "py,pyw,rb,php,pl,lua,sh,bash,zsh,fish,bat,cmd,ps1,sql,"
          (String.concat "asm,c,h,cc,cpp,cxx,hh,hpp,hxx,ino,cs,java,kt,kts,go,rs,swift,m,mm,dart,"
            (String.concat "v,sv,svh,vhd,vhdl,html,htm,xhtml,css,scss,sass,less,styl,mk,cmake,gradle,m4,awk"
                           "")))))))

(define build_openers
  (lambda ()
    (set! openers (new_list))
    ;; 图片 → 时光集（app/album.scm）：扩展名表与 album 的 ext_ok 保持一致
    ;; （stb_image 能解码的常见格式；改一处要同步改另一处）
    (push openers (mk2 "png,jpg,jpeg,bmp,gif,tga" "album"))
    ;; 纯文本 / 代码 / 日志 / 配置 → Markdown 阅读器：它不做类型筛选，**任何文件都按
    ;; 文本读入、按 Markdown 排版**（md 语法只是锦上添花），所以这张表可以很长——
    ;; 加一类文本就是往字符串里加一个扩展名（不含点、逗号分隔、大小写不敏感）。
    (push openers (mk2 OPENER_TEXT "markdown"))
    ;; 音频 → 音乐盒（app/musicbox.scm）：只列 (native Music) **实际能解码**的两种格式
    ;; （WAV / MP3，见 am_native_Music.h）；musicbox 收到绝对路径就直接打开播放该文件，
    ;; 并把列表换成它所在目录（上一首/下一首仍在同一目录里）。
    (push openers (mk2 "wav,mp3" "musicbox"))
    ;; 诊断行（e2e 据此断言"文本类扩展名表没被写坏"：二元 String.concat 写错时长度会明显偏小）
    (display "FMOPENERS n=") (display (length openers))
    (display " text_len=") (display (String.length OPENER_TEXT)) (newline)
    #t))

;; 文件名 → 应用名（#f = 没有可拉起的 App，调用方退化为显示详情）
(define opener_for
  (lambda (name)
    (define n (length openers))
    (define i 0)
    (define r #f)
    (while (< i n)
      { (if r
            #f
            (if (== (FSX.ext_match name (get_item (get_item openers i) 0)) 1)
                (set! r (get_item (get_item openers i) 1))
                #f))
        (set! i (+ i 1)) })
    r))

;; 打开一个文件：有映射 → 拉起对应 App（传绝对路径）；无映射 → 显示详情
(define op_open
  (lambda (name)
    (define app (opener_for name))
    (define ap #f)
    (if app
        { (set! ap (Fs.abspath (FSX.join cur name)))
          (if (null? ap)
              (say_warn "路径过长，无法作为启动参数传递")
              (if (App.launch_with app ap)
                  { (display "FMOPEN ") (display name) (display " -> ") (display app) (newline)
                    (say (String.concat "打开 " (String.concat name
                           (String.concat " → " app)))) }
                  (say_warn (String.concat "拉起失败：" app)))) }
        (show_info name))))

(define op_enter
  (lambda ()
    (define row (sel_row))
    (if row
        (if (== (get_item row 1) 1)
            (goto (FSX.join cur (get_item row 0)))
            (op_open (get_item row 0)))
        (op_up))))     ;; 选中 ".." 行（或空列表）= 返回上级

(define op_new_file
  (lambda ()
    (define def (String.concat (stamp) ".txt"))
    (define nm #f)
    (define name "")
    (define path "")
    (display "FMDEF file=") (display def) (newline)
    (set! nm (Ui.input_with "新建文件（默认 .txt）" def))
    ;; ① 整理名字：取消 → 空串；没写扩展名 → 补 ".txt"
    (if (null? nm) (set! name "") (set! name nm))
    (if (and (> (String.length name) 0) (== (String.length (FSX.ext_of name)) 0))
        (set! name (String.concat name ".txt"))
        #f)
    ;; ② 执行（平铺书写而不是层层嵌套 if：手工数嵌套括号太容易错，见 2026-11 教训）
    (if (== (String.length name) 0)
        (say "已取消（文件名为空）")
        { (set! path (FSX.join cur name))
          (if (Fs.exists path)
              (say_warn (String.concat "已存在：" name))
              { (if (Fs.write path "")
                    (say (String.concat "已新建文件 " name))
                    (say_warn "新建失败（不可写）"))
                (load_dir)
                (select_name name) }) })))

(define op_new_dir
  (lambda ()
    (define def (stamp))
    (define nm #f)
    (define name "")
    (define path "")
    (display "FMDEF dir=") (display def) (newline)
    (set! nm (Ui.input_with "新建目录" def))
    (if (null? nm) (set! name "") (set! name nm))
    (if (== (String.length name) 0)
        (say "已取消（目录名为空）")
        { (set! path (FSX.join cur name))
          (if (Fs.exists path)
              (say_warn (String.concat "已存在：" name))
              { (if (Fs.mkdir path)
                    (say (String.concat "已新建目录 " name))
                    (say_warn "新建目录失败（不可写）"))
                (load_dir)
                (select_name name) }) })))

(define op_rename
  (lambda ()
    (define row (sel_row))
    (define old "")
    (define nm "")
    (if row (set! old (get_item row 0)) #f)
    (if (== (String.length old) 0)
        (say "请先选择一个条目")
        { (set! nm (Ui.input_with "重命名 / 移动（可带 / 指定目录）" old))
          (if (null? nm) (set! nm "") #f)
          (if (or (== (String.length nm) 0) (String.equals nm old))
              (say "已取消（名字未变）")
              { (if (Fs.rename (FSX.join cur old) (FSX.join cur nm))
                    (say (String.concat "已重命名 "
                           (String.concat old (String.concat " → " nm))))
                    (say_warn "重命名失败（目标已存在或不可写）"))
                (load_dir)
                (select_name (FSX.leaf nm)) }) })))

(define op_delete
  (lambda ()
    (define row (sel_row))
    (define nm "")
    (define isd 0)
    (define path "")
    (define ok 0)
    (if row { (set! nm (get_item row 0)) (set! isd (get_item row 1)) } #f)
    (if (== (String.length nm) 0)
        (say "请先选择一个条目")
        { (set! path (FSX.join cur nm))
          (if (Ui.confirm "删除确认"
                          (if (== isd 1)
                              (String.concat "目录 " (String.concat nm
                                " 及其下全部内容将被删除，且不可恢复。"))
                              (String.concat "文件 " (String.concat nm " 将被删除，且不可恢复。"))))
              { (if (== isd 1)
                    (set! ok (remove_tree path))
                    (set! ok (if (Fs.remove path) 1 0)))
                (load_dir)
                (if (== ok 1)
                    (say (String.concat "已删除 " nm))
                    (say_warn "删除失败（不可写）")) }
              (say "已取消删除")) })))

(define op_up
  (lambda ()
    (if (String.equals cur ".")
        (say "已在资源根")
        { (goto (FSX.parent cur))
          (say (String.concat "上级 → " (dir_label))) })))

(define op_refresh
  (lambda ()
    { (load_dir)
      (say "已刷新") }))

;; ---- 复制 / 移动（预留位，见文件头的"扩展空间"说明）--------------------

(define op_copy
  (lambda ()
    (Ui.message "复制（预留）"
                (String.concat "复制尚未实现。落地方式：\n"
                  (String.concat "① build_ops 里把「复制」的可用标志置 1；\n"
                    (String.concat "② 实现本函数：小文件用 (Fs.read)+(Fs.write)，\n"
                      "   大文件/目录树在 am_native_Fs.c 加 Fs.copy 原语。"))))))

(define op_move
  (lambda ()
    (Ui.message "移动（预留）"
                ;; 二元的 (String.concat …) 只能两两拼（多传参数的结果未规定，实测会吞掉前半截）
                (String.concat "跨目录移动可用「重命名」完成：\n"
                  (String.concat "在重命名框里输入 目标目录/新名字。\n"
                                 "同名移动/覆盖策略待定，故单列此按钮占位。")))))

;; ---- 操作表（唯一按钮清单：绘制 / 命中 / 键盘都按表驱动）---------------
;; 每项 = (mk3 名称 处理函数 是否可用)；前 5 项画在第一排，其余画在第二排。

(define ops (cdr '(0)))

(define build_ops
  (lambda ()
    (set! ops (new_list))
    (push ops (mk3 "进入" op_enter 1))
    (push ops (mk3 "新建文件" op_new_file 1))
    (push ops (mk3 "新建目录" op_new_dir 1))
    (push ops (mk3 "重命名" op_rename 1))
    (push ops (mk3 "删除" op_delete 1))
    (push ops (mk3 "上级" op_up 1))
    (push ops (mk3 "复制" op_copy 0))   ;; 预留：可用标志 0 = 灰显
    (push ops (mk3 "移动" op_move 0))   ;; 预留
    (push ops (mk3 "刷新" op_refresh 1))
    #t))

;; 第 idx 个操作按钮的左上角；越界返回 #f
(define op_pos
  (lambda (idx)
    (define n (length ops))
    (if (or (< idx 0) (>= idx n))
        #f
        (if (< idx 5)
            (mk2 (+ 2 (* idx (+ BTN_W BTN_GAP))) BAR1_Y)
            (mk2 (+ 2 (* (- idx 5) (+ BTN_W BTN_GAP))) BAR2_Y)))))

;; 像素坐标 → 操作下标（#f = 不在任何按钮上）
(define op_hit
  (lambda (px py)
    (define row 0)
    (define base 0)
    (define i 0)
    (define p #f)
    (define r #f)
    (define stop 0)
    (if (and (>= py BAR1_Y) (< py (+ BAR1_Y BTN_H)))
        { (set! row 0) (set! base 0) }
        (if (and (>= py BAR2_Y) (< py (+ BAR2_Y BTN_H)))
            { (set! row 1) (set! base 5) }
            (set! row -1)))
    (if (>= row 0)
        { (set! i base)
          (while (and (< i (length ops)) (== stop 0))
            { (set! p (op_pos i))
              (if p
                  (if (and (>= px (get_item p 0)) (< px (+ (get_item p 0) BTN_W)))
                      { (set! r i) (set! stop 1) }
                      #f)
                  (set! stop 1))
              (set! i (+ i 1)) }) })
    r))

;; ---- 绘制 ----------------------------------------------------------------

(define draw_button
  (lambda (label x y enabled)
    (if (== enabled 1)
        { (frect x y BTN_W BTN_H 48 56 74)
          (drect x y BTN_W BTN_H 92 104 130)
          (dtxt label (+ x (Math.floor (/ (- BTN_W (FSX.text_w label)) 2))) (+ y 2) 226 232 244) }
        { (frect x y BTN_W BTN_H 32 34 40)
          (drect x y BTN_W BTN_H 60 64 74)
          (dtxt label (+ x (Math.floor (/ (- BTN_W (FSX.text_w label)) 2))) (+ y 2) 96 100 110) })
    #t))

(define draw_ops
  (lambda ()
    (define n (length ops))
    (define i 0)
    (define p #f)
    (define it #f)
    (while (< i n)
      { (set! p (op_pos i))
        (if p
            { (set! it (get_item ops i))
              (draw_button (get_item it 0) (get_item p 0) (get_item p 1) (get_item it 2)) }
            #f)
        (set! i (+ i 1)) })
    ;; 第二排右侧的提示（说明两枚灰按钮的来历）
    (dtxt "灰=预留" (- SW 52) (+ BAR2_Y 2) 70 76 90)
    #t))

;; 顶部的 ".." 行（返回上级目录）：根目录下变灰（按下只提示，不跳转）
(define draw_parent_row
  (lambda (y)
    (define cr 96)
    (define cg 100)
    (define cb 110)
    (if (== sel 0)
        { (frect 2 (+ y 1) (- SW 8) (- ROW_H 2) 40 50 68)
          (frect 2 (+ y 1) 3 (- ROW_H 2) 120 180 250) }
        #f)
    (if (not (at_root)) { (set! cr 138) (set! cg 190) (set! cb 255) } #f)
    (dtxt (if (at_root) "..   （已在资源根）" "..   上级目录") 10 (+ y ROW_TXT_DY) cr cg cb)
    #t))

(define draw_row
  (lambda (idx y)
    (define row (get_item rows idx))
    (define nm (get_item row 0))
    (define isd (get_item row 1))
    (define txt nm)
    (define cr 214) (define cg 222) (define cb 234)
    (define sz 0)
    ;; idx 是**条目**下标，显示行 = idx+1（0 是 ".."），高亮判定要用显示行
    (if (== (+ idx 1) sel)
        { (frect 2 (+ y 1) (- SW 8) (- ROW_H 2) 40 50 68)
          (frect 2 (+ y 1) 3 (- ROW_H 2) 120 180 250) }
        #f)
    (if (== isd 1)
        { (set! txt (String.concat nm "/"))
          (set! cr 138) (set! cg 190) (set! cb 255) }
        (set! txt nm))
    (dtxt (FSX.clip_text txt NAME_W) 10 (+ y ROW_TXT_DY) cr cg cb)
    (if (== isd 0)
        { (set! sz (get_item row 2))
          (if (> sz 0)
              (dtxt (FSX.human_size sz) SIZE_X (+ y ROW_TXT_DY) 104 116 138)
              #f) }
        #f)
    #t))

;; 右侧细滚动条（只在条目多于一屏时画）：滑块位置与大小都由**像素偏移**
;; scroll / max_scroll 推出（与列表的像素滚动同一口径，停在半行时滑块也是连续位置）
(define draw_scrollbar
  (lambda ()
    (define ms (max_scroll))
    (define bar 0)
    (define by 0)
    (if (> ms 0)
        { (set! bar (Math.floor (/ (* VIEW_H VIEW_H) (+ ms VIEW_H))))
          (if (< bar 14) (set! bar 14) #f)
          (set! by (+ LIST_Y (Math.floor (/ (* scroll (- VIEW_H bar)) ms))))
          (frect (- SW 4) LIST_Y 3 VIEW_H 32 38 50)
          (frect (- SW 4) by 3 bar 96 116 148) }
        #f)
    #t))

(define draw_info
  (lambda ()
    (define row (sel_row))
    (frect 0 (- INFO_Y 3) SW 16 26 30 38)
    (if (> flash_ttl 0)
        (dtxt (FSX.clip_text flash_text FLASH_W) 10 INFO_Y flash_r flash_g flash_b)
        (if row
            { (dtxt (FSX.clip_text
                               (String.concat "/" (FSX.join cur (get_item row 0))) INFO_PATH_W)
                             10 INFO_Y 150 172 200)
              (dtxt (if (== (get_item row 1) 1) "目录" "文件")
                             (- SW 54) INFO_Y 120 136 158) }
            ;; 选中 ".." 行时描述它（空目录/读不出来也一样——列表区另有专门提示）
            (dtxt (if (at_root) "..   资源根（没有更上级目录）"
                                          "..   点按返回上级目录")
                           10 INFO_Y 120 140 165)))
    #t))

;; 列表区：像素滚动 + 视口裁剪。
;; 裁剪为何必要：停在半行时首/尾两行只露半截，高亮条与字形的墨迹会溢出到页眉、
;; 信息行上；(Gfx.set_clip) 对 fill_rect / 字形绘制都生效（见 graphics.h 的裁剪矩形），
;; 所以这里先夹后画、画完立即 reset_clip（否则底栏按钮与滚动条也会被裁掉）。
(define draw_list
  (lambda ()
    (define n (n_disp))
    (define i 0)
    (define last 0)
    (define y 0)
    (Gfx.set_clip (sxi 0) (syi LIST_Y) (ssz SW) (ssz VIEW_H))
    (frect 0 LIST_Y SW VIEW_H 14 17 22)
    ;; 从“视口顶那一行”开始画，多画两行（上下各一行半截，其余交给裁剪）
    (set! i (Math.floor (/ scroll ROW_H)))
    (set! last (+ i (+ LIST_ROWS 2)))
    (if (> last n) (set! last n) #f)
    (while (< i last)
      { (set! y (- (+ LIST_Y (* i ROW_H)) scroll))
        (if (== i 0) (draw_parent_row y) (draw_row (- i 1) y))
        (set! i (+ i 1)) })
    ;; 空目录/读不出来时，在 ".." 行下面给一句提示
    (if (== (n_rows) 0)
        (dtxt (if (== err 1) "（目录无法读取）" "（空目录 · 用「新建文件/新建目录」开始）")
                       10 (+ (- (+ LIST_Y ROW_H) scroll) ROW_TXT_DY) 110 118 134)
        #f)
    (Gfx.reset_clip)
    #t))

;; 退出按钮（EX，屏幕像素口径）在**顶栏内垂直居中**：顶栏高 = 行高 × 1.6 随字际变，
;; 而 EX 的按钮几何是固定的 16 设计 px（真高 = round(16×RS) 屏幕 px）+ 默认贴顶 y=2，
;; 在更高的顶栏里会明显偏上。x 仍交给 EX 自己算（(EX.bx) 就是它的自动位置）。
(define draw_exit
  (lambda ()
    (EX.draw_button_at (EX.bx) (Math.round (/ (- (* HEAD_H RS) EX.btn_h) 2.0)))))

(define draw_all
  (lambda ()
    (frect 0 0 SW SH 14 17 22)
    (frect 0 0 SW HEAD_H 30 38 52)
    (dtxt "文件管理" 6 HEAD_TXT_Y 236 242 250)
    ;; 路径行 + 条目数（右上角留给 EX 的「退出」按钮）
    (dtxt (FSX.clip_text (dir_label) DIR_CLIP) 6 (+ PATH_Y TEXT_GAP) 150 172 200)
    (dtxt (String.concat (String.atom_to_string (n_rows)) " 项")
                   COUNT_X (+ PATH_Y TEXT_GAP) 120 136 158)
    (draw_list)
    (draw_scrollbar)
    (draw_info)
    (draw_ops)
    (draw_exit)
    (Gfx.refresh)
    #t))

;; ---- 输入 ----------------------------------------------------------------

(define handle_tap
  (lambda (px py)
    (define idx #f)
    (define op_idx #f)
    (define row #f)
    (define old 0)
    (set! op_idx (op_hit px py))
    (if op_idx
        (if (== (get_item (get_item ops op_idx) 2) 1)
            ((get_item (get_item ops op_idx) 1))
            (say "该操作尚未实现（预留位）"))
        (if (and (>= py LIST_Y) (< py (+ LIST_Y VIEW_H)))
            ;; 行号由**像素偏移**反算：视口顶对应内容的第 scroll 个像素
            { (set! idx (Math.floor (/ (+ (- py LIST_Y) scroll) ROW_H)))
              (if (and (>= idx 0) (< idx (n_disp)))
                  { (set! old sel)
                    (set! sel idx)
                    (clamp_sel)
                    ;; 再点已选中的行 = 进入 / 详情 / 上级（小屏没有双击）
                    (if (== old idx) (op_enter) #f) }
                  #f) }
            #f))
    #t))

;; 触屏：拖动 = **像素级跟手**滚动（指移多少内容移多少）+ 松手惯性。
;; 判据与手感细节：
;;   · 是否“拖动”看离按下点的**最大位移**（含横向），而不是纵向位移的累加：
;;     来回揉手不会把一次长拖动误判成点按；
;;   · 按下即断惯性（刹车）：这一下的松手不算点按（否则“想停住”会变成“打开了文件”）；
;;   · 速度用指数滑动平均（α=0.5）估，松手时若真的拖动过就交给 fling；
;;     手指停住不动时 dy=0，均值自然衰减，不会“停了很久一松手又飞出去”；
;;   · 只有**按下点落在列表视口内**才滚动（从底栏按钮上开始的拖动不误触列表）。
(define handle_touch
  (lambda ()
    (define dy 0)
    (define dx 0)
    (define ady 0)
    (define dur 0)
    (define vavg 0)
    (if (Touch.is_pressed)
        { (if (== prev_down 0)
              { (set! prev_down 1)
                (set! press_stop (if (== fling 0) 0 1))
                (set! fling 0)
                (set! sum_dy 0)
                (set! press_ms (Diag.ms))
                (set! drag_max 0)
                (set! drag_last (tdy))
                (set! press_x (tdx))
                (set! press_y (tdy))
                (set! press_in_list
                      (if (and (>= press_y LIST_Y) (< press_y (+ LIST_Y VIEW_H))) 1 0)) }
              #f)
          (set! dy (- (tdy) drag_last))
          (set! drag_last (tdy))
          (set! dx (- (tdx) press_x))
          (if (> (Math.abs dx) drag_max) (set! drag_max (Math.abs dx)) #f)
          (set! ady (Math.abs (- (tdy) press_y)))
          (if (> ady drag_max) (set! drag_max ady) #f)
          (if (and (== press_in_list 1) (not (== dy 0)))
              { (set! sum_dy (+ sum_dy dy))
                (set! scroll (- scroll dy))
                (set! dirty 1)
                (clamp_scroll) }
              #f) }
        { (if (== prev_down 1)
              { (set! prev_down 0)
                ;; 松手这一拍先把“最后一次没被采到的位移”补上：App 每拍只能采一次触屏
                ;; 电平（60Hz），一次快速划动的末段 10~20px 很容易落在两次采样之间；
                ;; 不在松手时补，手指移了 30px 内容却只走 20px——观感就是“没跟上”。
                (if (== press_in_list 1)
                    { (set! dy (- (tdy) drag_last))
                      (set! dx (- (tdx) press_x))
                      (if (> (Math.abs dx) drag_max) (set! drag_max (Math.abs dx)) #f)
                      (set! ady (Math.abs (- (tdy) press_y)))
                      (if (> ady drag_max) (set! drag_max ady) #f)
                      (if (not (== dy 0))
                          { (set! sum_dy (+ sum_dy dy))
                            (set! scroll (- scroll dy))
                            (set! dirty 1)
                            (clamp_scroll) }
                          #f) }
                    #f)
                ;; 刹车（按下时打断了惯性）只压制"点按"，不压制"真拖动后的甩"
                (if (< drag_max TAP_SLOP)
                    (if (== press_stop 0) (handle_tap press_x press_y) #f)
                    (if (== press_in_list 1)
                            { ;; 手势平均速度 → 惯性初速（与拍长无关；停住再抬手自然不甩）
                              (set! dur (- (Diag.ms) press_ms))
                              (if (< dur 1) (set! dur 1) #f)
                              (set! vavg (/ (* sum_dy 16.0) dur))
                              (display "FMDRAG px=")
                              (display (Math.floor scroll))
                              (display " v=")
                              (display (Math.floor (* vavg 10)))
                              (newline)
                              (if (> (Math.abs vavg) FLING_MIN_V)
                                  { (set! fling (clamp_fling vavg))
                                    (set! dirty 1)
                                    (display "FMFLING start=")
                                    (display (Math.floor scroll)) (newline) }
                                  #f) }
                            #f)) }
              #f) })
    #t))

(define handle_keys
  (lambda ()
    (define k 0)
    (set! k (Key.take_press))
    (while (not (== k 0))
      { (if (== k 1) { (set! sel (- sel 1)) (clamp_sel) } #f)
        (if (== k 2) { (set! sel (+ sel 1)) (clamp_sel) } #f)
        (if (== k 13) (op_enter) #f)
        (if (== k 8) (op_up) #f)
        (if (== k 127) (op_delete) #f)
        (set! k (Key.take_press)) })
    #t))

;; ---- 主循环 --------------------------------------------------------------

;; 节拍 60Hz；**只在脏的时候重绘**（空闲帧只做几次 native 取值，几乎不花 CPU）。
;; 脏的来源：目录重载 / 选中变化 / 滚动与惯性 / 反馈文案的出现与消失 /
;; 宿主模态框关闭或实例恢复（画面归自己，必须补一帧）。
(define tick
  (lambda ()
    { (EX.check)
      (if (App.modal_closed) (set! dirty 1) #f)
      (if (> flash_ttl 0)
          { (set! flash_ttl (- flash_ttl 1))
            (if (== flash_ttl 0) { (set! flash_text "") (set! dirty 1) } #f) }
          #f)
      (handle_keys)
      (handle_touch)
      ;; 滚轮（见「滚轮」段）：每拍先幂等重新声明认领（宿主在新实例冷启动 / 恢复时
      ;; 会清掉认领，重复声明无副作用），再把本拍到达的增量交给 handle_wheel 缓动落位。
      ;; 通道里的增量是**帧缓冲像素**，÷RS 换算成设计坐标（滚动量都在设计单位里算）。
      (if (== WHEEL_OK 1)
          { (Touch.wheel_enable)
            (set! wheel_total (Math.round (/ (Touch.wheel) RS))) }
          (set! wheel_total 0))
      (handle_wheel)
      (step_fling)
      (if (== dirty 1) { (set! dirty 0) (draw_all) } #f) }))

;; ---- 恢复钩子（从别的 App 返回 / 从后台恢复）----------------------------

;; 从别的 App 返回 / 从后台恢复：**重新扫一遍目录**。
;; 为什么不用 op_refresh：返回是常态（读文档、看图之后都会回），不该每次都闪一条
;; “已刷新”；而且这里必须自己把 dirty 置上（EX 的恢复钩子**代替**了重绘回调）。
;; 别的 App 可能刚保存/改名/删除了文件，不重扫就会显示过期的列表。
(define on_resume
  (lambda ()
    { (relayout)     ;; 别的 App 可能把字模换掉了：先按当前字模重算行高再重排
      (load_dir)
      (set! dirty 1)
      (display "FMRESUME ") (display cur) (newline) }))

;; ---- 启动 ----------------------------------------------------------------

(define boot
  (lambda ()
    { (layout_init)   ;; 等比缩放 + 竖向分区（任意逻辑分辨率；见布局段）
      (relayout)      ;; 行高 = 字体行高 × 1.6（见布局段）
      ;; 滚轮原生通道（见「滚轮」段）：WASM GUI 有，掌机/桌面/串口键盘没有
      ;; （返回 #f → WHEEL_OK 保持 0，滚轮全走页面合成的老路，行为不变）。
      ;; 必须在装定时器之前认领：页面收到第一个 wheel 事件时就要知道该走哪条通路。
      (if (Touch.wheel_available)
          (if (Touch.wheel_enable) (set! WHEEL_OK 1) #f)
          #f)
      (display "FMWHEEL ok=") (display WHEEL_OK) (newline)
      (build_ops)
      (build_openers)
      (load_dir)
      (draw_all)
      (set! dirty 0)
      (set! ts (System.set_interval TICK_MS tick)) }))

(EX.install_with draw_all)
(EX.on_resume on_resume)   ;; 返回/恢复时重扫当前目录（见 on_resume 的说明）
(boot)