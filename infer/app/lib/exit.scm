;; ============================================================================
;; 灵机 App 退出辅助库（Exit）—— 让硬 A/ESC 拥有 J2ME 那样的“挂断键”语义
;;
;; 为什么需要它：
;;   2026-10 的接口改造后，宿主不再抢着处理 A/ESC（见 infer/am_native_App.h）：
;;   它只把“用户按了返回”记成一条**返回请求**。谁来消费这条请求？答案是 App 自己。
;;   本模块把“消费 → 弹全局退出确认框 → 收尾 → 退出 / 留下继续”这套动作、
;;   以及触屏上那个可见的「退出」按钮，封成几个可组合的小接口。每个 App 三行：
;;
;;       (import EX "app/lib/exit.scm")   ; 与其它 (native ...)/(import ...) 放一起
;;       (EX.install_with 重绘函数)        ; 启动时一次（只要不重绘就用 (EX.install)）
;;       (EX.check)                       ; **每拍**一次（画完按钮、推屏之前）
;;
;;   装了它的 App 立刻获得：
;;     · 硬 A/ESC（或网页上的 ESC 按钮）→ 宿主弹出全局确认框「是否退出？确认 / 留下」；
;;     · 屏幕右上角统一的「退出」按钮（(EX.draw_button) 画，见下）——触屏不再派生
;;       “返回”软按键，所以每个 App 都要有一个可见入口，这一行就够。
;;
;; 接口：
;;       (EX.install)               —— 记录屏幕宽度（画按钮的几何基准）
;;       (EX.install_with 重绘函数)  —— 另登记“留下”之后的重绘函数，擦掉对话框残影
;;       (EX.check)                 —— 每拍轮询：返回请求 + 右上角按钮
;;       (EX.draw_button)           —— 画右上角「退出/返回」按钮（46x16；无触屏时不画）
;;       (EX.on_exit 收尾函数)       —— 用户确认退出后、实例销毁**前**调用一次：
;;                                     落盘、停外设、发“再见”帧都放这里。
;;       (EX.on_resume 恢复函数)     —— 从后台/挂起恢复（含从别的 App 返回）时调用一次，
;;                                     **代替**重绘函数（自己负责刷新数据 + 重绘）。
;;       (EX.set_style 底 描边 文字 按下) —— 按主题换按钮配色（四个参数都是调色板给的
;;                                     (r g b) 三元列表，见 app/lib/theme.scm）；不调就是
;;                                     下面的深色默认值，其它 App 逐像素不变。
;;
;; **轮询点是 App 自己的每拍**：装好之后再在每帧的绘制/逻辑路径里调一次
;;       (EX.check)
;;   （本目录各 App 都放在「画完右上角按钮、推屏之前」，即 (EX.draw_button) 之后、
;;     (Gfx.refresh) 之前。）这样一个 App 只保留**自己的**定时器，不会被本模块的
;;   定时器抢调度。
;;
;;   为什么按钮的命中判定交给宿主（(App.set_exit_button)）：
;;   本模块的 (EX.check) 跑在 App 自己的每拍上，慢节奏 App（例如星历 1000ms/拍）用
;;   "每拍采样触屏电平"根本抓不住一次 ~150ms 的点按——实测星历里点「退出」完全无反应。
;;   因此 (EX.draw_button) 会把按钮矩形登记给宿主，宿主在**触摸边沿**（事件级）判定命中，
;;   命中即等同硬 A/ESC 置"返回请求"，App 在下一次 (EX.check) 里照常弹全局确认框。
;;   本模块仍保留一份电平式的本地判定，作为没有该宿主服务的实现上的兜底。
;;
;;   为什么不再用本模块自己的 System.set_interval 轮询（2026-10-30 实测教训）：
;;   上游运行时每轮事件循环对**同一进程**只触发一个定时器回调（回调不可重入，
;;   其余的顺延到下一轮）。于是"App 的 tick + 本模块的 poll"两个 interval 会互相
;;   错开：实测 tick 间隔从 33ms 拉到约 63ms；而把 dt 钳到 50ms 防跳变的 App
;;   （如俄罗斯方块）就会每拍丢掉十几毫秒——重力、动画整体变慢。改为每拍
;;   (EX.check) 后，App 的节拍完全不受影响（探针 dt_sum 与墙钟一致）。
;;
;; 触屏退出入口（触屏不再派生“返回”软按键，所以每个 App 都要给一个可见入口）：
;;   —— 点按按钮 = 与硬 A/ESC 完全相同的流程（全局确认框 → 收尾 → 退出）。
;;      落在按钮内的那一次按下/松开沿会被 (EX.check) **吞掉**（不让 App 也响应这一下），
;;      所以 App 的输入代码一行都不用改。布局上只需保证右上角 54x18 不被占用。
;;
;; 按钮本身由通用控件库 app/lib/button.scm 绘制（圆角底 + 1px 描边 + 居中 12px 标签 +
;; 按下高亮）。本模块只负责几何、样式参数、宿主热区登记与点按 → 退出流程，不再自己
;; 拼 (Gfx.fill_rect) / (Gfx.draw_rect) / (Gfx.draw_text)（2026-11 统一到控件库）。
;;
;; 后台运行（P4）：
;;   退出确认框是**三按钮**的「确认 / 后台 / 留下」——中间那枚「后台」把实例冻结保留
;;   （解释器与内存池都不释放），回到应用列表后该项带「● 运行中」角标，选中即恢复同一
;;   实例。恢复时宿主会置 (App.resumed)，本模块据此调一次登记的重绘函数。
;;   App 自己也可以直接 (App.hide) 走同一条路（调用前把该落的盘先落完——冻结后不再
;;   有执行机会）。单实例平台（ESP32）没有后台能力，宿主按退出处理。
;;
;; 返回链（2026-11）：**退出会回到拉起本 App 的上一个 App**（若本实例是被别的 App 拉起的），
;;   确认框标题也随之变成「退出并返回 X？」；只有顶层 App（从应用列表进入）退出才回列表。
;;   「后台」语义不变：冻结本 App → 回应用列表（≈ home；「退出」才像 back）。
;;
;;   本模块据此把右上角按钮的文案也跟着变（(App.back_to) 非空 → 画「返回」，
;;   否则「退出」）：用户不必点开确认框才知道“这一下是回上一 App”。
;;   文案在**安装时**与**每次恢复时**各算一次（不是每拍），因为 (App.back_to) 会分配
;;   字符串（每拍取值等于每拍制造垃圾）。
;;
;; 恢复钩子（on_resume）：
;;   (EX.on_resume fn) —— 恢复时先跑 fn（自己刷新数据），**不再**另外调重绘函数；
;;   适用“返回后数据可能已过期”的 App：文件管理器在别的 App 保存/删改过文件后返回，
;;   必须重扫目录。没登记的 App 行为不变（仍只补一次重绘）。
;;
;;   于是“退出前落盘”在 App 里只值一行：
;;       (EX.install_with draw_all)
;;       (EX.on_exit do_save)                    ; 确认退出 → 先存盘 → 再销毁
;;
;; 两段式收尾（P2，见 am_native_App.h 的协议说明）：
;;   (App.exit) 返回 #t 只代表“用户同意了”，**不代表可以销毁**；宿主会留出
;;   2000ms 的收尾窗口（可跨多拍；期间 (App.is_active) 已为 #f）。本模块在调用
;;   收尾函数之后立刻 (App.exit_now) 宣告收尾完毕，宿主随即在帧末销毁。
;;   收尾函数里可以放心做多拍的事情（含再弹 (Ui.confirm ...) 询问用户）——
;;   模态框存续期间宿主会自动续期，不会把 App 从对话中掐断。
;;
;;   若收尾函数抛出运行时错误（进程停机），宿主按“进程已停”处理，仍会销毁实例，
;;   不会卡在收尾窗口里——但那就没有机会落盘了，所以收尾函数应尽量写简单。
;;
;; 零快照约定（为什么要有“重绘函数”）：
;;   退出确认框是**宿主画的**（ui_confirm_modal_*，与控制台/俄罗斯方块同款），
;;   关闭后画面暂时留着对话框像素，靠 App 重绘覆盖。绝大多数 App 每拍整屏重绘，
;;   (EX.install) 就够；只在对“有状态才重绘”的 App（计算器、二维码等）或长时间
;;   不刷新的 App 才需要 install_with。
;;
;; 语义要点（写错了会踩坑）：
;;   · (App.back_requested) 取走即清零。本模块独占消费它，App 自己别再读——
;;     否则两边抢，谁先读到谁处理，行为不确定。
;;   · (App.exit) 是**阻塞**调用：期间整个虚拟机进程（含本 App 的所有定时器）暂停，
;;     所以确认框存续期间 App 自然定住（与 J2ME 的 pause 同构），不需要额外代码。
;;   · 想用 A 做“应用内返回”（读信页回目录之类）的 App，别装本模块：自己
;;     `(if (App.back_requested) ...)` 处理即可（取走即清零，见上）。
;;
;; 解释器约束（manual.md，逐条遵守）：算术恒二参数；无 list/let；块内不 define；
;; System.set_interval 产值，必须用 set! 消费。
;;
;; 注意：模块内的名字**不要带点号**——`EX.xxx` 这种写法是“导入方”的引用形式，
;; 模块内 define 带点号会被当成模块别名成员访问而链接失败。
;; ============================================================================

(native App)
(native System)
(native Gfx)
(native Touch)

(import BTN "app/lib/button.scm")   ; 通用按钮控件（圆角底/描边/居中标签/按下高亮）

;; 排在导入方的名字请勿带点号——`EX.xxx` 是“导入方”的引用形式，模块内 define
;; 带点号会被当成模块别名成员访问而链接失败。

;; 屏幕宽度（画按钮时用；安装时记录，缺省 320）
(define sw 0)

;; 调用方「页眉/顶栏」的高度：显式给定时按钮在栏内**垂直居中**（markdown 阅读器等自己画
;; 顶栏的 App 用），不给则沿用旧的行为（贴顶 2k）。见 (EX.set_bar_h]。
(define bar_h 0)

;; 标签像素宽 / 中号字模行高（按钮几何随字号撑开的判据，见 scale_geom）
(define label_px
  (lambda (s) (Gfx.text_width_px (Gfx.font_role_px 1) s)))
(define line_px
  (lambda ()
    (define fi (Gfx.font_info (+ 256 1)))   ;; 0x100|1 = 语义中号
    (if (list? fi) (max2 1 (get_item fi 2)) 15)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))

;; “留下”之后要调用的重绘函数；#f 表示不需要（依赖 App 自己的重绘）
(define redraw_fn #f)

;; 用户确认退出后、销毁前的收尾函数；#f 表示不需要
(define cleanup_fn #f)

;; 从后台/挂起恢复时要调用的函数（通常 = 重扫数据 + 重绘）；#f 表示只补一次重绘
(define resume_fn #f)

;; ---- 「退出」按钮的几何 ---------------------------------------------------
;; 默认位置：屏幕**右上角**（btn_x < 0 表示按屏宽自动算）。少数布局把整屏都用满的
;; App（例如计算器：顶部整块是表达式/历史显示区）可用 (EX.draw_button_at x y)
;; 换到别的角落——例如左上角（右对齐的表达式很少顶到左边）。
;;
;; 分辨率自适应（2026-12-10）：下面四个数是 **320×240 设计基准值**，(scale_geom) 在
;; (install) 时按 k = min(W/320, H/240) 把它们等比放大后再用。
;; 为什么必须改：标签字模走语义档位（font 1 = 中号，px 随分辨率变：320×240 → 12px、
;; 480×360 → 18px、640×480 → 24px、960×720 → 36px），而几何原来写死 46×16——
;; 实测 640×480 上「退出」被 (BTN.clip_label) 裁成空串（可用 38px 放不下 2×24px 字），
;; 按钮变成一块空白的圆角底。等比放大后按钮与标签的相对比例在任何分辨率下都等于
;; 320×240（k = 1 时几何不变，逐像素输出与改动前完全一致）。
;; 小屏（k < 1）不缩小：按钮要保持可点（宁可占多一点）。
(define btn_w 46)
(define btn_h 16)
(define btn_x -1)
(define btn_y 2)
(define btn_margin 4)          ;; 距屏幕右缘 / 标签两侧内边距（设计 px）
(define k_scale 1.0)

(define scale_geom
  (lambda ()
    (define kx 0.0)
    (define ky 0.0)
    (set! sw (Gfx.width))
    (if (< sw 1) (set! sw 320) #f)
    (set! kx (/ sw 320.0))
    (set! ky (/ (Gfx.height) 240.0))
    (set! k_scale (if (< kx ky) kx ky))
    (if (< k_scale 1.0) (set! k_scale 1.0) #f)
    ;; 尺寸先按分辨率等比放大，再按**标签实测宽**与字号行高撑开：
    ;;   ① 标签字体固定为语义中号（见文件末尾的 (BTN.set_font btn 1)），用户把中号调到
    ;;      24px 以上时，46×16 的按钮装不下 2 个汉字——BTN 会把它裁成空串（实测
    ;;      320×240 + 中号 24px 上按钮变成一块空的圆角底，用户找不到退出入口）；
    ;;   ② 高度至少容纳一行中号字（行高 + 上下各 1 个设计 px 内缩）。
    ;; 正常字号/分辨率下 max() 两边都取前者，逐像素与改动前一致。
    (set! btn_w (max2 (Math.round (* 46.0 k_scale))
                      (+ (label_px "退出")
                         (Math.round (* 8.0 k_scale)))))
    (set! btn_h (max2 (Math.round (* 16.0 k_scale))
                      (+ (line_px) (Math.round (* 2.0 k_scale)))))
    ;; 纵向：给了栏高就在栏内居中（与栏内文字同一条中线），否则沿用贴顶 2k（旧行为）
    (set! btn_y (if (> bar_h 0)
                    (max2 0 (Math.floor (/ (- bar_h btn_h) 2)))
                    (Math.round (* 2.0 k_scale))))
    (set! btn_margin (Math.round (* 4.0 k_scale)))
    (BTN.set_radius btn (Math.round (* 4.0 k_scale)))
    (BTN.set_size btn btn_w btn_h)
    (BTN.set_pos btn 0 btn_y)
    #t))

;; 指定「顶栏高」：按钮在栏内垂直居中（0 = 取消，回到贴顶 2k）。
;; 由调用方在算好自己页眉高度后调（本模块不知道别人的版面）。会立即重算几何。
(define set_bar_h
  (lambda (h)
    (set! bar_h (if (and (number? h) (> h 0)) h 0))
    (scale_geom)      ;; 立即按新栏高重算按钮矩形（幂等；内部自己读屏宽）
    #t))

;; 按钮左上角（自动位置时按当前屏宽算）
(define bx
  (lambda ()
    (if (== sw 0) (set! sw (Gfx.width)) #f)
    (if (< btn_x 0) (- sw (+ btn_w btn_margin)) btn_x)))

;; 按钮控件（app/lib/button.scm 的描述表）：样式在文件末尾一次性配好，
;; 矩形每拍按 (bx) / btn_y / btn_w / btn_h 同步（见 sync_rect）。
(define btn (BTN.new))

;; 把按钮矩形同步为**当前**几何（(EX.draw_button_at) 会改 btn_x/btn_y）。
;; 为什么 (EX.check) 也要调：少数 App（fallingsand / forkqueue / waterpool）只轮询
;; (EX.check) 而**从不画这枚按钮**（它们有自己的返回入口）——若命中判定依赖
;; “上一帧画按钮时写进去的矩形”，那些 App 的按钮矩形会停在模块加载时的初值上，
;; 把屏幕左上角误当成退出按钮（实测：fallingsand 点左上材质按钮就弹退出确认框）。
;; 用 (BTN.set_pos)/(BTN.set_size) 就地改矩形，不产生每次分配。
(define sync_rect
  (lambda ()
    {
      (BTN.set_pos btn (bx) btn_y)
      (BTN.set_size btn btn_w btn_h)
    }))

;; 显示 / 隐藏（2026-12-01 新增；默认显示，其它 App 一行不用改）。
;;   (EX.set_shown 0) —— 隐藏右上角按钮：不画、把宿主热区清零、并把按钮矩形挪到屏幕外。
;;     矩形"挪到屏幕外"而不是只置一个标志，是为了让 (BTN.track) 的**电平记账照常跑**
;;     （p_prev 仍会更新）：否则"隐藏期间手指按在按钮位置、正好在重新显示的那一刻"会
;;     被当成一次上升沿而武装，松手就弹退出框。隐藏期间 track 永不命中也不吞沿，
;;     所以 App 自己照常收到那次触摸。
;;   (EX.check) 隐藏时仍照常处理硬 A/ESC 与恢复（只有按钮命中判定被跳过）。
;; shown = **当前生效**的显示状态（画/命中都用它）；want = 期望状态。
;; 区别只有一处：`(EX.set_shown 1)` 若正好发生在"手指还按着"的时候（= 正是这一下触摸
;; 把按钮唤出来的），要**等手指抬起**再真正生效 —— 否则 (BTN.track) 会把这一下的按下沿
;; 当成"按在退出按钮上"而武装，松手就弹退出框（而且宿主热区也会当场被登记上）。
;; 隐藏是立即生效的（不需要等手指）。
(define shown 1)
(define want 1)

;; 隐藏/待显示时把矩形挪到屏幕外：让 (BTN.track) 的电平记账照常跑，但永不命中、也不吞沿。
(define hide_rect
  (lambda ()
    {
      (BTN.set_pos btn 0.0 -1000.0)
      (BTN.set_size btn 1.0 1.0)
      (App.set_exit_button 0 0 0 0)
      #t }))

(define set_shown
  (lambda (v)
    {
      (set! want v)
      (if (== v 0) { (set! shown 0) (hide_rect) (BTN.reset btn) } #f)
      #t }))

;; 统一的「退出」按钮（深底 + 细描边 + 12px 字，与各 App 的 HUD 同色系）。
;; 按住期间画激活底色（BTN.armed），松手即走退出流程。
(define draw_button
  (lambda ()
    (if (== shown 0)
        (App.set_exit_button 0 0 0 0)
        (if (Touch.is_available)
            {
              (sync_rect)
              (BTN.draw_state btn (BTN.armed btn))
              ;; 把热区登记给宿主：点按由宿主在**触摸边沿**上判定，慢节奏 App 也不会漏
              (App.set_exit_button (BTN.x_of btn) (BTN.y_of btn) btn_w btn_h)
            }
            (App.set_exit_button 0 0 0 0)))))

;; 指定位置画按钮（少数把整屏用满的 App 用；同时更新命中判定用的矩形）
(define draw_button_at
  (lambda (px py)
    {
      (set! btn_x px)
      (set! btn_y py)
      (draw_button)
    }))

;; 按钮文案：被别的 App 拉起时画「返回」（退出 = 回上一个 App），顶层画「退出」。
;; 只在安装时与恢复时各算一次 —— (App.back_to) 每次调用都会分配一个字符串，
;; 每拍取值等于每拍制造垃圾（本模块的 (EX.check) 跑在 App 每一拍上）。
;; 诊断行 EXBTN label=... 供端到端回归断言（与 FM/MD 各 App 的诊断行同一风格）。
(define apply_label
  (lambda ()
    (if (null? (App.back_to))
        { (BTN.set_label btn "退出")
          (display "EXBTN label=退出") (newline) }
        { (BTN.set_label btn "返回")
          (display "EXBTN label=返回") (newline) })))

;; 退出流程（硬 A/ESC 与按钮共用）：
;;   (App.exit) 确认（#t）→ 收尾函数 → 宣告收尾完毕（宿主帧末销毁）；留下（#f）→ 重绘。
(define do_exit
  (lambda ()
    {
      ;; App.exit 会阻塞解释器。先结束本次按钮手势，避免返回后旧释放分支再次进入这里。
      (BTN.reset btn)
      (Touch.take_release)
      (if (App.exit)
          {
            (if cleanup_fn (cleanup_fn) #f)
            (App.exit_now)
          }
          (if redraw_fn (redraw_fn) #f))
    }))

;; 每拍调用一次（App 自己的 tick 里，画完按钮、推屏之前）：
;;   ① 硬 A/ESC 的返回请求 → 全局确认框；
;;   ② 右上角按钮：按下落在按钮内 → 武装并**吞掉**该按下沿；在按钮内松手 → 吞掉松开沿 +
;;      走同一条退出流程。用「电平 + 命中」判定而不是无条件 take_press，
;;      是为了不把 App 自己的点按吃掉（落在别处的按下沿原样留给 App）。
(define check
  (lambda ()
    {
      ;; 刚从后台/挂起恢复（含从别的 App 返回）：挂起期间画面归别人，必须补一次重绘；
      ;; 顺带刷新按钮文案（返回链可能在这期间变了：被拉起 / 从列表进来变成顶层）。
      ;; 登记了 resume_fn 就交给它做（它负责刷数据 + 重绘），否则只补一次重绘。
      (if (App.resumed)
          { (apply_label)
            (if resume_fn
                (resume_fn)
                (if redraw_fn (redraw_fn) #f)) }
          #f)
      (if (App.back_requested) (do_exit) #f)
      ;; 按钮命中/点按交给控件：(BTN.track) 内部做电平→边沿判定，按下落在按钮内即
      ;; 武装并吞掉按下沿，在按钮内松手返回 #t 并吞掉松开沿（与旧实现逐条一致）。
      ;; 待显示 → 手指已抬起才生效（见 set_shown 的说明）
      (if (and (== want 1) (== shown 0) (not (Touch.is_pressed)))
          { (set! shown 1) (sync_rect) (BTN.reset btn) }
          (if (== shown 0) (hide_rect) #f))
      ;; 先 sync_rect：不画按钮的 App（fallingsand/forkqueue/waterpool）也要用当前几何。
      ;; 隐藏态**不**同步：矩形要留在屏幕外（见 set_shown 的说明）。
      (if (== shown 1) (sync_rect) #f)
      (if (BTN.track btn) (do_exit) #f)
    }))

;; 安装：记录屏幕宽度（画按钮的几何基准）+ 按当前返回链定按钮文案。
;; **不**再安装定时器（轮询点是 (EX.check)）。
;; 为什么安装时就能知道返回链：宿主在**目标上前台之前**就写好了 back_rel，
;; 冷启动的 boot（本函数所在处）读到的 (App.back_to) 已经是本次拉起的结果。
(define install
  (lambda ()
    {
      (scale_geom)            ;; 按钮几何按逻辑分辨率等比放大（内含 sw = (Gfx.width)）
      (apply_label)
    }))

;; 同上，并登记“留下”之后的重绘函数
(define install_with
  (lambda (redraw)
    (set! redraw_fn redraw)
    (install)))

;; 登记退出前的收尾函数（落盘/停外设/最后一帧提示）；在 install 之前或之后皆可
(define on_exit
  (lambda (cleanup)
    (set! cleanup_fn cleanup)))

;; 按主题换按钮配色（参数是 (r g b) 三元列表）。只有需要跟随主题的 App
;; （目前是 Markdown 阅读器）调它；不调就是本文件末尾那套深色默认值。
(define set_style
  (lambda (bg border text active)
    {
      (BTN.set_bg btn (get_item bg 0) (get_item bg 1) (get_item bg 2))
      (BTN.set_border btn (get_item border 0) (get_item border 1) (get_item border 2))
      (BTN.set_text_color btn (get_item text 0) (get_item text 1) (get_item text 2))
      (BTN.set_active_bg btn (get_item active 0) (get_item active 1) (get_item active 2))
    }))

;; 登记“从后台/挂起恢复”时要跑的函数（刷数据 + 重绘）；不登记则只补一次重绘。
;; 例：文件管理器 (EX.on_resume rescan) —— 别的 App 可能刚改/删过文件。
(define on_resume
  (lambda (fn)
    (set! resume_fn fn)))

;; ---- 按钮样式（通用控件的参数，全部有默认值；这里只覆盖与默认不同的部分）----
;; 深底 60/62/74 + 细描边 120/124/140 + 12px 抗锯齿字 225/228/235，与各 App 的 HUD 同色系；
;; 激活（按住）底色用各 App 通用强调色 116/172/226；圆角 4px。
;; 宽度 46：12px 字模下「退出」两字步进 24px，加上两侧各 4px 内边距与 1px 描边共需 34px，
;; 46 给到 ~11px 的左右余量（原 36 太窄：可用宽度 28px 只剩 2px 余量，观感拥挤；
;; 而裁剪逻辑又为…预留半角位，直接画成了「退…」——见 doc/AGENTS.md 2026-11-15（五））。
;; 字体固定 1（12px 抗锯齿），不再跟随 App 的 (Gfx.set_font)——统一按钮的字号。
(BTN.set_label btn "退出")
(BTN.set_font btn 1)
(BTN.set_text_color btn 225 228 235)
(BTN.set_bg btn 60 62 74)
(BTN.set_active_bg btn 116 172 226)
(BTN.set_radius btn 4)
(BTN.set_border btn 120 124 140)
(BTN.set_pos btn 0 btn_y)
(BTN.set_size btn btn_w btn_h)
