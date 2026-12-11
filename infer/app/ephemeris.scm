;@id=ephemeris
;@title=玲珑星历
;@version=2026-12-11
;; ============================================================================
;; 星历 · 农历（Ephemeris / Nongli）—— 灵机应用程序（单页布局）
;;
;; 一屏内并排呈现两类信息（原为 ephemeris.scm / nongli.scm 两个 App，2026-11 合并）：
;;   · 星历：太阳/月亮地平坐标 · 月相（相位角/照亮比/月相名）· 月盘亮肢与倾斜 · VSOP87 校对
;;   · 农历：农历年月日（含闰月）· 干支纪年/月/日 · 生肖 · 本月中气 · 下一节气 · 下朔
;;
;; 本 App 是**薄壳**：全部天文计算来自共享模块 app/lib/ephem.scm（纯计算库），
;; 这里只负责「读系统时间 → 驱动库 → 用 Gfx 绘制文字与天空页背景」。

;; 天空页背景（2026-12-07，2026-12-11 改为固定半径计算）：来自 app/lib/atmos.scm
;; 的大气散射算法库。
;;   · 默认 bg_model=2（「模型3/5」Nishita多次）；按 6px 粗采样 + 双线性放大，
;;     只画在天空圆盘内，保持全亮度（不加暗遮罩）；循环里还可选「散射关」
;;     （不调 Atmos，圆盘内画暗蓝底，只留网格/日月/轨迹）；
;;   · 底色**固定按半径 60px 的天盘计算**（Atmos.setup 的 radius 恒为 60，粗表
;;     22x22），绘制时按像素比例双线性放大到实际天空盘（半径 = 0.27·屏宽/0.45·内容区高）。
;;     这样背景计算量与分辨率无关：960x720 与 320x240 付同样的代价。
;;   · 坐标网格用加色方式叠加，颜色 (8,16,32)，参照 celestial.c 赤道网格；
;;   · 底栏（数据页/天空页共用，无边框按钮同 app/waterpool.scm）：
;;     [模型n/5][设定时间][日轨迹][实时] 手动?   [数据][天空]；
;;     设定时间打开加减步进器模态框（年/月/日/时/分 五列；点 +/- 单步、长按连发；
;;     「此刻」取系统当前时刻，「取消」不改，「确认」生效）；日轨迹开关周日弧线；
;;     实时从手动时刻回到当前时刻并恢复时钟运行；
;;   · 所有按钮（含页签、模态框）复用 app/lib/button.scm 的命中/点按，绘制走
;;     draw_flat_btn（三态：常态/选中/按下，无描边），按下必有高亮。
;;
;; 输入：当前系统时间（本地库 Time：UTC 整数日 + 当日秒）+ 项目默认观测点
;;       南京 119.0°E / 32.0°N / UTC+8（取自 ui_app.c 中 global_state 的初值）。
;;
;; 刷新节奏（P0「惰性天空」）：输入仍每 100ms 采样；数据页 1 Hz 整页重绘（全是文字）。
;;   天空页只画会变的部分：时钟文字 1 Hz；日月位置每 SKY_ASTRO_SEC(20s) 重算并只重画
;;   右上/左下/右下三块读数；整幅天空（背景+网格+轨迹+日月盘）只在事件时重画：
;;   进页 / 切模型 / 切日轨迹 / 改时刻 / 背景粗表过时 / 日月标记移动 1 像素 /
;;   轨迹推进一批。按钮按下只重画底栏，模态框打开/步进只叠画遮罩+面板（不重画天空）。
;;   昂贵绘制前有视觉提示：整幅天空重绘前顶栏蓝条「正在计算...」；轨迹分拍建表中
;;   左列显示「轨迹推算中」（见 busy_show / draw_sky_info）。
;;
;; ---- 单页排版（320x240 设计基准 → 任意分辨率 / 任意字号，见下节「版面度量」）--
;;
;; 320x240 / 12px 中号字模 / 中号行高 15px 下**现在**的基准版面：
;;
;;   顶栏 y=0..24（高 = 1.6×行高）
;;   y=7   玲珑仪简版 · 南京 119.0°E 32.0°N            [退出 46x17 @ 右上角]
;;   ── 内容区 y=24..216（高 192 = 屏高 − 两栏）──────────────────────────────
;;   y=24  2026-10-20 10:00:03 UTC+8
;;   y=40  ───── 分组分隔线 ─────
;;   y=48  太阳   高度 +40.34°   方位 143.82°
;;   y=65  月亮   高度 -49.56°   方位  80.96°
;;   y=81  ─────
;;   y=88  月相   相位角 74.5°  照亮 63.4%  上弦月
;;   y=105 月盘   亮肢 253.3°   倾斜 215.6°  北向 18.9°
;;   y=121 ─────
;;   y=129 农历   丙午马  九月十一
;;   y=146 干支   丙午年 戊戌月 丁卯日
;;   y=163 中气   霜降 10-23 17:36
;;   y=180 节气   霜降 10-23 17:36   下朔 11-09 15:04
;;   y=195 ─────
;;   y=202 VSOP87 黄经 206.703°   日地 0.9959 AU
;;   ── 底栏 y=216..240（高 = 1.6×行高）────────────────────────────────────
;;   y=220 [模型n/5][设定时间][日轨迹][实时] 手动?   [数据][天空]
;;
;; 与改造前的差别只有一处：顶栏/底栏按需求固定为 1.6×行高（旧版没有顶栏、底栏 16px），
;; 于是行块从 203 压到 192 高，各行 y 相应上移/微压；**行与列的相对比例保持不变**
;; （设计值 DH_* 就是旧 y 减 19，(sxf/syf) 按度量换算，见下文「设计基准行位置」）。
;;
;; 排版约定（下面每条都已改成相对量）：
;;   · 标签列固定在设计 x=6（暗灰蓝），字段名（高度/方位/…）中灰，数值按主题着色；
;;   · 数值列左边界对齐（设计 x=44 起；月相/月盘/VSOP 组的数值列按字段名宽度顺延），
;;     数值、日期、时刻一律**分片绘制**（符号/整数/小数/单位各一片，降垃圾量），见下；
;;   · 分组用 1px 暗分隔线；数据行按内容区等比分布，底栏贴屏幕底沿；
;;   · 顶栏（标题）与底栏（按钮/页签）高度都是 **1.6 × 中号行高**（需求）；
;;     右上角的「退出/返回」按钮由 app/lib/exit.scm 画在顶栏内（(EX.set_bar_h)）。
;;
;; ---- 与合并前的关系 --------------------------------------------------------
;;   · 字段一个都没丢，只是把两个 App 各自的「小标题 + 若干行」压成「标签 + 一行」：
;;     太阳/月亮各由 3 行（小标题 + 高度 + 方位）压成 1 行，月相/月盘同理；
;;     农历的「年月日 + 干支」两行保留，节气与下朔并到一行，年表与 VSOP87 移到页脚。
;;   · 农历年表在后台按拍推进（每拍 4 步，约 1.3 s 算完），算完前农历组显示进度；
;;     因只有一页，进度与星历数据同帧可见，不需要切页。
;;   · 只保留**一个** System.set_interval：上游每轮事件循环对同一进程只触发一个
;;     定时器回调，多定时器会互相拖延（教训见 app/lib/exit.scm 头部）。
;;   · 星历数据在本帧内先算好并快照到 v_* 变量，再跑农历推算（后者会改写 ephem 的
;;     时间基与黄经中间量），绘制只读快照 —— 两组数据互不污染。
;;
;; ---- 农历算法（移植自 infer/nongli.c，其星历部分来自 ephemeris.c = J. Meeus AA）--
;;   · 牛顿迭代求朔（月日黄经差 = 0）与中气（太阳黄经 = 330°,0°,30°,…,300°）
;;   · 无中气之月为闰月，闰月序号继承前一个月
;;   · 农历年界：含「雨水」的朔望月为正月，其朔日落在本公历年
;;   · 干支纪年（1984 甲子）/纪月（五虎遁）/纪日（1900-01-31 甲辰为基准）、生肖
;;   · 北京时间民用日编号 cst_day_number 统一判定月首/日序（避免时刻偏差）
;;
;; 时间表示：与星历库一致，用 (dn, sod)（UTC 整数日 + 当日秒），避免 32 位宿主
;;   上大数浮点（儒略日）的精度损失。
;;
;; 命名约定：标识符一律下划线分隔（不使用短划线）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Time)
(native Touch)

(import Ephem "app/lib/ephem.scm")
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 全局退出确认
(import Atmos "app/lib/atmos.scm") ; 天空页背景：大气散射算法库
(import BTN "app/lib/button.scm") ; 底栏/模态框按钮控件

;; ============================================================================
;; 版面度量：320x240 设计基准 → 任意逻辑分辨率 / 任意字号
;; ============================================================================
;;
;; 设计基准（320x240；中号 12px 抗锯齿字模：半角步进 7px / 全角步进 12px / 行高 15px）：
;;   · 横向：设计 x 乘 XS（= max(全角步进/12, 屏宽/320)）—— 正常搭配下两者相等，
;;     字号偏小时按屏宽铺开、偏大时按字宽（宁可右侧略裁也不压字）；
;;   · 纵向：内容区各行的设计 y 乘 YS = 内容区高 / 203 —— 行块按比例填满内容区；
;;   · 数字/半角分片用**实测数字步进 AD**（基准 7px）推算单元格，不再写死 7；
;;   · 顶栏 / 底栏高度 = 1.6 × 中号行高（需求）；内容区 = 屏幕余下的全部高度；
;;   · 天空盘：圆心 = 内容区中心，半径 = min(0.27·屏宽, 0.45·内容区高)（基准 86px）。
;;
;; 为什么按字模度量而不是按分辨率：中号字号由宿主的语义档位决定（320x240→12px、
;; 480x360/480x480→18px、640x480→24px、960x720→36px；用户还能在设置页改），而字模的
;; 行高/步进与字号并不严格线性（烧录字模行高表 15/23/30/45）。全部写成相对量后，任何
;; 「分辨率 × 字号」组合下版面比例都与 320x240 基准一致：文字不互相压叠、也不被裁掉。
;;
;; 版面度量在 layout_init 里算（模块加载时调一次；从后台恢复时经 (EX.on_resume)
;; 重算一次，以便用户改过字号后返回仍是对的）。

;; 设计基准宽（只作为「相对比例」的来源，不再直接当像素用；竖向比例用 DCH）
(define DW 320.0)

;; 内容区各行的设计位置（相对内容区顶 = 旧版面 y 减 19）
(define DH_CLOCK 0)
(define DH_SEP1 17)
(define DH_SUN 25)
(define DH_MOON 43)
(define DH_SEP2 60)
(define DH_PHASE 68)
(define DH_DISC 86)
(define DH_SEP3 103)
(define DH_LUNAR 111)
(define DH_GANZHI 129)
(define DH_TERM 147)
(define DH_TERM2 165)
(define DH_SEP4 181)
(define DH_VSOP 188)
(define DCH 203.0)              ; 基准内容区高（旧 y=19..222 的行块）

;; ---- 运行时度量（下面的值是 320x240 基准值；layout_init 按实际屏/字号重算）----
(define PW 320)                 ; 屏幕宽（帧缓冲像素）
(define PH 240)                 ; 屏幕高
(define FM 12)                  ; 中号字号（px）
(define LH 15)                  ; 中号行高（px）
(define FW 12)                  ; 全角步进（px）
(define AD 7)                   ; 数字/半角步进（px）
(define ASC 10)                 ; CJK 墨迹上高（px；栏内文字垂直居中用）
(define XS 1.0)                 ; 设计 x → 屏幕 x
(define YS 1.0)                 ; 设计行位置 → 屏幕
(define TOPBAR_H 24)            ; 顶栏高 = 1.6 × 中号行高
(define BOTBAR_H 24)            ; 底栏高 = 1.6 × 中号行高
(define CTOP 24)                ; 内容区顶（= 顶栏高）
(define CH 192)                 ; 内容区高
(define TITLE_Y 7)              ; 顶栏标题墨迹顶
(define BAR_Y 216)              ; 底栏顶
(define BH 16)                  ; 底栏按钮/页签高
(define BR 7)                   ; 按钮圆角
(define SKY_CX 160)             ; 天空盘圆心
(define SKY_CY 120)
(define SKY_R 86)               ; 天空盘半径（高度 0° 地平圈）
(define SKS 1.0)                ; 天空图元比例（= SKY_R / 86）

;; 右上角「退出/返回」按钮的矩形（与 app/lib/exit.scm 的 (EX) 同口径；见 layout_init）
(define EX_W 46) (define EX_H 17) (define EX_X 270) (define EX_Y 3)

;; 底栏按钮矩形（屏幕像素；BTN 的命中直接用触屏坐标比对，故这里就是最终矩形）
(define MODEL_X 4) (define MODEL_W 53)
(define TIME_X 61) (define TIME_W 56)
(define TRACK_X 121) (define TRACK_W 44)
(define LIVE_X 169) (define LIVE_W 32)
(define MANUAL_X 205) (define MANUAL_Y 223)
(define TAB_Y 221) (define TAB_W 36) (define TAB_H 16)
(define TAB_X0 244)             ; 「数据」
(define TAB_X1 280)             ; 「天空」

;; 模态框（屏幕像素；面板按字号等比缩放后整块居中）
(define MOD_X 8) (define MOD_Y 8) (define MOD_W 304) (define MOD_H 224)
(define MSX 1.0) (define MSY 1.0)   ; 面板内设计坐标缩放（= 面板尺寸 / 304,224）
(define MCOL_N 5)
(define MCOL_X0 10) (define MCOL_W 56) (define MCOL_GAP 5)
(define MCOL_LBL_CY 60) (define MCOL_UP_Y 74) (define MCOL_VAL_Y 96)
(define MCOL_DN_Y 124) (define MSTEP_H 20) (define MVAL_H 26)
(define MACT_Y 152) (define MACT_W 88) (define MACT_H 24)

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))

;; ---- 设计坐标 → 屏幕像素的助手 -------------------------------------------
;; x 乘 XS；内容区的行先加内容区顶再乘 YS；长度按 XS 缩放（>0 时至少 1px）。
(define sxf (lambda (x) (Math.round (* x XS))))
(define syf (lambda (y) (+ CTOP (Math.round (* y YS)))))
(define ssz (lambda (v) (if (<= v 0.0) 0 (max2 1 (Math.round (* v XS))))))
;; 天空页角块：内容区顶往下 k 行 / 内容区底往上 k 行（行高 = 中号行高）
(define skyrow (lambda (k) (+ CTOP (* k LH))))
(define skybot (lambda (k) (- (+ CTOP CH) (* k LH))))
;; 模态框内：设计坐标（面板左上角 8,8 为原点）→ 屏幕像素
(define mdx (lambda (x) (+ MOD_X (Math.round (* (- x 8.0) MSX)))))
(define mdy (lambda (y) (+ MOD_Y (Math.round (* (- y 8.0) MSY)))))
(define mcol_x (lambda (c) (+ MCOL_X0 (* c (+ MCOL_W MCOL_GAP)))))

;; 标题（数据页与天空页共用）
(define TITLE "玲珑仪简版 · 南京 119.0°E 32.0°N")

;; 页签（两页共用，右下角）：[数据][天空]
(define page 0)                 ; 0 = 数据页（文字），1 = 天空页（地平坐标图）
(define page_dirty 0)           ; 1 = 换页后本拍需要重绘

;; ---- 版面度量 ------------------------------------------------------------
(define layout_init
  (lambda () {
    (set! PW (Gfx.width))
    (set! PH (Gfx.height))
    (if (< PW 1) (set! PW 320) #f)
    (if (< PH 1) (set! PH 240) #f)
    ;; ---- 中号字模度量（字号由宿主语义档位给，行高/步进按实际字模量）----
    (set! FM (Math.round (Gfx.font_role_px 1)))
    (if (< FM 8) (set! FM 12) #f)
    (if (> FM 48) (set! FM 48) #f)
    (define fi (Gfx.font_info_px FM))
    (set! FW (if (list? fi) (get_item fi 1) FM))
    (set! LH (if (list? fi) (get_item fi 2) (Math.round (* 1.25 FM))))
    (if (< FW 4) (set! FW 12) #f)
    (if (< LH 4) (set! LH 15) #f)
    (set! AD (Math.round (/ (Gfx.text_width_px FM "00") 2.0)))
    (if (< AD 3) (set! AD (Math.round (/ (* FW 7.0) 12.0))) #f)
    (if (< AD 3) (set! AD 7) #f)
    (define gm (Gfx.glyph_metrics FM 20013))      ; 「中」= 0x4E2D（CJK 墨迹上高）
    (set! ASC (if (list? gm) (get_item gm 1) (Math.round (* 0.66 LH))))
    (if (< ASC 4) (set! ASC (Math.round (* 0.66 LH))) #f)
    ;; ---- 顶栏 / 底栏 = 1.6 × 中号行高；内容区 = 其余全部高度 ----
    (set! TOPBAR_H (Math.round (* 1.6 LH)))
    (set! BOTBAR_H TOPBAR_H)
    (set! CTOP TOPBAR_H)
    (set! CH (- PH (* 2 BOTBAR_H)))
    (if (< CH 24) (set! CH 24) #f)
    ;; ---- 横/纵比例 ----
    ;; 横向取「字宽比例」与「屏宽比例」的较大者：
    ;;   · 正常搭配（宿主字号档位随分辨率走）两者相等，版面与 320x240 基准严格同比例；
    ;;   · 用户把字号调得比分辨率档位**小**时按屏宽铺开（字距变大，仍不重叠，占满屏宽）；
    ;;   · 调得比档位**大**时按字宽（XS > 屏宽比例）—— 没有任何折行机制，宁可右侧略裁，
    ;;     也不能让数值压到下一个字段名上。
    (set! XS (max2 (/ (* 1.0 FW) 12.0) (/ (* 1.0 PW) DW)))
    (set! YS (/ (* 1.0 CH) DCH))
    (set! TITLE_Y (max2 0 (Math.round (/ (- TOPBAR_H ASC) 2.0))))
    ;; ---- 天空盘：内容区中心 + 相对半径 ----
    (set! SKY_CX (Math.floor (/ PW 2.0)))
    (set! SKY_CY (+ CTOP (Math.floor (/ CH 2.0))))
    (set! SKY_R (Math.round (min2 (* 0.27 PW) (* 0.45 CH))))
    (if (< SKY_R 12) (set! SKY_R 12) #f)
    (set! SKS (/ (* 1.0 SKY_R) 86.0))
    ;; ---- 底栏：按钮高/圆角/内边距/宽度都按字号实测 ---------------------------------
    (set! BH (max2 8 (Math.round (* LH 1.0666667))))     ; 基准 16px（= 16/15 行高）
    (set! BAR_Y (- PH BOTBAR_H))
    (set! BR (max2 2 (Math.round (* 7.0 XS))))           ; 基准圆角 7px
    (define pad (max2 2 (Math.round (* 4.0 XS))))        ; 标签两侧内边距（基准 4px）
    (define gap (max2 1 (Math.round (* 4.0 XS))))        ; 按钮间距（基准 4px）
    (define by (+ BAR_Y (Math.floor (/ (- BOTBAR_H BH) 2.0))))
    ;; 模型按钮按**最宽标签**（「模型5/5」/「散射关」）定宽：切模型时按钮不抖动
    (set! MODEL_W (+ (+ (max2 (Gfx.text_width_px FM "模型5/5")
                              (Gfx.text_width_px FM "散射关")) pad) pad))
    (set! TIME_W (+ (+ (Gfx.text_width_px FM "设定时间") pad) pad))
    (set! TRACK_W (+ (+ (Gfx.text_width_px FM "日轨迹") pad) pad))
    (set! LIVE_W (+ (+ (Gfx.text_width_px FM "实时") pad) pad))
    (set! MODEL_X (max2 1 (Math.round (* 4.0 XS))))
    (set! TIME_X (+ (+ MODEL_X MODEL_W) gap))
    (set! TRACK_X (+ (+ TIME_X TIME_W) gap))
    (set! LIVE_X (+ (+ TRACK_X TRACK_W) gap))
    (set! MANUAL_X (+ (+ LIVE_X LIVE_W) gap))
    (set! MANUAL_Y (+ by (Math.floor (/ (- BH ASC) 2.0))))
    ;; 右上角「退出/返回」按钮的几何（与 app/lib/exit.scm 的 scale_geom 一致）：
    ;; k = min(W/320, H/240)，宽 ≥46k 且装得下「退出」两字 + 两侧 4k，高 ≥16k 且容一行中号字，
    ;; 在顶栏内垂直居中。缓存下来：本地电平兜底判定每拍都要用，不能每拍重新量字宽。
    (define k (max2 1.0 (min2 (/ (* 1.0 PW) 320.0) (/ (* 1.0 PH) 240.0))))
    (set! EX_W (max2 (Math.round (* 46.0 k))
                     (+ (Gfx.text_width_px FM "退出") (Math.round (* 8.0 k)))))
    (set! EX_H (max2 (Math.round (* 16.0 k)) (+ LH (Math.round (* 2.0 k)))))
    (set! EX_X (- (- PW (Math.round (* 4.0 k))) EX_W))
    (set! EX_Y (max2 0 (Math.floor (/ (- TOPBAR_H EX_H) 2.0))))
    ;; 页签贴右下角（基准：两枚 36x16 紧邻，右边距 4）
    (define tpad (max2 2 (Math.round (* 6.0 XS))))
    (set! TAB_W (+ (+ (Gfx.text_width_px FM "数据") tpad) tpad))
    (set! TAB_X1 (- (- PW (max2 1 (Math.round (* 4.0 XS)))) TAB_W))
    (set! TAB_X0 (- TAB_X1 TAB_W))
    (set! TAB_Y by)
    (set! TAB_H BH)
    ;; ---- 模态框：面板按字号等比缩放，整块居中（小屏时钳到屏内留 2px 边）----
    (define msx (/ (* 1.0 FW) 12.0))
    (define msy (/ (* 1.0 LH) 15.0))
    (define pw2 (min2 (Math.round (* 304.0 msx)) (- PW 4)))
    (define ph2 (min2 (Math.round (* 224.0 msy)) (- PH 4)))
    (set! MOD_W pw2) (set! MOD_H ph2)
    (set! MOD_X (Math.floor (/ (- PW pw2) 2.0)))
    (set! MOD_Y (Math.floor (/ (- PH ph2) 2.0)))
    (set! MSX (/ (* 1.0 pw2) 304.0))
    (set! MSY (/ (* 1.0 ph2) 224.0))
    (set! MCOL_X0 (mdx 10))
    (set! MCOL_W (Math.round (* 56.0 MSX)))
    (set! MCOL_GAP (Math.round (* 5.0 MSX)))
    (set! MCOL_LBL_CY (mdy 60))
    (set! MCOL_UP_Y (mdy 74))
    (set! MCOL_VAL_Y (mdy 96))
    (set! MCOL_DN_Y (mdy 124))
    (set! MSTEP_H (Math.round (* 20.0 MSY)))
    (set! MVAL_H (Math.round (* 26.0 MSY)))
    (set! MACT_Y (mdy 152))
    (set! MACT_W (Math.round (* 88.0 MSX)))
    (set! MACT_H (Math.round (* 24.0 MSY)))
    ;; 诊断行：分辨率/字号/比例，供端到端回归断言（与 [bridge] screen= 同风格）
    (display "[ephemeris] screen=") (display PW) (display "x") (display PH)
    (display " font=") (display FM) (display " lh=") (display LH)
    (display " bar=") (display TOPBAR_H)
    (display " xs=") (display (Math.to_fixed XS 3))
    (display " ys=") (display (Math.to_fixed YS 3))
    (display " skyR=") (display SKY_R)
    (display " panel=") (display MOD_X) (display ",") (display MOD_Y)
    (display ",") (display MOD_W) (display ",") (display MOD_H)
    ;; 底栏控件矩形（端到端回归据此点按，不用猜标签宽度）
    (display " model=") (display MODEL_X) (display ",") (display MODEL_W)
    (display " time=") (display TIME_X) (display ",") (display TIME_W)
    (display " track=") (display TRACK_X) (display ",") (display TRACK_W)
    (display " live=") (display LIVE_X) (display ",") (display LIVE_W)
    (display " tabs=") (display TAB_X0) (display ",") (display TAB_W)
    (display " btnY=") (display BAR_Y) (display ",") (display BH)
    (newline)
  }))

;; 中号字一行（y = 墨迹顶，与旧版 (Gfx.draw_text) 的 y 语义一致，但字号显式给定：
;; 不依赖宿主 (Gfx.set_font) 的单例状态，跨 App 不串扰）。
(define txt (lambda (s x y r g b) (Gfx.draw_text_px FM s x y r g b)))
(define txtc (lambda (s cx cy r g b) (Gfx.draw_text_centered_px FM s cx cy r g b 1)))

(layout_init)

;; ============================================================================
;; 通用格式化（两页共用）
;; ============================================================================

(define absv (lambda (v) (if (< v 0.0) (- 0.0 v) v)))

(define padz
  (lambda (s n) {
    (define r s)
    (while (< (String.length r) n) { (set! r (String.concat "0" r)) })
    r
  }))

(define pad2
  (lambda (n) {
    (define v (Math.floor n))
    (if (< v 10.0)
        (String.concat "0" (String.atom_to_string v))
        (String.atom_to_string v))
  }))

;; 时分：由当日秒（可为小数）给出 "HH:MM"（仅供 fmt_time_bj 拼接中气时刻；
;; 该串每日只变几次，不是每秒生成的新串，不构成驻留表增长源）
(define hhmm
  (lambda (sod) {
    (define h (Math.floor (/ sod 3600.0)))
    (define mi (Math.floor (/ (- sod (* h 3600.0)) 60.0)))
    (String.concat (pad2 h) (String.concat ":" (pad2 mi)))
  }))

;; ============================================================================
;; 星历：显示量（本帧快照）与计算
;; ============================================================================

(define v_y 1970)
(define v_m 1)
(define v_d 1)
(define v_h 0)
(define v_mi 0)
(define v_s 0)
(define v_sun_az 0.0)
(define v_sun_alt 0.0)
(define v_moon_az 0.0)
(define v_moon_alt 0.0)
(define v_phase 0.0)                ; 相位角（度）
(define v_k 0.0)                    ; 月面照亮比例
(define v_elong 0.0)                ; 月日黄经差（度，定月相名用）
(define v_bright_pa 0.0)            ; 亮肢方位角（度）
(define v_tilt 0.0)                 ; 月盘倾斜角（度）
(define v_north 0.0)                ; 天球北向角（度）
(define v_vsop_lon 0.0)             ; VSOP87 校对黄经（度）
(define v_vsop_r 0.0)               ; 日地距离（AU）
(define v_ldays 0)                  ; 本地民用日编号（天空页按它缓存周日轨迹）

;; 时刻偏移 / 手动模式（底栏「设定时间」加减步进器模态框，两页共用）
(define manual 0)
(define manual_days 0)
(define manual_sod 0.0)
(define ep_cur_days 0)
(define ep_cur_sod 0.0)
(define time_dirty 0)

(define now_shifted
  (lambda () {
    (if (== manual 0)
        { (set! ep_cur_days (Time.utc_days)) (set! ep_cur_sod (Time.utc_sod)) }
        #f)
  }))

(define phase_name
  (lambda (e) (cond ((< e 22.5) "新月（朔）")
                    ((< e 67.5) "娥眉月")
                    ((< e 112.5) "上弦月")
                    ((< e 157.5) "盈凸月")
                    ((< e 202.5) "满月（望）")
                    ((< e 247.5) "亏凸月")
                    ((< e 292.5) "下弦月")
                    ((< e 337.5) "残月")
                    (else "新月（朔）"))))

;; 只刷新本地民用时（UTC+8 的年月日时分秒 + 本地日号）：便宜、不动日月位置。
;; 天空页的 1 Hz 时钟文字只需要它，不必每秒重算整套星历。
(define time_compute
  (lambda () {
    (now_shifted)
    (define udays ep_cur_days)
    (define usod ep_cur_sod)
    (define ldays udays)
    (define lsod (+ usod Ephem.TZ_SEC))
    (if (>= lsod 86400) { (set! lsod (- lsod 86400)) (set! ldays (+ ldays 1)) })
    (Ephem.civil ldays)
    (set! v_y (Ephem.get_civ_y))
    (set! v_m (Ephem.get_civ_m))
    (set! v_d (Ephem.get_civ_d))
    (set! v_h (Math.floor (/ lsod 3600.0)))
    (set! v_mi (Math.floor (/ (- lsod (* v_h 3600.0)) 60.0)))
    (set! v_s (- lsod (+ (* v_h 3600.0) (* v_mi 60.0))))
    (set! v_ldays ldays)
  }))

;; 读时 → 驱动星历库 → 把结果**快照**进 v_*（此后本帧不再依赖 ephem 的模块状态，
;; 农历推算可以随意改写时间基/黄经中间量而不影响本组数值）。
(define astro_compute
  (lambda () {
    (time_compute)
    (define udays ep_cur_days)
    (define usod ep_cur_sod)
    ;; 库的时间基（UT）
    (Ephem.set_time udays usod)
    (Ephem.set_gmst)
    ;; 日月位置与各种角度
    (Ephem.moon_equatorial)
    (Ephem.sun_equatorial)
    (Ephem.sun_altaz)
    (set! v_sun_az (Ephem.get_az))
    (set! v_sun_alt (Ephem.get_alt))
    (Ephem.moon_altaz)
    (set! v_moon_az (Ephem.get_az))
    (set! v_moon_alt (Ephem.get_alt))
    (Ephem.moon_phase)
    (set! v_phase (Ephem.get_phase))
    (Ephem.moon_bright_limb)
    (set! v_bright_pa (Ephem.get_bright_pa))
    (Ephem.moon_tilt)               ; 内部会改写 eq_az/eq_alt，故上面已先取值
    (set! v_tilt (Ephem.get_disk_tilt))
    (set! v_north (Ephem.get_tilt_north))
    (Ephem.vsop_sun)
    (set! v_vsop_lon (Ephem.get_vsop_lon))
    (set! v_vsop_r (Ephem.get_vsop_r))
    (set! v_k (* 0.5 (+ 1.0 (Math.cos (Ephem.to_rad v_phase)))))
    (set! v_elong (Ephem.norm360 (- (Ephem.get_moon_lon) (Ephem.get_sun_lon))))
  }))

;; ============================================================================
;; 农历：常量表
;; ============================================================================

;; 十二中气对应的太阳黄经（0=雨水…11=大寒）
(define major_term_lon '(330 0 30 60 90 120 150 180 210 240 270 300))
;; 十二中气名
(define term_names '("雨水" "春分" "谷雨" "小满" "夏至" "大暑"
                     "处暑" "秋分" "霜降" "小雪" "冬至" "大寒"))
;; 月名（正月…腊月）
(define month_names '("正" "二" "三" "四" "五" "六" "七" "八" "九" "十" "冬" "腊"))
;; 农历日名
(define lunar_day_names '("初一" "初二" "初三" "初四" "初五" "初六" "初七" "初八" "初九" "初十"
                          "十一" "十二" "十三" "十四" "十五" "十六" "十七" "十八" "十九" "二十"
                          "廿一" "廿二" "廿三" "廿四" "廿五" "廿六" "廿七" "廿八" "廿九" "三十"))
;; 天干 / 地支 / 生肖
(define stems '("甲" "乙" "丙" "丁" "戊" "己" "庚" "辛" "壬" "癸"))
(define branches '("子" "丑" "寅" "卯" "辰" "巳" "午" "未" "申" "酉" "戌" "亥"))
(define zodiacs '("鼠" "牛" "虎" "兔" "龙" "蛇" "马" "羊" "猴" "鸡" "狗" "猪"))
;; 五虎遁年起月法：甲/己→丙寅，乙/庚→戊寅，丙/辛→庚寅，丁/壬→壬寅，戊/癸→甲寅
(define month_gan_start '(2 4 6 8 0 2 4 6 8 0))
;; 二十四节气名（按太阳黄经 315° 起每 15° 一个：315=立春, 330=雨水, 345=惊蛰, 0=春分, …）
(define term24_names '("立春" "雨水" "惊蛰" "春分" "清明" "谷雨" "立夏" "小满"
                       "芒种" "夏至" "小暑" "大暑" "立秋" "处暑" "白露" "秋分"
                       "寒露" "霜降" "立冬" "小雪" "大雪" "冬至" "小寒" "大寒"))

;; ---- 推算结果（模块级；Animac 无多值返回）----------------------------------

(define out_year 0)
(define out_month 0)
(define out_day 0)
(define out_leap 0)
(define out_ok 0)
(define out_ystr "")
(define out_dstr "")
(define out_mname "")
(define out_dname "")
(define out_zodiac "")
(define out_mgz "")
(define out_dgz "")
(define out_termname "")
(define out_termtime "")

;; ---- 小工具 ---------------------------------------------------------------

(define pmod
  (lambda (a n) {
    (define v (mod a n))
    (if (< v 0.0) { (set! v (+ v n)) })
    v
  }))

;; (dn, sod) → 北京时间 "MM-DD HH:MM"
(define fmt_time_bj
  (lambda (dn sod) {
    (define ldays dn)
    (define lsod (+ sod Ephem.TZ_SEC))
    (if (>= lsod 86400.0) { (set! lsod (- lsod 86400.0)) (set! ldays (+ ldays 1)) })
    (Ephem.civil ldays)
    (String.concat (pad2 (Ephem.get_civ_m))
      (String.concat "-"
        (String.concat (pad2 (Ephem.get_civ_d))
          (String.concat " " (hhmm lsod)))))
  }))

;; ---- 星历库驱动：在任意时刻求值（牛顿迭代用）------------------------------

;; 把 (dn, sod) 归一化（sod ∈ [0, 86400)），写回 nrm_dn / nrm_sod
(define nrm_dn 0)
(define nrm_sod 0.0)
(define normalize_time
  (lambda (dn sod) {
    (define s sod)
    (define d dn)
    (while (>= s 86400.0) { (set! s (- s 86400.0)) (set! d (+ d 1)) })
    (while (< s 0.0) { (set! s (+ s 86400.0)) (set! d (- d 1)) })
    (set! nrm_dn d)
    (set! nrm_sod s)
  }))

;; 在 (dn, sod) 之后 off_sec 秒处求「月日黄经差」（归一化到 (−180,180]）
(define diff_at
  (lambda (dn sod off_sec) {
    (normalize_time dn (+ sod off_sec))
    (Ephem.set_time nrm_dn nrm_sod)
    (define f (Ephem.moon_sun_diff))
    (if (> f 180.0) { (set! f (- f 360.0)) })
    f
  }))

;; 在 (dn, sod) 之后 off_sec 秒处求太阳视黄经
(define sunlon_at
  (lambda (dn sod off_sec) {
    (normalize_time dn (+ sod off_sec))
    (Ephem.set_time nrm_dn nrm_sod)
    (Ephem.sun_lon)
  }))

;; 迭代求朔（月日黄经差 = 0）：结果写入 nm_dn / nm_sod
;;
;; NOTE 1：不用 nongli.c 的数值微分牛顿法。32 位宿主浮点有效尾数约 19 位，
;;         黄经差量级 100° 时分辨率约 1e-4°；0.001 天步长只引起 1.2e-5° 的变化，
;;         差分会退化成量化噪声，导数失真会让迭代跳到错误的朔。
;; NOTE 2：也不用较大步长的中心差分——虽然导数可用，但多一倍求值开销。这里
;;         直接采用「月日黄经差的平均速率」作固定斜率（与 find_solar_term 对
;;         太阳用 0.9856 °/天同构）：真实速率在 11.3~13.2 °/天之间，误差因子
;;         |1 - 12.19/rate| < 0.1，三四步即收敛到 1e-5 天以内，且完全无差分噪声。
(define nm_dn 0)
(define nm_sod 0.0)
(define find_new_moon
  (lambda (dn0 sod0) {
    (define dn dn0)
    (define sod sod0)
    (define i 0)
    (define f 0.0)
    (define dj 0.0)
    (while (< i 20) {
      (set! f (diff_at dn sod 0.0))
      (set! dj (/ (- 0.0 f) 12.19))
      (if (> dj 20.0) { (set! dj 20.0) })
      (if (< dj -20.0) { (set! dj -20.0) })
      (normalize_time dn (+ sod (* dj 86400.0)))
      (set! dn nrm_dn)
      (set! sod nrm_sod)
      (set! i (+ i 1))
      (if (< (Math.abs dj) 0.000001) { (set! i 20) })
    })
    (set! nm_dn dn)
    (set! nm_sod sod)
  }))

;; 牛顿迭代求中气（太阳黄经 = target）：结果写入 mt_dn / mt_sod
(define mt_dn 0)
(define mt_sod 0.0)
(define find_solar_term
  (lambda (dnx sdx target) {
    (normalize_time dnx sdx)
    (define dn0 nrm_dn)
    (define sod0 nrm_sod)
    (define dn dn0)
    (define sod sod0)
    (define i 0)
    (define f 0.0)
    (define dj 0.0)
    (while (< i 20) {
      (set! f (Ephem.norm360 (- (sunlon_at dn sod 0.0) target)))
      (if (> f 180.0) { (set! f (- f 360.0)) })
      (set! dj (/ (- 0.0 f) 0.9856))        ; 太阳黄经变化率 °/天
      (normalize_time dn (+ sod (* dj 86400.0)))
      (set! dn nrm_dn)
      (set! sod nrm_sod)
      (set! i (+ i 1))
      (if (< (Math.abs dj) 0.000001) { (set! i 20) })
    })
    ;; 折叠到初值 ± 半年内（与 nongli.c 的 PERIOD/2 折叠等价）
    (define dd (+ (- dn dn0) (/ (- sod sod0) 86400.0)))
    (while (> dd 182.625) {
      (normalize_time dn (- sod (* 365.25 86400.0)))
      (set! dn nrm_dn) (set! sod nrm_sod)
      (set! dd (- dd 365.25))
    })
    (while (< dd -182.625) {
      (normalize_time dn (+ sod (* 365.25 86400.0)))
      (set! dn nrm_dn) (set! sod nrm_sod)
      (set! dd (+ dd 365.25))
    })
    (set! mt_dn dn)
    (set! mt_sod sod)
  }))

;; ---- 年表缓存与分帧推算 ---------------------------------------------------
;; nm_list：升序 ((dn sod) ...)   —— 朔
;; mt_list：升序 ((dn sod idx) ...) —— 中气（idx = 0..11，对应 major_term_lon）

(define synodic 29.5306)
(define cache_year -999999)
(define nm_list '())
(define nm_n 0)
(define mt_list '())
(define mt_n 0)

(define tbl_ready 0)                ; 0 = 推算中，1 = 就绪
(define build_kind 0)               ; 0 = 朔表，1 = 中气表
(define build_i 0)
(define build_total 0)
(define build_year 0)
(define raw_list '())               ; 临时收集（cons 构建，不用 push）
(define cur_dn 0)                   ; 朔表游标
(define cur_sod 0.0)

;; 列表插入（升序，按首字段 dn），函数式构建
(define insert_pair
  (lambda (lst x) {
    (if (null? lst)
        (cons x '())
        (if (< (get_item x 0) (get_item (car lst) 0))
            (cons x lst)
            (cons (car lst) (insert_pair (cdr lst) x))))
  }))
(define sort_pairs
  (lambda (lst) {
    (define out '())
    (define cur lst)
    (while (not (null? cur)) {
      (set! out (insert_pair out (car cur)))
      (set! cur (cdr cur))
    })
    out
  }))

;; 启动一年表推算：确定需要覆盖的时间范围与步数
(define build_begin
  (lambda (ystart) {
    (set! build_year ystart)
    (set! build_kind 0)
    (set! build_i 0)
    (set! raw_list '())
    (set! nm_list '())
    (set! mt_list '())
    (set! tbl_ready 0)
    ;; 朔表游标：公历年 ystart 的 1 月 1 日之前 1 个朔望月
    (set! cur_dn (- (Ephem.days_from_civil ystart 1 1) 40))
    (set! cur_sod 0.0)
    (set! build_total 0)
  }))

;; 推算一步：解一个朔或一个中气
(define build_step
  (lambda () {
    (if (== build_kind 0)
        {
          ;; ---- 朔表：覆盖 ystart 与 ystart+1 两年 ----
          (find_new_moon cur_dn cur_sod)
          (set! raw_list (cons (cons nm_dn (cons nm_sod '())) raw_list))
          (set! build_i (+ build_i 1))
          ;; 游标前移 0.8 个朔望月，继续求下一个
          (normalize_time nm_dn (+ nm_sod (* 0.8 (* synodic 86400.0))))
          (set! cur_dn nrm_dn)
          (set! cur_sod nrm_sod)
          (define end_dn (+ (Ephem.days_from_civil (+ build_year 1) 12 31) 10))
          (if (or (> cur_dn end_dn) (>= build_i 40))
              {
                (set! nm_list (sort_pairs raw_list))
                (set! nm_n (length nm_list))
                (set! raw_list '())
                (set! build_kind 1)
                (set! build_i 0)
              })
        }
        {
          ;; ---- 中气表：ys 年 12 个 + (ys+1) 年 12 个 ----
          (define yr build_year)
          (define k build_i)
          (if (>= k 12) { (set! yr (+ yr 1)) (set! k (- k 12)) })
          (define start_dn (Ephem.days_from_civil yr 1 1))
          ;; 以年初太阳黄经确定初值（nongli.c 的 Bug1 修复）
          (Ephem.set_time start_dn 0)
          (define lon0 (Ephem.sun_lon))
          (define target (get_item major_term_lon k))
          (define diff (Ephem.norm360 (- target lon0)))
          (define guess_sec (* (/ diff 0.9856) 86400.0))
          (find_solar_term start_dn guess_sec target)
          ;; 只保留落在该公历年 ±30 天内的中气
          (define lo (- start_dn 30))
          (define hi (+ (Ephem.days_from_civil (+ yr 1) 1 1) 30))
          (if (and (>= mt_dn lo) (<= mt_dn hi))
              { (set! raw_list (cons (cons mt_dn (cons mt_sod (cons k '()))) raw_list)) })
          (set! build_i (+ build_i 1))
          (if (>= build_i 24)
              {
                (set! mt_list (sort_pairs raw_list))
                (set! mt_n (length mt_list))
                (set! raw_list '())
                (set! cache_year build_year)
                (set! tbl_ready 1)
              })
        })
  }))

;; 每拍推进 BUILD_BATCH 步（每步一解，避免单拍超时）；返回 1 表示本拍推进过
;; （调用方据此刷新进度显示，也在"刚好算完"的那一拍补算农历结果）。
(define BUILD_BATCH 4)
(define build_batch
  (lambda () {
    (define did 0)
    (define k 0)
    (while (and (== tbl_ready 0) (< k BUILD_BATCH)) {
      (build_step)
      (set! did 1)
      (set! k (+ k 1))
    })
    did
  }))

;; 确保覆盖指定农历年（必要时重启推算）
(define ensure_year
  (lambda (ystart) {
    (if (not (== cache_year ystart)) { (build_begin ystart) })
  }))

;; ---- 农历推算（移植 nongli.c: lunar_calculate）-----------------------------

;; 在 mt_list 中取第 i 项的第 j 个字段
(define mt_item (lambda (i j) (get_item (get_item mt_list i) j)))
(define nm_item (lambda (i j) (get_item (get_item nm_list i) j)))

(define lunar_compute
  (lambda (dn sod) {
    (define today_cst (Ephem.cst_day_number dn sod))
    ;; 本地（北京）日期决定「公历年」的取法（与 nongli.c 一致：1 月归上一年）
    (Ephem.civil today_cst)
    (define gy (Ephem.get_civ_y))
    (define gm (Ephem.get_civ_m))
    (define ystart (if (< gm 2) (- gy 1) gy))
    (set! out_ok 0)
    (if (and (== tbl_ready 1) (== cache_year ystart))
        {
          ;; ---- 定位当前朔望月 ----
          (define mi 0)
          (define found 0)
          (define mstart_dn 0)
          (define mstart_sod 0.0)
          (define mnext_dn 0)
          (define mnext_sod 0.0)
          (while (and (< mi (- nm_n 1)) (== found 0)) {
            (define a_cst (Ephem.cst_day_number (nm_item mi 0) (nm_item mi 1)))
            (define b_cst (Ephem.cst_day_number (nm_item (+ mi 1) 0) (nm_item (+ mi 1) 1)))
            (if (and (>= today_cst a_cst) (< today_cst b_cst))
                {
                  (set! found 1)
                  (set! mstart_dn (nm_item mi 0))
                  (set! mstart_sod (nm_item mi 1))
                  (set! mnext_dn (nm_item (+ mi 1) 0))
                  (set! mnext_sod (nm_item (+ mi 1) 1))
                })
            (set! mi (+ mi 1))
          })
          (if (== found 1)
              {
                (define mstart_cst (Ephem.cst_day_number mstart_dn mstart_sod))
                (define mnext_cst (Ephem.cst_day_number mnext_dn mnext_sod))
                (set! out_day (+ (- today_cst mstart_cst) 1))
                ;; ---- 本月中气 ----
                (define ti 0)
                (define tcount 0)
                (define tfirst -1)
                (define tlast_prev -1)
                (while (< ti mt_n) {
                  (define t_cst (Ephem.cst_day_number (mt_item ti 0) (mt_item ti 1)))
                  (if (and (>= t_cst mstart_cst) (< t_cst mnext_cst))
                      {
                        (set! tcount (+ tcount 1))
                        (if (== tfirst -1) { (set! tfirst ti) })
                      })
                  (if (< t_cst mstart_cst) { (set! tlast_prev ti) })
                  (set! ti (+ ti 1))
                })
                ;; ---- 闰月判定 ----
                (define mnum 0)
                (set! out_leap 0)
                (if (== tcount 0)
                    {
                      (set! out_leap 1)
                      (if (>= tlast_prev 0) { (set! mnum (mt_item tlast_prev 2)) })
                    }
                    { (set! mnum (mt_item tfirst 2)) })
                (set! out_month (+ mnum 1))
                (set! out_mname (String.concat
                                  (String.concat (if (== out_leap 1) "闰" "") (get_item month_names mnum))
                                  "月"))
                (define di (- out_day 1))
                (if (< di 0) { (set! di 0) })
                (if (> di 29) { (set! di 29) })
                (set! out_dname (get_item lunar_day_names di))
                ;; 本月中气的名称与时刻
                (if (>= tfirst 0)
                    {
                      (set! out_termname (get_item term_names (mt_item tfirst 2)))
                      (set! out_termtime (fmt_time_bj (mt_item tfirst 0) (mt_item tfirst 1)))
                    }
                    { (set! out_termname "无（闰月）") (set! out_termtime "") })
                ;; ---- 农历年：含「雨水」的朔望月为正月，其朔日在 ystart 年 ----
                (define zhengyu_cst 0)
                (define found_zy 0)
                (define i2 0)
                (while (and (< i2 (- nm_n 1)) (== found_zy 0)) {
                  (define a_cst2 (Ephem.cst_day_number (nm_item i2 0) (nm_item i2 1)))
                  (define b_cst2 (Ephem.cst_day_number (nm_item (+ i2 1) 0) (nm_item (+ i2 1) 1)))
                  (define j2 0)
                  (while (and (< j2 mt_n) (== found_zy 0)) {
                    (define t_cst2 (Ephem.cst_day_number (mt_item j2 0) (mt_item j2 1)))
                    (if (and (>= t_cst2 a_cst2) (< t_cst2 b_cst2) (== (mt_item j2 2) 0))
                        {
                          (Ephem.civil a_cst2)
                          (if (== (Ephem.get_civ_y) ystart)
                              { (set! zhengyu_cst a_cst2) (set! found_zy 1) })
                          (set! j2 mt_n)
                        }
                        { (set! j2 (+ j2 1)) })
                  })
                  (set! i2 (+ i2 1))
                })
                (define lyear ystart)
                (if (and (== found_zy 1) (< today_cst zhengyu_cst)) { (set! lyear (- ystart 1)) })
                (set! out_year lyear)
                ;; ---- 干支 ----
                (define ygan (pmod (- lyear 1984) 10.0))
                (define yzhi (pmod (- lyear 1984) 12.0))
                (set! out_ystr (String.concat (get_item stems ygan) (get_item branches yzhi)))
                (set! out_zodiac (get_item zodiacs yzhi))
                (define mgan (pmod (+ (get_item month_gan_start ygan) mnum) 10.0))
                (define mzhi (pmod (+ mnum 2) 12.0))
                (set! out_mgz (String.concat (get_item stems mgan) (get_item branches mzhi)))
                (define base_dn (Ephem.days_from_civil 1900 1 31))
                (define off (- today_cst base_dn))
                (define dgan (pmod off 10.0))
                (define dzhi (pmod (+ off 4) 12.0))
                (set! out_dgz (String.concat (get_item stems dgan) (get_item branches dzhi)))
                (set! out_ok 1)
              })
        })
  }))

;; ---- 下一个朔 / 下一个节气 ------------------------------------------------

(define next_nm_dn 0)
(define next_nm_sod 0.0)
(define next_nm_ok 0)

(define find_next_new_moon
  (lambda (dn sod) {
    (define i 0)
    (define found 0)
    (set! next_nm_ok 0)
    (while (and (< i nm_n) (== found 0)) {
      (define a_dn (nm_item i 0))
      (define a_sod (nm_item i 1))
      (if (or (> a_dn dn) (and (== a_dn dn) (> a_sod sod)))
          {
            (set! next_nm_dn a_dn)
            (set! next_nm_sod a_sod)
            (set! next_nm_ok 1)
            (set! found 1)
          })
      (set! i (+ i 1))
    })
  }))

(define next_term_dn 0)
(define next_term_sod 0.0)
(define next_term_idx 0)

(define find_next_term
  (lambda (dn sod) {
    (Ephem.set_time dn sod)
    (define lon (Ephem.sun_lon))
    ;; 下一个 15° 整倍数（严格大于当前黄经）
    (define k (Math.floor (/ lon 15.0)))
    (define target (* 15.0 (+ k 1)))
    (define diff (Ephem.norm360 (- target lon)))
    (find_solar_term dn (* diff (/ 86400.0 0.9856)) target)
    (set! next_term_dn mt_dn)
    (set! next_term_sod mt_sod)
    ;; 名称索引：黄经 315° 为立春 ⇒ idx = ((target + 45) / 15) mod 24
    (set! next_term_idx (pmod (/ (+ target 45.0) 15.0) 24.0))
  }))

;; 该时刻应覆盖的公历年起点（1 月归上一年，与 nongli.c 一致）
(define year_start_of
  (lambda (udays usod) {
    (Ephem.civil (Ephem.cst_day_number udays usod))
    (if (< (Ephem.get_civ_m) 2) (- (Ephem.get_civ_y) 1) (Ephem.get_civ_y))
  }))

;; 每秒一次：年表就绪则重算当日农历与下朔/下一节气；跨年则重启年表推算
;; （重启后由 build_batch 继续推进，农历组显示进度）。
(define lunar_update
  (lambda (udays usod) {
    (define ystart (year_start_of udays usod))
    (if (== tbl_ready 1)
        {
          (if (not (== cache_year ystart))
              { (build_begin ystart) }
              {
                (lunar_compute udays usod)
                (find_next_new_moon udays usod)
                (find_next_term udays usod)
              })
        }
        #f)
  }))

;; 读时 + 跑农历推演（可能重启年表推算）
(define lunar_refresh
  (lambda () (lunar_update ep_cur_days ep_cur_sod)))

;; ============================================================================
;; 绘制（单页）
;; ============================================================================

;; 分组分隔线（1px 暗色，只做视觉分块，不抢视线；横跨满可用宽度，随屏宽伸展）
(define sep
  (lambda (dy) {
    (define x0 (sxf 6))
    (Gfx.fill_rect x0 (syf dy) (- PW (* 2 x0)) (max2 1 (Math.round XS)) 44 48 58)
  }))

;; 标签列（暗灰蓝）与中灰的字段名；y 为屏幕墨迹顶、x 为屏幕像素；返回实测末端 x
(define lbl (lambda (y s) (piece s (sxf 6) y 150 158 172)))
(define mfd (lambda (y x s) (piece s x y 205 210 220)))
;; ---- 分片数值绘制（降低每秒垃圾量）----------------------------------------
;;
;; **背景（已由上游修复，此处保留为历史与性能考虑）**：旧解释器把运行期生成的 ≤32 字符
;; 短串**永久驻留**且驻留表是 GC 根（manual §3.4 的实现副作用），所以"每秒变化的文本整串
;; 拼"会持续吃内存——实测（旧 vendor 5f82267，16MB 池、100ms 拍）：整串拼时钟 ≈6 min 即
;; `[Runtime] 指令执行异常`，只修时钟 ≈1 h。上游 771b7c7 改为**弱驻留**（不再当根，GC 后
;; 按轮次戳扫尾 + 表压缩），同一写法已能连跑 12 h；本 App **仍保留**分片绘制，因为每秒少
;; 生成上百个中间串意味着更少的 GC 轮次与更小的 WASM 端停顿（属优化，不再是正确性必需）。
;;
;; 分片的依据：数字/半角字符的步进为 **AD**（运行时实测：`(Gfx.text_width_px FM "00")/2`，
;; 12px 烧录字模上恰为 7px），全角为 FW。把会变的文本拆成"符号 / 整数 / . / 小数 / 单位"
;; 几片，每片取值有限（整数几十种、两位小数 100 种、时分秒各 60 种），驻留表很快饱和。
;; 单元格位置一律用 AD 推算（= 旧版面 7px 单元格的等比形式），换字号/换字模都不错位。

;; 分片绘制时的当前颜色（避免把 r/g/b 一路传参）
(define ink_r 255)
(define ink_g 255)
(define ink_b 255)
(define set_ink (lambda (r g b) { (set! ink_r r) (set! ink_g g) (set! ink_b b) }))

;; 文本宽度（宿侧量测；返回立即值，不进堆）
(define tw (lambda (s) (Gfx.text_width_px FM s)))

;; 画一片文本并返回**实测**末端 x（比例字模下每片宽度不等，逐片累加才不会压字/露缝）
(define piece
  (lambda (s x y r g b) {
    (txt s x y r g b)
    (+ x (tw s))
  }))

;; 列位：设计列位与「前一片实测末端 + 间隙」取较大者。
;; 320x240 的等宽 12px 字模上两者相等（版面与旧版逐像素一致）；换到更大字号/比例字模
;; （MiSans 的数字比等宽字模宽）后自动右移，避免数值压到下一个字段名上。
(define col_at
  (lambda (design_x prev_end)
    (max2 (sxf design_x) (+ prev_end (max2 1 (Math.round (* 4.0 XS)))))))

;; 非负定点数的"数字部分"：整数右对齐到 iw 个数字格、小数 dgt 位；返回实测末端 x。
;; 取整方式与旧版 fixed() 一致（×10^dgt 后四舍五入），避免尾差。
(define draw_num
  (lambda (y x v dgt iw) {
    (define sc (Math.pow 10.0 dgt))
    (define xs (Math.floor (+ (* v sc) 0.5)))
    (define ip (Math.floor (/ xs sc)))
    (define fp (- xs (* ip sc)))
    (define istr (String.atom_to_string ip))
    (define fstr (padz (String.atom_to_string fp) dgt))
    (define ni (String.length istr))
    (define nx x)
    (define k ni)
    (while (< k iw) { (set! k (+ k 1)) (set! nx (+ nx AD)) })   ; 左补空白，使整数右对齐
    (set! nx (piece istr nx y ink_r ink_g ink_b))
    (if (> dgt 0)
        {
          (set! nx (piece "." nx y ink_r ink_g ink_b))
          (set! nx (piece fstr nx y ink_r ink_g ink_b))
        }
        #f)
    nx
  }))

;; 无符号定点数 + 单位（unit 为 "°" / "%" / " AU" 等字面量）
(define draw_fix
  (lambda (y x v dgt iw unit) {
    (define nx (draw_num y x v dgt iw))
    (piece unit nx y ink_r ink_g ink_b)
  }))

;; 有符号定点数 + 单位
(define draw_fix_signed
  (lambda (y x v dgt iw unit) {
    (define nx (piece (if (>= v 0.0) "+" "-") x y ink_r ink_g ink_b))
    (draw_fix y nx (absv v) dgt iw unit)
  }))

;; (dn, sod) → 分片绘制北京时间 "MM-DD HH:MM"（片间按实测宽度推进，自然成串）
(define draw_time_bj
  (lambda (y x dn sod) {
    (define ldays dn)
    (define lsod (+ sod Ephem.TZ_SEC))
    (if (>= lsod 86400.0) { (set! lsod (- lsod 86400.0)) (set! ldays (+ ldays 1)) })
    (Ephem.civil ldays)
    (define hn (Math.floor (/ lsod 3600.0)))
    (define mn (Math.floor (/ (- lsod (* hn 3600.0)) 60.0)))
    (define nx (piece (pad2 (Ephem.get_civ_m)) x y ink_r ink_g ink_b))
    (set! nx (piece "-" nx y ink_r ink_g ink_b))
    (set! nx (piece (pad2 (Ephem.get_civ_d)) nx y ink_r ink_g ink_b))
    (set! nx (piece " " nx y ink_r ink_g ink_b))
    (set! nx (piece (pad2 hn) nx y ink_r ink_g ink_b))
    (set! nx (piece ":" nx y ink_r ink_g ink_b))
    (piece (pad2 mn) nx y ink_r ink_g ink_b)
  }))

;; ---- 公历时刻行（分片：日期串每日才变，时分秒用 pad2，分隔符为字面量）--------
;; 各列的**单元格**位置：旧版面是 7px 等宽字符网格（"YYYY-MM-DD" 10 格 + 1 空格 + HH + ':' +
;; MM + ':' + SS），所以这里一律用 «基位 + n×AD» 现算（换字号/换宽字模都不错位）。

(define clock_date
  (lambda () (String.concat
               (String.concat (String.atom_to_string v_y) "-")
               (String.concat (pad2 v_m) (String.concat "-" (pad2 v_d))))))

(define draw_clock
  (lambda () {
    (define y (syf DH_CLOCK))
    (define nx (piece (clock_date) (sxf 6) y 130 200 255))
    (set! nx (piece " " nx y 130 200 255))
    (set! nx (piece (pad2 v_h) nx y 130 200 255))
    (set! nx (piece ":" nx y 130 200 255))
    (set! nx (piece (pad2 v_mi) nx y 130 200 255))
    (set! nx (piece ":" nx y 130 200 255))
    (set! nx (piece (pad2 v_s) nx y 130 200 255))
    (piece " UTC+8" nx y 130 200 255)
  }))

;; 农历组：年表未就绪时显示推算进度 / 结果超出年表范围时的提示
(define draw_lunar_rows
  (lambda ()
    (if (== tbl_ready 0)
        {
          (lbl (syf DH_LUNAR) "推算农历年表中…")
          (txt (String.concat
                 (String.concat (if (== build_kind 0) "朔表 " "中气表 ")
                   (String.concat (String.atom_to_string build_i)
                     (if (== build_kind 0) " / ~26" " / 24")))
                 (String.concat "    覆盖公历年 "
                   (String.atom_to_string build_year)))
               (sxf 6) (syf DH_GANZHI) 170 176 188)
        }
        {
          (if (== out_ok 1)
              {
                (define y1 (syf DH_LUNAR))
                (define y2 (syf DH_GANZHI))
                (define y3 (syf DH_TERM))
                (define y4 (syf DH_TERM2))
                (define e 0)
                (lbl y1 "农历")
                (set! e (piece (String.concat out_ystr out_zodiac) (sxf 44) y1 255 232 140))
                (piece (String.concat out_mname out_dname) (col_at 96 e) y1 255 232 140)
                (lbl y2 "干支")
                (piece (String.concat out_ystr
                         (String.concat "年 " (String.concat out_mgz
                           (String.concat "月 " (String.concat out_dgz "日")))))
                       (sxf 44) y2 235 235 170)
                (lbl y3 "中气")
                (piece (String.concat out_termname (String.concat "  " out_termtime))
                       (sxf 44) y3 150 210 255)
                (lbl y4 "节气")
                (set! e (piece (get_item term24_names next_term_idx) (sxf 44) y4 150 210 255))
                (set_ink 150 210 255)
                (set! e (draw_time_bj y4 (col_at 86 e) next_term_dn next_term_sod))
                (set! e (col_at 170 e))
                (set! e (mfd y4 e "下朔"))
                (set_ink 150 210 255)
                (if (== next_nm_ok 1)
                    (draw_time_bj y4 (col_at 198 e) next_nm_dn next_nm_sod)
                    (txt "—" (col_at 198 e) y4 150 210 255))
              }
              { (txt "（本日不在年表范围内）" (sxf 6) (syf DH_LUNAR) 255 120 120) })
        })
  ))

(define draw_data
  (lambda () {
    (Gfx.clear)
    ;; ---- 标题（顶栏）与公历时刻 ----
    (txt TITLE (sxf 6) TITLE_Y 255 255 255)
    (draw_clock)
    (sep DH_SEP1)
    ;; ---- 太阳 ----
    (define ysun (syf DH_SUN))
    (lbl ysun "太阳")
    (define e (mfd ysun (sxf 44) "高度"))
    (set_ink 255 232 140)
    (set! e (draw_fix_signed ysun (col_at 72 e) v_sun_alt 2 2 "°"))
    (set! e (mfd ysun (col_at 140 e) "方位"))
    (set_ink 255 232 140)
    (draw_fix ysun (col_at 168 e) v_sun_az 2 3 "°")
    ;; ---- 月亮 ----
    (define ymoon (syf DH_MOON))
    (lbl ymoon "月亮")
    (set! e (mfd ymoon (sxf 44) "高度"))
    (set_ink 180 220 255)
    (set! e (draw_fix_signed ymoon (col_at 72 e) v_moon_alt 2 2 "°"))
    (set! e (mfd ymoon (col_at 140 e) "方位"))
    (set_ink 180 220 255)
    (draw_fix ymoon (col_at 168 e) v_moon_az 2 3 "°")
    (sep DH_SEP2)
    ;; ---- 月相 ----
    (define yphase (syf DH_PHASE))
    (lbl yphase "月相")
    (set! e (mfd yphase (sxf 44) "相位角"))
    (set_ink 235 235 235)
    (set! e (draw_fix yphase (col_at 84 e) v_phase 1 3 "°"))
    (set! e (mfd yphase (col_at 140 e) "照亮"))
    (set_ink 235 235 235)
    (set! e (draw_fix yphase (col_at 168 e) (* 100.0 v_k) 1 3 "%"))
    (txt (phase_name v_elong) (col_at 220 e) yphase 235 235 160)
    ;; ---- 月盘 ----
    (define ydisc (syf DH_DISC))
    (lbl ydisc "月盘")
    (set! e (mfd ydisc (sxf 44) "亮肢"))
    (set_ink 200 220 255)
    (set! e (draw_fix ydisc (col_at 72 e) (Ephem.norm360 v_bright_pa) 1 3 "°"))
    (set! e (mfd ydisc (col_at 128 e) "倾斜"))
    (set_ink 200 220 255)
    (set! e (draw_fix ydisc (col_at 156 e) v_tilt 1 3 "°"))
    (set! e (mfd ydisc (col_at 206 e) "北向"))
    (set_ink 200 220 255)
    (draw_fix ydisc (col_at 234 e) v_north 1 3 "°")
    (sep DH_SEP3)
    ;; ---- 农历（年表未就绪时显示进度）----
    (draw_lunar_rows)
    (sep DH_SEP4)
    ;; ---- 页脚：VSOP87 校对与年表覆盖 ----
    (define yvsop (syf DH_VSOP))
    (set! e (lbl yvsop "VSOP87"))
    (set! e (mfd yvsop (col_at 52 e) "黄经"))
    (set_ink 150 160 170)
    (set! e (draw_fix yvsop (col_at 80 e) v_vsop_lon 3 3 "°"))
    (set! e (mfd yvsop (col_at 146 e) "日地"))
    (set_ink 150 160 170)
    (draw_fix yvsop (col_at 174 e) v_vsop_r 4 1 " AU")
    (draw_ep_buttons)
    (draw_tabs)
  }))


;; ============================================================================
;; 页 1：天空 —— 地平坐标可视化（太阳/月亮实时位置 + 周日轨迹 + 日出日落）
;; ============================================================================
;;
;; 圆盘投影（天顶等距）：
;;   圆心 = 天顶；半径 R 对应高度 0°（地平圈）；半径 R/3、2R/3 为高度 60°、30° 的等高圈。
;;   r = R·(90 − alt)/90，x = CX − r·sin(az)，y = CY − r·cos(az)。
;;   方位按**人抬头看天**的视角：北在上、南在下、东在左、西在右
;;   （与"从天上往下看"的星图左右相反；也正好是躺下头朝北看天的样子）。
;;   两条正交轴就是天球子午圈方向（北-天顶-南）与卯酉圈方向（东-天顶-西）。
;;
;; 天空盘几何（SKY_CX / SKY_CY / SKY_R 见「版面度量」，由 layout_init 按内容区算出；
;; 圆内的所有图元——标记半径、升落标注偏移——都乘 SKS = SKY_R/86）。
;; 等高圈半径：60° = R/3、30° = 2R/3（函数形式：R 是运行时值）。
(define sky_r60 (lambda () (/ (* 1.0 SKY_R) 3.0)))
(define sky_r30 (lambda () (/ (* 2.0 SKY_R) 3.0)))

;; 天空页背景：Atmos 算法库的粗采样网格（双线性放大；圆外钳到地平线）
(define BG_OFF 5)                 ; bg_model=5：关闭大气散射（圆盘内画暗底）
(define bg_model 2)               ; 0..4 = 5 种 Atmos 模型；5 = 关闭（默认「模型3/5」）
(define sun_track 1)              ; 1 = 显示太阳周日轨迹（含升落标记与时刻）
;; **固定计算半径 60px**（需求）：大气散射只在半径 60 的「标准天盘」上按 6px 粗采样，
;; 与屏幕分辨率无关；绘制时把 60 盘的双线性插值结果**按像素比例放大**到实际天空盘。
;; 于是 960x720 与 320x240 的背景计算量完全相同（22x22 个样本，Atmos.shade 只跑这些），
;; 分辨率只影响最后的放大插值（逐像素双线性，见 bg_draw_atmos）。
(define ATM_R 60.0)               ; 背景计算固定半径（px）
(define BG_SS 6)                  ; 60 盘上的采样步长（px）
(define BG_NX (+ 2 (Math.floor (/ (* 2 ATM_R) BG_SS))))
(define BG_NY (+ 2 (Math.floor (/ (* 2 ATM_R) BG_SS))))
(define BG_N (* BG_NX BG_NY))
;; 太阳移动多少才值得重建背景粗表：白天放宽（1.5° ≈ 6 分钟），
;; 近地平线（黎明/黄昏）收紧（0.5° ≈ 2 分钟）——那一段颜色变化最快。
(define bg_eps
  (lambda () (if (< (Math.abs v_sun_alt) 12.0) 0.5 1.5)))
(define PI 3.141592653589793)
;; 坐标网格：celestial.c 赤道网格颜色 (8,16,32)，加色叠加
(define GRID_R 8) (define GRID_G 16) (define GRID_B 32)
(define bg_valid 0)
(define bg_last_model -1)
(define bg_last_alt 999.0)
(define bg_last_az 0.0)
;; 上一次整幅重绘时日月标记的屏幕坐标：天空页 20s 重算后据此判断“要不要整幅重画”
(define sky_sun_x -9999) (define sky_sun_y -9999)
(define sky_moon_x -9999) (define sky_moon_y -9999)

;; 底栏（两页共用；无边框按钮，样式同 app/waterpool.scm 的控件栏）：
;;   [模型n/5][设定时间][日轨迹][实时]  手动?          [数据][天空]
;; 高度 = 1.6 × 中号行高（同顶栏），按钮高 ≈ 1.07 行高、圆角 7（按 XS 缩放）、无描边：
;; 常态 34/46/62，选中（实时/日轨迹/页签） 28/104/92，按下 116/172/226（见 draw_flat_btn）。
;; 具体矩形由 layout_init 算出（MODEL_X/MODEL_W/… 等，见「版面度量」）。

(define modal_open 0)
(define modal_scrim_dirty 0)      ; 1 = 刚打开模态框：补画一次遮罩+面板+退出按钮
;; 模态框里正在编辑的**本地（UTC+8）**年月日时分（整数，步进器直接改这些）
(define t_y 1970)
(define t_m 1)
(define t_d 1)
(define t_h 0)
(define t_mi 0)
;; 长按连发状态（0..9 为步进键，见 step_apply）
(define t_rep_btn -1)
(define t_rep_n 0)
(define t_rep_fired 0)

;; ---- 绘制调度（P0：惰性天空）--------------------------------------------
;; 整幅重绘只由 page_dirty（事件：换页/切模型/切日轨迹/开合模态框/改时刻）触发；
;; 其余都是局部刷新：
;;   bar_dirty    底栏按钮按下/松开 → 只重画底栏
;;   modal_dirty  模态框面板内容     → 只重画面板
;;   exit_dirty   右上「退出」按下   → 只重画那枚按钮
;;   clock_dirty  天空页 1 Hz 时钟   → 只擦左上时钟块
;;   skytext_dirty 天空页日月读数    → 只擦右上/左下/右下三块读数
(define bar_dirty 0)
(define modal_dirty 0)
(define exit_dirty 0)
(define clock_dirty 0)
(define skytext_dirty 0)
(define SKY_ASTRO_SEC 20)         ; 天空页日月位置的重算间隔（秒）
(define sky_astro_s -999999)      ; 上次天空重算的 UTC 当日秒

;; 底栏四枚按钮与两枚页签：矩形由 layout_init 算出（宽度 = 实测标签宽 + 两侧内边距，
;; 互不重叠、也无模型名标签）；这里直接用最终屏幕矩形建控件。
(define model_btn (BTN.make "模型3/5" MODEL_X BAR_Y MODEL_W BH))
(define time_btn (BTN.make "设定时间" TIME_X BAR_Y TIME_W BH))
(define track_btn (BTN.make "日轨迹" TRACK_X BAR_Y TRACK_W BH))
(define live_btn (BTN.make "实时" LIVE_X BAR_Y LIVE_W BH))
(define tab_data_btn (BTN.make "数据" TAB_X0 TAB_Y TAB_W TAB_H))
(define tab_sky_btn (BTN.make "天空" TAB_X1 TAB_Y TAB_W TAB_H))

;; ---- 无边框按钮（水球控件栏同款三态）--------------------------------------
;; BTN 只负责命中/按住/点按记账；绘制统一走这里：不画描边，圆角 BR（按 XS 缩放）。
;;   draw_flat_btn      底栏（纯黑底）用**不透明**的三态色 27/36/49、22/82/72、
;;                      109/162/213（= 原来 alpha 200/240 叠在纯黑上的实测值）。
;;                      不透明才能“只重画按钮矩形”而不与旧像素二次混合（按下高亮局部刷新）。
;;   draw_flat_btn_blend 模态框内用（面板每次整块重画，半透明水球色视觉一致）。
;; 标签用**中号字号**画（txtc），不用 (BTN.clip_label)：按钮宽度本身就是按实测标签宽
;; 算的，永远装得下；换字号后也不会被旧字号的裁剪度量误截断。
(define draw_flat_btn_paint
  (lambda (b cr cg cb cm) {
    (Gfx.rounded_rect (BTN.x_of b) (BTN.y_of b) (BTN.w_of b) (BTN.h_of b)
                      BR BR BR BR cr cg cb cm)
    (txtc (BTN.label_of b)
      (+ (BTN.x_of b) (Math.floor (/ (BTN.w_of b) 2)))
      (+ (BTN.y_of b) (Math.floor (/ (BTN.h_of b) 2)))
      240 246 255)
  }))

(define draw_flat_btn
  (lambda (b selected) {
    (define pressed (BTN.armed b))
    (define cr 27) (define cg 36) (define cb 49)
    (if pressed
        { (set! cr 109) (set! cg 162) (set! cb 213) }
        (if selected { (set! cr 22) (set! cg 82) (set! cb 72) } #f))
    (draw_flat_btn_paint b cr cg cb 1)
  }))

(define draw_flat_btn_blend
  (lambda (b selected) {
    (define pressed (BTN.armed b))
    (define cr 34) (define cg 46) (define cb 62) (define cm 200)
    (if pressed
        { (set! cr 116) (set! cg 172) (set! cb 226) (set! cm 240) }
        (if selected { (set! cr 28) (set! cg 104) (set! cb 92) } #f))
    (draw_flat_btn_paint b cr cg cb cm)
  }))

;; 模态框步进器布局：五列（年/月/日/时/分），每列 [列名] / [+] / [值] / [−]。
;; MCOL_* / MACT_* 是**屏幕像素**，由 layout_init 按字号与面板尺寸算出（见「版面度量」）；
;; 列宽 56、列距 5、列名 y=60、+ 按钮 y=74、值框 y=96、− 按钮 y=124、动作行 y=152
;; 都是 320x240 设计值，经 MSX/MSY 映射到当前面板。

(define col_labels '("年" "月" "日" "时" "分"))

;; 按钮表：0..9 = 五列 × (上+, 下−)，10..12 = (此刻, 取消, 确认)
(define make_modal_buttons
  (lambda () {
    (define out (cdr (cons 0 '())))
    (define c 0)
    (while (< c MCOL_N) {
      (define x (mcol_x c))
      (define bup (BTN.make "" x MCOL_UP_Y MCOL_W MSTEP_H))
      (define bdn (BTN.make "" x MCOL_DN_Y MCOL_W MSTEP_H))
      (push out bup)
      (push out bdn)
      (set! c (+ c 1))
    })
    (define acts '("此刻" "取消" "确认"))
    (define axs '(16 112 208))
    (define j 0)
    (while (< j 3) {
      (define b2 (BTN.make (get_item acts j)
                   (mdx (get_item axs j)) MACT_Y MACT_W MACT_H))
      (push out b2)
      (set! j (+ j 1))
    })
    out
  }))

(define modal_btns (make_modal_buttons))

;; 按**当前**版面几何重新摆放所有控件（模块加载时一次；从后台恢复/改字号后经
;; relayout 再跑一次）。平移量就地改描述表，不产生每次分配。
(define place_widgets
  (lambda () {
    (BTN.set_rect model_btn MODEL_X BAR_Y MODEL_W BH)
    (BTN.set_rect time_btn TIME_X BAR_Y TIME_W BH)
    (BTN.set_rect track_btn TRACK_X BAR_Y TRACK_W BH)
    (BTN.set_rect live_btn LIVE_X BAR_Y LIVE_W BH)
    (BTN.set_rect tab_data_btn TAB_X0 TAB_Y TAB_W TAB_H)
    (BTN.set_rect tab_sky_btn TAB_X1 TAB_Y TAB_W TAB_H)
    (define c 0)
    (while (< c MCOL_N) {
      (define x (mcol_x c))
      (BTN.set_rect (get_item modal_btns (* c 2)) x MCOL_UP_Y MCOL_W MSTEP_H)
      (BTN.set_rect (get_item modal_btns (+ (* c 2) 1)) x MCOL_DN_Y MCOL_W MSTEP_H)
      (set! c (+ c 1))
    })
    (define axs '(16 112 208))
    (define j 0)
    (while (< j 3) {
      (BTN.set_rect (get_item modal_btns (+ 10 j))
                    (mdx (get_item axs j)) MACT_Y MACT_W MACT_H)
      (set! j (+ j 1))
    })
  }))

(place_widgets)

(define sky_radius (lambda (alt) (/ (* SKY_R (- 90.0 alt)) 90.0)))
(define sky_x (lambda (az alt) (- SKY_CX (* (sky_radius alt) (Math.sin (Ephem.to_rad az))))))
(define sky_y (lambda (az alt) (- SKY_CY (* (sky_radius alt) (Math.cos (Ephem.to_rad az))))))

;; ---- 太阳周日轨迹 / 日出日落（按本地民用日缓存，**分拍**推进）----------------
;; 一天需 ≈290 次太阳位置求值（144 个样本 + 升落二分细化）。**不能在一拍里做完**：
;; 每次求值都会产生一批短命闭包，290 次叠在一起足以把 16MB 池（VM 8MB + 堆 8MB）
;; 的堆峰值顶到 5MB 以上，进而让同拍的农历年表推算分配失败（实测：点开天空页后
;; `[Runtime] 指令执行异常`）。改为每拍推进 TRK_BATCH 个样本（默认 12 个 = 2 小时），
;; 约 1.3 s 建完，期间已算出的那段轨迹逐拍长出来。
;; 日出日落判据：太阳中心高度 = −0.833°（34′ 大气折射 + 16′ 太阳视半径）。

(define SUN_H0 -0.833)
(define TRK_BATCH 12)             ; 每拍推进的采样数（10 分钟/样本）

(define trk_day -999999)          ; 缓存对应的本地日（v_ldays）
(define trk_building 0)           ; 1 = 正在分拍推算
(define trk_k 0)                  ; 下一个待采样的序号（0..144）
(define trk_prev_alt 99.0)
(define trk_prev_off 0.0)
(define trk_above 0)
(define trk_xs '())               ; 轨迹点 x（预分配 145 个，原地 set_item! 写）
(define trk_ys '())               ; 轨迹点 y（同上）
(define trk_n 0)                  ; 已写入的可见点数
(define trk_rise_x 0)             ; 升/落端点（画在地平圈上，接上弧线两端）
(define trk_rise_y 0)
(define trk_set_x 0)
(define trk_set_y 0)
(define trk_rise_ok 0)
(define trk_set_ok 0)
(define trk_rise_az 0.0)
(define trk_set_az 0.0)
(define trk_rise_str "")
(define trk_set_str "")
(define trk_polar 0)              ; 1 = 全天在地平上，2 = 全天在地平下

;; 本地方午夜对应的 UTC 时刻（写 mid_dn / mid_sod）
(define mid_dn 0)
(define mid_sod 0.0)
(define set_local_midnight
  (lambda (ldays) {
    (normalize_time ldays (- 0 Ephem.TZ_SEC))
    (set! mid_dn nrm_dn)
    (set! mid_sod nrm_sod)
  }))

;; 本地方午夜之后 off 秒处的太阳地平坐标（写 sa_alt / sa_az，返回高度）
(define sa_alt 0.0)
(define sa_az 0.0)
(define sun_at_off
  (lambda (off) {
    (normalize_time mid_dn (+ mid_sod off))
    (Ephem.set_time nrm_dn nrm_sod)
    (Ephem.set_gmst)
    (Ephem.sun_equatorial)
    (Ephem.sun_altaz)
    (set! sa_alt (Ephem.get_alt))
    (set! sa_az (Ephem.get_az))
    sa_alt
  }))

;; 在 [lo, hi] 秒区间内二分求高度穿过 SUN_H0 的时刻（写 cr_off / cr_az）
(define cr_off 0.0)
(define cr_az 0.0)
(define refine_cross
  (lambda (lo hi rising) {
    (define a lo)
    (define b hi)
    (define i 0)
    (define al 0.0)
    (while (< i 14) {
      (set! al (sun_at_off (/ (+ a b) 2.0)))
      (if (if (== rising 1) (< al SUN_H0) (>= al SUN_H0))
          { (set! a (/ (+ a b) 2.0)) }
          { (set! b (/ (+ a b) 2.0)) })
      (set! i (+ i 1))
    })
    (set! cr_off (/ (+ a b) 2.0))
    (sun_at_off cr_off)           ; 取该时刻的方位（写 sa_az）
    (set! cr_az sa_az)
  }))

;; 长度 n 的全零列表（一次 cons 构建，之后用 set_item! 原地写，不再复制）
(define zero_list
  (lambda (n) {
    (define out '())
    (define i 0)
    (while (< i n) { (set! out (cons 0 out)) (set! i (+ i 1)) })
    out
  }))

;; 开始（或重启）某一天的分拍推算
;; 背景采样颜色（RGB 列表；建表后双线性放大）
(define bg_r (zero_list BG_N))
(define bg_g (zero_list BG_N))
(define bg_b (zero_list BG_N))
(define bg_sun_x 0.0)
(define bg_sun_y 0.0)
(define bg_sun_z 1.0)

(define bg_sun_update
  (lambda () {
    (define ar (Ephem.to_rad v_sun_az))
    (define er (Ephem.to_rad v_sun_alt))
    (define ca (Math.cos er))
    (set! bg_sun_x (* ca (Math.sin ar)))
    (set! bg_sun_y (* ca (Math.cos ar)))
    (set! bg_sun_z (Math.sin er))
  }))

;; 背景粗表是否已过时（与 bg_check 同一判据）。
;; 天空页的周期重算据此决定“要不要整幅重绘”，而不是每秒都重画。
(define bg_stale
  (lambda () {
    (define need 0)
    (define eps (bg_eps))
    (if (> (Math.abs (- v_sun_alt bg_last_alt)) eps) (set! need 1) #f)
    (define daz (- v_sun_az bg_last_az))
    (if (> daz 180.0) (set! daz (- daz 360.0)) #f)
    (if (< daz -180.0) (set! daz (+ daz 360.0)) #f)
    (if (> (Math.abs daz) eps) (set! need 1) #f)
    need
  }))

;; 只有模型/太阳明显变化时才重建背景颜色网格；否则复用缓存。
(define bg_check
  (lambda () {
    (bg_sun_update)
    (define need 0)
    (if (== bg_valid 0) (set! need 1) #f)
    (if (not (== bg_last_model bg_model)) (set! need 1) #f)
    (if (== (bg_stale) 1) (set! need 1) #f)
    (if (== need 1)
        { (Atmos.setup bg_model ATM_R bg_sun_x bg_sun_y bg_sun_z v_sun_alt)
          (bg_fill)
          (set! bg_last_model bg_model)
          (set! bg_last_alt v_sun_alt)
          (set! bg_last_az v_sun_az)
          (set! bg_valid 1) }
        #f)
  }))

(define bg_fill
  (lambda () {
    (define bg_iy 0)
    (while (< bg_iy BG_NY) {
      (define bg_dy0 (- (* bg_iy BG_SS) ATM_R))
      (define bg_ix 0)
      (while (< bg_ix BG_NX) {
        (define bg_dx (- (* bg_ix BG_SS) ATM_R))
        (define bg_rr (Math.sqrt (+ (* bg_dx bg_dx) (* bg_dy0 bg_dy0))))
        (define bg_ux bg_dx)
        (define bg_uy bg_dy0)
        (if (> bg_rr ATM_R)
            { (define bg_ss (/ ATM_R bg_rr))
              (set! bg_ux (* bg_dx bg_ss))
              (set! bg_uy (* bg_dy0 bg_ss)) }
            #f)
        (Atmos.shade bg_ux bg_uy)
        (define bg_idx (+ (* bg_iy BG_NX) bg_ix))
        (set_item! bg_r bg_idx (Atmos.get_r))
        (set_item! bg_g bg_idx (Atmos.get_g))
        (set_item! bg_b bg_idx (Atmos.get_b))
        (set! bg_ix (+ bg_ix 1))
      })
      (set! bg_iy (+ bg_iy 1))
    })
  }))

;; 在天空圆盘内双线性放大背景；圆外像素不画
(define bg_draw_atmos
  (lambda () {
    (bg_check)
    ;; 60 盘 → 实际盘的放大系数：屏幕偏移乘它即得 60 盘上的偏移（需求：按像素比例插值放大）
    (define bg_k (/ ATM_R (* 1.0 SKY_R)))
    (define bg_py (- SKY_CY SKY_R))
    (while (< bg_py (+ SKY_CY SKY_R)) {
      (define bg_dy2 (- (+ bg_py 0.5) SKY_CY))
      (define bg_px (- SKY_CX SKY_R))
      (while (< bg_px (+ SKY_CX SKY_R)) {
        (define bg_dx2 (- (+ bg_px 0.5) SKY_CX))
        (if (<= (+ (* bg_dx2 bg_dx2) (* bg_dy2 bg_dy2)) (* SKY_R SKY_R))
            {
              (define bg_u (/ (+ (* bg_dx2 bg_k) ATM_R) BG_SS))
              (define bg_v (/ (+ (* bg_dy2 bg_k) ATM_R) BG_SS))
              (define bg_i0 (Math.floor bg_u))
              (define bg_j0 (Math.floor bg_v))
              (define bg_tx (- bg_u bg_i0))
              (define bg_ty (- bg_v bg_j0))
              (if (< bg_i0 0.0) { (set! bg_i0 0.0) (set! bg_tx 0.0) })
              (if (> bg_i0 (- BG_NX 2.0)) { (set! bg_i0 (- BG_NX 2.0)) (set! bg_tx 1.0) })
              (if (< bg_j0 0.0) { (set! bg_j0 0.0) (set! bg_ty 0.0) })
              (if (> bg_j0 (- BG_NY 2.0)) { (set! bg_j0 (- BG_NY 2.0)) (set! bg_ty 1.0) })
              (define bg_id00 (+ (* bg_j0 BG_NX) bg_i0))
              (define bg_id10 (+ bg_id00 1))
              (define bg_id01 (+ bg_id00 BG_NX))
              (define bg_id11 (+ bg_id01 1))
              (define bg_w00 (* (- 1.0 bg_tx) (- 1.0 bg_ty)))
              (define bg_w10 (* bg_tx (- 1.0 bg_ty)))
              (define bg_w01 (* (- 1.0 bg_tx) bg_ty))
              (define bg_w11 (* bg_tx bg_ty))
              (define bg_cr (+ (* bg_w00 (get_item bg_r bg_id00))
                               (+ (* bg_w10 (get_item bg_r bg_id10))
                                  (+ (* bg_w01 (get_item bg_r bg_id01))
                                     (* bg_w11 (get_item bg_r bg_id11))))))
              (define bg_cg (+ (* bg_w00 (get_item bg_g bg_id00))
                               (+ (* bg_w10 (get_item bg_g bg_id10))
                                  (+ (* bg_w01 (get_item bg_g bg_id01))
                                     (* bg_w11 (get_item bg_g bg_id11))))))
              (define bg_cb (+ (* bg_w00 (get_item bg_b bg_id00))
                               (+ (* bg_w10 (get_item bg_b bg_id10))
                                  (+ (* bg_w01 (get_item bg_b bg_id01))
                                     (* bg_w11 (get_item bg_b bg_id11))))))
              (Gfx.set_pixel bg_px bg_py bg_cr bg_cg bg_cb)
            }
            #f)
        (set! bg_px (+ bg_px 1))
      })
      (set! bg_py (+ bg_py 1))
    })
  }))

;; 关闭大气散射：圆盘内一层暗蓝（保留圆盘轮廓/网格/日月/轨迹）
(define bg_fill_off
  (lambda () (Gfx.fill_circle SKY_CX SKY_CY SKY_R 10 12 20)))

(define draw_sky_bg
  (lambda ()
    (if (== bg_model BG_OFF) (bg_fill_off) (bg_draw_atmos))))

(define trk_begin
  (lambda (ldays) {
    (set! trk_day ldays)
    (set! trk_building 1)
    (set! trk_k 0)
    (set! trk_prev_alt 99.0)
    (set! trk_prev_off 0.0)
    (set! trk_above 0)
    (set! trk_xs (zero_list 145))
    (set! trk_ys (zero_list 145))
    (set! trk_n 0)
    (set! trk_rise_ok 0)
    (set! trk_set_ok 0)
    (set! trk_rise_str "")
    (set! trk_set_str "")
    (set! trk_polar 0)
    (set_local_midnight ldays)
  }))

;; 收尾：接上精确的升/落端点、反转成升序、标注极昼/极夜
(define trk_finish
  (lambda () {
    (if (== trk_rise_ok 1)
        { (set! trk_rise_x (Math.round (sky_x trk_rise_az 0.0)))
          (set! trk_rise_y (Math.round (sky_y trk_rise_az 0.0))) }
        #f)
    (if (== trk_set_ok 1)
        { (set! trk_set_x (Math.round (sky_x trk_set_az 0.0)))
          (set! trk_set_y (Math.round (sky_y trk_set_az 0.0))) }
        #f)
    (if (and (== trk_rise_ok 0) (== trk_set_ok 0))
        { (if (> trk_above 0) (set! trk_polar 1) (set! trk_polar 2)) }
        #f)
    (set! trk_building 0)
  }))

;; 每拍推进一批样本（返回 1 表示本拍动过）
(define trk_step
  (lambda () {
    (define moved 0)
    (define n 0)
    (while (and (== trk_building 1) (< n TRK_BATCH)) {
      (define off (* trk_k 600.0))
      (define cur_alt (sun_at_off off))
      (define cur_az sa_az)
      (if (> trk_k 0)
          {
            (if (and (< trk_prev_alt SUN_H0) (>= cur_alt SUN_H0))
                {
                  (refine_cross trk_prev_off off 1)
                  (set! trk_rise_ok 1)
                  (set! trk_rise_str (hhmm cr_off))
                  (set! trk_rise_az cr_az)
                  ;; 端点屏幕坐标当场算好：分批建表期间弧线不必等 trk_finish 才接上端点
                  (set! trk_rise_x (Math.round (sky_x cr_az 0.0)))
                  (set! trk_rise_y (Math.round (sky_y cr_az 0.0)))
                }
                #f)
            (if (and (>= trk_prev_alt SUN_H0) (< cur_alt SUN_H0))
                {
                  (refine_cross trk_prev_off off 0)
                  (set! trk_set_ok 1)
                  (set! trk_set_str (hhmm cr_off))
                  (set! trk_set_az cr_az)
                  (set! trk_set_x (Math.round (sky_x cr_az 0.0)))
                  (set! trk_set_y (Math.round (sky_y cr_az 0.0)))
                }
                #f)
          }
          #f)
      (if (>= cur_alt 0.0)
          {
            (set! trk_above (+ trk_above 1))
            {
              (set_item! trk_xs trk_n (Math.round (sky_x cur_az cur_alt)))
              (set_item! trk_ys trk_n (Math.round (sky_y cur_az cur_alt)))
              (set! trk_n (+ trk_n 1))
            }
          }
          #f)
      (set! trk_prev_alt cur_alt)
      (set! trk_prev_off off)
      (set! trk_k (+ trk_k 1))
      (set! moved 1)
      (if (> trk_k 144) { (trk_finish) } #f)
      (set! n (+ n 1))
    })
    moved
  }))

;; ---- 绘制：天空页 ---------------------------------------------------------

;; 等高圈 + 两条正交轴 + 方位/高度标注
(define draw_add_circle
  (lambda (cx cy r cr cg cb) {
    (define n 120)
    (define step (/ (* 2.0 PI) n))
    (define i 0)
    (while (< i n) {
      (define a (* i step))
      (define b (* (+ i 1) step))
      (Gfx.draw_line_aa_mode
        (+ cx (* r (Math.cos a))) (+ cy (* r (Math.sin a)))
        (+ cx (* r (Math.cos b))) (+ cy (* r (Math.sin b)))
        1.0 cr cg cb 3)
      (set! i (+ i 1))
    })
  }))

;; 等高圈 + 两条正交轴 + 方位/高度标注；网格用加色叠加到天空背景上
(define sky_grid
  (lambda () {
    (draw_add_circle SKY_CX SKY_CY (sky_r60) GRID_R GRID_G GRID_B)
    (draw_add_circle SKY_CX SKY_CY (sky_r30) GRID_R GRID_G GRID_B)
    (draw_add_circle SKY_CX SKY_CY SKY_R GRID_R GRID_G GRID_B)
    (Gfx.draw_line_aa_mode SKY_CX (- SKY_CY SKY_R) SKY_CX (+ SKY_CY SKY_R)
      1.0 GRID_R GRID_G GRID_B 3)
    (Gfx.draw_line_aa_mode (- SKY_CX SKY_R) SKY_CY (+ SKY_CX SKY_R) SKY_CY
      1.0 GRID_R GRID_G GRID_B 3)
    ;; 四正方向（圈外；偏移量按字号/半径缩放：半字宽与行高）
    (define hw (Math.round (/ FW 2.0)))
    (define out (Math.round (* 6.0 SKS)))
    (txt "北" (- SKY_CX hw) (- (- SKY_CY SKY_R) LH) 200 205 255)
    (txt "南" (- SKY_CX hw)
         (min2 (+ (+ SKY_CY SKY_R) out) (- (- PH BOTBAR_H) ASC)) 200 205 255)
    (txt "东" (- (- (- SKY_CX SKY_R) FW) out) (- SKY_CY (Math.round (/ ASC 2.0))) 200 205 255)
    (txt "西" (+ (+ SKY_CX SKY_R) out) (- SKY_CY (Math.round (/ ASC 2.0))) 200 205 255)
    ;; 高度标注：放在**上半部分**（沿北向轴线、各圈内侧）
    (txt "60°" (+ SKY_CX out) (- (- SKY_CY (sky_r60)) LH) 185 190 245)
    (txt "30°" (+ SKY_CX out) (- (- SKY_CY (sky_r30)) LH) 185 190 245)
  }))

;; 太阳周日轨迹（地平以上部分，暖色细线）
(define draw_sun_track
  (lambda () {
    (define px 0)
    (define py 0)
    (define first 1)
    (if (== trk_rise_ok 1)
        { (set! px trk_rise_x) (set! py trk_rise_y) (set! first 0) }
        #f)
    (define i 0)
    (while (< i trk_n) {
      (define pxx (get_item trk_xs i))
      (define pyy (get_item trk_ys i))
      (if (== first 1)
          { (set! px pxx) (set! py pyy) (set! first 0) }
          {
            (Gfx.draw_line px py pxx pyy 138 106 62)
            (set! px pxx)
            (set! py pyy)
          })
      (set! i (+ i 1))
    })
    (if (if (== trk_set_ok 1) (== first 0) #f)
        { (Gfx.draw_line px py trk_set_x trk_set_y 138 106 62) }
        #f)
  }))

;; 日出/日落标记 + 时刻（写在地平圈外侧、标记附近；越界时夹回屏内）
(define draw_rise_set
  (lambda (az s r g b) {
    (define hx (sky_x az 0.0))
    (define hy (sky_y az 0.0))
    ;; 标注推离地平圈 16px（按 SKS 缩放），文字宽约 5 个数字格（HH:MM）
    (define off (* 16.0 SKS))
    (define ox (* off (- 0.0 (Math.sin (Ephem.to_rad az)))))
    (define oy (* off (- 0.0 (Math.cos (Ephem.to_rad az)))))
    (define tx (- (+ hx ox) (* 2.5 AD)))
    (define ty (- (+ hy oy) (* 0.4 LH)))
    (define tx_max (- PW (* 5.5 AD)))
    (if (< tx (Math.round (* 2.0 SKS))) (set! tx (Math.round (* 2.0 SKS))) #f)
    (if (> tx tx_max) (set! tx tx_max) #f)
    (if (< ty CTOP) (set! ty CTOP) #f)
    (if (> ty (- (+ CTOP CH) LH)) (set! ty (- (+ CTOP CH) LH)) #f)
    (Gfx.fill_circle (Math.round hx) (Math.round hy)
                     (max2 1 (Math.round (* 2.0 SKS))) r g b)
    (txt s (Math.round tx) (Math.round ty) r g b)
  }))

;; 太阳：地平以上画红色圆面；以下在对应方位的地平圈上画空心标记
;; 日/月标记的屏幕坐标：地平线上用实际高度，地平线下用同方位的地平圈点。
(define sun_marker_x
  (lambda () (Math.round (if (>= v_sun_alt 0.0)
                             (sky_x v_sun_az v_sun_alt) (sky_x v_sun_az 0.0)))))
(define sun_marker_y
  (lambda () (Math.round (if (>= v_sun_alt 0.0)
                             (sky_y v_sun_az v_sun_alt) (sky_y v_sun_az 0.0)))))
(define moon_marker_x
  (lambda () (Math.round (if (>= v_moon_alt 0.0)
                             (sky_x v_moon_az v_moon_alt) (sky_x v_moon_az 0.0)))))
(define moon_marker_y
  (lambda () (Math.round (if (>= v_moon_alt 0.0)
                             (sky_y v_moon_az v_moon_alt) (sky_y v_moon_az 0.0)))))

(define draw_sun
  (lambda () {
    (define r5 (max2 2 (Math.round (* 5.0 SKS))))
    (define r7 (max2 3 (Math.round (* 7.0 SKS))))
    (define r4 (max2 2 (Math.round (* 4.0 SKS))))
    (if (>= v_sun_alt 0.0)
        {
          (Gfx.fill_circle (sun_marker_x) (sun_marker_y) r5 240 76 52)
          (Gfx.draw_circle (sun_marker_x) (sun_marker_y) r7 150 62 48)
        }
        {
          (Gfx.draw_circle (sun_marker_x) (sun_marker_y) r4 146 78 62)
        })
  }))

;; 亮瓣朝向：图面上"亮侧"的单位向量（limb_ux, limb_uy，屏幕坐标 x 右 / y 下）
;;
;; 做法：取太阳相对月亮的天球切向分量——沿"高度增大"方向 dalt、沿"方位增大"方向
;; daz·cos(malt)——再乘图面投影的**局部尺度**换成屏幕位移：
;;   · 高度方向 → 径向（朝圆心），每度 R/90 像素；
;;   · 方位方向 → 切向，每度 ρ·π/180 像素（ρ = 该点的图面半径）。
;; 这样得到的是"站在该点看月亮"的真实亮瓣朝向经同一投影映射后的结果（与库的
;; bright_pa/tilt_north 同源；用有限差分核对过，差 < 0.5°）。
(define limb_ux 0.0)
(define limb_uy -1.0)
(define compute_limb_dir
  (lambda () {
    (define dalt (- v_sun_alt v_moon_alt))
    (define daz (Ephem.norm360 (- v_sun_az v_moon_az)))
    (if (> daz 180.0) (set! daz (- daz 360.0)) #f)
    (define we (* daz (Math.cos (Ephem.to_rad v_moon_alt))))
    (define rho (sky_radius v_moon_alt))
    (define kr (/ SKY_R 90.0))
    (define kt (* rho (/ 3.141592653589793 180.0)))
    (define azr (Ephem.to_rad v_moon_az))
    (define gx (- (* (* kr dalt) (Math.sin azr)) (* (* kt we) (Math.cos azr))))
    (define gy (+ (* (* kr dalt) (Math.cos azr)) (* (* kt we) (Math.sin azr))))
    ;; 自屏幕上方顺时针的角度 → 单位向量
    (define ang (Ephem.to_deg (Math.atan2 gx (- 0.0 gy))))
    (set! limb_ux (Math.sin (Ephem.to_rad ang)))
    (set! limb_uy (- 0.0 (Math.cos (Ephem.to_rad ang))))
  }))

;; 月盘：暗部深灰、亮部月白；明暗界线为投圆的半椭圆
;;   局部坐标 u 沿亮侧、v 垂直于它；相位角 i（0=满月，180=新月），r 为盘半径：
;;   盘内（u²+v² ≤ r²）且 u ≥ −cos(i)·√(r²−v²) ⇒ 亮部。
(define draw_moon_disc
  (lambda (mx my r) {
    (compute_limb_dir)
    (define ci (Math.cos (Ephem.to_rad v_phase)))
    (define ux limb_ux)
    (define uy limb_uy)
    (define vx (- 0.0 uy))                ; 局部 v 轴（垂直于 u）
    (define vy ux)
    (define rr (* r r))
    (Gfx.fill_circle mx my r 52 54 62)    ; 暗部：整盘深灰
    ;; 亮部：**按屏幕像素**逐点反算局部坐标（避免按局部栅格正算时旋转造成的漏点）
    (define dy (- 0 r))
    (while (<= dy r) {
      (define py (+ my dy))
      (define dx (- 0 r))
      (while (<= dx r) {
        (define u (+ (* dx ux) (* dy uy)))
        (define v (+ (* dx vx) (* dy vy)))
        (define q (- rr (* v v)))
        (if (>= q 0.0)
            {
              (define e (Math.sqrt q))          ; 该行的盘面半宽
              (if (if (>= u (* (- 0.0 ci) e)) (<= u e) #f)
                  { (Gfx.set_pixel (+ mx dx) py 250 248 214) }
                  #f)
            }
            #f)
        (set! dx (+ dx 1))
      })
      (set! dy (+ dy 1))
    })
    (Gfx.draw_circle mx my r 96 98 110)   ; 盘缘
  }))

;; 月亮：地平以上按月相绘制；以下画空心标记
(define draw_moon
  (lambda () {
    (if (>= v_moon_alt 0.0)
        (draw_moon_disc (moon_marker_x) (moon_marker_y)
                        (max2 3 (Math.round (* 7.0 SKS))))
        {
          (Gfx.draw_circle (moon_marker_x) (moon_marker_y)
                           (max2 2 (Math.round (* 4.0 SKS))) 104 106 118)
        })
  }))

;; ---- 天空页交互按钮 --------------------------------------------------------
;; 模型按钮文字：0..4 → 模型n/5；5 → 散射关（右侧不再有模型名标签）
(define model_btn_label
  (lambda ()
    (if (== bg_model BG_OFF) "散射关"
        (String.concat "模型"
          (String.concat (String.atom_to_string (+ bg_model 1)) "/5")))))

;; 模型按钮：模型1/5 → … → 模型5/5 → 散射关 → 模型1/5 …
(define model_btn_click
  (lambda () {
    (if (>= bg_model BG_OFF)
        (set! bg_model 0)
        (set! bg_model (+ bg_model 1)))
    (set! bg_valid 0)
    (set! page_dirty 1)
  }))

;; 日轨迹按钮：显示/隐藏太阳周日轨迹（轨迹仍在后台分拍推算，切回即可见）
(define track_btn_click
  (lambda () {
    (set! sun_track (- 1 sun_track))
    (set! page_dirty 1)
  }))

;; 实时按钮：回到当前时刻并恢复时钟运行（手动模式 → 实时）
;; 只有**从手动态离开**时才丢弃当日轨迹/大气缓存；本来就是实时则只强制重算一次。
(define real_time_btn_click
  (lambda () {
    (set! manual 0)
    (set! time_dirty 1)
    (set! page_dirty 1)
  }))

;; 底栏：[模型n/5][设定时间][日轨迹][实时] +「手动」标记（页签由 draw_tabs 画）
(define draw_ep_buttons
  (lambda () {
    (BTN.set_label model_btn (model_btn_label))
    (draw_flat_btn model_btn #f)
    (draw_flat_btn time_btn #f)
    (draw_flat_btn track_btn (== sun_track 1))
    (draw_flat_btn live_btn (== manual 0))
    (if (== manual 1)
        { (txt "手动" MANUAL_X MANUAL_Y 255 224 128) }
        #f)
  }))

;; 指标栏（要求：太阳高/方在左下、月亮高/方在右下、月亮相位在右上；至少含当前时间）
;; 天空页的信息栏拆成四块，便于“只擦这一块再画”：
;;   · 时钟块（左上，内容区顶往下 0/1 行）—— 1 Hz 局部更新；
;;   · 月相块（右上，内容区顶往下 0..5 行）、太阳块（左下，内容区底往上 1..3 行）、
;;     月亮块（右下，同左）—— 随天空重算（10~30s）局部更新。
;; 块的位置全部相对**内容区**与**屏宽**给出（设计值：左 3 / 右 250 = 屏宽−70、行距 = 行高），
;; 于是任何分辨率/字号下四块都贴在四角、不会压到天空盘。这些块都在圆盘外（纯黑底）上，
;; 所以擦除就是 fill_rect 黑底，不需要保存背景。

;; 天空页左右两块栏位的左边界（设计 x=3 / 320−70）
(define skyl_x (lambda () (sxf 3)))
(define skyr_x (lambda () (- PW (sxf 70))))
(define skyval_dx (lambda () (sxf 20)))      ; 角块里数值相对栏位左边界的偏移（设计 20px）

(define draw_sky_clock_text
  (lambda () {
    (define x0 (skyl_x))
    (define y1 (skyrow 1))
    (define nx (piece (clock_date) x0 (skyrow 0) 130 200 255))
    (set! nx (piece (pad2 v_h) x0 y1 205 225 245))
    (set! nx (piece ":" nx y1 205 225 245))
    (set! nx (piece (pad2 v_mi) nx y1 205 225 245))
    (set! nx (piece ":" nx y1 205 225 245))
    (piece (pad2 v_s) nx y1 205 225 245)
  }))

(define draw_sky_clock
  (lambda () {
    (define pad (Math.round (* 2.0 XS)))
    (define wclk (min2 (Math.round (* 100.0 XS)) (- SKY_CX (sxf 4))))
    (Gfx.fill_rect 0 (- CTOP pad) wclk (+ (* 2 LH) (* 2 pad)) 0 0 0)
    (draw_sky_clock_text)
  }))

(define draw_sky_phase_text
  (lambda () {
    (define x0 (skyr_x))
    (txt "月相" x0 (skyrow 0) 150 158 172)
    (txt "照亮" x0 (skyrow 1) 150 158 172)
    (set_ink 235 235 235)
    (draw_fix (skyrow 2) x0 (* 100.0 v_k) 1 3 "%")
    (txt "相位角" x0 (skyrow 3) 150 158 172)
    (set_ink 235 235 235)
    (draw_fix (skyrow 4) x0 v_phase 1 3 "°")
    (txt (phase_name v_elong) x0 (skyrow 5) 235 235 160)
  }))

(define draw_sky_phase
  (lambda () {
    (define pad (Math.round (* 4.0 XS)))
    (define x0 (- (skyr_x) pad))
    (Gfx.fill_rect x0 (- CTOP pad) (- PW x0) (+ (* 6 LH) (* 2 pad)) 0 0 0)
    (draw_sky_phase_text)
  }))

(define draw_sky_sun_text
  (lambda () {
    (define x0 (skyl_x))
    (define vx (+ x0 (skyval_dx)))
    (txt "太阳" x0 (skybot 3) 255 205 70)
    (txt "高" x0 (skybot 2) 150 158 172)
    (set_ink 255 232 140)
    (draw_fix_signed (skybot 2) vx v_sun_alt 1 2 "°")
    (txt "方" x0 (skybot 1) 150 158 172)
    (set_ink 255 232 140)
    (draw_fix (skybot 1) vx v_sun_az 1 3 "°")
  }))

(define draw_sky_sun
  (lambda () {
    (define pad (Math.round (* 2.0 XS)))
    (Gfx.fill_rect 0 (- (skybot 3) pad) (Math.round (* 76.0 XS)) (+ (* 3 LH) (* 2 pad)) 0 0 0)
    (draw_sky_sun_text)
  }))

(define draw_sky_moon_text
  (lambda () {
    (define x0 (skyr_x))
    (define vx (+ x0 (skyval_dx)))
    (txt "月亮" x0 (skybot 3) 130 200 255)
    (txt "高" x0 (skybot 2) 150 158 172)
    (set_ink 180 220 255)
    (draw_fix_signed (skybot 2) vx v_moon_alt 1 2 "°")
    (txt "方" x0 (skybot 1) 150 158 172)
    (set_ink 180 220 255)
    (draw_fix (skybot 1) vx v_moon_az 1 3 "°")
  }))

(define draw_sky_moon
  (lambda () {
    (define pad (Math.round (* 4.0 XS)))
    (define x0 (- (skyr_x) pad))
    (Gfx.fill_rect x0 (- (skybot 3) pad) (- PW x0) (+ (* 3 LH) (* 2 pad)) 0 0 0)
    (draw_sky_moon_text)
  }))

;; 整幅重绘时的信息栏（一次画全）
(define draw_sky_info
  (lambda () {
    (define x0 (skyl_x))
    (txt TITLE (sxf 6) TITLE_Y 255 255 255)
    (draw_sky_clock_text)
    (txt "UTC+8" x0 (skyrow 2) 118 136 160)
    (if (== trk_polar 1)
        { (txt "极昼" x0 (skyrow 3) 150 158 172) } #f)
    (if (== trk_polar 2)
        { (txt "极夜" x0 (skyrow 3) 150 158 172) } #f)
    ;; 周日轨迹还在分拍推算：给个常驻提示（随整幅重绘刷新，建完自动消失）
    (if (and (== trk_building 1) (== sun_track 1))
        { (txt "轨迹推算中" x0 (skyrow 3) 255 220 120) }
        #f)
    (draw_sky_phase_text)
    (draw_sky_sun_text)
    (draw_sky_moon_text)
  }))

;; 天空重算后的局部刷新（三个数值块；时钟另由 draw_sky_clock 每秒更新）
(define draw_sky_astro_text
  (lambda () {
    (draw_sky_phase)
    (draw_sky_sun)
    (draw_sky_moon)
  }))

(define draw_sky
  (lambda () {
    (if (not (== trk_day v_ldays)) { (trk_begin v_ldays) } #f)
    (Gfx.clear)
    (draw_sky_bg)
    (draw_sky_info)
    (sky_grid)
    (if (== sun_track 1)
        { (draw_sun_track)
          (if (== trk_rise_ok 1) { (draw_rise_set trk_rise_az trk_rise_str 232 186 96) } #f)
          (if (== trk_set_ok 1) { (draw_rise_set trk_set_az trk_set_str 232 156 96) } #f) }
        #f)
    (draw_sun)
    (draw_moon)
    (set! sky_sun_x (sun_marker_x)) (set! sky_sun_y (sun_marker_y))
    (set! sky_moon_x (moon_marker_x)) (set! sky_moon_y (moon_marker_y))
    (draw_ep_buttons)
    (draw_tabs)
  }))

;; ============================================================================
;; 页签（两页共用，右下角 [数据][天空]；点按切换）
;; ============================================================================

(define draw_tabs
  (lambda () {
    (draw_flat_btn tab_data_btn (== page 0))
    (draw_flat_btn tab_sky_btn (== page 1))
  }))

(define reset_page_btns
  (lambda () {
    (BTN.reset model_btn)
    (BTN.reset time_btn)
    (BTN.reset tab_data_btn)
    (BTN.reset tab_sky_btn)
  }))

(define select_page
  (lambda (p)
    (if (not (== p page))
        { (set! page p)
          (set! page_dirty 1)
          (set! time_dirty 1)     ; 进页先重算一次（数据页含农历；天空页含日月）
          (reset_page_btns) }
        #f)))

(define reset_modal_btns
  (lambda () {
    (define i 0)
    (while (< i 13) {
      (BTN.reset (get_item modal_btns i))
      (set! i (+ i 1))
    })
  }))

;; 模态框预览："YYYY-MM-DD hh:mm"（五列拼成的一行）
(define modal_time_text
  (lambda () {
    (String.concat (padz (String.atom_to_string t_y) 4)
      (String.concat "-"
        (String.concat (pad2 t_m)
          (String.concat "-"
            (String.concat (pad2 t_d)
              (String.concat " "
                (String.concat (pad2 t_h)
                  (String.concat ":" (pad2 t_mi)))))))))
  }))

;; 第 c 列的数值文本（年 4 位，其余 2 位）
(define modal_col_text
  (lambda (c)
    (if (== c 0) (padz (String.atom_to_string t_y) 4)
        (if (== c 1) (pad2 t_m)
            (if (== c 2) (pad2 t_d)
                (if (== c 3) (pad2 t_h) (pad2 t_mi)))))))

(define modal_open_dialog
  (lambda () {
    (set! t_y v_y)
    (set! t_m v_m)
    (set! t_d v_d)
    (set! t_h v_h)
    (set! t_mi v_mi)
    (set! t_rep_btn -1)
    (set! t_rep_n 0)
    (set! t_rep_fired 0)
    (set! modal_open 1)
    (set! modal_scrim_dirty 1)
    (set! modal_dirty 1)
    (reset_modal_btns)
    (reset_page_btns)
  }))

(define modal_close
  (lambda () {
    (set! modal_open 0)
    (set! t_rep_btn -1)
    (set! t_rep_n 0)
    (set! t_rep_fired 0)
    (reset_modal_btns)
    (set! page_dirty 1)
  }))

;; 年/月改变后，把日夹回该月的合法范围
(define modal_clamp_day
  (lambda () {
    (define dim (Math.floor (Ephem.month_days t_y t_m)))
    (if (< t_d 1) (set! t_d 1) #f)
    (if (> t_d dim) (set! t_d dim) #f)
  }))

;; 单步：col 0=年 1=月 2=日 3=时 4=分；dir 为 +1 / -1。
;; 步进规则同 C 版设置页：年夹在 [1970,2099]、月/日/时/分循环；分钟跨 0/59 时进位到小时。
(define modal_step
  (lambda (col dir) {
    (define dim 31)
    (define nm 0)
    (if (== col 0)
        { (set! t_y (+ t_y dir))
          (if (< t_y 1970) (set! t_y 1970) #f)
          (if (> t_y 2099) (set! t_y 2099) #f)
          (modal_clamp_day) }
        #f)
    (if (== col 1)
        { (set! t_m (+ t_m dir))
          (if (< t_m 1) (set! t_m 12) #f)
          (if (> t_m 12) (set! t_m 1) #f)
          (modal_clamp_day) }
        #f)
    (if (== col 2)
        { (set! dim (Math.floor (Ephem.month_days t_y t_m)))
          (if (> dir 0)
              (if (>= t_d dim) (set! t_d 1) (set! t_d (+ t_d 1)))
              (if (<= t_d 1) (set! t_d dim) (set! t_d (- t_d 1)))) }
        #f)
    (if (== col 3)
        { (set! t_h (+ t_h dir))
          (if (< t_h 0) (set! t_h 23) #f)
          (if (> t_h 23) (set! t_h 0) #f) }
        #f)
    (if (== col 4)
        { (set! nm (+ t_mi dir))
          (if (>= nm 60) { (set! t_mi 0) (set! t_h (+ t_h 1)) } #f)
          (if (< nm 0) { (set! t_mi 59) (set! t_h (- t_h 1)) } #f)
          (if (and (>= nm 0) (< nm 60)) (set! t_mi nm) #f)
          (if (< t_h 0) (set! t_h 23) #f)
          (if (> t_h 23) (set! t_h 0) #f) }
        #f)
    (set! modal_dirty 1)
  }))

;; 0..9 → 列（i/2）与方向（偶数 = +，奇数 = −）
(define step_apply
  (lambda (i) {
    (define col (Math.floor (/ i 2)))
    (if (== (mod i 2) 0) (modal_step col 1) (modal_step col -1))
  }))

;; 「此刻」：把字段改成系统当前本地（UTC+8）时刻
(define modal_now
  (lambda () {
    (define ldays (Time.utc_days))
    (define lsod (+ (Time.utc_sod) Ephem.TZ_SEC))
    (if (>= lsod 86400)
        { (set! lsod (- lsod 86400)) (set! ldays (+ ldays 1)) }
        #f)
    (Ephem.civil ldays)
    (set! t_y (Ephem.get_civ_y))
    (set! t_m (Ephem.get_civ_m))
    (set! t_d (Ephem.get_civ_d))
    (set! t_h (Math.floor (/ lsod 3600.0)))
    (set! t_mi (Math.floor (/ (- lsod (* t_h 3600.0)) 60.0)))
    (set! modal_dirty 1)
  }))

(define modal_confirm
  (lambda () {
    (modal_clamp_day)
    (normalize_time (Ephem.days_from_civil (Math.floor t_y) (Math.floor t_m) (Math.floor t_d))
      (- (+ (* t_h 3600.0) (* t_mi 60.0)) Ephem.TZ_SEC))
    (set! manual_days nrm_dn)
    (set! manual_sod nrm_sod)
    (set! manual 1)
    (set! ep_cur_days nrm_dn)
    (set! ep_cur_sod nrm_sod)
    (set! time_dirty 1)
    (modal_close)
  }))

;; 动作键：0=此刻 1=取消 2=确认
(define modal_action
  (lambda (i) {
    (if (== i 0) (modal_now)
        (if (== i 1) (modal_close)
            (modal_confirm)))
  }))

;; 长按加减号连发：按住 4 拍（≈400ms）后开始，每 2 拍（≈200ms）一步。
;; 已连发过的手势在松手时不再额外计入一步（松手那一下由 modal_poll 处理）。
(define modal_repeat
  (lambda () {
    (define held -1)
    (define i 0)
    (while (< i 10) {
      (if (BTN.armed (get_item modal_btns i)) (set! held i) #f)
      (set! i (+ i 1))
    })
    (if (< held 0)
        { (set! t_rep_btn -1)
          (set! t_rep_n 0)
          (set! t_rep_fired 0) }
        { (if (== held t_rep_btn)
              { (set! t_rep_n (+ t_rep_n 1))
                (if (>= t_rep_n 4)
                    (if (== (mod t_rep_n 2) 0)
                        { (step_apply held) (set! t_rep_fired 1) }
                        #f)
                    #f) }
              { (set! t_rep_btn held)
                (set! t_rep_n 0)
                (set! t_rep_fired 0) }) })
  }))

;; ---- 按下高亮：本 App 只在需要时重绘，armed 变化必须补一次 page_dirty --------
;; 否则按下色要等下一次秒跳才上屏（等于看不见），按下后没等到重绘的画面也就没反馈。
(define bar_armed_prev 0)
(define modal_armed_prev 0)
(define exit_armed_prev 0)

(define bar_armed_any
  (lambda () {
    (define a 0)
    (if (BTN.armed model_btn) (set! a 1) #f)
    (if (BTN.armed time_btn) (set! a 1) #f)
    (if (BTN.armed track_btn) (set! a 1) #f)
    (if (BTN.armed live_btn) (set! a 1) #f)
    (if (BTN.armed tab_data_btn) (set! a 1) #f)
    (if (BTN.armed tab_sky_btn) (set! a 1) #f)
    a
  }))

(define modal_armed_any
  (lambda () {
    (define a 0)
    (define i 0)
    (while (< i 13) {
      (if (BTN.armed (get_item modal_btns i)) (set! a 1) #f)
      (set! i (+ i 1))
    })
    a
  }))

;; 右上角「退出/返回」按钮的**本地电平**兜底判定（宿主热区不可用时的老路径；
;; 正常路径由 (EX.draw_button) 把矩形登记给宿主、按触摸边沿判定）。
;; 几何必须与 app/lib/exit.scm 的 (EX) 一致：它按 k = min(W/320, H/240) 等比放大，
;; 宽度至少装得下 2 个中号字 + 两侧各 4k，高度至少一行中号字 + 2k，并在顶栏内居中。
(define exit_armed_now
  (lambda () {
    (define tx (Touch.x))
    (define ty (Touch.y))
    (if (Touch.is_pressed)
        (if (and (>= tx EX_X) (and (< tx (+ EX_X EX_W)) (and (>= ty EX_Y) (< ty (+ EX_Y EX_H))))) 1 0)
        0)
  }))

(define modal_poll
  (lambda () {
    (define hit -1)
    (define i 0)
    (while (< i 10) {
      (define b (get_item modal_btns i))
      (if (BTN.track b) (set! hit i) #f)
      (set! i (+ i 1))
    })
    (if (>= hit 0)
        {
          ;; 连发过的手势已经在按住期间走过步，松手不再重复
          (if (and (== hit t_rep_btn) (== t_rep_fired 1)) #f (step_apply hit))
          (set! t_rep_btn -1)
          (set! t_rep_n 0)
          (set! t_rep_fired 0)
        }
        { (modal_repeat) })
    (define j 0)
    (while (< j 3) {
      (define ba (get_item modal_btns (+ 10 j)))
      (if (BTN.track ba) (modal_action j) #f)
      (set! j (+ j 1))
    })
    ;; 按下/松开 → 立刻重绘（否则按下高亮要等下一次秒跳才可见）
    (define ma (modal_armed_any))
    (if (not (== ma modal_armed_prev))
        { (set! modal_armed_prev ma) (set! modal_dirty 1) }
        #f)
    ;; 模态框期间吞掉落在按钮外的按下/松开沿，避免关闭后漏给底层
    (Touch.take_press)
    (Touch.take_release)
  }))

;; 加减号（矢量绘制，与 C 版设置页同一手法；按钮标签留空）：臂长 5px、笔宽 2px（设计值，
;; 按 XS 缩放）
(define draw_step_glyph
  (lambda (b plus) {
    (define cx (+ (BTN.x_of b) (Math.floor (/ (BTN.w_of b) 2))))
    (define cy (+ (BTN.y_of b) (Math.floor (/ (BTN.h_of b) 2))))
    (define hw (max2 2 (Math.round (* 5.0 XS))))
    (define th (max2 1 (Math.round (* 2.0 XS))))
    (Gfx.fill_rect (- cx hw) (- cy (Math.floor (/ th 2)))
                   (+ (* 2 hw) 1) th 235 240 255)
    (if plus
        (Gfx.fill_rect (- cx (Math.floor (/ th 2))) (- cy hw)
                       th (+ (* 2 hw) 1) 235 240 255)
        #f)
  }))

;; 全屏暗遮罩：只在“整幅重绘”时画一次；面板局部刷新时保留它。
(define draw_modal_scrim
  (lambda () (Gfx.rounded_rect 0 0 PW PH 0 0 0 0 4 6 10 210)))

;; 模态框面板（不透明）：局部刷新只重画这块，天空与遮罩原样保留。
;; 面板几何全部相对 MOD_X/MOD_Y/MOD_W/MOD_H（按字号缩放后整块居中，见 layout_init）；
;; 内部按设计坐标经 mdx/mdy 映射，所以面板放大后五列/预览框/动作行都跟着同比例放大。
(define draw_modal_panel
  (lambda () {
    (define rr (max2 2 (Math.round (* 10.0 MSX))))
    (define rr2 (max2 1 (- rr 1)))
    (define pvx (mdx 16))
    (define pvy (mdy 34))
    (define pvw (Math.round (* 288.0 MSX)))
    (define pvh (Math.round (* 20.0 MSY)))
    (define brd (max2 2 (Math.round (* 5.0 MSX))))
    (define brd2 (max2 1 (- brd 1)))
    (Gfx.rounded_rect MOD_X MOD_Y MOD_W MOD_H rr rr rr rr 36 44 62 1)
    (Gfx.rounded_rect (+ MOD_X 1) (+ MOD_Y 1) (- MOD_W 2) (- MOD_H 2)
                      rr2 rr2 rr2 rr2 22 28 40 1)
    (txt "设定时间" (mdx 20) (mdy 16) 235 240 255)
    (txt "UTC+8" (mdx 264) (mdy 16) 130 150 180)
    ;; 预览：完整日期 + 时分
    (Gfx.rounded_rect pvx pvy pvw pvh brd brd brd brd 12 16 26 1)
    (txtc (modal_time_text) (+ pvx (Math.floor (/ pvw 2)))
          (+ pvy (Math.floor (/ pvh 2))) 235 240 255)
    ;; 五列步进器：列名 / + / 值 / −
    (define c 0)
    (while (< c MCOL_N) {
      (define x (mcol_x c))
      (define cx (+ x (Math.floor (/ MCOL_W 2))))
      (define bup (get_item modal_btns (* c 2)))
      (define bdn (get_item modal_btns (+ (* c 2) 1)))
      (txtc (get_item col_labels c) cx MCOL_LBL_CY 150 158 172)
      (draw_flat_btn_blend bup #f)
      (draw_step_glyph bup #t)
      (Gfx.rounded_rect x MCOL_VAL_Y MCOL_W MVAL_H brd brd brd brd 52 64 86 1)
      (Gfx.rounded_rect (+ x 1) (+ MCOL_VAL_Y 1) (- MCOL_W 2) (- MVAL_H 2)
                        brd2 brd2 brd2 brd2 18 22 32 1)
      (txtc (modal_col_text c) cx (+ MCOL_VAL_Y (Math.round (* 13.0 MSY))) 245 248 255)
      (draw_flat_btn_blend bdn #f)
      (draw_step_glyph bdn #f)
      (set! c (+ c 1))
    })
    ;; 动作行：此刻 / 取消 / 确认（确认用选中色作主操作）
    (define a 0)
    (while (< a 3) {
      (define ba (get_item modal_btns (+ 10 a)))
      (draw_flat_btn_blend ba (== a 2))
      (set! a (+ a 1))
    })
    (txtc "长按加减号可连续调整" (Math.floor (/ PW 2)) (mdy 194) 130 150 180)
  }))

(define ui_poll
  (lambda () {
    ;; 退出按钮的按下高亮（模态框期间也照常判定）
    (define ea (exit_armed_now))
    (if (not (== ea exit_armed_prev))
        { (set! exit_armed_prev ea) (set! exit_dirty 1) }
        #f)
    (if (== modal_open 1)
        { (modal_poll) }
        {
          ;; 底栏模型/设定时间/日轨迹/实时两页都可用（数据页也会跟着改时刻）
          (if (BTN.track model_btn) (model_btn_click) #f)
          (if (BTN.track time_btn) (modal_open_dialog) #f)
          (if (BTN.track track_btn) (track_btn_click) #f)
          (if (BTN.track live_btn) (real_time_btn_click) #f)
          (if (BTN.track tab_data_btn) (select_page 0) #f)
          (if (BTN.track tab_sky_btn) (select_page 1) #f)
          ;; 底栏按钮按下/松开 → 立刻重绘按下高亮
          (define ba (bar_armed_any))
          (if (not (== ba bar_armed_prev))
              { (set! bar_armed_prev ba) (set! bar_dirty 1) }
              #f)
        })
  }))

;; 页分发（模态框盖在当前页之上，两页都适用）
(define draw_page
  (lambda () {
    (if (== page 0) (draw_data) (draw_sky))
    (if (== modal_open 1) { (draw_modal_scrim) (draw_modal_panel) } #f)
  }))

;; ============================================================================
;; 每拍与启动/退出
;; ============================================================================

;; 昂贵绘制前的忙提示：顶部蓝色小条先上屏，绘制期间一直可见
;; （与宿主玲珑仪的 gfx_draw_busy 同位置/同配色：顶栏正中 100x14）。
;; 只用于“事件触发的整幅天空重绘”；轨迹分拍推进时不显示，避免每拍闪一下。
(define busy_show
  (lambda () {
    (define bw (min2 (Math.round (* 100.0 XS)) (- PW 4)))
    (define bh (min2 (- TOPBAR_H 2) (max2 8 (Math.round (* 0.95 LH)))))
    (Gfx.fill_rect (Math.floor (/ (- PW bw) 2)) (Math.floor (/ (- TOPBAR_H bh) 2))
                   bw bh 17 85 238)
    (txtc "正在计算..." (Math.floor (/ PW 2)) (Math.floor (/ TOPBAR_H 2)) 255 255 255)
    (Gfx.refresh)
  }))

;; 整屏重绘：内容 +「退出」按钮 + 推屏。
;; 也被 (EX.install_with ...) 在"留下/后台恢复"之后调用，用来擦掉确认框残影。
(define redraw_all
  (lambda () {
    (draw_page)
    (EX.draw_button)
    (Gfx.refresh)
  }))

;; 后台恢复/“留下”后的重绘：天空页也先给个忙提示（这一帧一样是整幅天空）
(define redraw_all_busy
  (lambda () {
    (if (== page 1) (busy_show) #f)
    (redraw_all)
  }))

;; ---- 每拍（100ms）--------------------------------------------------------
;; 输入/按钮/模态框仍每拍服务；绘制按需：
;;   · 数据页：保持 1 Hz 整页重绘（画面全是文字，便宜）；
;;   · 天空页：1 Hz 只重画左上时钟文字；日月位置每 SKY_ASTRO_SEC(20s) 重算并只重画
;;     右上/左下/右下三块读数；整幅天空只在事件时重画（进页/切模型/切日轨迹/改时刻/
;;     背景粗表过时/轨迹推进一批）；
;;   · 交互：换页/切模型/切日轨迹仍整页重绘；按钮按下只重画底栏；模态框打开只叠画
;;     遮罩+面板、步进只重画面板；退出按钮按下只重画那枚按钮。
(define last_sec -1)
(define update_timer 0)

(define tick
  (lambda () {
    (EX.check)
    (ui_poll)
    (define s (Time.utc_sod))
    (define jump (if (> (Math.abs (- s last_sec)) 2) 1 0))   ; 时钟被拨动/后台恢复
    (define sec_changed (if (== s last_sec) 0 1))
    (set! last_sec s)
    (define need_full 0)
    (define busy_hint 0)
    ;; 交互整幅重绘请求（换页/切模型/切日轨迹/开合模态框…）
    (if (== page_dirty 1)
        { (set! page_dirty 0) (set! need_full 1) (set! busy_hint 1) }
        #f)
    (if (== page 0)
        { ;; ---- 数据页：1 Hz 整页重绘（文字为主）----
          (define building (if (== modal_open 1) 0 (build_batch)))
          (if (== modal_open 0)
              (if (or (and (== manual 0) (== sec_changed 1)) (== time_dirty 1))
                  { (set! time_dirty 0)
                    (astro_compute)
                    (lunar_refresh)
                    (set! need_full 1) }
                  #f)
              #f)
          (if (== building 1)
              { (if (== tbl_ready 1) { (lunar_refresh) })
                (set! need_full 1) }
              #f)
        }
        { ;; ---- 天空页：惰性绘制 ----
          (define due (if (>= (Math.abs (- s sky_astro_s)) SKY_ASTRO_SEC) 1 0))
          (define do_astro
            (if (or (== time_dirty 1)
                    (and (== manual 0) (or (== due 1) (== jump 1))))
                1 0))
          (if (== do_astro 1)
              { (astro_compute)
                (set! sky_astro_s s)
                (if (== time_dirty 1)
                    { (set! time_dirty 0) (set! need_full 1) (set! busy_hint 1) }
                    #f)
                (if (if (== bg_model BG_OFF) #f (== (bg_stale) 1))
                    { (set! need_full 1) (set! busy_hint 1) } #f)
                ;; 标记真的移动了 1 像素（或穿地平线换了画法）才值得整幅重画
                (if (or (not (== (sun_marker_x) sky_sun_x))
                        (not (== (sun_marker_y) sky_sun_y)))
                    { (set! need_full 1) (set! busy_hint 1) } #f)
                (if (or (not (== (moon_marker_x) sky_moon_x))
                        (not (== (moon_marker_y) sky_moon_y)))
                    { (set! need_full 1) (set! busy_hint 1) } #f)
                ;; 跨本地日：轨迹要换整条（draw_sky 里按 trk_day != v_ldays 重建）
                (if (not (== trk_day v_ldays))
                    { (set! need_full 1) (set! busy_hint 1) } #f)
                (if (== need_full 0)
                    { (set! clock_dirty 1) (set! skytext_dirty 1) }
                    #f) }
              { (if (and (== manual 0) (== sec_changed 1))
                    { (time_compute) (set! clock_dirty 1) }
                    #f) })
          ;; 日轨迹：只在天空页、显示、且没被模态框挡住时推进
          (if (and (== sun_track 1) (== modal_open 0))
              (if (== (trk_step) 1) (set! need_full 1) #f)
              #f)
        })
    ;; ---- 绘制 ----
    (if (== need_full 1)
        { (if (and (== busy_hint 1) (== page 1) (== modal_open 0)) (busy_show) #f)
          (redraw_all)
          (set! bar_dirty 0) (set! modal_dirty 0) (set! exit_dirty 0)
          (set! clock_dirty 0) (set! skytext_dirty 0)
          (set! modal_scrim_dirty 0) }
        {
          (define any 0)
          (if (== modal_scrim_dirty 1)
              { ;; 刚打开：底栏回到常态，再叠遮罩/面板/退出按钮（不重画天空）
                (draw_ep_buttons) (draw_tabs)
                (draw_modal_scrim) (draw_modal_panel)
                (EX.draw_button)
                (set! any 1) }
              (if (and (== modal_open 1) (== modal_dirty 1))
                  { (draw_modal_panel) (set! any 1) }
                  #f))
          (if (and (== modal_open 0) (== bar_dirty 1))
              { (draw_ep_buttons) (draw_tabs) (set! any 1) }
              #f)
          (if (and (== page 1) (and (== modal_open 0) (== clock_dirty 1)))
              { (draw_sky_clock) (set! any 1) }
              #f)
          (if (and (== page 1) (and (== modal_open 0) (== skytext_dirty 1)))
              { (draw_sky_astro_text) (set! any 1) }
              #f)
          (if (== exit_dirty 1)
              { (EX.draw_button) (set! any 1) }
              #f)
          (set! bar_dirty 0) (set! modal_dirty 0) (set! exit_dirty 0)
          (set! clock_dirty 0) (set! skytext_dirty 0)
          (set! modal_scrim_dirty 0)
          (if (== any 1) (Gfx.refresh) #f)
        })
  }))

;; ---- 启动 ----------------------------------------------------------------

;; 从后台/挂起恢复（含从别的 App 返回）：字号/分辨率可能已被设置页改过，
;; 先按当前度量重算版面 + 重摆控件，再整屏重绘（替代 EX 的默认重绘）。
(define relayout_resume
  (lambda () {
    (layout_init)
    (place_widgets)
    (EX.set_bar_h TOPBAR_H)
    (set! sky_sun_x -9999) (set! sky_sun_y -9999)
    (set! sky_moon_x -9999) (set! sky_moon_y -9999)
    (set! bg_valid 0)
    (set! trk_day -999999)
    (set! time_dirty 1)
    (astro_compute)
    (redraw_all_busy)
  }))

(define ud0 (Time.utc_days))
(define us0 (Time.utc_sod))
(build_begin (year_start_of ud0 us0))   ; 农历年表在后台分拍推进
(astro_compute)
(draw_page)
(EX.draw_button)
(Gfx.refresh)
(set! last_sec us0)
(set! update_timer (System.set_interval 100 tick))

;; ---- 退出：硬 A/ESC → 宿主全局退出确认框（见 app/lib/exit.scm）----
;;  确认 → 宿主本帧末销毁本 App；留下 → 继续运行（并调 redraw_all 擦掉对话框残影）
(EX.install_with redraw_all_busy)
(EX.on_resume relayout_resume)
;; 「退出/返回」按钮在顶栏内垂直居中（顶栏高 = 1.6 × 中号行高）
(EX.set_bar_h TOPBAR_H)
