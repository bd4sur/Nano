;@id=bridge
;@title=造桥模拟
;@version=2026-12-10
;; ============================================================================
;; 造桥模拟 / BRIDGE BUILDER —— Nano「灵机应用程序」Scheme App（Poly Bridge 式 2D）
;;
;; 两部分：
;;   · app/lib/bridge_core.scm —— 力学内核（XPBD 桁架 + 连续路面 + 只受拉绳索 +
;;     三质点刚体卡车），不依赖 Gfx，可桌面单跑（tools/bridge/selftest.scm）；
;;   · 本文件 —— 关卡、建造交互、绘制、热力图、胜负判定。
;;
;; 玩法：拖拽架桥（鼠标/触屏，吸附到 1 m 网格）→ 点「测试」让卡车开过去。
;;   材料：路面（可行车，唯一能承轮的面）、木（便宜、软、易屈曲）、钢（贵、硬）、
;;   绳索（只受拉，可下垂，不能行车）。木/钢单根最长 4 m（长杆受压易屈曲，是自由度也是陷阱）。
;;
;; 加载试验（每关做两次，同一次「测试」里连着跑）：
;;   ① 一辆卡车；② 两辆同样的卡车一前一后紧挨着（间距 0.2 m）。
;;   两次都通过才算通关；复盘热力图取两次试验的**逐根最大利用率**。
;;
;; 锚点：除关卡自带锚点外，玩家可用「锚点」工具在陆地上自建固定锚点
;;   （点按放置、再点同一个删除）—— 用来搭桥塔、多支撑等更自由的结构。
;;
;; 热力图（点右下角图例切换两种视图）：
;;   ① 利用率 u = max(|P|/P_y, |P_comp|/P_cr)：冷蓝→绿→黄→橙→红（红=即将断）；
;;   ② 轴力符号：暖色=受拉、冷色=受压（按各自的容量归一）、灰=松弛的索。
;;   测试结束后画面停在「复盘」：每根杆保留本轮的**最大利用率**，断掉的画成灰✕。
;;
;; 分辨率（2026-12-10）：**任意逻辑分辨率自适应**。全部版面、关卡几何与物理量都写在
;;   320×240 设计坐标系里，启动时按 RS = min(W/320, H/240) 等比映射到屏幕（只缩放、
;;   不按 x/y 各自拉伸），绘制走 frect/rrect/dtxt/aline/acirc 等助手（吃设计坐标）、
;;   触摸坐标先除以 RS；正文字号 = 12×RS。于是 480×360 / 480×480 / 640×480 / 960×720
;;   上的版面比例与 320×240 完全一致（详见下面「画布与布局」一节的注释）。
;;
;; 解释器约束（manual.md）：算术恒二元、无一元取负、无 let/list/append/map、
;;   define 只能 (define f (lambda ...))、cond 每子句单表达式、while 体非独立词法
;;   区域（局部量在 lambda 体顶层 define）、/ 与 mod 恒浮点、Math 无 min/max、
;;   定时器回调必须包一层 lambda（wasm32 上直接注册模块级闭包会一次都不触发）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native App)
(native Ui)                        ; (Ui.confirm)：清空材料的确认框走宿主全局模态

(import BR "app/lib/bridge_core.scm")
(import BTN "app/lib/button.scm")
(import EX "app/lib/exit.scm")     ; 硬 A/ESC → 全局退出确认框

;; ---- 画布与布局（任意分辨率适配：设计坐标系 + 等比缩放）-------------------
;; 全部版面、关卡几何与物理量都写在 **320×240 设计坐标系**（DW×DH）里，启动时算一次
;; 等比缩放 RS 把设计坐标映射到屏幕：
;;     PW/PH = 屏幕像素（(Gfx.width)/(Gfx.height)）
;;     RS    = min(PW/320, PH/240)      —— 只做等比缩放：圆还是圆、梁不会被拉扁
;;     W/H   = 设计坐标下的屏宽/屏高 = PW/RS、PH/RS
;; 4:3 屏（320×240 / 480×360 / 640×480 / 960×720）上 W=320、H=240，即**旧版面的每个
;; 数值都乘了 RS**；更高的屏（480×480）H 变大，多出来的高度自然成为画面下方的地面
;;（HUD 仍贴屏幕上沿、工具栏仍贴下沿）；更宽的屏 W 变大，工具栏按钮按现宽铺满、
;; 右侧多出一段天空。
;; 绘制一律走下面的助手（吃设计坐标，内部换算屏幕像素），触摸坐标一律先除以 RS。
;; 字号：正文 = 12×RS（钳到字体系统的 8..48px），按钮字模也显式给 px（id = 512+px），
;; 不依赖宿主 (Gfx.set_font) 的单例状态。
(define DW 320.0)                  ; 设计基准宽
(define DH 240.0)                  ; 设计基准高
(define PW (Gfx.width))            ; 屏幕像素宽
(define PH (Gfx.height))           ; 屏幕像素高
(define RS 1.0)                    ; 设计 → 屏幕 等比缩放（layout_init 里算）
(define W DW)                      ; 设计坐标下的屏宽
(define H DH)                      ; 设计坐标下的屏高
(define F12 12)                    ; 正文字号（设计 12px × RS）
(define F16 16)                    ; 大号字（设计 16px × RS；备用：标题/强调）
(define BTN_FONT 524)              ; 按钮字模 id = 512 + F12（0x200|px，见 layout_init）

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define clamp (lambda (v a b) (if (< v a) a (if (> v b) b v))))

;; 设计 → 屏幕：浮点版（AA 图元端点/半径）、取整版（fill_rect 等整型图元）、长度版
;;（ssz 给整型图元、ssp 给浮点图元；>0 时下限 1，否则 1 设计 px 的细节在缩放后整条消失；
;;  0 保持 0：fill_rect 的 w/h = 0 语义是“不画”，不能被抬成 1px）
(define sxf (lambda (x) (* x RS)))
(define syf (lambda (y) (* y RS)))
(define sxi (lambda (x) (Math.round (* x RS))))
(define syi (lambda (y) (Math.round (* y RS))))
(define ssz (lambda (v) (if (<= v 0.0) 0 (max2 1 (Math.round (* v RS))))))
(define ssp (lambda (v) (if (<= v 0.0) 0.0 (max2 1.0 (* v RS)))))

;; 触摸（屏幕像素）→ 设计坐标
(define tdx (lambda () (/ (+ 0.0 (Touch.x)) RS)))
(define tdy (lambda () (/ (+ 0.0 (Touch.y)) RS)))

;; ---- 绘制助手（一律吃设计坐标）--------------------------------------------
(define frect (lambda (x y w h r g b)
  (Gfx.fill_rect (sxi x) (syi y) (ssz w) (ssz h) r g b)))
(define rrect (lambda (x y w h rad r g b mode)
  (Gfx.rounded_rect (sxi x) (syi y) (ssz w) (ssz h)
                    (ssz rad) (ssz rad) (ssz rad) (ssz rad) r g b mode)))
;; 1px 描边：基准分辨率走整型 draw_rect（逐像素不变）；高分辨率上按 RS 加粗成四根细条，
;; 否则 960×720 的面板边框只剩一根发丝宽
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
(define dtxt (lambda (s x y r g b)
  (Gfx.draw_text_px F12 s (sxi x) (syi y) r g b)))
(define aline (lambda (x1 y1 x2 y2 w r g b mode)
  (Gfx.draw_line_aa_mode (sxf x1) (syf y1) (sxf x2) (syf y2) (ssp w) r g b mode)))
(define acirc (lambda (x y rad r g b mode)
  (Gfx.fill_circle_aa (sxf x) (syf y) (ssp rad) r g b mode)))
;; 按钮矩形存**屏幕像素**（(BTN.track) 内部直接拿 (Touch.x)/(Touch.y) 比对），故单独换算
(define set_btn (lambda (b x y w h)
  (BTN.set_rect b (sxi x) (syi y) (ssz w) (ssz h))))

(define layout_init
  (lambda ()
    (set! RS (min2 (/ (+ 0.0 PW) DW) (/ (+ 0.0 PH) DH)))
    (if (< RS 0.1) (set! RS 0.1) #f)              ; 防御：退化分辨率也能画
    (set! W (/ (+ 0.0 PW) RS))
    (set! H (/ (+ 0.0 PH) RS))
    (set! F12 (clamp (Math.round (* 12.0 RS)) 8 48))
    (set! F16 (clamp (Math.round (* 16.0 RS)) 8 48))
    (set! BTN_FONT (+ 512 F12))
    (display "[bridge] screen=") (display PW) (display "x") (display PH)
    (display " design=") (display (Math.round W)) (display "x") (display (Math.round H))
    (display " scale=") (display (Math.to_fixed RS 3))
    (display " font=") (display F12) (newline)))
(layout_init)

(define HUD_H 14)
(define TOOL_Y (- H 20))           ; 工具栏顶（设计坐标；320×240 上 = 220）
(define PPM 20)                    ; 1 m = 20 px（与 bridge_core 一致；网格即 20px）
(define VIEW_Y0 (+ HUD_H 2))
(define VIEW_Y1 (- TOOL_Y 1))

;; ---- 版面几何（全部设计坐标；随 W/H 现算，320×240 上等于旧版面的数值）------
;; 工具栏 9 枚按钮按现宽铺满：320 宽时恰好 x=2+35i、w=33（与旧版面一致）
(define TBN 9)
(define TBN_GAP 2)
(define TBN_W (Math.floor (/ (- (- W 4) (* TBN_GAP (- TBN 1))) TBN)))
(define TBN_STEP (+ TBN_W TBN_GAP))
(define tool_x (lambda (i) (+ 2 (* i TBN_STEP))))
;; 结果面板：宽 W-80、竖直居中（320×240 上 x=40 y=62 w=240 h=104）
(define RES_W (- W 80))
(define RES_X 40)
(define RES_H 104)
(define RES_Y (+ 62 (/ (- H DH) 2)))

(define TICK_MS 33)
(define STEP_MS 4)                 ; 物理子步（与 bridge_core 的 DT 一致）
(define STEP_MAX 6)                ; 单拍最多推进的子步数（≈24ms）
(define RESYNC_MS 120)

(define MODE_BUILD 0)
(define MODE_TEST 1)
(define MODE_RESULT 2)

;; 加载试验：1 = 一辆卡车，2 = 两辆卡车（紧挨着，后车后轴比前车后轴落后
;; GAP2 = 2 m（轴距=车长）+ 0.2 m 间隙）
(define GAP2 (+ (* 2 PPM) 4))
(define PEND_MS 700)               ; 第 1 次结束到第 2 次开始的间隔

;; ---- 状态 ----------------------------------------------------------------
(define mode MODE_BUILD)
(define lvl 0)
(define EDGES (cdr '(0)))          ; (ax ay bx by kind) 屏幕像素，16 的倍数
(define UNDO (cdr '(0)))           ; 撤销栈（整份 EDGES 的深拷贝）
(define UANC (cdr '(0)))           ; 玩家自建锚点 (x y) 屏幕像素（只增删，随关卡清空）
(define anc_mode 0)                ; 1 = 「锚点」工具开启（点陆地放/删锚点）
(define mat 2)                     ; 当前材料（2 路面 0 木 1 钢 3 索）
(define eraser 0)
(define drag 0)
(define sx0 0) (define sy0 0) (define ghost 0)
(define gx1 0) (define gy1 0) (define gok 0)
(define dirty 1)
(define view 0)                    ; 0 利用率 / 1 受力符号
(define acc 0)
(define last_ms 0)
(define test_ms 0)
(define result 0)                  ; 0 进行中 1 通关 2 坠落 3 卡住 4 手动停止
(define phase 1)                   ; 当前加载试验：1 = 单车 2 = 双车
(define pend 0)                    ; >0：距下一次试验开始的毫秒数（两次试验之间的短暂停顿）
(define res1 0) (define res2 0)    ; 两次试验各自的结果码
(define rmax1 0.0) (define rmax2 0.0)  ; 两次试验各自的峰值利用率
(define brk1 0) (define brk2 0)    ; 两次试验各自断掉的根数
(define rmaxp 0.0)                 ; 本场试验的峰值利用率
(define rutil (cdr '(0)))          ; 复盘：每根杆本轮最大利用率
(define rbrk (cdr '(0)))
(define hud_str "")
(define msg "")     ; 操作提示（非法建梁的原因）
(define msg_t 0)   ; 提示剩余时间 ms
(define hud_cost -1)
(define stat_str "")
(define tap5 0) (define tap6 0) (define tap7 0)
(define tapmx 0) (define tapmy 0)
(define stat_w -1)
(define stat_u -1.0)

;; ---- 关卡表 --------------------------------------------------------------
;; level = (名称 预算 地形折线 锚点 卡车x 卡车y 终点x 预设解)
(define LV (cdr '(0)))

(define mk_level
  (lambda (name ground anchors tx ty goal sol start target)
    (cons name (cons ground (cons anchors
      (cons tx (cons ty (cons goal (cons sol (cons start (cons target (cdr '(0)))))))))))))

;; 关卡几何（屏幕像素，网格 16）：桥台在两侧崖顶，卡车从左平台出发，越过右侧终点线即通关。
(define lv1 (mk_level "小溪"
  '((-20 140) (80 140) (80 236) (240 236) (240 140) (340 140))
  '((80 140) (240 140)) 20 132 288
  '((80 140 240 140 2)
    (80 140 100 160 0) (100 160 120 140 0) (120 140 140 160 0)
    (140 160 160 140 0) (160 140 180 160 0) (180 160 200 140 0)
    (200 140 220 160 0) (220 160 240 140 0)
    (100 160 140 160 0) (140 160 180 160 0) (180 160 220 160 0)
    (100 140 100 160 0) (140 140 140 160 0)
    (180 140 180 160 0) (220 140 220 160 0))
  (cdr '(0)) 38))

(define lv2 (mk_level "深谷"
  '((-20 140) (60 140) (60 236) (260 236) (260 140) (340 140))
  '((60 140) (260 140)) 20 132 288
  '((60 140 260 140 2)
    (60 140 80 160 0) (80 160 100 140 0) (100 140 120 160 0)
    (120 160 140 140 0) (140 140 160 160 0) (160 160 180 140 0)
    (180 140 200 160 0) (200 160 220 140 0) (220 140 240 160 0)
    (240 160 260 140 0)
    (80 160 120 160 0) (120 160 160 160 0)
    (160 160 200 160 0) (200 160 240 160 0)
    (80 140 80 160 0) (120 140 120 160 0) (160 140 160 160 0)
    (200 140 200 160 0) (240 140 240 160 0))
  (cdr '(0)) 48))

(define lv3 (mk_level "峡谷"
  '((-20 140) (80 140) (80 236) (150 236) (150 160) (170 160) (170 236)
    (240 236) (240 140) (340 140))
  '((80 140) (160 160) (240 140)) 20 132 288
  '((80 140 160 140 2) (160 140 240 140 2)
    (80 140 100 160 0) (100 160 120 140 0) (120 140 140 160 0)
    (140 160 160 140 0)
    (160 140 180 160 0) (180 160 200 140 0) (200 140 220 160 0)
    (220 160 240 140 0)
    (100 160 140 160 0) (180 160 220 160 0)
    (100 140 100 160 0) (140 140 140 160 0)
    (180 140 180 160 0) (220 140 220 160 0)
    (160 140 160 160 0))
  (cdr '(0)) 38))

;; 第四关「双塔」：两岸各有一座高于桥面的岩塔（塔在行车区间之外），
;; 桥顶可以拉斜索 —— 第一次让「绳索只受拉」成为划算的解法。
(define lv4 (mk_level "双塔"
  '((-20 60) (20 60) (20 140) (60 140) (60 236) (260 236) (260 140) (300 140)
    (300 60) (340 60))
  '((60 140) (260 140) (20 60) (300 60)) 30 132 288
  '((60 140 260 140 2)
    (60 140 80 160 0) (80 160 100 140 0) (100 140 120 160 0)
    (120 160 140 140 0) (140 140 160 160 0) (160 160 180 140 0)
    (180 140 200 160 0) (200 160 220 140 0) (220 140 240 160 0)
    (240 160 260 140 0)
    (80 160 120 160 0) (120 160 160 160 0)
    (160 160 200 160 0) (200 160 240 160 0)
    (80 140 80 160 0) (120 140 120 160 0) (160 140 160 160 0)
    (200 140 200 160 0) (240 140 240 160 0)
    (20 60 120 140 3) (300 60 200 140 3))
  (cdr '(0)) 75))

;; 第五关「大跨」：12 m 无中间支撑的裸跨。单层桁架在这个跨度上峰值利用率已接近 1.0
;;（路面 26 kN 是瓶颈），是全场最硬的一关 —— 优先看"能不能站住"，不追求好看。
(define lv5 (mk_level "大跨"
  '((-20 140) (60 140) (60 236) (300 236) (300 140) (340 140))
  '((60 140) (300 140)) 20 132 308
  '((60 140 300 140 2)
    (60 140 80 160 0) (80 160 100 140 0) (100 140 120 160 0)
    (120 160 140 140 0) (140 140 160 160 0) (160 160 180 140 0)
    (180 140 200 160 0) (200 160 220 140 0) (220 140 240 160 0)
    (240 160 260 140 0) (260 140 280 160 0) (280 160 300 140 0)
    (80 160 120 160 0) (120 160 160 160 0) (160 160 200 160 0)
    (200 160 240 160 0) (240 160 280 160 0)
    (80 140 80 160 0) (120 140 120 160 0) (160 140 160 160 0)
    (200 140 200 160 0) (240 140 240 160 0) (280 140 280 160 0))
  (cdr '(0)) 60))

;; 第六关「礁石」：12 m 大跨中间有一座礁石，顶面正好与桁架下弦同高（y=160）——
;; 把下弦接到礁石锚点上，跨就变成 6 m + 6 m。想硬跨 12 m（单层桁架 u≈1.0）基本必断。
(define lv6 (mk_level "礁石"
  '((-20 140) (60 140) (60 236) (170 236) (170 160) (190 160) (190 236)
    (300 236) (300 140) (340 140))
  '((60 140) (180 160) (300 140)) 20 132 308
  '((60 140 300 140 2)
    (60 140 80 160 0) (80 160 100 140 0) (100 140 120 160 0)
    (120 160 140 140 0) (140 140 160 160 0) (160 160 180 140 0)
    (180 140 200 160 0) (200 160 220 140 0) (220 140 240 160 0)
    (240 160 260 140 0) (260 140 280 160 0) (280 160 300 140 0)
    (80 160 120 160 0) (120 160 160 160 0)
    (160 160 180 160 0) (180 160 200 160 0)
    (200 160 240 160 0) (240 160 280 160 0)
    (80 140 80 160 0) (120 140 120 160 0) (160 140 160 160 0)
    (200 140 200 160 0) (240 140 240 160 0) (280 140 280 160 0))
  (cdr '(0)) 58))

;; 第七关「双礁」：12 m 大跨里有两座露出水面的礁石（顶面同样与下弦同高）。
;; 单个礁石关只有一次"减半"，这里是两段 4 m —— 也顺带教"把长跨切成若干短跨"的通用手法。
(define lv7 (mk_level "双礁"
  '((-20 140) (60 140) (60 236) (130 236) (130 160) (150 160) (150 236)
    (210 236) (210 160) (230 160) (230 236) (300 236) (300 140) (340 140))
  '((60 140) (140 160) (220 160) (300 140)) 20 132 308
  '((60 140 300 140 2)
    (60 140 80 160 0) (80 160 100 140 0) (100 140 120 160 0)
    (120 160 140 140 0) (140 140 160 160 0) (160 160 180 140 0)
    (180 140 200 160 0) (200 160 220 140 0) (220 140 240 160 0)
    (240 160 260 140 0) (260 140 280 160 0) (280 160 300 140 0)
    (80 160 120 160 0) (120 160 140 160 0) (140 160 160 160 0)
    (160 160 200 160 0) (200 160 220 160 0) (220 160 240 160 0)
    (240 160 280 160 0)
    (80 140 80 160 0) (120 140 120 160 0) (160 140 160 160 0)
    (200 140 200 160 0) (240 140 240 160 0) (280 140 280 160 0))
  (cdr '(0)) 60))


;; 第八关「斜坡」：左右桥台不等高（右岸高 1 m），桥面必须带 5.7° 的坡。
;; 注意：带坡度的路面，其 1 m 细分点会落在非格点位置（例如 (100,138)），玩家只能在
;; 两个桥台端点上接构件 —— 这一关**故意**不保证可解，用来试"坡度"这个维度。
(define lv8 (mk_level "斜坡"
  '((-20 140) (60 140) (60 236) (260 236) (260 120) (340 120))
  '((60 140) (260 120)) 20 132 288
  '((60 140 260 120 2))
  (cdr '(0)) 25))

(push LV lv1) (push LV lv2) (push LV lv3) (push LV lv4) (push LV lv5) (push LV lv6) (push LV lv7) (push LV lv8)

(define lv_name (lambda () (get_item (get_item LV lvl) 0)))
(define lv_ground (lambda () (get_item (get_item LV lvl) 1)))
(define lv_anchors (lambda () (get_item (get_item LV lvl) 2)))
;; 全部固定锚点 = 关卡自带 + 玩家自建
(define all_anchors
  (lambda ()
    (define r (elist)) (define i 0) (define n 0)
    (set! n (length (lv_anchors)))
    (set! i 0)
    (while (< i n) { (push r (get_item (lv_anchors) i)) (set! i (+ i 1)) })
    (set! n (length UANC))
    (set! i 0)
    (while (< i n) { (push r (get_item UANC i)) (set! i (+ i 1)) })
    r))
(define lv_tx (lambda () (get_item (get_item LV lvl) 3)))
(define lv_ty (lambda () (get_item (get_item LV lvl) 4)))
(define lv_goal (lambda () (get_item (get_item LV lvl) 5)))
(define lv_sol (lambda () (get_item (get_item LV lvl) 6)))
(define lv_start (lambda () (get_item (get_item LV lvl) 7)))    ; 起始设计（可空）
(define lv_target (lambda () (get_item (get_item LV lvl) 8)))   ; 目标成本（★ 的判据）
(define BEST (cdr '(0)))           ; 每关最好成绩（成本，0 = 未通关）
(define sel 0)                     ; 1 = 选关面板
;; 补齐 BEST（必须在 define 之后：本解释器的顶层 define 不会对"更早执行的顶层语句"提升）
(set! i 0)
(while (< i (length LV)) { (push BEST 0) (set! i (+ i 1)) })

;; ---- 小工具 --------------------------------------------------------------
(define elist (lambda () (cdr '(0))))
(define L3 (lambda (a b c) (cons a (cons b (cons c (cdr '(0)))))))   ; 本解释器没有 list
(define den (lambda (v) v))        ; 只为可读：这个解释器没有 Math.max/min
;; min2/max2/clamp 在文件上方的「画布与布局」块里定义（版面换算要用）

;; 地形在某屏幕 x 处的地面 y（屏幕像素）；无地形返回 999
(define ground_at
  (lambda (px)
    (define g (lv_ground)) (define i 0) (define n (length g))
    (define x1 0) (define y1 0) (define x2 0) (define y2 0) (define r 999)
    (set! i 0)
    (while (< i (- n 1)) {
      (set! x1 (get_item (get_item g i) 0)) (set! y1 (get_item (get_item g i) 1))
      (set! x2 (get_item (get_item g (+ i 1)) 0)) (set! y2 (get_item (get_item g (+ i 1)) 1))
      (if (and (>= px x1) (<= px x2))
          (if (< (- x2 x1) 1)
              (set! r y1)
              (set! r (+ y1 (* (- y2 y1) (/ (- px x1) (- x2 x1))))))
          #f)
      (set! i (+ i 1)) })
    r))

;; ---- 设计边：增删/复制/造价 ----------------------------------------------
(define copy_edges
  (lambda (src)
    (define r (elist)) (define i 0) (define e 0)
    (set! i 0)
    (while (< i (length src)) {
      (set! e (get_item src i))
      (push r (cons (get_item e 0) (cons (get_item e 1) (cons (get_item e 2)
              (cons (get_item e 3) (cons (get_item e 4) (elist)))))))
      (set! i (+ i 1)) })
    r))

(define edge_len (lambda (e)
  (define dx (- (get_item e 2) (get_item e 0)))
  (define dy (- (get_item e 3) (get_item e 1)))
  (/ (Math.sqrt (+ (* dx dx) (* dy dy))) (+ 0.0 PPM))))

(define unit_cost
  (lambda (k) (cond ((== k 0) 1.0) ((== k 1) 3.0) ((== k 2) 2.0) (else 2.0))))

(define cost_of
  (lambda (es)
    (define i 0) (define s 0.0) (define e 0)
    (set! i 0)
    (while (< i (length es)) {
      (set! e (get_item es i))
      (set! s (+ s (* (edge_len e) (unit_cost (get_item e 4)))))
      (set! i (+ i 1)) })
    (Math.round s)))

(define push_undo
  (lambda () (push UNDO (copy_edges EDGES))
    (while (> (length UNDO) 40) (pop UNDO))))

;; 吸附（半径刻意不大：节点 8px、材料本体 6px —— 一个格子是 16px）：
;;   ① 离已有节点/锚点 ≤6px → 直接吸到该节点；
;;   ② 离某根材料 ≤4px → 吸到"这根材料上最近的格点"（于是可以沿着已铺的路面接梁）；
;;   ③ 否则落到最近的 16px 格点。
(define sX 0) (define sY 0)
(define snap
  (lambda (mx my)
    (define ANC (all_anchors))
    (define gx 0) (define gy 0) (define gsurf 0)
    (define best 1.0e9) (define bx 0) (define by 0) (define i 0) (define e 0)
    (define dx 0) (define dy 0) (define d 0.0) (define ax 0) (define ay 0)
    (define ex 0) (define ey 0) (define t 0.0) (define cxp 0.0) (define cyp 0.0)
    (define px2 0) (define py2 0)
    ;; ① 节点（含玩家自建的锚点）
    (set! i 0)
    (while (< i (length ANC)) {
      (set! e (get_item ANC i))
      (set! dx (- mx (get_item e 0))) (set! dy (- my (get_item e 1)))
      (set! d (+ (* dx dx) (* dy dy)))
      (if (and (< d 36.0) (< d best))
          { (set! best d) (set! bx (get_item e 0)) (set! by (get_item e 1)) }
          #f)
      (set! i (+ i 1)) })
    (set! i 0)
    (while (< i (length EDGES)) {
      (set! e (get_item EDGES i))
      (set! dx (- mx (get_item e 0))) (set! dy (- my (get_item e 1)))
      (set! d (+ (* dx dx) (* dy dy)))
      (if (and (< d 36.0) (< d best))
          { (set! best d) (set! bx (get_item e 0)) (set! by (get_item e 1)) }
          #f)
      (set! dx (- mx (get_item e 2))) (set! dy (- my (get_item e 3)))
      (set! d (+ (* dx dx) (* dy dy)))
      (if (and (< d 36.0) (< d best))
          { (set! best d) (set! bx (get_item e 2)) (set! by (get_item e 3)) }
          #f)
      (set! i (+ i 1)) })
    (if (< best 36.0)
        { (set! sX bx) (set! sY by) }
        {
          ;; ② 材料本体
          (set! best 16.0)
          (set! i 0)
          (while (< i (length EDGES)) {
            (set! e (get_item EDGES i))
            (set! ax (get_item e 0)) (set! ay (get_item e 1))
            (set! ex (- (get_item e 2) ax)) (set! ey (- (get_item e 3) ay))
            (set! t (/ (+ (* (- mx ax) ex) (* (- my ay) ey))
                       (+ (+ (* ex ex) (* ey ey)) 0.001)))
            (set! t (clamp t 0.0 1.0))
            (set! cxp (+ ax (* ex t))) (set! cyp (+ ay (* ey t)))
            (set! dx (- mx cxp)) (set! dy (- my cyp))
            (set! d (+ (* dx dx) (* dy dy)))
            (if (< d best) { (set! best d) (set! bx (Math.round cxp)) (set! by (Math.round cyp)) } #f)
            (set! i (+ i 1)) })
          (if (< best 16.0)
              {
                ;; 取"这根材料上"最近的格点
                (set! gx (* PPM (Math.round (/ (+ 0.0 bx) PPM))))
                (set! gy (* PPM (Math.round (/ (+ 0.0 by) PPM))))
                (set! sX gx) (set! sY gy)
              }
              {
                ;; ③ 最近的格点
                (set! gx (* PPM (Math.round (/ mx PPM))))
                (set! gy (* PPM (Math.round (/ my PPM))))
                (set! sX gx) (set! sY gy)
              })
        })
    (set! sX (clamp sX PPM (- W PPM)))
    (set! sY (clamp sY (+ HUD_H 2) (- TOOL_Y PPM)))
    (set! gsurf (ground_at sX))
    (if (> sY gsurf) (set! sY gsurf) #f)
    1))

;; ---- 玩家自建锚点 -------------------------------------------------------
;; 「锚点」工具：在**陆地上**点按放置一个固定锚点；再点同一个位置即删除。
;; 「陆地」= 该格点贴在地表（snap 已把点钳到地表之上）——于是不能把锚点挂在天上，
;;   也不会掉进峡谷；rock 顶、台地边缘、岸顶都算。
(define anc_index
  (lambda (px py)
    (define i 0) (define n (length UANC)) (define e 0) (define r -1)
    (set! i 0)
    (while (< i n) {
      (set! e (get_item UANC i))
      (if (and (== (get_item e 0) px) (== (get_item e 1) py)) (set! r i) #f)
      (set! i (+ i 1)) })
    r))

(define anc_remove
  (lambda (k)
    (define i k) (define n (length UANC))
    (while (< i (- n 1)) {
      (set_item! UANC i (get_item UANC (+ i 1)))
      (set! i (+ i 1)) })
    (pop UANC)
    #undefined))

(define anc_on_land
  (lambda (px py)
    (define g (ground_at px))
    (and (< g 900.0) (>= py (- g 2.0)) (<= py (+ g 2.0)))))

(define anc_toggle
  (lambda (px py)
    (define k 0) (define i 0) (define n 0) (define e 0) (define hit 0)
    (set! k (anc_index px py))
    (if (> k -1)
        { (anc_remove k)
          (set! msg "已删除锚点")
          (display "[bridge] anchor - ") (display px) (display ",") (display py) (newline) }
        {
          ;; 与关卡自带锚点重合 → 无需新增
          (set! n (length (lv_anchors))) (set! i 0)
          (while (< i n) {
            (set! e (get_item (lv_anchors) i))
            (if (and (== (get_item e 0) px) (== (get_item e 1) py)) (set! hit 1) #f)
            (set! i (+ i 1)) })
          (if (== hit 1)
              (set! msg "这里已有固定锚点")
              (if (anc_on_land px py)
                  { (push UANC (cons px (cons py (elist))))
                    (set! msg "已放置锚点")
                    (display "[bridge] anchor + ") (display px) (display ",") (display py)
                    (newline) }
                  (set! msg "只能放在陆地上")))
        })
    (set! msg_t 1400)
    (set! dirty 1)
    1))

;; 模态框回来后清干净在途输入（边沿锁存 + 按钮 armed + 画布拖拽状态）
(define flush_input
  (lambda ()
    (define k 0)
    (Touch.take_press)
    (Touch.take_release)
    (set! drag 0)
    (set! ghost 0)
    (while (< k 9) { (BTN.reset (get_item BT k)) (set! k (+ k 1)) })
    (BTN.reset ANCB)
    #undefined))

;; 落一条边：合法性（长度/地形/预算/重复/条数）
(define try_add
  (lambda (ax ay bx by k)
    (define dx (- bx ax)) (define dy (- by ay))
    (define d (Math.sqrt (+ (* dx dx) (* dy dy))))
    (define bi 0) (define bj 0) (define ci -9) (define cj -9)
    (define bestcos -2.0) (define blen 0.0) (define cl 0.0) (define cs 0.0)
    (define lim 0.0)
    (define i 0) (define e 0) (define ok 1) (define l 0.0)
    (set! msg "") (set! msg_t 0)
    ;; 木/钢单根上限 4 m（4 个格子）：拖动超长时**不取消**，直接沿拖动方向放到满长（最近的合法格点）
    (if (and (or (== k 0) (== k 1)) (> d (+ 0.0 (* 4.0 PPM))))
        {
          (set! lim (* 4.0 PPM))
          (set! bi -4)
          (while (<= bi 4) {
            (set! bj -4)
            (while (<= bj 4) {
              (set! cl (Math.sqrt (+ (* (* bi PPM) (* bi PPM)) (* (* bj PPM) (* bj PPM)))))
              (if (and (> cl 23.0) (<= cl (+ lim 0.6)))
                  {
                    (set! cs (/ (+ (* (* bi PPM) dx) (* (* bj PPM) dy)) (den (max2 0.001 (* cl d)))))
                    (if (or (> cs bestcos) (and (== cs bestcos) (< (Math.abs (- cl lim)) (Math.abs (- blen lim)))))
                        { (set! bestcos cs) (set! blen cl) (set! ci bi) (set! cj bj) }
                        #f)
                  }
                  #f)
              (set! bj (+ bj 1)) })
            (set! bi (+ bi 1)) })
          (if (> ci -9)
              {
                (set! bx (+ ax (* ci PPM)))
                (set! by (+ ay (* cj PPM)))
                (set! d blen)
                (set! dx (- bx ax)) (set! dy (- by ay))
              }
              #f)
        }
        #f)
    (if (< d 1.0) { (set! ok 0) (set! msg "太短了") } #f)
    ;; 端点不得钻进地形（贴着地面是合法的：桥台就在地表上）
    (if (> ay (ground_at ax)) { (set! ok 0) (set! msg "不能插进地面") } #f)
    (if (> by (ground_at bx)) { (set! ok 0) (set! msg "不能插进地面") } #f)
    ;; 中点也不能深钻地形（留 3px 容差：下垂的索略微入土不算错）
    (if (> (/ (+ ay by) 2.0) (+ 3.0 (ground_at (/ (+ ax bx) 2.0)))) (set! ok 0) #f)
    ;; 重复边
    (set! i 0)
    (while (< i (length EDGES)) {
      (set! e (get_item EDGES i))
      (if (and (== (get_item e 0) ax) (== (get_item e 1) ay)
               (and (== (get_item e 2) bx) (== (get_item e 3) by)))
          { (set! ok 0) (set! msg "这里已经有梁了") } #f)
      (if (and (== (get_item e 2) ax) (== (get_item e 3) ay)
               (and (== (get_item e 0) bx) (== (get_item e 1) by)))
          (set! ok 0) #f)
      (set! i (+ i 1)) })
    (if (> (length EDGES) 159) { (set! ok 0) (set! msg "材料太多了") } #f)
    (set! l (edge_len (cons ax (cons ay (cons bx (cons by (cons k (elist))))))))
    ;; 方向钳制后的最终长度（路面/绳索不限长，木/钢 <= 4 m）
    (if (== ok 1)
        (if (and (or (== k 0) (== k 1)) (> l 4.05))
            { (set! ok 0) (set! msg "木/钢单根最长 4 m") }
            #f)
        #f)
    (if (== ok 1) (set! msg_t 0) (set! msg_t 1600))
    (if (== ok 1)
        {
          (push_undo)
          (push EDGES (cons ax (cons ay (cons bx (cons by (cons k (elist)))))))
          (set! dirty 1)
          (display "[bridge] add ") (display ax) (display ",") (display ay)
          (display " -> ") (display bx) (display ",") (display by)
          (display " k=") (display k) (newline)
        }
        #f)
    ok))

;; 删掉离 (mx,my) 最近的边（≤8px）
(define try_del
  (lambda (mx my)
    (define i 0) (define e 0) (define best -1) (define bd 81.0)
    (define ax 0) (define ay 0) (define bx 0) (define by 0)
    (define dx 0) (define dy 0) (define t 0.0) (define cx 0.0) (define cy 0.0)
    (define d 0.0)
    (set! i 0)
    (while (< i (length EDGES)) {
      (set! e (get_item EDGES i))
      (set! ax (get_item e 0)) (set! ay (get_item e 1))
      (set! bx (get_item e 2)) (set! by (get_item e 3))
      (set! dx (- bx ax)) (set! dy (- by ay))
      (set! t (/ (+ (* (- mx ax) dx) (* (- my ay) dy))
                 (+ (+ (* dx dx) (* dy dy)) 0.001)))
      (set! t (clamp t 0.0 1.0))
      (set! cx (+ ax (* dx t))) (set! cy (+ ay (* dy t)))
      (set! d (+ (* (- mx cx) (- mx cx)) (* (- my cy) (- my cy))))
      (if (< d bd) { (set! bd d) (set! best i) } #f)
      (set! i (+ i 1)) })
    (if (> best -1)
        {
          (push_undo)
          ;; 原位删除：把后面的元素前移后 pop
          (set! i best)
          (while (< i (- (length EDGES) 1)) {
            (set_item! EDGES i (get_item EDGES (+ i 1)))
            (set! i (+ i 1)) })
          (pop EDGES)
          (set! dirty 1)
          1
        }
        0)))

;; ---- 按钮 ----------------------------------------------------------------
(define BT (cdr '(0)))
(define bt_label '("路面" "木" "钢" "索" "橡皮" "撤销" "清空" "网格" "测试"))
(define bt_mat   '(2 0 1 3 -1 -2 -3 -5 -4))
(define gridon 1)                  ; 1 = 显示背景网格（灰线 + 格点）
(define i 0)
(while (< i 9) {
  (define b (BTN.make (get_item bt_label i) 2 (+ TOOL_Y 2) TBN_W 18))
  (set_btn b (tool_x i) (+ TOOL_Y 2) TBN_W 18)
  (BTN.set_font b BTN_FONT)        ; 标签字号 = 12×RS（显式 px，不跟宿主单例字模）
  (BTN.set_bg b 38 46 60)
  (BTN.set_active_bg b 96 150 210)
  (BTN.set_radius b (ssz 4))
  (BTN.set_text_color b 226 232 240)
  (push BT b)
  (set! i (+ i 1)) })

;; 测试态的按钮（复用最后两枚：idx 6 = 停止/建造，idx 7 = 重试）
(define set_label_all
  (lambda ()
    (BTN.set_label (get_item BT 6) "清空")
    (BTN.set_label (get_item BT 7) "测试")))

;; 「锚点」工具（第 10 枚控件）：放在画布右下角（试验/复盘态的那个位置被图例占着，而
;; 本按钮只在建造态画）—— 这样 9 枚工具栏按钮不必再撑窄字号。
(define ANCB (BTN.make "锚点" (- W 70) (- TOOL_Y 18) 68 16))
(set_btn ANCB (- W 70) (- TOOL_Y 18) 68 16)
(BTN.set_font ANCB BTN_FONT)
(BTN.set_bg ANCB 38 46 60)
(BTN.set_active_bg ANCB 196 150 60)
(BTN.set_radius ANCB (ssz 4))
(BTN.set_text_color ANCB 238 240 244)

;; ---- 关卡装载 ------------------------------------------------------------
(define load_level
  (lambda (n)
    (set! lvl (clamp n 0 (- (length LV) 1)))
    (set! EDGES (copy_edges (lv_start)))
    (set! UNDO (elist))
    (set! UANC (elist))
    (set! anc_mode 0)
    (set! mode MODE_BUILD)
    (set! phase 1)
    (set! pend 0)
    (set! res1 0) (set! res2 0)
    (set! rmax1 0.0) (set! rmax2 0.0)
    (set! brk1 0) (set! brk2 0)
    (set! rmax 0.0) (set! rmaxp 0.0)
    (set! rutil (elist)) (set! rbrk (elist))
    (set! drag 0)
    (set! ghost 0)
    (set! eraser 0)
    (set! mat 2)
    (set! dirty 1)
    (set! hud_cost -1)
    (set_label_all)
    (display "[bridge] load ") (display (lv_name))
    (newline)))

;; ---- 测试 ----------------------------------------------------------------
(define rmax 0.0)
(define rtime 0)
(define stuck_ms 0)
(define lastx 0.0)

;; 开一场加载试验：p=1 单车，p=2 双车（两辆同样的卡车紧挨着，后车后轴比前车落后 GAP2）
(define start_phase
  (lambda (p)
    (set! phase p)
    (set! mode MODE_TEST)
    (set! result 0)
    (set! pend 0)
    (set! test_ms 0)
    (set! stuck_ms 0)
    (set! acc 0)
    (set! rtime 0)
    (set! rmaxp 0.0)
    (set! dirty 1)
    (if (== p 1)
        {
          ;; 双车试验的峰值并入同一张复盘图（逐根取最大）——每次测试从头一张
          (set! rutil (elist)) (set! rbrk (elist))
          (BR.build EDGES (all_anchors) (lv_ground) (lv_tx) (lv_ty))
          (set! lastx (BR.truck_last_fx))
        }
        {
          (BR.build2 EDGES (all_anchors) (lv_ground) (lv_tx) (lv_ty)
                     (+ (lv_tx) GAP2) (lv_ty))
          (set! lastx (BR.truck_last_fx))
        })
    (display "[bridge] test lvl=") (display (+ lvl 1))
    (display " phase=") (display p)
    (display " trucks=") (display (if (== p 1) 1 2))
    (display " anchors=") (display (length (all_anchors)))
    (display " edges=") (display (length EDGES))
    (display " beams=") (display (length BR.MA))
    (display " cost=") (display (cost_of EDGES)) (newline)))

;; 复盘面板的「建造」：保留当前设计回建造模式（不重新开始关卡）
(define to_build
  (lambda ()
    (set! mode MODE_BUILD)
    (set! pend 0)
    (set! dirty 1)
    (set! hud_cost -1)
    #undefined))

(define code_str
  (lambda (c) (cond ((== c 1) "PASS") ((== c 2) "FALL")
                    ((== c 3) "STUCK") (else "STOP"))))

(define code_zh
  (lambda (c) (cond ((== c 1) "通过") ((== c 2) "坠落")
                    ((== c 3) "卡住") (else "中止"))))

;; 复盘图：每根杆保留**两次试验的较大**利用率、任一试验断过就画灰✕
(define snapshot_result
  (lambda ()
    (define i 0) (define n (length BR.MU)) (define u 0.0) (define b 0)
    (set! rmaxp (max2 rmaxp (sanitize (BR.max_util))))
    (set! i 0)
    (while (< i n) {
      (set! u (sanitize (get_item BR.MU i)))
      (set! b (get_item BR.MBRK i))
      (if (< i (length rutil))
          {
            (if (> u (get_item rutil i)) (set_item! rutil i u) #f)
            (if (== b 1) (set_item! rbrk i 1) #f)
          }
          { (push rutil u) (push rbrk b) })
      (set! i (+ i 1)) })
    (set! rmax (max2 rmax rmaxp))
    #undefined))

;; 两次都过才算通关；否则报失败的第一次
(define final_code
  (lambda ()
    (if (== res1 1)
        (if (== res2 1) 1 res2)
        res1)))

(define finish
  (lambda (code)
    (snapshot_result)
    (if (== phase 1)
        { (set! res1 code) (set! rmax1 rmaxp) (set! brk1 (BR.broken_count))
          (set! pend PEND_MS) }
        { (set! res2 code) (set! rmax2 rmaxp) (set! brk2 (BR.broken_count))
          (set! result (final_code))
          (set! mode MODE_RESULT)
          (if (== result 1)
              (if (or (== (get_item BEST lvl) 0) (< (cost_of EDGES) (get_item BEST lvl)))
                  (set_item! BEST lvl (cost_of EDGES))
                  #f)
              #f)
          (set! dirty 1) })
    (set! dirty 1)
    (display "[bridge] result=") (display (code_str code))
    (display " lvl=") (display (+ lvl 1))
    (display " phase=") (display phase)
    (display " trucks=") (display (if (== phase 1) 1 2))
    (display " t=") (display (/ rtime 1000.0))
    (display " umax=") (display (Math.to_fixed rmaxp 2))
    (display " brk=") (display (BR.broken_count))
    (display " amax=") (display (Math.to_fixed BR.AMAX 3))
    (display " cost=") (display (cost_of EDGES))
    (newline)
    (if (== phase 2)
        {
          (display "[bridge] final=")
          (display (code_str result))
          (display " lvl=") (display (+ lvl 1))
          (display " one=") (display (code_str res1))
          (display " two=") (display (code_str res2))
          (display " u1=") (display (Math.to_fixed rmax1 2))
          (display " u2=") (display (Math.to_fixed rmax2 2))
          (display " umax=") (display (Math.to_fixed rmax 2))
          (display " brk=") (display (+ brk1 brk2))
          (display " cost=") (display (cost_of EDGES))
          (newline)
        }
        #f)
    result))

;; ---- 输入 ----------------------------------------------------------------
(define handle_tools
  (lambda ()
    (define i 0) (define b 0) (define hit 0)
    (set! i 0)
    (while (< i 9) {
      (set! b (get_item BT i))
      (set! hit (if (BTN.track b) 1 0))
      (if (== hit 1)
          (cond ((== i 8) (start_phase 1))
                ((== i 7) { (set! gridon (if (== gridon 1) 0 1)) (set! dirty 1) })
                ((== i 6)
                 ;; 清空是破坏性操作 → 弹宿主的两按钮确认框（阻塞到用户选择）。
                 ;; 有起始设计的关卡（如「加固」）清空 = 回到起始设计，而不是空白。
                 ;; 模态框关闭后画面留着对话框像素，必须自己重绘；顺带把在途触摸边沿
                 ;; 与按钮的 armed 状态清干净，否则"点确认"那一下会被当成一次新建梁。
                 (if (Ui.confirm (if (> (length (lv_start)) 0) "恢复初始设计？" "清空全部材料？")
                                 (if (> (length (lv_start)) 0)
                                     "当前改动会被丢弃（可撤销）"
                                     "现有材料会被全部删除（可撤销）"))
                     { (flush_input) (push_undo) (set! EDGES (copy_edges (lv_start))) (set! dirty 1) }
                     { (flush_input) (set! dirty 1) }))
                ((== i 5) (if (> (length UNDO) 0)
                              { (set! EDGES (get_item UNDO (- (length UNDO) 1))) (pop UNDO) (set! dirty 1) }
                              #f))
                ((== i 4) { (set! eraser (if (== eraser 1) 0 1)) (set! anc_mode 0) (set! dirty 1) })
                (else { (set! mat (get_item bt_mat i)) (set! eraser 0) (set! anc_mode 0) (set! dirty 1) }))
          #f)
      (set! i (+ i 1)) })
    ;; 画布右下角的「锚点」工具（只在建造态画/跟踪）
    (if (BTN.track ANCB)
        {
          (set! anc_mode (if (== anc_mode 1) 0 1))
          (set! eraser 0)
          (set! msg (if (== anc_mode 1)
                        "锚点：点按陆地放置，再点同一个删除"
                        ""))
          (set! msg_t (if (== anc_mode 1) 2400 0))
          (set! dirty 1)
        }
        #f)))

(define handle_canvas
  (lambda ()
    (define mx 0) (define my 0)
    (if (Touch.take_press)
        {
          (set! mx (tdx)) (set! my (tdy))
          (if (< my HUD_H)
              (if (< mx 100) { (set! sel 1) (set! dirty 1) } #f)
              #f)
          (if (and (> my VIEW_Y0) (< my VIEW_Y1))
              (if (== anc_mode 1)
                  { (snap mx my) (anc_toggle sX sY) }
                  (if (== eraser 1)
                      (try_del mx my)
                      {
                        (set! drag 1)
                        (snap mx my)
                        (set! sx0 sX) (set! sy0 sY)
                        (set! gx1 sX) (set! gy1 sY)
                        (set! ghost 1)
                        (set! dirty 1)
                      }))
              #f)
        }
        #f)
    (if (== drag 1)
        (if (Touch.is_pressed)
            {
              (set! mx (tdx)) (set! my (tdy))
              (snap mx my)
              (if (or (not (== sX gx1)) (not (== sY gy1)))
                  { (set! gx1 sX) (set! gy1 sY) (set! dirty 1) }
                  #f)
            }
            {
              (Touch.take_release)
              (set! drag 0)
              (set! ghost 0)
              (try_add sx0 sy0 gx1 gy1 mat)
              (set! dirty 1)
            })
        #f)))

;; ---- 绘制：地形 ----------------------------------------------------------
(define draw_sky
  (lambda ()
    ;; 单一底色（原来分四条横带，浅色亮条会干扰判读；深浅交给地形与网格去表达）
    (frect 0 0 W H 28 37 52)))

;; 背景网格（建造态可开关）：灰色细线标出格子，格点上再点一个浅灰点
(define draw_grid
  (lambda ()
    (define gx 0) (define gy 0) (define g 0) (define x2 0)
    ;; 竖线（只画到地面以上）
    (set! gx PPM)
    (while (< gx W) {
      (set! g (ground_at gx))
      (if (> g VIEW_Y1) (set! g VIEW_Y1) #f)
      (if (> g VIEW_Y0) (frect gx VIEW_Y0 1 (- g VIEW_Y0) 50 60 78) #f)
      (set! gx (+ gx PPM)) })
    ;; 横线（按列裁到地面以上）
    (set! gy (* PPM (Math.ceil (/ (+ 0.0 VIEW_Y0) (+ 0.0 PPM)))))
    (while (< gy VIEW_Y1) {
      (set! x2 0)
      (while (< x2 W) {
        (set! g (ground_at (+ x2 (/ PPM 2.0))))
        (if (< gy g) (frect x2 gy PPM 1 50 60 78) #f)
        (set! x2 (+ x2 PPM)) })
      (set! gy (+ gy PPM)) })
    ;; 格点
    (set! gx PPM)
    (while (< gx W) {
      (set! gy (* PPM (Math.ceil (/ (+ 0.0 VIEW_Y0) (+ 0.0 PPM)))))
      (while (< gy VIEW_Y1) {
        (if (< gy (ground_at gx))
            (frect (- gx 1) (- gy 1) 3 3 84 96 118)
            #f)
        (set! gy (+ gy PPM)) })
      (set! gx (+ gx PPM)) })
    #undefined))

(define draw_ground
  (lambda ()
    (define x 0) (define gy 0)
    (set! x 0)
    (while (< x W) {
      (set! gy (ground_at (+ x 5)))
      (if (< gy 900)
          (if (> gy VIEW_Y1) (set! gy VIEW_Y1) #f)
          (set! gy VIEW_Y1))
      (frect x gy 10 (- VIEW_Y1 gy) 74 64 52)
      (if (< gy VIEW_Y1)
          (frect x gy 10 2 108 94 74)
          #f)
      (set! x (+ x 10)) })))

;; ---- 绘制：单元与节点 ----------------------------------------------------
;; 利用率色标：**16 级**（u∈[0,1] 等分），冷蓝 → 青 → 绿 → 黄 → 橙 → 红
(define UCPAL
  '((40 90 200) (50 120 225) (55 150 240) (60 180 235)
    (65 205 210) (70 215 175) (75 215 140) (110 220 105)
    (155 225 80) (200 225 60) (235 210 55) (245 180 45)
    (247 145 40) (240 105 45) (230 70 55) (215 40 50)))

(define util_color
  (lambda (u)
    (define k (Math.round (* 15.0 (clamp u 0.0 1.0))))
    (get_item UCPAL k)))

(define sign_color
  (lambda (k)
    (define f (get_item BR.MF k)) (define u (get_item BR.MU k))
    (define t 0.0)
    (if (== (get_item BR.MROP k) 1)
        (if (< f 1.0) (L3 110 110 118) (L3 235 120 90))
        (if (> f 0.0)
            { (set! t (clamp (/ f (max2 1.0 (get_item BR.MPY k))) 0.0 1.0))
              (L3 235 (Math.round (- 210 (* 110 t))) (Math.round (- 200 (* 150 t)))) }
            { (set! t (clamp (/ (- 0.0 f) (max2 1.0 (get_item BR.MPCR k))) 0.0 1.0))
              (L3 (Math.round (- 150 (* 90 t))) (Math.round (- 190 (* 60 t))) 240) }))))

(define mat_color
  (lambda (k) (cond ((== k 0) (L3 150 190 120))
                    ((== k 1) (L3 150 190 230))
                    ((== k 2) (L3 200 158 96))
                    (else (L3 205 205 210)))))

(define draw_member
  (lambda (x1 y1 x2 y2 w r g b)
    (if (and (== (Math.round x1) (Math.round x2)) (> (Math.abs (- y2 y1)) 1.0))
        (frect (- x1 (/ w 2.0)) (min2 y1 y2) w (max2 1.0 (Math.abs (- y2 y1))) r g b)
        (if (and (== (Math.round y1) (Math.round y2)) (> (Math.abs (- x2 x1)) 1.0))
            (frect (min2 x1 x2) (- y1 (/ w 2.0)) (max2 1.0 (Math.abs (- x2 x1))) w r g b)
            (aline x1 y1 x2 y2 w r g b 1)))))

(define draw_world_members
  (lambda (rr gg bb)
    (define k 0) (define n (length BR.MA)) (define ia 0) (define ib 0)
    (define c (elist)) (define kind 0) (define u 0.0) (define brk 0)
    (set! k 0)
    (while (< k n) {
      (set! kind (get_item BR.MKIND k))
      (if (== kind 4)
          #f
          {
            (set! ia (get_item BR.MA k)) (set! ib (get_item BR.MB k))
            (set! brk (get_item BR.MBRK k))
            (if (== brk 1)
                (set! c (L3 96 96 104))
                {
                  (if (== view 0)
                      (set! c (util_color (get_item BR.MU k)))
                      (set! c (sign_color k)))
                  (if (== rr 1)
                      {
                        (set! u (get_item rutil k))
                        (set! c (util_color u))
                      }
                      #f)
                })
            (draw_member (BR.node_px ia) (BR.node_py ia)
                         (BR.node_px ib) (BR.node_py ib)
                         (cond ((== kind 2) 4.0) ((== kind 3) 1.6) (else 2.6))
                         (get_item c 0) (get_item c 1) (get_item c 2))
          })
      (set! k (+ k 1)) })))

(define draw_world_nodes
  (lambda ()
    (define i 0) (define n (length BR.NPX))
    (set! i 0)
    (while (< i n) {
      ;; 卡车节点（键 <0）不当作结构节点画
      (if (>= (BR.node_key i) 0)
          (if (== (get_item BR.NFIX i) 1)
              (frect (- (BR.node_px i) 3) (- (BR.node_py i) 3) 6 6 230 230 240)
              (frect (- (BR.node_px i) 1) (- (BR.node_py i) 1) 2 2 210 214 220))
          #f)
      (set! i (+ i 1)) })))

;; 一辆卡车（三质点刚体的三个节点下标）画成：车厢粗线 + 轮子
(define draw_truck_at
  (lambda (a f c)
    (define rx (BR.node_px a)) (define ry (BR.node_py a))
    (define fx (BR.node_px f)) (define fy (BR.node_py f))
    (define cx (BR.node_px c)) (define cy (BR.node_py c))
    (define ang (Math.atan2 (- fy ry) (- fx rx)))
    ;; 车厢（沿轴距方向的旋转矩形近似：画成粗线）
    (aline rx ry fx fy 15 210 90 70 1)
    (aline cx cy (+ cx (* 6.0 (Math.cos ang))) (+ cy (* 6.0 (Math.sin ang))) 13 240 220 200 1)
    (acirc rx ry 6.4 40 42 50 1)
    (acirc fx fy 6.4 40 42 50 1)
    (acirc rx ry 2.4 150 150 160 1)
    (acirc fx fy 2.4 150 150 160 1)))

(define draw_truck
  (lambda ()
    (draw_truck_at BR.TRUCK BR.TRUCKF BR.TRUCKC)
    (if (>= BR.TRUCK2 0)
        (draw_truck_at BR.TRUCK2 BR.TRUCKF2 BR.TRUCKC2)
        #f)
    #undefined))

;; ---- 绘制：建造模式 ------------------------------------------------------
(define draw_design
  (lambda ()
    (define i 0) (define e 0) (define c (elist)) (define k 0)
    (set! i 0)
    (while (< i (length EDGES)) {
      (set! e (get_item EDGES i))
      (set! k (get_item e 4))
      (set! c (mat_color k))
      (draw_member (+ 0.0 (get_item e 0)) (+ 0.0 (get_item e 1))
                   (+ 0.0 (get_item e 2)) (+ 0.0 (get_item e 3))
                   (cond ((== k 2) 4.0) ((== k 3) 1.6) (else 2.6))
                   (get_item c 0) (get_item c 1) (get_item c 2))
      (frect (- (get_item e 0) 2) (- (get_item e 1) 2) 4 4 225 228 235)
      (frect (- (get_item e 2) 2) (- (get_item e 3) 2) 4 4 225 228 235)
      (set! i (+ i 1)) })
    ;; 锚点（关卡自带 = 白色；玩家自建 = 琥珀色，一眼能区分）
    (set! i 0)
    (while (< i (length (lv_anchors))) {
      (set! e (get_item (lv_anchors) i))
      (frect (- (get_item e 0) 3) (- (get_item e 1) 3) 7 7 230 230 240)
      (set! i (+ i 1)) })
    (set! i 0)
    (while (< i (length UANC)) {
      (set! e (get_item UANC i))
      (frect (- (get_item e 0) 3) (- (get_item e 1) 3) 7 7 246 198 92)
      (frect (- (get_item e 0) 1) (- (get_item e 1) 1) 3 3 92 60 20)
      (set! i (+ i 1)) })
    ;; 终点线（右侧那根绿线）：立杆 + 「终点」旗
    (frect (lv_goal) VIEW_Y0 2 (- (ground_at (lv_goal)) VIEW_Y0) 70 190 120)
    (frect (- (lv_goal) 34) VIEW_Y0 32 13 46 150 96)
    (dtxt "终点" (- (lv_goal) 31) VIEW_Y0 250 252 250)
    ;; 幽灵
    (if (== ghost 1)
        (if (== eraser 0)
            {
              (set! c (mat_color mat))
              (aline (+ 0.0 sx0) (+ 0.0 sy0) (+ 0.0 gx1) (+ 0.0 gy1) 4.0
                                     (get_item c 0) (get_item c 1) (get_item c 2) 1)
              (acirc gx1 gy1 3.0 255 255 255 1)
            }
            #f)
        #f)))

;; ---- 绘制：HUD / 图例 ----------------------------------------------------
(define str2
  (lambda (a b) (String.concat a (String.atom_to_string b))))

;; 利用率 → "37%"（NaN/inf 一律显示 "?"：wasm32 的 float32 在杆件断裂瞬间可能出现 inf-inf）
(define sanitize (lambda (u) (if (nan? u) 0.0 (if (> (Math.abs u) 1000.0) 1000.0 u))))
(define pct
  (lambda (u)
    (if (or (nan? u) (> (Math.abs u) 1000.0))
        "?"
        (String.concat (String.atom_to_string (Math.round (* 100.0 u))) "%"))))

(define refresh_hud
  (lambda ()
    (define c (cost_of EDGES))
    (if (not (== c hud_cost))
        {
          (set! hud_cost c)
          (set! hud_str (str2 "用料 " c))
          (set! dirty 1)
        }
        #f)))

(define draw_hud
  (lambda ()
    (frect 0 0 W HUD_H 18 24 32)
    ;; 左侧一块「关卡名 n/N」的选关热区（点它打开选关面板）
    (rrect 1 1 96 12 3 34 44 60 1)
    (dtxt (lv_name) 5 1 225 232 240)
    (dtxt (str2 (str2 "" (+ lvl 1)) (str2 "/" (length LV))) 46 1 150 190 230)
    (dtxt hud_str 100 1 200 220 160)
    (if (not (== mode MODE_BUILD))
        (dtxt stat_str (- W 120) 2 240 200 140)
        #f)))

(define draw_legend
  (lambda ()
    (define x (- W 66)) (define y (- TOOL_Y 11)) (define i 0) (define e 0)
    (frect (- x 44) (- y 3) 108 12 18 24 32)
    (dtxt (if (== view 0) "利用率" "受力") (- x 42) (- y 3) 200 210 220)
    (set! i 0)
    (while (< i 16) {
      (set! e (get_item UCPAL i))
      (frect (+ x (* i 4)) y 4 6 (get_item e 0) (get_item e 1) (get_item e 2))
      (set! i (+ i 1)) })))

;; ---- 绘制：结果面板 ------------------------------------------------------
(define draw_result
  (lambda ()
    (define x RES_X) (define y RES_Y) (define w RES_W) (define h RES_H)
    (rrect x y w h 8 20 26 36 0)
    (drect x y w h 92 110 140)
    (dtxt (cond ((== result 1) "通关！两次试验均通过")
                         ((== result 2) "失败：卡车掉下去了")
                         ((== result 3) "失败：卡车卡住了")
                         (else "已停止测试"))
                  (+ x 12) (+ y 8)
                  (if (== result 1) 120 230) (if (== result 1) 230 120) 120)
    ;; 两次加载试验的逐项结果（热力图/星级按两次的较差者算）
    (dtxt (str2 (str2 "试 1 单车 " (code_zh res1)) (str2 " 峰值 " (pct rmax1)))
                   (+ x 12) (+ y 26) 210 216 226)
    (dtxt (str2 (str2 "试 2 双车 " (code_zh res2)) (str2 " 峰值 " (pct rmax2)))
                   (+ x 12) (+ y 40) 210 216 226)
    (dtxt (str2 "最大利用率 " (pct rmax)) (+ x 12) (+ y 56) 220 220 228)
    (dtxt (str2 (str2 "成本 " (cost_of EDGES)) (str2 " / 目标 " (lv_target)))
                  (+ x 12) (+ y 70) 200 210 220)
    (if (== result 1)
        (dtxt (if (<= (cost_of EDGES) (lv_target)) "★★" "★")
                       (- (+ x w) 50) (+ y 8) 250 214 110)
        #f)
    (dtxt (if (== result 1) "点「下一关」继续" "点「重试」再来一次")
                  (+ x 12) (+ y 86) 150 180 210)))

;; ---- 工具栏绘制 ----------------------------------------------------------
(define draw_toolbar
  (lambda ()
    (define i 0) (define b 0)
    (frect 0 TOOL_Y W (- H TOOL_Y) 18 24 32)
    (if (== mode MODE_BUILD)
        {
          (set! i 0)
          (while (< i 9) {
            (set! b (get_item BT i))
            (set_btn b (tool_x i) (+ TOOL_Y 2) TBN_W 18)
            (BTN.set_label b (get_item bt_label i))
            (if (== i 0) (BTN.draw_state b (== mat 2))
                (if (== i 1) (BTN.draw_state b (and (== mat 0) (== eraser 0)))
                    (if (== i 2) (BTN.draw_state b (and (== mat 1) (== eraser 0)))
                        (if (== i 3) (BTN.draw_state b (and (== mat 3) (== eraser 0)))
                            (if (== i 4) (BTN.draw_state b (== eraser 1))
                                (if (== i 7) (BTN.draw_state b (== gridon 1))
                                    (BTN.draw_state b (BTN.armed b))))))))
            (set! i (+ i 1)) })
          ;; 右下角的「锚点」工具（第 10 枚控件）：建造态才有，位置借画布下沿
          (set_btn ANCB (- W 70) (- TOOL_Y 18) 68 16)
          (BTN.set_label ANCB (if (== anc_mode 1) "* 锚点" "锚点"))
          (BTN.draw_state ANCB (== anc_mode 1))
        }
        {
          (if (== mode MODE_TEST)
              {
                ;; 停止 = 取消本次试验、保留设计回建造态；重试 = 重跑
                (BTN.set_label (get_item BT 6) "停止")
                (set_btn (get_item BT 6) (- W 122) (+ TOOL_Y 2) 56 18)
                (BTN.draw (get_item BT 6))
                (BTN.set_label (get_item BT 7) "重试")
                (set_btn (get_item BT 7) (- W 62) (+ TOOL_Y 2) 56 18)
                (BTN.draw (get_item BT 7))
              }
              {
                (BTN.set_label (get_item BT 6) "建造")
                (set_btn (get_item BT 6) (if (== result 1) (- W 182) (- W 122)) (+ TOOL_Y 2) 56 18)
                (BTN.draw (get_item BT 6))
                (BTN.set_label (get_item BT 7) "重试")
                (set_btn (get_item BT 7) (if (== result 1) (- W 122) (- W 62)) (+ TOOL_Y 2) 56 18)
                (BTN.draw (get_item BT 7))
                (if (== result 1)
                    {
                      (BTN.set_label (get_item BT 5) "下一关")
                      (set_btn (get_item BT 5) (- W 62) (+ TOOL_Y 2) 56 18)
                      (BTN.draw (get_item BT 5))
                    }
                    #f)
              })
        })))

;; ---- 选关面板 ------------------------------------------------------------
;; 两列 × 最多 4 行的卡片网格（7~8 个关卡都放得下），当前关高亮，通关过的显示星级与最佳成本。
;; 几何按现屏宽/高现算（320×240 上：x=32 y=50 w=120 h=34、步进 128/38，与旧版面一致）
(define SEL_COLS 2)
(define SEL_H 34)
(define SEL_X 32)
(define SEL_W (Math.floor (/ (- W 80) SEL_COLS)))
(define SEL_DX (+ SEL_W 8))
(define SEL_Y (+ 50 (/ (- H DH) 2)))
(define SEL_DY (+ SEL_H 4))

(define sel_index
  (lambda (mx my)
    (define c (Math.floor (/ (- mx SEL_X) SEL_DX)))
    (define r (Math.floor (/ (- my SEL_Y) SEL_DY)))
    (define i -1)
    (if (and (>= c 0) (< c SEL_COLS) (>= r 0) (< r 4))
        (if (< (- mx (+ SEL_X (* c SEL_DX))) SEL_W)
            (if (< (- my (+ SEL_Y (* r SEL_DY))) SEL_H)
                (set! i (+ (* r SEL_COLS) c))
                #f)
            #f)
        #f)
    i))

(define draw_select
  (lambda ()
    (define i 0) (define c 0) (define r 0) (define x 0) (define y 0) (define b 0)
    (frect 0 0 W H 16 20 30)
    (rrect 20 20 (- W 40) (- H 42) 9 30 38 52 1)
    (drect 20 20 (- W 40) (- H 42) 96 116 148)
    (dtxt "选择关卡" 32 28 232 238 246)
    (set! i 0)
    (while (< i (length LV)) {
      (set! c (- i (* SEL_COLS (Math.floor (/ i SEL_COLS)))))
      (set! r (Math.floor (/ i SEL_COLS)))
      (set! x (+ SEL_X (* c SEL_DX)))
      (set! y (+ SEL_Y (* r SEL_DY)))
      (set! b (get_item BEST i))
      (rrect x y SEL_W SEL_H 6
                        (if (== i lvl) 58 44) (if (== i lvl) 92 52) (if (== i lvl) 140 66) 1)
      (dtxt (str2 (str2 "" (+ i 1)) (str2 "  " (get_item (get_item LV i) 0)))
                     (+ x 8) (+ y 5) 228 234 242)
      (dtxt (if (== b 0)
                         "未通关"
                         (str2 (if (<= b (get_item (get_item LV i) 8)) "★★ " "★ ") b))
                     (+ x 8) (+ y 19)
                     (if (== b 0) 132 204) (if (== b 0) 148 222) (if (== b 0) 168 178))
      (set! i (+ i 1)) })
    (dtxt "点卡片进入 · 点面板外关闭" 34 (- H 38) 150 166 190)
    (EX.draw_button)
    (Gfx.refresh)))

(define select_tick
  (lambda ()
    (define mx 0) (define my 0) (define k 0)
    (if (Touch.take_press)
        {
          (set! mx (tdx)) (set! my (tdy))
          (set! k (sel_index mx my))
          (if (and (>= k 0) (< k (length LV)))
              { (load_level k) (set! sel 0) }
              { (set! sel 0) (set! dirty 1) })
        }
        #f)
    (Touch.take_release)
    (if (== dirty 1) { (set! dirty 0) (render) } #f)))

;; ---- 主绘制 --------------------------------------------------------------
(define render
  (lambda ()
    (if (== sel 1) (draw_select) (render_game))))

(define render_game
  (lambda ()
    (draw_sky)
    (if (and (== mode MODE_BUILD) (== gridon 1)) (draw_grid) #f)
    (draw_ground)
    (if (== mode MODE_BUILD)
        (draw_design)
        {
          (if (== mode MODE_RESULT)
              {
                (draw_world_members 1 1 1)
                (draw_world_nodes)
                (draw_truck)
                (draw_result)
              }
              {
                (draw_world_members 0 0 0)
                (draw_world_nodes)
                (draw_truck)
              })
        })
    (if (not (== mode MODE_BUILD))
        (draw_legend)
        (if (> msg_t 0)
            (dtxt msg 6 (- TOOL_Y 14) 240 170 120)
            (if (== (length EDGES) 0)
                (dtxt "拖动建桥：从桥台拖到对岸" 6 (- TOOL_Y 14) 170 190 210)
                #f)))
    (draw_hud)
    (draw_toolbar)
    (EX.draw_button)
    (Gfx.refresh)))

;; ---- 每拍 ----------------------------------------------------------------
(define now_ms 0)
(define dt 0)
(define nsub 0)

(define tick
  (lambda ()
    (EX.check)
    (set! now_ms (System.timestamp))
    (set! dt (- now_ms last_ms))
    (set! last_ms now_ms)
    (if (< dt 0) (set! dt 0))
    (if (> dt RESYNC_MS) (set! dt RESYNC_MS))

    (if (== sel 1)
        (select_tick)
        (if (== mode MODE_BUILD)
        {
          (handle_tools)
          (handle_canvas)
          (if (> msg_t 0) (set! msg_t (- msg_t dt)) #f)
          (refresh_hud)
          (if (== dirty 1) { (set! dirty 0) (render) } #f)
        }
        {
          ;; 测试/复盘：只 track 本模式真正画出来的按钮，且一拍只执行一个动作
          ;;   （历史 bug：TEST 时把"停止"和早已移位的"测试/重试"按钮同时 track，
          ;;    于是一次点按先停止、又立刻重试 —— 看起来像"停止 = 重试"。）
          (set! tap6 (if (BTN.track (get_item BT 6)) 1 0))
          (set! tap7 (if (BTN.track (get_item BT 7)) 1 0))
          ;; 注意：本解释器里 **0 是真值**（只有 #f 为假），所以不能写
          ;; `(if (if cond (BTN.track …) 0) 1 0)` —— 那个 0 会被当成真、每拍都触发。
          (set! tap5 0)
          (if (and (== mode MODE_RESULT) (== result 1))
              (if (BTN.track (get_item BT 5)) (set! tap5 1) #f)
              #f)
          (cond ((== tap6 1) (to_build))                        ; 停止 / 建造：都回建造态（保留设计）
                ((== tap7 1) (start_phase 1))                   ; 重试：从第一次（单车）重跑
                ((== tap5 1) (load_level (if (>= (+ lvl 1) (length LV)) 0 (+ lvl 1))))  ; 下一关
                (else #f))
          ;; 点按分流：HUD 左侧「关卡名 n/N」→ 选关；右下角图例 → 切换热力图视图。
          ;; （这一支在 TEST/RESULT 态也要能用 —— 复盘时想换关不必先点「建造」。）
          (if (Touch.take_press)
              {
                (set! tapmx (tdx)) (set! tapmy (tdy))
                (if (and (< tapmy HUD_H) (< tapmx 100))
                    { (set! sel 1) (set! dirty 1) }
                    (if (and (> tapmx (- W 110)) (> tapmy (- TOOL_Y 16)))
                        (set! view (if (== view 0) 1 0))
                        #f))
              }
              #f)
          ;; 物理推进（按墙钟，固定子步）
          (if (== mode MODE_TEST)
              (if (> pend 0)
                  {
                    ;; 两次试验之间：第 1 次已结束，稍停一拍再上双车，免得画面一跳而过
                    (set! pend (- pend dt))
                    (set! stat_str "准备双车")
                    (if (<= pend 0) { (set! pend 0) (start_phase 2) } #f)
                    (render)
                  }
                  {
                    (set! acc (+ acc dt))
                    (set! nsub (Math.floor (/ acc STEP_MS)))
                    (if (> nsub STEP_MAX) (set! nsub STEP_MAX) #f)
                    (if (> nsub 0) (set! acc (- acc (* nsub STEP_MS))) #f)
                    (if (> nsub 0)
                        {
                          (BR.step nsub)
                          (set! test_ms (+ test_ms (* nsub STEP_MS)))
                          (set! rtime test_ms)
                          (set! rmaxp (max2 rmaxp (sanitize (BR.max_util))))
                          ;; 卡住判定：4 s 内车队**最后**一辆前进 < 6 px
                          ;; （与「通过」用同一个判据点 —— 整队都要过线）
                          (if (> (- (BR.truck_last_fx) lastx) 6.0)
                              { (set! lastx (BR.truck_last_fx)) (set! stuck_ms 0) }
                              (set! stuck_ms (+ stuck_ms (* nsub STEP_MS))))
                          ;; 每拍只判一次结局（finish 会把 mode/pend 置上，后面的判据自然不再进）
                          (if (>= stuck_ms 4000) (finish 3) #f)
                          (if (BR.truck_fallen (+ VIEW_Y1 6)) (finish 2) #f)
                          ;; 通过 = **整队都过了**终点线（双车时最后一辆车的前轴也要越过）
                          (if (and (== mode MODE_TEST) (> (BR.truck_last_fx) (lv_goal)))
                              (if (< (BR.truck_last_py) (+ VIEW_Y1 2)) (finish 1) #f)
                              #f)
                          (if (and (== mode MODE_TEST) (>= test_ms 45000)) (finish 4) #f)
                        }
                        #f)
                    (set! stat_u rmaxp)
                    (set! stat_str (str2 (if (== phase 1) "单车 " "双车 ") (pct rmaxp)))
                    (render)
                  })
              { (if (== dirty 1) { (set! dirty 0) (render) } #f) })
        }))))

;; ---- 启动 ----------------------------------------------------------------
(load_level 0)
(set! last_ms (System.timestamp))
(tick)
(set! _timer (System.set_interval TICK_MS (lambda () (tick))))
(EX.install_with render)
