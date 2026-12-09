;@id=angrybirds
;@title=愤怒的小鸟
;@version=2026-12-10
;; ============================================================================
;; 愤怒的小鸟 —— 灵机（Animac）Scheme App（单文件）
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx / Math / String / System / Touch 本地库
;;
;; 玩法：手指按住弹弓上的小鸟往左后方拉，松手弹出（拉的越远初速越大）；小鸟把
;;   木箱 / 石块 / **玻璃** 搭的塔敲塌、砸死所有绿猪即过关。每关一小串小鸟（3~4 只），
;;   用完还没清场就失败。共 **8 关**（小屋 → 双峰 → 玻璃屋 → 玻璃桥 → 双子堡 →
;;   金字塔与哨塔 → 城堡 → 高塔），过关自动进下一关（最后一关回到第 1 关），
;;   失败点按重试本关。关卡结构与设计原则见下方"关卡数据"注释。
;;
;; 四种小鸟：红鸟（7px 6kg）、黄快鸟（5.5px 4kg ×1.28 初速）、黑大鸟（9.5px 11kg ×0.82）、
;;   **炸弹鸟**（8.5px 7kg；发射后**点按任意处**即引爆，重击或落地也会自动炸）。
;;   爆炸：半径 72px、中心冲量 2500、按 (1-d/R) 线性衰减，冲量折算成 J/m 累加进速度并
;;   顺带判损伤（玻璃/木/石/猪按各自阈值），睡眠中的塔也会被炸醒炸散。
;;
;; 三种材质：木（M 0.42/恢复 0.16/碎阈值 200）、石（0.62/0.10/380）、**玻璃**
;;   （0.18/0.06/120，最轻最滑最脆）。玻璃画成真半透明（见下方"绘制"注释）。
;;
;; ---------------------------------------------------------------------------
;; 物理：**自研二维刚体引擎**（不是"脚本动画"）
;;
;;   每只物体是一个刚体：位置 / 速度 / 朝向 / 角速度 / 质量 / 转动惯量，
;;   形状为圆（鸟、猪）或矩形（木箱、石块、玻璃、地面、墙）。
;;   每个物理子步（8ms）依次做：
;;     ① 半隐式欧拉积分：v += g·dt（重力 820 px/s²）、位置 += v·dt、角度 += ω·dt；
;;     ② 宽相：按 AABB 粗筛所有刚体对（O(N²)，N≤21 个物体，代价可忽略）；
;;        两边都在睡眠的物体对直接跳过；全静止时整帧不做物理（见 step_physics）；
;;     ③ 窄相：圆-圆（最近点）、圆-矩形（把圆心变到矩形局部系、夹到盒内求最近点）、
;;        矩形-矩形（SAT 分离轴：4 条轴取最小穿透轴）；矩形-矩形用**顶点包含**生成
;;        1~4 个接触点（这是箱子能稳稳叠起来、也能被撞翻的关键，单点接触会抖）；
;;     ④ 顺序冲量求解器（6 轮迭代）：法向冲量（含恢复系数 + Baumgarte 位置纠偏）
;;        与切向摩擦冲量（库仑摩擦锥 |jt| ≤ μ·jn），冲量作用在**接触点**上，
;;        力臂 r 产生力矩 → 箱子会真的转起来、塔会真的倒；
;;     ⑤ 损伤：每个子步把"接触累计法向冲量 × 1/m"折算成等效速度突变，超过材质阈值的
;;        物体被摧毁（猪 70、木 200、石 380 px/s；只统计初始接近速度 < -60 px/s 的接触，
;;        静息自重不算）。注意**不能用**求解前后的净速度变化：被地面+平台夹住的木柱挨了
;;        满弓后净速度仍≈0（冲量全被静态地基吃掉），却已经从内部"碎了"。
;;
;;   地面与左右墙也是刚体（质量为 0 的静态矩形），因此"箱子落地/靠墙"与
;;   "箱子叠箱子"走同一条代码路径，没有特殊分支。
;;
;;   自测口径（gcc 无头宿主 + 真 WASM 浏览器）：8 关初始结构均静止不塌（落成 0.5s 后
;;   全部入睡）；每关都有一组"可通关剧本"（tools/play_angrybirds.py 实测）；只按同一
;;   角度平射通常过不了中后段关卡（需要瞄弱点 / 用炸弹鸟的引爆位置）；弱弓发完判负。
;;
;; ---------------------------------------------------------------------------
;; 解释器约束（manual.md，逐条遵守——这些点都踩过）：
;;   · 算术/比较运算符固定**二元**，(f a b c) 会污染操作数栈；
;;   · 没有一元取负（写 (- 0 x)）、没有 let/case/do/for/return/list/append/map；
;;   · define 只允许出现在 lambda 体顶层（块内只能 set!）；
;;   · cond 每个子句只接受单个表达式；while 的循环体不是独立词法区域；
;;   · `/`、`mod` 恒返回浮点，列表下标一律用整数变量；
;;   · '() 字面量是模块级静态槽，空表一律 (cdr '(0)) 现造（本 App 的表只建一次，
;;     之后只用 set_item! 原地改写，零分配）；
;;   · Math.PI 是函数，要写 (Math.PI)；
;;   · 定时器回调用一层 lambda 注册（wasm32 上"自由变量很多的模块级闭包"直接注册
;;     可能一次都不触发，见 app/doom.scm 的文件头记录）；
;;   · 本 App 的列表全部在启动时一次性 push 建好，之后只用 set_item! 原地改写（零分配）；
;;     每帧只重建"分数"等少数几个短字符串，且仅在值变化时重建（避免短串垃圾）。
;;
;; 自观测：`(native Diag)` 只用于每 240 拍打一行 `frame_ms avg/max/fps`（wasm32 实测
;;   avg≈3.2ms、max≈21ms），方便判断物理开销；分母为 0（虚拟时钟下 Diag.ms 不走）时
;;   跳过该行——任何运行期错误都会终止 Scheme 进程，诊断代码也得防空分母。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Diag)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 宿主全局退出确认框 + 右上角「退出」按钮

;; ============================================================================
;; 画布：**任意分辨率适配**（设计基准 320×240 = 世界坐标系）
;; ----------------------------------------------------------------------------
;; 全部物理量、关卡数据与 HUD 版面都写在 320×240 的「设计坐标系」（下称“世界”，DW×DH）
;; 里；运行时按**等比**缩放 RS = min(W/320, H/240) 映射到实际逻辑分辨率，世界水平居中
;; （OX），竖直顶部对齐（OY = 0：多出来的高度全部给地面，像“看得见更多地面”）。
;; 于是：
;;   · **物理引擎与关卡数据一字未改** —— 同一套弹道、同一套材质阈值，任何分辨率下手感
;;     完全相同（自检口径：诊断行的 shoot vx/vy 与 320×240 上一字不差）；
;;   · 只做等比缩放（不做 x/y 各自拉伸）：圆永远是圆，箱体不会被拉扁；
;;   · 字号、线宽、圆角、粒子尺寸、眼睛/引信火花这类小细节一律跟 RS 走（12/16px 设计字号
;;     → 18/24 → 24/32 → 36/48，正好落在字体系统 8..48px 的范围内）；
;;   · 非 4:3 屏幕（如 480×480，RS = 1.5 → 世界 480×360）多出的竖直空间自然表现为更厚的
;;     地面；比 4:3 更宽的屏幕则左右各留一段天空（世界仍居中）。
;; 基准校验：RS = 1 时下面全部 sxf/sxi/ssz 都是恒等（取整）变换 ⇒ 320×240 上逐像素不变
;;   （回归口径：与改动前的整帧 RGBA 转储逐字节 cmp 一致）。
;; ============================================================================

(define DW 320.0)               ; 设计基准宽（世界宽）
(define DH 240.0)               ; 设计基准高（世界高）
(define W (Gfx.width))          ; 实际逻辑画布宽
(define H (Gfx.height))         ; 实际逻辑画布高
(define RS 1.0)                 ; 世界 → 屏幕的等比缩放（layout_init 里算）
(define OX 0.0)                 ; 世界原点在屏幕上的偏置（水平居中）
(define OY 0.0)                 ; 竖直偏置（顶部对齐，恒 0）
(define F12 12)                 ; 小号字：设计 12px 对应的屏幕 px
(define F16 16)                 ; 大号字：设计 16px 对应的屏幕 px

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))

;; 世界 → 屏幕：浮点版（AA 图元的亚像素端点）与取整版（fill_rect/fill_circle 等整型图元）。
;; 尺寸类（ssz/ssp）下限 1：否则被缩小的高分辨率 1px 细节会整条消失。
(define sxf (lambda (x) (+ OX (* x RS))))
(define syf (lambda (y) (+ OY (* y RS))))
(define sxi (lambda (x) (Math.round (+ OX (* x RS)))))
(define syi (lambda (y) (Math.round (+ OY (* y RS)))))
(define ssz (lambda (v) (max2 1 (Math.round (* v RS)))))
(define ssp (lambda (v) (max2 1.0 (* v RS))))

;; 1 设计 px 的线：基准分辨率上仍走最快的整型 draw_line（逐像素不变）；高分辨率上改走
;; 抗锯齿线并按 RS 加粗——否则 960×720 上箱体轮廓只剩一根发丝宽的线。
(define dline
  (lambda (x1 y1 x2 y2 r g b)
    (if (< RS 1.5)
        (Gfx.draw_line x1 y1 x2 y2 r g b)
        (Gfx.draw_line_aa_mode x1 y1 x2 y2 (* 1.0 RS) r g b 1))))

;; 1px 描边矩形（与 (Gfx.draw_rect) 同一几何，高分辨率上按 RS 加粗）
(define drect
  (lambda (x y w h r g b)
    (if (< RS 1.5)
        (Gfx.draw_rect x y w h r g b)
        {
          (dline x y (+ x (- w 1)) y r g b)
          (dline x (+ y (- h 1)) (+ x (- w 1)) (+ y (- h 1)) r g b)
          (dline x y x (+ y (- h 1)) r g b)
          (dline (+ x (- w 1)) y (+ x (- w 1)) (+ y (- h 1)) r g b) })))

(define HUD_H 20)               ; 顶栏高（设计 px）
(define GROUND_Y 206)           ; 地面线（设计 px）

;; 启动时算版面：缩放因子 / 偏置 / 两档字号
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

(define layout_init
  (lambda ()
    (define kx 0.0)
    (define ky 0.0)
    (set! kx (/ W DW))
    (set! ky (/ H DH))
    (set! RS (min2 kx ky))
    (if (< RS 0.1) (set! RS 0.1) #f)          ; 防御：退化分辨率也能画
    (set! OX (/ (- W (* DW RS)) 2.0))
    (set! OY 0.0)
    ;; 字号跟世界缩放走（设计 12/16px → 屏幕 px），钳到字体系统允许的 8..48px
    (set! F12 (clampv (Math.round (* 12.0 RS)) 8 48))
    (set! F16 (clampv (Math.round (* 16.0 RS)) 8 48))
    (display "[angrybirds] screen=") (display W) (display "x") (display H)
    (display " scale=") (display (Math.to_fixed RS 3))
    (display " font=") (display F12) (display "/") (display F16) (newline)))

;; 文本统一走 _px 系列（字号显式给出，x/y 仍按设计坐标给）：不依赖 (Gfx.set_font) 的
;; 宿主单例字模状态，HUD/结算面板的字号严格 = 设计字号 × RS，跨分辨率排版一致。
(define dtxt (lambda (s x y r g b) (Gfx.draw_text_px F12 s (sxi x) (syi y) r g b)))
(define dtxtc (lambda (s x y r g b) (Gfx.draw_text_centered_px F12 s (sxi x) (syi y) r g b 1)))
(define dtxtc16 (lambda (s x y r g b) (Gfx.draw_text_centered_px F16 s (sxi x) (syi y) r g b 1)))

(define TICK_MS 16)             ; 节拍：尽量每帧一拍
(define DT 0.008)               ; 物理子步（125Hz，最大速度下每步位移 < 7px，不穿模）
(define DT_MAX_MS 40)           ; 单拍最多认领的流逝时间（切后台回来不"补课"）
(define MAX_SUB 5)              ; 单拍最多推进的子步数

;; ============================================================================
;; 物理常量
;; ============================================================================

(define GRAV 820.0)             ; 重力加速度（px/s²）
(define DRAG 0.9995)            ; 线速度每子步阻尼
(define ADRAG 0.996)            ; 角速度每子步阻尼
(define MAXV 780.0)             ; 速度上限（防穿模）
(define MAXW 14.0)              ; 角速度上限（rad/s）
(define ITERS 6)                ; 冲量求解迭代轮数
(define SLOP 0.02)              ; 允许的穿透量（消抖）
(define BAUM 0.22)              ; 位置纠偏系数（Baumgarte）
(define MAXBIAS 60.0)           ; 纠偏速度上限（px/s）

;; 材质（刚体类型）
(define TY_WOOD 0)
(define TY_STONE 1)
(define TY_PIG 2)
(define TY_BIRD 3)
(define TY_STATIC 4)
(define TY_GLASS 5)             ; 玻璃：轻、滑、一撞就碎

;; 形状
(define SH_CIRCLE 0)
(define SH_BOX 1)

;; 材质参数：恢复系数 / 摩擦系数 / 摧毁阈值（|Δv| px/s，≥1e9 表示不会坏）
(define MU_WOOD 0.42)
(define MU_STONE 0.62)
(define MU_PIG 0.45)
(define MU_BIRD 0.40)
(define MU_STATIC 0.60)
(define MU_GLASS 0.18)
(define RE_WOOD 0.16)
(define RE_STONE 0.10)
(define RE_PIG 0.25)
(define RE_BIRD 0.35)
(define RE_STATIC 0.28)
(define RE_GLASS 0.06)
(define TH_PIG 100.0)
(define TH_WOOD 200.0)
(define TH_STONE 380.0)
(define TH_GLASS 120.0)         ; 玻璃最脆（木 200、石 380）
(define TH_BIG 1000000000.0)

;; ============================================================================
;; 弹弓与鸟
;; ============================================================================

(define SLING_X 64.0)
(define SLING_Y 150.0)
(define MAXPULL 46.0)           ; 最大拉伸（像素）
(define LAUNCH_K 13.0)          ; 拉伸 → 初速（1/s）：46px → 598 px/s
(define MINPULL 7.0)

;; 四种鸟（每种 4 个数）：半径 / 质量 / 初速倍率 / 是否炸弹鸟
;;   0 红鸟（7px 6kg）   1 黄快鸟（5.5px 4kg ×1.28）   2 黑大鸟（9.5px 11kg ×0.82）
;;   3 炸弹鸟（8.5px 7kg，发射后点按引爆；重击/落地也会自动炸）
(define BIRD_SPECS '(7.0 6.0 1.0 0.0
                     5.5 4.0 1.28 0.0
                     9.5 11.0 0.82 0.0
                     8.5 7.0 0.98 1.0))

;; 爆炸：半径 72px、中心冲量 2500（冲量按 (1-d/R) 线性衰减）、闪光时长 0.35s
(define BLAST_R 72.0)
(define BLAST_J 2500.0)
(define BOOM_T 0.35)
(define BOMB_HIT_DV 380.0)      ; 撞击时等效速度突变超过它 → 立即引爆

;; ============================================================================
;; 刚体：全部用平行列表（零分配，下标随机访问 O(1)）
;; ============================================================================

(define NB 32)                  ;; 刚体槽位总数（0=鸟，1..3=静态地面/墙，其余=关卡物体）

(define b_x (cdr '(0)))         ;; 位置（中心）
(define b_y (cdr '(0)))
(define b_vx (cdr '(0)))        ;; 线速度
(define b_vy (cdr '(0)))
(define b_a (cdr '(0)))         ;; 朝向（弧度）
(define b_w (cdr '(0)))         ;; 角速度
(define b_hx (cdr '(0)))        ;; 半宽（圆形时为半径）
(define b_hy (cdr '(0)))        ;; 半高
(define b_sh (cdr '(0)))        ;; 形状
(define b_ty (cdr '(0)))        ;; 材质/类型
(define b_iv (cdr '(0)))        ;; 1/质量（0 = 静态）
(define b_iw (cdr '(0)))        ;; 1/转动惯量（0 = 静态）
(define b_re (cdr '(0)))        ;; 恢复系数
(define b_mu (cdr '(0)))        ;; 摩擦系数
(define b_th (cdr '(0)))        ;; 摧毁阈值
(define b_ac (cdr '(0)))        ;; 1 = 存在
(define b_cu (cdr '(0)))        ;; cos(角度) 缓存
(define b_su (cdr '(0)))        ;; sin(角度) 缓存
(define b_ax0 (cdr '(0)))       ;; AABB
(define b_ay0 (cdr '(0)))
(define b_ax1 (cdr '(0)))
(define b_ay1 (cdr '(0)))
(define b_spd (cdr '(0)))       ;; 本子步速率（唤醒判据）
(define b_imp (cdr '(0)))       ;; 本子步累计法向冲量（损伤判据）
(define b_sl (cdr '(0)))        ;; 1 = 睡眠（静止物体冻结，被快速物体接触时唤醒）
(define b_st (cdr '(0)))        ;; 静止计时（秒）


(define FLOOR_I 1)
(define WALL_L 2)
(define WALL_R 3)
(define BIRD_I 0)
(define LV_BASE 4)

(define init_bodies
  (lambda ()
    (define i 0)
    (while (< i NB) {
      (push b_x 0.0) (push b_y 0.0)
      (push b_vx 0.0) (push b_vy 0.0)
      (push b_a 0.0) (push b_w 0.0)
      (push b_hx 1.0) (push b_hy 1.0)
      (push b_sh SH_CIRCLE) (push b_ty TY_STATIC)
      (push b_iv 0.0) (push b_iw 0.0)
      (push b_re 0.0) (push b_mu 0.5) (push b_th TH_BIG)
      (push b_ac 0)
      (push b_cu 1.0) (push b_su 0.0)
      (push b_ax0 0.0) (push b_ay0 0.0) (push b_ax1 0.0) (push b_ay1 0.0)
      (push b_spd 0.0) (push b_sl 0) (push b_st 0.0) (push b_imp 0.0)
      (set! i (+ i 1)) })))

;; 刷新刚体 AABB（矩形按旋转后的包围盒）
(define update_aabb
  (lambda (i)
    (define x (get_item b_x i))
    (define y (get_item b_y i))
    (define hx (get_item b_hx i))
    (define hy (get_item b_hy i))
    (define cu (get_item b_cu i))
    (define su (get_item b_su i))
    (define ex 0.0)
    (define ey 0.0)
    (if (== (get_item b_sh i) SH_CIRCLE)
        { (set! ex hx) (set! ey hx) }
        { (set! ex (+ (* (Math.abs cu) hx) (* (Math.abs su) hy)))
          (set! ey (+ (* (Math.abs su) hx) (* (Math.abs cu) hy))) })
    (set_item! b_ax0 i (- x ex))
    (set_item! b_ay0 i (- y ey))
    (set_item! b_ax1 i (+ x ex))
    (set_item! b_ay1 i (+ y ey))))

;; 建一个刚体（会覆盖该槽位的全部字段）
(define set_body
  (lambda (i x y hx hy sh mass ty)
    (define inertia 1.0)
    (if (== sh SH_CIRCLE)
        (set! inertia (* 0.5 (* mass (* hx hx))))
        (set! inertia (* (/ mass 3.0) (+ (* hx hx) (* hy hy)))))
    (set_item! b_x i x)
    (set_item! b_y i y)
    (set_item! b_vx i 0.0)
    (set_item! b_vy i 0.0)
    (set_item! b_a i 0.0)
    (set_item! b_w i 0.0)
    (set_item! b_hx i hx)
    (set_item! b_hy i hy)
    (set_item! b_sh i sh)
    (set_item! b_ty i ty)
    (set_item! b_ac i 1)
    (set_item! b_cu i 1.0)
    (set_item! b_su i 0.0)
    (set_item! b_spd i 0.0)
    (set_item! b_imp i 0.0)
    (set_item! b_sl i 0)
    (set_item! b_st i 0.0)
    (if (> mass 0.0)
        { (set_item! b_iv i (/ 1.0 mass))
          (set_item! b_iw i (/ 1.0 inertia)) }
        { (set_item! b_iv i 0.0)
          (set_item! b_iw i 0.0) })
    (if (== ty TY_WOOD)
        { (set_item! b_re i RE_WOOD) (set_item! b_mu i MU_WOOD)
          (set_item! b_th i TH_WOOD) })
    (if (== ty TY_STONE)
        { (set_item! b_re i RE_STONE) (set_item! b_mu i MU_STONE)
          (set_item! b_th i TH_STONE) })
    (if (== ty TY_PIG)
        { (set_item! b_re i RE_PIG) (set_item! b_mu i MU_PIG)
          (set_item! b_th i TH_PIG) })
    (if (== ty TY_BIRD)
        { (set_item! b_re i RE_BIRD) (set_item! b_mu i MU_BIRD)
          (set_item! b_th i TH_BIG) })
    (if (== ty TY_GLASS)
        { (set_item! b_re i RE_GLASS) (set_item! b_mu i MU_GLASS)
          (set_item! b_th i TH_GLASS) })
    (if (== ty TY_STATIC)
        { (set_item! b_re i RE_STATIC) (set_item! b_mu i MU_STATIC)
          (set_item! b_th i TH_BIG) })
    (update_aabb i)))

;; ============================================================================
;; 接触点（每子步重建；平行列表 + 累计冲量）
;; ============================================================================

(define CMAX 96)
(define c_n 0)
(define c_ia (cdr '(0)))
(define c_ib (cdr '(0)))
(define c_nx (cdr '(0)))
(define c_ny (cdr '(0)))
(define c_px (cdr '(0)))
(define c_py (cdr '(0)))
(define c_pen (cdr '(0)))
(define c_jn (cdr '(0)))
(define c_jt (cdr '(0)))
(define c_vn (cdr '(0)))         ;; 接触点的初始接近速度（损伤判据用）

(define init_contacts
  (lambda ()
    (define i 0)
    (while (< i CMAX) {
      (push c_ia 0) (push c_ib 0)
      (push c_nx 0.0) (push c_ny 0.0)
      (push c_px 0.0) (push c_py 0.0)
      (push c_pen 0.0)
      (push c_jn 0.0) (push c_jt 0.0)
      (push c_vn 0.0)
      (set! i (+ i 1)) })))

(define add_contact
  (lambda (ia ib nx ny px py pen)
    (define k c_n)
    (if (< k CMAX)
        {
          (set_item! c_ia k ia)
          (set_item! c_ib k ib)
          (set_item! c_nx k nx)
          (set_item! c_ny k ny)
          (set_item! c_px k px)
          (set_item! c_py k py)
          (set_item! c_pen k pen)
          (set_item! c_jn k 0.0)
          (set_item! c_jt k 0.0)
          (set_item! c_vn k 0.0)
          (set! c_n (+ c_n 1)) })))

;; ---- 圆-圆 ---------------------------------------------------------------
(define collide_cc
  (lambda (ia ib)
    (define ax (get_item b_x ia))
    (define ay (get_item b_y ia))
    (define bx (get_item b_x ib))
    (define by (get_item b_y ib))
    (define ra (get_item b_hx ia))
    (define rb (get_item b_hx ib))
    (define dx (- bx ax))
    (define dy (- by ay))
    (define d2 (+ (* dx dx) (* dy dy)))
    (define d 0.0)
    (define nx 1.0)
    (define ny 0.0)
    (define pen 0.0)
    (if (> d2 0.000001)
        { (set! d (Math.sqrt d2))
          (set! nx (/ dx d))
          (set! ny (/ dy d)) }
        (set! d 0.0))
    (set! pen (- (+ ra rb) d))
    (if (> pen 0.0)
        (add_contact ia ib nx ny (+ ax (* nx ra)) (+ ay (* ny ra)) pen))))

;; ---- 圆(ia) - 矩形(ib) ---------------------------------------------------
;; 把圆心变到矩形局部系，夹到盒内求最近点；圆心在盒内时沿最浅的轴推出。
(define collide_cb
  (lambda (ia ib)
    (define cx (get_item b_x ia))
    (define cy (get_item b_y ia))
    (define bx (get_item b_x ib))
    (define by (get_item b_y ib))
    (define cu (get_item b_cu ib))
    (define su (get_item b_su ib))
    (define hx (get_item b_hx ib))
    (define hy (get_item b_hy ib))
    (define r (get_item b_hx ia))
    (define dx (- cx bx))
    (define dy (- cy by))
    (define lx (+ (* dx cu) (* dy su)))
    (define ly (- (* dy cu) (* dx su)))
    (define qx 0.0)
    (define qy 0.0)
    (define nlx 0.0)
    (define nly 0.0)
    (define pen 0.0)
    (define ddx 0.0)
    (define ddy 0.0)
    (define d 0.0)
    (define inside #f)
    (set! qx (if (< lx (- 0 hx)) (- 0 hx) (if (> lx hx) hx lx)))
    (set! qy (if (< ly (- 0 hy)) (- 0 hy) (if (> ly hy) hy ly)))
    (set! inside (and (< (Math.abs lx) hx) (< (Math.abs ly) hy)))
    (if inside
        (if (> (- hx (Math.abs lx)) (- hy (Math.abs ly)))
            { (set! nlx (if (< lx 0.0) -1.0 1.0))
              (set! nly 0.0)
              (set! pen (+ (- hx (Math.abs lx)) r)) }
            { (set! nlx 0.0)
              (set! nly (if (< ly 0.0) -1.0 1.0))
              (set! pen (+ (- hy (Math.abs ly)) r)) })
        {
          (set! ddx (- lx qx))
          (set! ddy (- ly qy))
          (set! d (Math.sqrt (+ (* ddx ddx) (* ddy ddy))))
          (if (and (> d 0.000001) (< d r))
              { (set! nlx (/ ddx d))
                (set! nly (/ ddy d))
                (set! pen (- r d)) }
              (set! pen 0.0)) })
    (if (> pen 0.0)
        {
          ;; 局部法向（矩形 → 圆）旋到世界系，再取反得到"圆 → 矩形"
          (set! ddx (- (* nlx cu) (* nly su)))
          (set! ddy (+ (* nlx su) (* nly cu)))
          (add_contact ia ib (- 0 ddx) (- 0 ddy)
                       (+ cx (* (- 0 ddx) r)) (+ cy (* (- 0 ddy) r)) pen) })))

;; ---- 矩形-矩形的接触点：顶点包含法 --------------------------------------
;; 复用 SAT 给出的法向（ia → ib），把落在对方内部的顶点各生成一个接触点。
(define emit_bb_contacts
  (lambda (ia ib pen nx ny)
    (define ax (get_item b_x ia))
    (define ay (get_item b_y ia))
    (define bx (get_item b_x ib))
    (define by (get_item b_y ib))
    (define acu (get_item b_cu ia))
    (define asu (get_item b_su ia))
    (define bcu (get_item b_cu ib))
    (define bsu (get_item b_su ib))
    (define ahx (get_item b_hx ia))
    (define ahy (get_item b_hy ia))
    (define bhx (get_item b_hx ib))
    (define bhy (get_item b_hy ib))
    (define k 0)
    (define sx 1.0)
    (define sy 1.0)
    (define wx 0.0)
    (define wy 0.0)
    (define lx 0.0)
    (define ly 0.0)
    (define cnt 0)
    (while (< k 8) {
      (set! sx 1.0)
      (set! sy 1.0)
      (if (== (mod k 4) 1) (set! sx -1.0))
      (if (== (mod k 4) 2) { (set! sx -1.0) (set! sy -1.0) })
      (if (== (mod k 4) 3) (set! sy -1.0))
      (if (< k 4)
          {
            ;; ib 的顶点，测它是否在 ia 内
            (set! wx (+ (+ bx (* bcu (* bhx sx))) (- 0 (* bsu (* bhy sy)))))
            (set! wy (+ (+ by (* bsu (* bhx sx))) (* bcu (* bhy sy))))
            (set! lx (+ (* (- wx ax) acu) (* (- wy ay) asu)))
            (set! ly (- (* (- wy ay) acu) (* (- wx ax) asu)))
            (if (and (<= (Math.abs lx) ahx) (<= (Math.abs ly) ahy))
                { (add_contact ia ib nx ny wx wy pen)
                  (set! cnt (+ cnt 1)) }) }
          {
            ;; ia 的顶点，测它是否在 ib 内
            (set! wx (+ (+ ax (* acu (* ahx sx))) (- 0 (* asu (* ahy sy)))))
            (set! wy (+ (+ ay (* asu (* ahx sx))) (* acu (* ahy sy))))
            (set! lx (+ (* (- wx bx) bcu) (* (- wy by) bsu)))
            (set! ly (- (* (- wy by) bcu) (* (- wx bx) bsu)))
            (if (and (<= (Math.abs lx) bhx) (<= (Math.abs ly) bhy))
                { (add_contact ia ib nx ny wx wy pen)
                  (set! cnt (+ cnt 1)) }) })
      (set! k (+ k 1)) })
    ;; 十字交叉等退化情形：没有一个顶点落在对方内部，用中心连线中点兜底
    (if (== cnt 0)
        (add_contact ia ib nx ny (/ (+ ax bx) 2.0) (/ (+ ay by) 2.0) pen))))

;; ---- 矩形-矩形：SAT（4 条分离轴） ---------------------------------------
(define collide_bb
  (lambda (ia ib)
    (define ax (get_item b_x ia))
    (define ay (get_item b_y ia))
    (define bx (get_item b_x ib))
    (define by (get_item b_y ib))
    (define acu (get_item b_cu ia))
    (define asu (get_item b_su ia))
    (define bcu (get_item b_cu ib))
    (define bsu (get_item b_su ib))
    (define ahx (get_item b_hx ia))
    (define ahy (get_item b_hy ia))
    (define bhx (get_item b_hx ib))
    (define bhy (get_item b_hy ib))
    (define dx (- bx ax))
    (define dy (- by ay))
    (define k 0)
    (define ok 1)
    (define anx 1.0)
    (define any 0.0)
    (define best 1000000.0)
    (define nx 0.0)
    (define ny 0.0)
    (define ra 0.0)
    (define rb 0.0)
    (define d 0.0)
    (define ov 0.0)
    (while (and (< k 4) (== ok 1)) {
      (if (== k 0) { (set! anx acu) (set! any asu) }
          (if (== k 1) { (set! anx (- 0 asu)) (set! any acu) }
              (if (== k 2) { (set! anx bcu) (set! any bsu) }
                  { (set! anx (- 0 bsu)) (set! any bcu) })))
      (set! ra (+ (* ahx (Math.abs (+ (* acu anx) (* asu any))))
                  (* ahy (Math.abs (- (* acu any) (* asu anx))))))
      (set! rb (+ (* bhx (Math.abs (+ (* bcu anx) (* bsu any))))
                  (* bhy (Math.abs (- (* bcu any) (* bsu anx))))))
      (set! d (+ (* dx anx) (* dy any)))
      (set! ov (- (+ ra rb) (Math.abs d)))
      (if (<= ov 0.0)
          (set! ok 0)
          (if (< ov best)
              { (set! best ov)
                (if (< d 0.0)
                    { (set! nx (- 0 anx)) (set! ny (- 0 any)) }
                    { (set! nx anx) (set! ny any) }) }))
      (set! k (+ k 1)) })
    (if (== ok 1)
        (emit_bb_contacts ia ib best nx ny))))

;; ---- 一对刚体的窄相分派 --------------------------------------------------
(define collide_pair
  (lambda (ia ib)
    (define sa (get_item b_sh ia))
    (define sb (get_item b_sh ib))
    (if (== sa SH_BOX)
        (if (== sb SH_BOX)
            (collide_bb ia ib)
            (collide_cb ib ia))     ; ib 是圆、ia 是矩形
        (if (== sb SH_BOX)
            (collide_cb ia ib)
            (collide_cc ia ib)))))

;; ---- 宽相（AABB 粗筛） ---------------------------------------------------
(define build_contacts
  (lambda ()
    (define i 0)
    (define j 0)
    (define ax0 0.0)
    (define ay0 0.0)
    (define ax1 0.0)
    (define ay1 0.0)
    (set! c_n 0)
    (while (< i NB) {
      (if (== (get_item b_ac i) 1)
          {
            (set! ax0 (get_item b_ax0 i))
            (set! ay0 (get_item b_ay0 i))
            (set! ax1 (get_item b_ax1 i))
            (set! ay1 (get_item b_ay1 i))
            (set! j (+ i 1))
            (while (< j NB) {
              (if (and (== (get_item b_ac j) 1)
                       (or (> (get_item b_iv i) 0.0) (> (get_item b_iv j) 0.0))
                       (or (== (get_item b_sl i) 0) (== (get_item b_sl j) 0)))
                  (if (and (<= ax0 (get_item b_ax1 j))
                           (>= ax1 (get_item b_ax0 j))
                           (<= ay0 (get_item b_ay1 j))
                           (>= ay1 (get_item b_ay0 j)))
                      {
                        ;; 睡着的物体被"跑得快的"物体碰到就醒（慢速推挤不唤醒，
                        ;; 免得静息时的位置纠偏速度把自己吵醒）
                        (if (and (== (get_item b_sl i) 1)
                                 (> (get_item b_spd j) 30.0))
                            (wake_body i)
                            #f)
                        (if (and (== (get_item b_sl j) 1)
                                 (> (get_item b_spd i) 30.0))
                            (wake_body j)
                            #f)
                        (collide_pair i j) }))
              (set! j (+ j 1)) }) })
      (set! i (+ i 1)) })))

;; ---- 接触点的初始接近速度（求解前算一遍，供损伤判据） --------------------
(define compute_contact_vn
  (lambda ()
    (define k 0)
    (define ia 0)
    (define ib 0)
    (define nx 0.0)
    (define ny 0.0)
    (define pxx 0.0)
    (define pyy 0.0)
    (define vax 0.0)
    (define vay 0.0)
    (define vbx 0.0)
    (define vby 0.0)
    (set! k 0)
    (while (< k c_n) {
      (set! ia (get_item c_ia k))
      (set! ib (get_item c_ib k))
      (set! nx (get_item c_nx k))
      (set! ny (get_item c_ny k))
      (set! pxx (get_item c_px k))
      (set! pyy (get_item c_py k))
      (set! vax (- (get_item b_vx ia)
                   (* (get_item b_w ia) (- pyy (get_item b_y ia)))))
      (set! vay (+ (get_item b_vy ia)
                   (* (get_item b_w ia) (- pxx (get_item b_x ia)))))
      (set! vbx (- (get_item b_vx ib)
                   (* (get_item b_w ib) (- pyy (get_item b_y ib)))))
      (set! vby (+ (get_item b_vy ib)
                   (* (get_item b_w ib) (- pxx (get_item b_x ib)))))
      (set_item! c_vn k (+ (* (- vbx vax) nx) (* (- vby vay) ny)))
      (set! k (+ k 1)) })))

;; ============================================================================
;; 积分
;; ============================================================================

(define integrate
  (lambda (dt)
    (define i 0)
    (define vx 0.0)
    (define vy 0.0)
    (define av 0.0)
    (define a 0.0)
    (while (< i NB) {
      (if (and (== (get_item b_ac i) 1) (> (get_item b_iv i) 0.0)
               (== (get_item b_sl i) 0))
          {
            (set! vx (* (get_item b_vx i) DRAG))
            (set! vy (* (+ (get_item b_vy i) (* GRAV dt)) DRAG))
            (if (> vx MAXV) (set! vx MAXV))
            (if (< vx (- 0 MAXV)) (set! vx (- 0 MAXV)))
            (if (> vy MAXV) (set! vy MAXV))
            (if (< vy (- 0 MAXV)) (set! vy (- 0 MAXV)))
            (set_item! b_vx i vx)
            (set_item! b_vy i vy)
            (set_item! b_spd i (Math.sqrt (+ (* vx vx) (* vy vy))))
            (set_item! b_x i (+ (get_item b_x i) (* vx dt)))
            (set_item! b_y i (+ (get_item b_y i) (* vy dt)))
            (set! av (* (get_item b_w i) ADRAG))
            (if (> av MAXW) (set! av MAXW))
            (if (< av (- 0 MAXW)) (set! av (- 0 MAXW)))
            ;; 慢转阻尼：平放物体上被数值噪声"滚"起来的球会很快停住
            (if (< (Math.abs av) 0.8) (set! av (* av 0.90)))
            (set_item! b_w i av)
            (set! a (+ (get_item b_a i) (* av dt)))
            (set_item! b_a i a)
            (set_item! b_cu i (Math.cos a))
            (set_item! b_su i (Math.sin a))
            (update_aabb i) })
      (set! i (+ i 1)) })))

;; ============================================================================
;; 顺序冲量求解器（法向 + 摩擦 + Baumgarte 纠偏）
;; ============================================================================

(define solve_pass
  (lambda (dt)
    (define k 0)
    (define ia 0)
    (define ib 0)
    (define nx 0.0)
    (define ny 0.0)
    (define tx 0.0)
    (define ty 0.0)
    (define pxx 0.0)
    (define pyy 0.0)
    (define pen 0.0)
    (define ivA 0.0)
    (define ivB 0.0)
    (define iwA 0.0)
    (define iwB 0.0)
    (define rAx 0.0)
    (define rAy 0.0)
    (define rBx 0.0)
    (define rBy 0.0)
    (define ca 0.0)
    (define cb 0.0)
    (define kn 0.0)
    (define kt 0.0)
    (define vax 0.0)
    (define vay 0.0)
    (define vbx 0.0)
    (define vby 0.0)
    (define rvx 0.0)
    (define rvy 0.0)
    (define vn 0.0)
    (define vt 0.0)
    (define e 0.0)
    (define bias 0.0)
    (define jn 0.0)
    (define old 0.0)
    (define eff 0.0)
    (define d 0.0)
    (define muf 0.0)
    (define lim 0.0)
    (define jt 0.0)
    (set! k 0)
    (while (< k c_n) {
      (set! ia (get_item c_ia k))
      (set! ib (get_item c_ib k))
      (set! nx (get_item c_nx k))
      (set! ny (get_item c_ny k))
      (set! pxx (get_item c_px k))
      (set! pyy (get_item c_py k))
      (set! pen (get_item c_pen k))
      (set! ivA (get_item b_iv ia))
      (set! ivB (get_item b_iv ib))
      (set! iwA (get_item b_iw ia))
      (set! iwB (get_item b_iw ib))
      (if (== (get_item b_sl ia) 1) { (set! ivA 0.0) (set! iwA 0.0) } #f)
      (if (== (get_item b_sl ib) 1) { (set! ivB 0.0) (set! iwB 0.0) } #f)
      (set! rAx (- pxx (get_item b_x ia)))
      (set! rAy (- pyy (get_item b_y ia)))
      (set! rBx (- pxx (get_item b_x ib)))
      (set! rBy (- pyy (get_item b_y ib)))
      (set! ca (- (* rAx ny) (* rAy nx)))
      (set! cb (- (* rBx ny) (* rBy nx)))
      (set! kn (+ (+ ivA ivB) (+ (* (* ca ca) iwA) (* (* cb cb) iwB))))
      (if (> kn 0.000001)
          {
            (set! vax (- (get_item b_vx ia) (* (get_item b_w ia) rAy)))
            (set! vay (+ (get_item b_vy ia) (* (get_item b_w ia) rAx)))
            (set! vbx (- (get_item b_vx ib) (* (get_item b_w ib) rBy)))
            (set! vby (+ (get_item b_vy ib) (* (get_item b_w ib) rBx)))
            (set! rvx (- vbx vax))
            (set! rvy (- vby vay))
            (set! vn (+ (* rvx nx) (* rvy ny)))
            (set! e 0.0)
            (if (< vn -40.0)
                (set! e (* 0.5 (+ (get_item b_re ia) (get_item b_re ib)))))
            (set! bias (* BAUM (/ (- pen SLOP) dt)))
            (if (< bias 0.0) (set! bias 0.0))
            (if (> bias MAXBIAS) (set! bias MAXBIAS))
            (set! jn (/ (+ (* (- 0 (+ 1.0 e)) vn) bias) kn))
            (set! old (get_item c_jn k))
            (set! eff (+ old jn))
            (if (< eff 0.0) (set! eff 0.0))
            (set! d (- eff old))
            (set_item! c_jn k eff)
            (if (< (get_item c_vn k) -60.0)
                { (set_item! b_imp ia (+ (get_item b_imp ia) d))
                  (set_item! b_imp ib (+ (get_item b_imp ib) d)) }
                #f)
            (set_item! b_vx ia (- (get_item b_vx ia) (* d (* nx ivA))))
            (set_item! b_vy ia (- (get_item b_vy ia) (* d (* ny ivA))))
            (set_item! b_w ia (- (get_item b_w ia) (* d (* ca iwA))))
            (set_item! b_vx ib (+ (get_item b_vx ib) (* d (* nx ivB))))
            (set_item! b_vy ib (+ (get_item b_vy ib) (* d (* ny ivB))))
            (set_item! b_w ib (+ (get_item b_w ib) (* d (* cb iwB))))
            ;; ---- 切向（库仑摩擦） ----
            (set! tx (- 0 ny))
            (set! ty nx)
            (set! vax (- (get_item b_vx ia) (* (get_item b_w ia) rAy)))
            (set! vay (+ (get_item b_vy ia) (* (get_item b_w ia) rAx)))
            (set! vbx (- (get_item b_vx ib) (* (get_item b_w ib) rBy)))
            (set! vby (+ (get_item b_vy ib) (* (get_item b_w ib) rBx)))
            (set! rvx (- vbx vax))
            (set! rvy (- vby vay))
            (set! vt (+ (* rvx tx) (* rvy ty)))
            (set! ca (- (* rAx ty) (* rAy tx)))
            (set! cb (- (* rBx ty) (* rBy tx)))
            (set! kt (+ (+ ivA ivB) (+ (* (* ca ca) iwA) (* (* cb cb) iwB))))
            (if (> kt 0.000001)
                {
                  (set! jn (/ (- 0 vt) kt))
                  (set! muf (Math.sqrt (* (get_item b_mu ia) (get_item b_mu ib))))
                  (set! lim (* muf eff))
                  (set! old (get_item c_jt k))
                  (set! jt (+ old jn))
                  (if (> jt lim) (set! jt lim))
                  (if (< jt (- 0 lim)) (set! jt (- 0 lim)))
                  (set! d (- jt old))
                  (set_item! c_jt k jt)
                  (set_item! b_vx ia (- (get_item b_vx ia) (* d (* tx ivA))))
                  (set_item! b_vy ia (- (get_item b_vy ia) (* d (* ty ivA))))
                  (set_item! b_w ia (- (get_item b_w ia) (* d (* ca iwA))))
                  (set_item! b_vx ib (+ (get_item b_vx ib) (* d (* tx ivB))))
                  (set_item! b_vy ib (+ (get_item b_vy ib) (* d (* ty ivB))))
                  (set_item! b_w ib (+ (get_item b_w ib) (* d (* cb iwB)))) }) }) 
      (set! k (+ k 1)) })))

(define solve_contacts
  (lambda (dt)
    (define it 0)
    (while (< it ITERS) {
      (solve_pass dt)
      (set! it (+ it 1)) })))

;; ============================================================================
;; 粒子（碎屑）
;; ============================================================================

(define PN 48)
(define p_x (cdr '(0)))
(define p_y (cdr '(0)))
(define p_vx (cdr '(0)))
(define p_vy (cdr '(0)))
(define p_life (cdr '(0)))
(define p_c (cdr '(0)))          ;; 0=木 1=石 2=猪 3=羽毛

(define init_particles
  (lambda ()
    (define i 0)
    (while (< i PN) {
      (push p_x 0.0) (push p_y 0.0)
      (push p_vx 0.0) (push p_vy 0.0)
      (push p_life 0.0) (push p_c 0)
      (set! i (+ i 1)) })))

(define spawn_particle
  (lambda (x y vx vy life c)
    (define i 0)
    (define done 0)
    (while (and (< i PN) (== done 0)) {
      (if (<= (get_item p_life i) 0.0)
          {
            (set_item! p_x i x)
            (set_item! p_y i y)
            (set_item! p_vx i vx)
            (set_item! p_vy i vy)
            (set_item! p_life i life)
            (set_item! p_c i c)
            (set! done 1) })
      (set! i (+ i 1)) })))

(define spawn_burst
  (lambda (x y n c)
    (define i 0)
    (define ang 0.0)
    (define spd 0.0)
    (while (< i n) {
      (set! ang (+ (Math.random) i))
      (set! spd (+ 40.0 (* (Math.random) 130.0)))
      (spawn_particle x y
                      (* (Math.cos ang) spd)
                      (- (* (Math.sin ang) spd) 40.0)
                      (+ 0.35 (* (Math.random) 0.35)) c)
      (set! i (+ i 1)) })))

(define update_particles
  (lambda (dt)
    (define i 0)
    (while (< i PN) {
      (if (> (get_item p_life i) 0.0)
          {
            (set_item! p_life i (- (get_item p_life i) dt))
            (set_item! p_vy i (+ (get_item p_vy i) (* 700.0 dt)))
            (set_item! p_x i (+ (get_item p_x i) (* (get_item p_vx i) dt)))
            (set_item! p_y i (+ (get_item p_y i) (* (get_item p_vy i) dt))) })
      (set! i (+ i 1)) })))

;; ============================================================================
;; 游戏状态
;; ============================================================================

(define mode 0)                 ;; 0=进行中 1=胜利 2=失败
(define level 0)
(define pigs_left 0)
(define birds_used 0)
(define birds_total 3)          ;; 本关小鸟总数（关卡的鸟序列长度）
(define bird_pos 0)             ;; 当前是序列里的第几只（0 起）
(define bird_seq (cdr '(0)))    ;; 本关鸟序列（物种下标），build_level 里指向关卡数据
(define bird_species 0)
(define bird_state 0)           ;; 0=弹弓上 1=飞行中 2=等待下一只
(define bird_x SLING_X)
(define bird_y SLING_Y)
(define bird_r 7.0)
(define bird_m 5.0)
(define bird_mult 1.0)
(define bird_bomb 0)            ;; 1 = 炸弹鸟
(define bird_armed 0)           ;; 1 = 已发射且尚未引爆
(define bird_dv 0.0)            ;; 本子步鸟受到的等效速度突变（撞击引爆判据）
(define boom_x 0.0)
(define boom_y 0.0)
(define boom_t 0.0)
(define anim_t 0.0)             ;; 动画时钟（秒，引信闪烁等）
(define aim 0)
(define aim_a 0.0)
(define fly_t 0.0)
(define calm_t 0.0)
(define wait_t 0.0)
(define overlay_t 0.0)
(define score 0)
(define score_shown -1)
(define score_str "0")
(define level_str "关卡 1")
(define prev_touch 0)
(define acc_t 0.0)
(define last_ts 0)
(define ft_sum 0)
(define ft_n 0)
(define ft_max 0)
(define ft_t0 0)

;; ============================================================================
;; 关卡数据
;;   · 箱子：每组 5 个数 x y hx hy 类型（0 木 / 1 石 / 5 玻璃）
;;   · 猪：每组 3 个数 x y 半径；鸟：每关一串物种下标（0 红 / 1 黄快 / 2 黑大 / 3 炸弹）
;;
;; 设计原则（参照 Angry Birds 关卡生成研究：Stephenson & Renz 的 "Procedural
;; Generation of Complex Stable Structures" 与 "Generating Varied, Stable and
;; Solvable Levels"）：
;;   · 结构按"排"垒、可以多峰；每块都压在下方块的**顶面**上（不留悬空），落成即稳；
;;   · 材料分层：石 = 重且硬（承重墙/外壳/压顶）、木 = 中等、玻璃 = 轻且脆（弱点/窗）；
;;   · 猪放在"受保护"的位置：被石壳挡住、塞进夹层、或被上层结构遮住直射弹道；
;;   · 只留少数"弱点"（一撞就塌的关键块）给玩家瞄，弱点多用玻璃或细木柱；
;;   · 每关 3~5 只猪、4~5 只鸟，后期必须靠炸弹鸟（爆炸不受墙体遮挡是唯一的"穿墙"手段）。
;; 坐标由 tools 侧脚本按"底边对齐"生成并校验（无重叠/无悬空/不越界），改结构请照此办理。
;; ============================================================================

(define LV_COUNT 8)

(define LV_BLOCKS
  '(
    ;; 第 1 关：小屋（块 6 + 猪 3，鸟 红 红 黄）
    (    204.0 184.0 7.0 22.0 0.0
     262.0 184.0 7.0 22.0 0.0
     233.0 157.0 38.0 5.0 0.0
     212.0 132.0 6.0 20.0 0.0
     254.0 132.0 6.0 20.0 0.0
     233.0 107.0 32.0 5.0 1.0)

    ;; 第 2 关：双峰（块 5 + 猪 4，鸟 红 红 黄 炸弹）
    (    186.0 180.0 7.0 26.0 1.0
     233.0 180.0 9.0 26.0 1.0
     280.0 180.0 7.0 26.0 1.0
     209.0 149.0 21.0 5.0 0.0
     257.0 149.0 21.0 5.0 0.0)

    ;; 第 3 关：玻璃屋（块 6 + 猪 3，鸟 红 红 黄）
    (    204.0 178.0 6.0 28.0 5.0
     262.0 178.0 6.0 28.0 5.0
     233.0 146.0 35.0 4.0 5.0
     214.0 124.0 6.0 18.0 0.0
     252.0 124.0 6.0 18.0 0.0
     233.0 101.0 30.0 5.0 1.0)

    ;; 第 4 关：玻璃桥（块 7 + 猪 3，鸟 红 红 黄 炸弹）
    (    160.0 180.0 7.0 26.0 0.0
     196.0 180.0 7.0 26.0 0.0
     178.0 149.0 25.0 5.0 0.0
     270.0 180.0 7.0 26.0 0.0
     306.0 180.0 7.0 26.0 0.0
     288.0 149.0 25.0 5.0 0.0
     233.0 140.0 60.0 4.0 5.0)

    ;; 第 5 关：双子堡（块 6 + 猪 4，鸟 红 红 黄 炸弹）
    (    152.0 186.0 7.0 20.0 1.0
     184.0 186.0 7.0 20.0 1.0
     168.0 161.0 23.0 5.0 1.0
     250.0 189.0 6.0 17.0 0.0
     286.0 189.0 6.0 17.0 0.0
     268.0 167.0 25.0 5.0 0.0)

    ;; 第 6 关：金字塔（块 10 + 猪 5，鸟 红 红 黄 炸弹）
    (    150.0 192.0 7.0 14.0 1.0
     196.0 192.0 7.0 14.0 1.0
     173.0 173.0 27.0 5.0 0.0
     158.0 156.0 5.0 12.0 0.0
     188.0 156.0 5.0 12.0 0.0
     173.0 139.0 22.0 5.0 0.0
     268.0 180.0 7.0 26.0 1.0
     268.0 149.0 26.0 5.0 0.0
     268.0 127.0 6.0 17.0 0.0
     268.0 106.0 18.0 4.0 1.0)

    ;; 第 7 关：城堡（块 16 + 猪 5，鸟 红 黄 红 炸弹）
    (    172.0 184.0 8.0 22.0 1.0
     232.0 184.0 8.0 22.0 1.0
     292.0 184.0 8.0 22.0 1.0
     202.0 157.0 30.0 5.0 0.0
     262.0 157.0 30.0 5.0 0.0
     190.0 137.0 6.0 15.0 1.0
     224.0 137.0 6.0 15.0 1.0
     242.0 137.0 6.0 15.0 1.0
     276.0 137.0 6.0 15.0 1.0
     207.0 117.0 24.0 5.0 0.0
     259.0 117.0 24.0 5.0 0.0
     190.0 99.0 6.0 13.0 5.0
     224.0 99.0 6.0 13.0 5.0
     242.0 99.0 6.0 13.0 5.0
     276.0 99.0 6.0 13.0 5.0
     233.0 81.0 34.0 5.0 1.0)

    ;; 第 8 关：高塔（块 9 + 猪 5，鸟 红 黄 红 炸弹）
    (    205.0 188.0 7.0 18.0 1.0
     261.0 188.0 7.0 18.0 1.0
     233.0 165.0 38.0 5.0 0.0
     216.0 147.0 6.0 13.0 0.0
     250.0 147.0 6.0 13.0 0.0
     233.0 129.0 34.0 5.0 1.0
     216.0 112.0 6.0 12.0 5.0
     250.0 112.0 6.0 12.0 5.0
     233.0 95.0 30.0 5.0 0.0)
))

(define LV_PIGS
  '(
    ;; 第 1 关：小屋
    (    233.0 197.0 9.0
     233.0 143.0 9.0
     233.0 93.0 9.0)

    ;; 第 2 关：双峰
    (    208.0 197.0 9.0
     258.0 197.0 9.0
     209.0 135.0 9.0
     257.0 135.0 9.0)

    ;; 第 3 关：玻璃屋
    (    233.0 197.0 9.0
     233.0 133.0 9.0
     233.0 87.0 9.0)

    ;; 第 4 关：玻璃桥
    (    178.0 197.0 9.0
     288.0 197.0 9.0
     233.0 127.0 9.0)

    ;; 第 5 关：双子堡
    (    168.0 197.0 9.0
     168.0 147.0 9.0
     268.0 197.0 9.0
     268.0 153.0 9.0)

    ;; 第 6 关：金字塔
    (    173.0 197.0 9.0
     173.0 159.0 9.0
     173.0 125.0 9.0
     250.0 135.0 9.0
     268.0 93.0 9.0)

    ;; 第 7 关：城堡
    (    202.0 197.0 9.0
     262.0 197.0 9.0
     207.0 143.0 9.0
     259.0 143.0 9.0
     233.0 67.0 9.0)

    ;; 第 8 关：高塔
    (    223.0 197.0 9.0
     243.0 197.0 9.0
     233.0 151.0 9.0
     233.0 115.0 9.0
     233.0 81.0 9.0)
))

(define LV_BIRDS
  '((0 0 1)
    (0 0 1 3)
    (0 0 1)
    (0 0 1 3)
    (0 0 1 3)
    (0 0 1 3)
    (0 1 0 3)
    (0 1 0 3)))

(define add_block
  (lambda (x y hx hy ty)
    (define area (* (* 4.0 hx) (* 4.0 hy)))
    (define mass 0.0)
    (define i LV_BASE)
    (define found 0)
    (if (== ty TY_STONE)
        (set! mass (* 0.0045 area))
        (if (== ty TY_GLASS)
            (set! mass (* 0.0026 area))
            (set! mass (* 0.0022 area))))
    (while (and (< i NB) (== found 0)) {
      (if (== (get_item b_ac i) 0)
          { (set! found 1)
            (set_body i x y hx hy SH_BOX mass ty) })
      (set! i (+ i 1)) })))

(define add_pig
  (lambda (x y r)
    (define i LV_BASE)
    (define found 0)
    (while (and (< i NB) (== found 0)) {
      (if (== (get_item b_ac i) 0)
          { (set! found 1)
            (set_body i x y r r SH_CIRCLE 2.0 TY_PIG) })
      (set! i (+ i 1)) })
    (set! pigs_left (+ pigs_left 1))))

(define add_from_list
  (lambda (lst stride)
    (define n (length lst))
    (define i 0)
    (while (< i n) {
      (if (== stride 5)
          (add_block (get_item lst i) (get_item lst (+ i 1))
                     (get_item lst (+ i 2)) (get_item lst (+ i 3))
                     (get_item lst (+ i 4)))
          (add_pig (get_item lst i) (get_item lst (+ i 1))
                   (get_item lst (+ i 2))))
      (set! i (+ i stride)) })))

;; ============================================================================
;; 建关卡
;; ============================================================================

(define load_bird
  (lambda ()
    (define sp (get_item bird_seq bird_pos))
    (define base (* sp 4))
    (set! bird_species sp)
    (set! bird_r (get_item BIRD_SPECS base))
    (set! bird_m (get_item BIRD_SPECS (+ base 1)))
    (set! bird_mult (get_item BIRD_SPECS (+ base 2)))
    (set! bird_bomb (get_item BIRD_SPECS (+ base 3)))
    (set! bird_armed 0)
    (set! bird_dv 0.0)
    (set! bird_x SLING_X)
    (set! bird_y SLING_Y)
    (set! bird_state 0)
    (set! aim 0)
    (set! calm_t 0.0)
    (set! fly_t 0.0)
    (set_item! b_ac BIRD_I 0)
    (display "[angrybirds] bird loaded idx=") (display bird_pos)
    (display " sp=") (display sp)
    (display " r=") (display bird_r)
    (display " used=") (display birds_used) (newline)))

(define build_level
  (lambda (lv)
    (define i 0)
    (while (< i NB) {
      (set_item! b_ac i 0)
      (set! i (+ i 1)) })
    (set! level lv)
    (set! score 0)
    (set! score_shown -1)
    (set! birds_used 0)
    (set! bird_pos 0)
    (set! bird_armed 0)
    (set! bird_dv 0.0)
    (set! boom_t 0.0)
    (set! pigs_left 0)
    (set! mode 0)
    (set! overlay_t 0.0)
    (set! wait_t 0.0)
    (set! acc_t 0.0)
    (set! prev_touch 0)
    (while (< i PN) {
      (set_item! p_life i 0.0)
      (set! i (+ i 1)) })
    ;; 静态场景：地面与左右墙（质量 0 的矩形，走同一条碰撞路径）。
    ;; 几何一律用**世界尺寸** DW/DH——物理世界恒为 320×240 设计坐标系，屏幕缩放只发生在
    ;; 绘制/触摸映射处（见文件头的“任意分辨率适配”）。
    (set_body FLOOR_I (/ DW 2.0) (+ GROUND_Y 300.0) 1200.0 300.0 SH_BOX 0.0 TY_STATIC)
    (set_body WALL_L -200.0 (/ DH 2.0) 200.0 600.0 SH_BOX 0.0 TY_STATIC)
    (set_body WALL_R (+ DW 200.0) (/ DH 2.0) 200.0 600.0 SH_BOX 0.0 TY_STATIC)
    ;; 关卡物体（箱子 + 猪）与小鸟序列
    (add_from_list (get_item LV_BLOCKS lv) 5)
    (add_from_list (get_item LV_PIGS lv) 3)
    (set! bird_seq (get_item LV_BIRDS lv))
    (set! birds_total (length bird_seq))
    (set! level_str (String.concat "关卡 "
                    (String.concat (String.atom_to_string (+ lv 1))
                                  (String.concat "/"
                                    (String.atom_to_string LV_COUNT)))))
    (load_bird)
    (display "[angrybirds] level=") (display lv)
    (display " pigs=") (display pigs_left)
    (display " birds=") (display birds_total) (newline)))

;; ============================================================================
;; 物理推进
;; ============================================================================

;; 场上有"醒着的动态刚体"吗？（全睡着时物理子步整个跳过，见 step_physics）
(define world_awake
  (lambda ()
    (define i 0)
    (define found 0)
    (while (and (< i NB) (== found 0)) {
      (if (and (== (get_item b_ac i) 1)
               (> (get_item b_iv i) 0.0)
               (== (get_item b_sl i) 0))
          (set! found 1)
          #f)
      (set! i (+ i 1)) })
    found))

(define step_physics
  (lambda (dt_real)
    (define sub 0)
    (define awake (world_awake))
    ;; 全静止（塔都睡了、也没有在飞的鸟）：整帧不做物理，顺手清掉时间累加器，
    ;; 免得下一帧"补课"补出好几步。
    (if (== awake 1)
        (set! acc_t (+ acc_t dt_real))
        (set! acc_t 0.0))
    (while (and (== awake 1) (>= acc_t DT) (< sub MAX_SUB)) {
      (integrate DT)
      (build_contacts)
      (compute_contact_vn)
      (solve_contacts DT)
      (apply_damage)
      (sleep_update DT)
      (set! acc_t (- acc_t DT))
      (set! sub (+ sub 1)) })
    (if (> acc_t (* DT MAX_SUB)) (set! acc_t (* DT MAX_SUB)))))

;; ---- 睡眠（静息物体冻结，避免无限缓慢滑动/滚动，顺带省算力） -------------
(define wake_body
  (lambda (i)
    (set_item! b_sl i 0)
    (set_item! b_st i 0.0)
    (set_item! b_spd i 0.0)))

(define wake_all
  (lambda ()
    (define i 0)
    (while (< i NB) {
      (if (== (get_item b_ac i) 1) (wake_body i) #f)
      (set! i (+ i 1)) })))

(define sleep_update
  (lambda (dt)
    (define i 0)
    (define vx 0.0)
    (define vy 0.0)
    (define sp 0.0)
    (while (< i NB) {
      (if (and (== (get_item b_ac i) 1) (> (get_item b_iv i) 0.0)
               (== (get_item b_sl i) 0))
          {
            (set! vx (get_item b_vx i))
            (set! vy (get_item b_vy i))
            (set! sp (Math.sqrt (+ (* vx vx) (* vy vy))))
            (if (and (< sp 14.0) (< (Math.abs (get_item b_w i)) 0.5))
                (set_item! b_st i (+ (get_item b_st i) dt))
                (set_item! b_st i 0.0))
            (if (> (get_item b_st i) 0.5)
                { (set_item! b_sl i 1)
                  (set_item! b_vx i 0.0)
                  (set_item! b_vy i 0.0)
                  (set_item! b_w i 0.0)
                  (set_item! b_spd i 0.0) }) }
          #f)
      (set! i (+ i 1)) })))

(define apply_damage
  (lambda ()
    (define i 0)
    (define dv 0.0)
    (while (< i NB) {
      (if (and (== (get_item b_ac i) 1) (> (get_item b_iv i) 0.0))
          {
            ;; 把本子步收到的法向冲量折算成"等效速度突变"：被刚性支撑夹住的
            ;; 木柱净速度可能接近 0（冲量全部传给了地基），但它确实承受了冲击。
            (set! dv (* (get_item b_imp i) (get_item b_iv i)))
            (if (== i BIRD_I) (set! bird_dv dv) #f)
            (if (> dv (get_item b_th i)) (destroy_body i) #f)
            (set_item! b_imp i 0.0) })
      (set! i (+ i 1)) })))

;; ============================================================================
;; 摧毁
;; ============================================================================

(define destroy_body
  (lambda (i)
    (define ty (get_item b_ty i))
    (define x (get_item b_x i))
    (define y (get_item b_y i))
    (if (== (get_item b_ac i) 1)
        {
          (set_item! b_ac i 0)
          (wake_all)
          (if (== ty TY_PIG)
              {
                (spawn_burst x y 8 2)
                (set! pigs_left (- pigs_left 1))
                (set! score (+ score 5000))
                (display "[angrybirds] pig down left=") (display pigs_left) (newline) }
              (if (== ty TY_STONE)
                  {
                    (spawn_burst x y 7 1)
                    (set! score (+ score 800))
                    (display "[angrybirds] stone broken") (newline) }
                  (if (== ty TY_WOOD)
                      {
                        (spawn_burst x y 7 0)
                        (set! score (+ score 500))
                        (display "[angrybirds] wood broken") (newline) }
                      (if (== ty TY_GLASS)
                          {
                            (spawn_burst x y 9 5)
                            (set! score (+ score 300))
                            (display "[angrybirds] glass broken") (newline) }
                          #f))))
          (if (== ty TY_BIRD)
              (set! bird_state 2)) })))

;; ============================================================================
;; 炸弹鸟：引爆
;; ============================================================================

;; 以鸟的位置为中心施加径向冲量：冲量 J = BLAST_J·(1−d/R)²，对每个刚体折算成
;; 速度增量 J/m 并顺带判损伤（等效速度突变 > 该物体阈值即摧毁）。被炸到的物体
;; 全部唤醒（睡眠中的塔也会被炸散）。
(define detonate
  (lambda ()
    (define i 0)
    (define cx 0.0)
    (define cy 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define d 0.0)
    (define f 0.0)
    (define iv 0.0)
    (define j 0.0)
    (define dv 0.0)
    (if (== bird_armed 1)
        {
          (set! bird_armed 0)
          (set! cx (get_item b_x BIRD_I))
          (set! cy (get_item b_y BIRD_I))
          (set! boom_x cx)
          (set! boom_y cy)
          (set! boom_t BOOM_T)
          (spawn_burst cx cy 24 4)
          (set_item! b_ac BIRD_I 0)
          (set! bird_state 2)
          (set! wait_t 0.0)
          (while (< i NB) {
            (if (and (== (get_item b_ac i) 1) (> (get_item b_iv i) 0.0))
                {
                  (set! dx (- (get_item b_x i) cx))
                  (set! dy (- (get_item b_y i) cy))
                  (set! d (Math.sqrt (+ (* dx dx) (* dy dy))))
                  (if (< d BLAST_R)
                      {
                        (set! iv (get_item b_iv i))
                        (set! f (- 1.0 (/ d BLAST_R)))
                        (if (< d 4.0)
                            { (set! dx 0.0) (set! dy -1.0) }
                            { (set! dx (/ dx d)) (set! dy (/ dy d)) })
                        (set! j (* BLAST_J f))
                        (wake_body i)
                        (set_item! b_vx i (+ (get_item b_vx i) (* j (* dx iv))))
                        (set_item! b_vy i (- (+ (get_item b_vy i) (* j (* dy iv)))
                                             (* 0.35 (* j iv))))
                        (set_item! b_w i (+ (get_item b_w i)
                                            (* 8.0 (- (Math.random) 0.5))))
                        (set! dv (* j iv))
                        (if (> dv (get_item b_th i)) (destroy_body i) #f) }
                      #f) }
                #f)
            (set! i (+ i 1)) })
          (display "[angrybirds] boom at ") (display (Math.round cx))
          (display ",") (display (Math.round cy)) (newline) }
        #f)))

;; ============================================================================
;; 输入
;; ============================================================================

(define dist2
  (lambda (x1 y1 x2 y2)
    (+ (* (- x2 x1) (- x2 x1)) (* (- y2 y1) (- y2 y1)))))

;; 右上角「退出」按钮的排除区（**屏幕**坐标）：EX 的按钮几何是 46×16 @ (W−50k, 2k)，
;; k = min(W/320, H/240)（= 本文件的 RS；见 app/lib/exit.scm 的 scale_geom），
;; 故排除区取 56k × 24k（按钮 + 两侧各 4px + 下沿余量）。
;; 为什么 App 自己还要判一次：按钮的按下/松开边沿正常会被 (EX.check) 吞掉，这里是
;; “炸弹鸟空中任意点按即引爆”与“结算面板任意点按继续”两条兜底，避免误点退出按钮。
(define in_exit_zone
  (lambda (tx ty)
    (and (> tx (- W (* 56.0 RS))) (< ty (* 24.0 RS)))))

(define input_update
  (lambda ()
    (define pressed (if (Touch.is_pressed) 1 0))
    (define tx (Touch.x))         ;; 屏幕坐标（只用于右上角「退出」按钮的排除区）
    (define ty (Touch.y))
    (define wx 0.0)               ;; 世界坐标（游戏逻辑一律用它）
    (define wy 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define d 0.0)
    (define k 1.0)
    (set! wx (/ (- tx OX) RS))
    (set! wy (/ (- ty OY) RS))
    ;; 结束态：点按重开（避开右上角「退出」按钮区域）
    (if (and (not (== mode 0)) (> overlay_t 0.5) (== pressed 1) (== prev_touch 0))
        (if (in_exit_zone tx ty)
            #f
            (if (== mode 1)
                (build_level (mod (+ level 1) LV_COUNT))
                (build_level level)))
        #f)
    (if (== mode 0)
        {
          ;; 炸弹鸟在空中：任意点按（右上角「退出」按钮区域除外）即引爆
          (if (and (== bird_state 1) (== bird_armed 1)
                   (== pressed 1) (== prev_touch 0))
              (if (in_exit_zone tx ty) #f (detonate))
              #f)
          ;; 抓住小鸟：按下点落在弹弓附近
          (if (and (== bird_state 0) (== aim 0) (== pressed 1) (== prev_touch 0))
              (if (< (dist2 wx wy bird_x bird_y) 1600.0)   ; 40 设计 px 的抓取半径
                  (set! aim 1)
                  #f)
              #f)
          (if (== aim 1)
              (if (== pressed 1)
                  {
                    ;; 只能向锚点左后方拉（dx > 0 的部分被截掉）
                    (set! dx (- wx SLING_X))
                    (set! dy (- wy SLING_Y))
                    (if (> dx 0.0) (set! dx 0.0))
                    (set! d (Math.sqrt (+ (* dx dx) (* dy dy))))
                    (if (> d MAXPULL)
                        {
                          (set! k (/ MAXPULL d))
                          (set! dx (* dx k))
                          (set! dy (* dy k)) })
                    (set! bird_x (+ SLING_X dx))
                    (set! bird_y (+ SLING_Y dy)) }
                  {
                    ;; 松手：拉伸量决定初速
                    (set! dx (- SLING_X bird_x))
                    (set! dy (- SLING_Y bird_y))
                    (set! d (Math.sqrt (+ (* dx dx) (* dy dy))))
                    (if (< d MINPULL)
                        { (set! bird_x SLING_X) (set! bird_y SLING_Y) }
                        (launch_bird dx dy d))
                    (set! aim 0) })
              #f) })
    (set! prev_touch pressed)))

(define launch_bird
  (lambda (dx dy d)
    (define k (* LAUNCH_K bird_mult))
    (set_body BIRD_I bird_x bird_y bird_r bird_r SH_CIRCLE bird_m TY_BIRD)
    (set_item! b_vx BIRD_I (* dx k))
    (set_item! b_vy BIRD_I (* dy k))
    (set_item! b_a BIRD_I (Math.atan2 dy dx))
    (set_item! b_cu BIRD_I (Math.cos (Math.atan2 dy dx)))
    (set_item! b_su BIRD_I (Math.sin (Math.atan2 dy dx)))
    (set_item! b_w BIRD_I (* 0.06 d))
    (update_aabb BIRD_I)
    (set! bird_state 1)
    (set! fly_t 0.0)
    (set! calm_t 0.0)
    (set! birds_used (+ birds_used 1))
    (set! bird_armed bird_bomb)
    (set! bird_dv 0.0)
    (display "[angrybirds] shoot vx=") (display (Math.round (* dx k)))
    (display " vy=") (display (Math.round (* dy k)))
    (display " d=") (display (Math.round d)) (newline)))

;; ============================================================================
;; 游戏逻辑（鸟的结算、胜负）
;; ============================================================================

(define update_game
  (lambda (dt)
    (define bs 0.0)
    (if (== mode 0)
        {
          (if (== bird_state 1)
              {
                (set! fly_t (+ fly_t dt))
                (set! bs (Math.sqrt (+ (* (get_item b_vx BIRD_I) (get_item b_vx BIRD_I))
                                       (* (get_item b_vy BIRD_I) (get_item b_vy BIRD_I)))))
                ;; 跑出画面（两侧有墙，实际只有"飞出屏幕上方又掉回来"之外的情形）
                ;; 直接结算，别让慢速出界的鸟把节拍卡住
                (if (or (> bs 45.0)
                        (> (get_item b_x BIRD_I) (+ DW 40.0))
                        (< (get_item b_x BIRD_I) -40.0)
                        (> (get_item b_y BIRD_I) (+ DH 60.0)))
                    (set! calm_t 0.0)
                    (set! calm_t (+ calm_t dt)))
                ;; 炸弹鸟：撞狠了（等效速度突变 > 150）或落地静下来 0.2s 就炸
                (if (and (== bird_armed 1) (== bird_bomb 1))
                    (if (or (> bird_dv BOMB_HIT_DV) (> calm_t 0.3)) (detonate) #f)
                    #f)
                (if (and (== bird_state 1)
                         (or (> calm_t 0.7) (> fly_t 6.0)
                             (> (get_item b_x BIRD_I) (+ DW 30.0))
                             (< (get_item b_x BIRD_I) -30.0)
                             (> (get_item b_y BIRD_I) (+ DH 50.0))))
                    {
                      (set_item! b_ac BIRD_I 0)
                      (set! bird_state 2)
                      (set! wait_t 0.0) }) }
              #f)
          (if (== bird_state 2)
              {
                (set! wait_t (+ wait_t dt))
                (if (and (> wait_t 0.9) (> pigs_left 0) (< birds_used birds_total))
                    {
                      (set! bird_pos (+ bird_pos 1))
                      (load_bird) }) }
              #f)
          ;; 胜负判定
          (if (== pigs_left 0)
              {
                (set! mode 1)
                (set! overlay_t 0.0)
                (set! score (+ score (* 10000
                                        (if (> birds_used birds_total)
                                            0
                                            (- birds_total birds_used)))))
                (set! score_shown -1)
                (display "[angrybirds] win score=") (display score) (newline) }
              (if (and (>= birds_used birds_total) (== bird_state 2) (> wait_t 0.9))
                  {
                    (set! mode 2)
                    (set! overlay_t 0.0)
                    (display "[angrybirds] lose score=") (display score) (newline) }
                  #f)) })
    (if (not (== mode 0)) (set! overlay_t (+ overlay_t dt)) #f)))

;; ============================================================================
;; 绘制
;; ============================================================================

;; 天空渐变色带（启动时算一次）
(define SKY_N 10)
(define sky_r (cdr '(0)))
(define sky_g (cdr '(0)))
(define sky_b (cdr '(0)))

(define init_sky
  (lambda ()
    (define i 0)
    (define t 0.0)
    (while (< i SKY_N) {
      (set! t (/ i (- SKY_N 1.0)))
      (push sky_r (Math.round (+ 118.0 (* t (- 206.0 118.0)))))
      (push sky_g (Math.round (+ 178.0 (* t (- 234.0 178.0)))))
      (push sky_b (Math.round (+ 232.0 (* t (- 248.0 232.0)))))
      (set! i (+ i 1)) })))

(define draw_sky
  (lambda ()
    (define i 0)
    (define bh 0.0)
    (set! bh (/ (* (+ GROUND_Y 6.0) RS) SKY_N))     ;; 屏幕 px（世界高度 × RS）
    (while (< i SKY_N) {
      (Gfx.fill_rect 0 (Math.round (* i bh)) W (+ (Math.round bh) 1)
                     (get_item sky_r i) (get_item sky_g i) (get_item sky_b i))
      (set! i (+ i 1)) })
    ;; 太阳与云（世界坐标 → 屏幕；半径同比例）
    (Gfx.fill_circle_aa (sxi 268.0) (syi 46.0) (ssz 13.0) 255 236 150 1)
    (Gfx.fill_circle_aa (sxi 268.0) (syi 46.0) (ssz 8.0) 255 248 196 1)
    (Gfx.fill_circle (sxi 56.0) (syi 48.0) (ssz 10.0) 250 252 255)
    (Gfx.fill_circle (sxi 68.0) (syi 44.0) (ssz 13.0) 250 252 255)
    (Gfx.fill_circle (sxi 82.0) (syi 49.0) (ssz 9.0) 250 252 255)
    (Gfx.fill_circle (sxi 176.0) (syi 34.0) (ssz 9.0) 250 252 255)
    (Gfx.fill_circle (sxi 188.0) (syi 30.0) (ssz 12.0) 250 252 255)
    (Gfx.fill_circle (sxi 200.0) (syi 35.0) (ssz 8.0) 250 252 255)))

;; 地面：总是铺满屏幕底部（更高的屏幕上“看见更多地面”）
(define draw_ground
  (lambda ()
    (define gy 0)
    (set! gy (syi GROUND_Y))
    (Gfx.fill_circle (sxi 46.0) (syi (+ GROUND_Y 62.0)) (ssz 86.0) 108 176 92)
    (Gfx.fill_circle (sxi 250.0) (syi (+ GROUND_Y 74.0)) (ssz 108.0) 96 164 84)
    (Gfx.fill_rect 0 gy W (- H gy) 126 92 54)
    (Gfx.fill_rect 0 gy W (ssz 6.0) 104 172 74)
    (Gfx.fill_rect 0 (+ gy (ssz 6.0)) W (ssz 2.0) 86 150 60)
    (Gfx.fill_rect 0 (+ gy (ssz 22.0)) W (ssz 1.0) 146 106 62)))

;; 旋转矩形（两枚三角形拼成；角度接近 0 时用更快的 fill_rect）
;; ---------------------------------------------------------------------------
;; 箱体绘制。**暂存量全部放模块级**：本机解释器对"函数内十几个局部 define + 嵌套块里
;; set!"存在布局敏感的槽位错乱（见 doc/AGENTS.md 的 layout 敏感记录）。这里把
;; draw_block 拆成几个短函数、状态走模块级变量——之前一整坨 20 个局部变量的写法
;; 会出"玻璃走木箱分支、木箱干脆不画"这类诡异症状。
;; ---------------------------------------------------------------------------
(define dk_x 0.0)
(define dk_y 0.0)
(define dk_hx 0.0)
(define dk_hy 0.0)
(define dk_cu 1.0)
(define dk_su 0.0)
(define dk_ty 0)
(define dk_r 186)
(define dk_g 124)
(define dk_b 62)
(define dk_dr 118)
(define dk_dg 70)
(define dk_db 30)
(define dk_x1 0.0)
(define dk_y1 0.0)
(define dk_x2 0.0)
(define dk_y2 0.0)
(define dk_x3 0.0)
(define dk_y3 0.0)
(define dk_x4 0.0)
(define dk_y4 0.0)

(define box_corners
  (lambda ()
    (set! dk_x1 (sxf (+ (+ dk_x (* dk_cu dk_hx)) (- 0 (* dk_su dk_hy)))))
    (set! dk_y1 (syf (+ (+ dk_y (* dk_su dk_hx)) (* dk_cu dk_hy))))
    (set! dk_x2 (sxf (+ (+ dk_x (- 0 (* dk_cu dk_hx))) (- 0 (* dk_su dk_hy)))))
    (set! dk_y2 (syf (+ (+ dk_y (- 0 (* dk_su dk_hx))) (* dk_cu dk_hy))))
    (set! dk_x3 (sxf (+ (+ dk_x (- 0 (* dk_cu dk_hx))) (* dk_su dk_hy))))
    (set! dk_y3 (syf (+ (+ dk_y (- 0 (* dk_su dk_hx))) (- 0 (* dk_cu dk_hy)))))
    (set! dk_x4 (sxf (+ (+ dk_x (* dk_cu dk_hx)) (* dk_su dk_hy))))
    (set! dk_y4 (syf (+ (+ dk_y (* dk_su dk_hx)) (- 0 (* dk_cu dk_hy)))))))

;; 两枚三角形拼出四边形 + 四条描边（顶点已是**屏幕**坐标，见 box_corners）
(define box_quad
  (lambda (mode r g b dr dg db)
    (Gfx.draw_triangle (Math.round dk_x1) (Math.round dk_y1)
                       (Math.round dk_x2) (Math.round dk_y2)
                       (Math.round dk_x3) (Math.round dk_y3) 0 r g b mode)
    (Gfx.draw_triangle (Math.round dk_x1) (Math.round dk_y1)
                       (Math.round dk_x3) (Math.round dk_y3)
                       (Math.round dk_x4) (Math.round dk_y4) 0 r g b mode)
    (dline (Math.round dk_x1) (Math.round dk_y1) (Math.round dk_x2) (Math.round dk_y2) dr dg db)
    (dline (Math.round dk_x2) (Math.round dk_y2) (Math.round dk_x3) (Math.round dk_y3) dr dg db)
    (dline (Math.round dk_x3) (Math.round dk_y3) (Math.round dk_x4) (Math.round dk_y4) dr dg db)
    (dline (Math.round dk_x4) (Math.round dk_y4) (Math.round dk_x1) (Math.round dk_y1) dr dg db)))

;; 玻璃高光：箱体局部坐标下的两点画一条亮线（左上角内侧的 L 形反光）
(define glass_edge
  (lambda (lx1 ly1 lx2 ly2)
    (Gfx.draw_line_aa_mode
       (sxf (+ (+ dk_x (* dk_cu lx1)) (- 0 (* dk_su ly1))))
       (syf (+ (+ dk_y (* dk_su lx1)) (* dk_cu ly1)))
       (sxf (+ (+ dk_x (* dk_cu lx2)) (- 0 (* dk_su ly2))))
       (syf (+ (+ dk_y (* dk_su lx2)) (* dk_cu ly2)))
       (ssp 1.2) 255 255 255 150)))

(define glass_highlight
  (lambda ()
    (glass_edge (+ (- 0 dk_hx) 2.0) (+ (- 0 dk_hy) 2.0)
                (* dk_hx 0.15) (+ (- 0 dk_hy) 2.0))
    (glass_edge (+ (- 0 dk_hx) 2.0) (+ (- 0 dk_hy) 3.0)
                (+ (- 0 dk_hx) 2.0) (* dk_hy 0.45))))

(define draw_block
  (lambda (i)
    (set! dk_x (get_item b_x i))
    (set! dk_y (get_item b_y i))
    (set! dk_hx (get_item b_hx i))
    (set! dk_hy (get_item b_hy i))
    (set! dk_cu (get_item b_cu i))
    (set! dk_su (get_item b_su i))
    (set! dk_ty (get_item b_ty i))
    ;; 木（默认）/ 石 / 玻璃 三套配色
    (set! dk_r 186) (set! dk_g 124) (set! dk_b 62)
    (set! dk_dr 118) (set! dk_dg 70) (set! dk_db 30)
    (if (== dk_ty TY_STONE)
        { (set! dk_r 158) (set! dk_g 166) (set! dk_b 176)
          (set! dk_dr 96) (set! dk_dg 104) (set! dk_db 118) }
        #f)
    (if (== dk_ty TY_GLASS)
        { (set! dk_r 110) (set! dk_g 200) (set! dk_b 232)
          (set! dk_dr 56) (set! dk_dg 142) (set! dk_db 176) }
        #f)
    (box_corners)
    (if (== dk_ty TY_GLASS)
        (if (< (Math.abs dk_su) 0.02)
            {
              ;; 玻璃（轴对齐）：**真半透明**只能走 rounded_rect（填充类图元的 mode
              ;; >=4 在底层退化成加色，只有 rounded_rect / 直线的 mode>=4 才是 alpha），
              ;; 再叠一层亮边与左上角反光。圆角半径 1 设计 px（×RS）。
              (Gfx.rounded_rect (sxi (- dk_x dk_hx)) (syi (- dk_y dk_hy))
                                (ssz (* 2.0 dk_hx)) (ssz (* 2.0 dk_hy))
                                (ssz 1.0) (ssz 1.0) (ssz 1.0) (ssz 1.0) dk_r dk_g dk_b 168)
              (drect (sxi (- dk_x dk_hx)) (syi (- dk_y dk_hy))
                             (ssz (* 2.0 dk_hx)) (ssz (* 2.0 dk_hy))
                             dk_dr dk_dg dk_db)
              (glass_highlight) }
            {
              ;; 玻璃（已倾斜）：填充类图元没有 alpha，改用浅色实底 + 亮边 + 反光
              (box_quad 1 196 234 246 dk_dr dk_dg dk_db)
              (glass_highlight) })
        (if (< (Math.abs dk_su) 0.02)
            {
              ;; 轴对齐（绝大多数静止箱体）：走更快的 fill_rect
              (Gfx.fill_rect (sxi (- dk_x dk_hx)) (syi (- dk_y dk_hy))
                             (ssz (* 2.0 dk_hx)) (ssz (* 2.0 dk_hy))
                             dk_r dk_g dk_b)
              (drect (sxi (- dk_x dk_hx)) (syi (- dk_y dk_hy))
                             (ssz (* 2.0 dk_hx)) (ssz (* 2.0 dk_hy))
                             dk_dr dk_dg dk_db)
              (Gfx.fill_rect (sxi (+ (- dk_x dk_hx) 2.0))
                             (syi (+ (- dk_y dk_hy) 2.0))
                             (- (ssz (* 2.0 dk_hx)) (ssz 4.0)) (ssz 1.0)
                             (+ dk_r 26) (+ dk_g 26) (+ dk_b 24)) }
            (box_quad 1 dk_r dk_g dk_b dk_dr dk_dg dk_db)))))

(define draw_pig
  (lambda (i)
    (define wx (get_item b_x i))          ;; 世界坐标（位置与半径）
    (define wy (get_item b_y i))
    (define wr (get_item b_hx i))
    (define x (sxi wx))                    ;; 屏幕坐标（只用于绘制）
    (define y (syi wy))
    (Gfx.fill_circle_aa x y (ssz wr) 112 198 66 1)
    (Gfx.fill_circle (+ x (ssz 1.0)) (+ y (ssz 2.0)) (ssz (* wr 0.62)) 150 218 96)
    (Gfx.fill_circle (- x (ssz 4.0)) (- y (ssz 3.0)) (ssz 3.0) 255 255 255)
    (Gfx.fill_circle (+ x (ssz 4.0)) (- y (ssz 3.0)) (ssz 3.0) 255 255 255)
    (Gfx.fill_circle (- x (ssz 4.0)) (- y (ssz 3.0)) (ssz 1.0) 40 40 40)
    (Gfx.fill_circle (+ x (ssz 4.0)) (- y (ssz 3.0)) (ssz 1.0) 40 40 40)
    (Gfx.fill_rect (- x (ssz 4.0)) (+ y (ssz 2.0)) (ssz 8.0) (ssz 6.0) 88 162 50)
    (Gfx.fill_circle (- x (ssz 2.0)) (+ y (ssz 5.0)) (ssz 1.0) 46 32 24)
    (Gfx.fill_circle (+ x (ssz 2.0)) (+ y (ssz 5.0)) (ssz 1.0) 46 32 24)))

;; 小鸟：身体圆 + 肚皮 + 眼睛 + 喙（沿朝向）
(define draw_bird
  (lambda (wx wy wr ang id)
    (define ca (Math.cos ang))
    (define sa (Math.sin ang))
    (define cx (sxf wx))                   ;; 屏幕坐标（浮点，取整在每次绘制处）
    (define cy (syf wy))
    (define rr (* wr RS))                  ;; 屏幕半径（浮点）
    (define r 230)
    (define g 66)
    (define bl 60)
    (define tx 0.0)
    (define ty 0.0)
    (define bx1 0.0)
    (define by1 0.0)
    (define bx2 0.0)
    (define by2 0.0)
    (if (== id 1) { (set! r 246) (set! g 196) (set! bl 56) } #f)
    (if (== id 2) { (set! r 62) (set! g 62) (set! bl 72) } #f)
    (if (== id 3) { (set! r 68) (set! g 64) (set! bl 78) } #f)
    (Gfx.fill_circle_aa (Math.round cx) (Math.round cy) (Math.round rr) r g bl 1)
    (Gfx.fill_circle (Math.round (+ cx (* sa (ssp 2.0)))) (Math.round (+ cy (* rr 0.35)))
                     (Math.round (* rr 0.55)) (+ r 12) (+ g 46) (+ bl 46))
    (Gfx.fill_circle (Math.round (+ cx (* ca (* rr 0.32)))) (Math.round (- cy (* rr 0.42)))
                     (Math.round (* rr 0.30)) 255 255 255)
    (Gfx.fill_circle (Math.round (+ cx (* ca (* rr 0.42)))) (Math.round (- cy (* rr 0.42)))
                     (Math.round (* rr 0.13)) 32 32 32)
    (set! tx (+ cx (* ca (* rr 1.25))))
    (set! ty (+ cy (* sa (* rr 1.25))))
    (set! bx1 (+ (+ cx (* ca (* rr 0.55))) (* (- 0 sa) (* rr 0.34))))
    (set! by1 (+ (+ cy (* sa (* rr 0.55))) (* ca (* rr 0.34))))
    (set! bx2 (+ (+ cx (* ca (* rr 0.55))) (* sa (* rr 0.34))))
    (set! by2 (+ (+ cy (* sa (* rr 0.55))) (* (- 0 ca) (* rr 0.34))))
    (Gfx.draw_triangle (Math.round bx1) (Math.round by1)
                       (Math.round bx2) (Math.round by2)
                       (Math.round tx) (Math.round ty) 0 250 176 48 1)
    ;; 炸弹鸟：头上一根引信 + 闪烁的火花（点按即可引爆）
    (if (== id 3)
        {
          (dline (Math.round (+ cx (* rr 0.30))) (Math.round (- cy (* rr 0.92)))
                 (Math.round (+ cx (* rr 0.52))) (Math.round (- cy (* rr 1.40)))
                 150 140 120)
          (Gfx.fill_circle (Math.round (+ cx (* rr 0.52)))
                           (Math.round (- cy (* rr 1.42)))
                           (Math.round (ssp (+ 2.0 (* 1.4 (Math.abs (Math.sin (* anim_t 18.0)))))))
                           255 196 72)
          (Gfx.fill_circle (Math.round (+ cx (* rr 0.52)))
                           (Math.round (- cy (* rr 1.42))) (ssz 1.0) 255 250 220) }
        #f)))

;; 弹弓（后叉 + 皮筋 + 前叉）
(define draw_sling_back
  (lambda ()
    (define lx (- SLING_X 9.0))
    (define ly (- SLING_Y 8.0))
    (define rx (+ SLING_X 9.0))
    (define ry (- SLING_Y 6.0))
    (define px (sxf bird_x))
    (define py (syf bird_y))
    (if (== bird_state 0)
        {
          (Gfx.draw_line_aa_mode (sxf (- SLING_X 10.0)) (syf (- SLING_Y 2.0)) px py (ssp 3.0) 74 44 30 1)
          (Gfx.draw_line_aa_mode (sxf (+ SLING_X 10.0)) (syf (- SLING_Y 2.0)) px py (ssp 3.0) 74 44 30 1) }
        #f)
    (Gfx.draw_line_aa_mode (sxf SLING_X) (syf GROUND_Y)
                           (sxf SLING_X) (syf (+ SLING_Y 4.0)) (ssp 8.0) 116 74 40 1)
    (Gfx.draw_line_aa_mode (sxf SLING_X) (syf (+ SLING_Y 6.0))
                           (sxf lx) (syf ly) (ssp 6.0) 132 86 46 1)
    (Gfx.draw_line_aa_mode (sxf (+ SLING_X 3.0)) (syf (+ SLING_Y 6.0))
                           (sxf rx) (syf ry) (ssp 6.0) 132 86 46 1)))

(define draw_sling_front
  (lambda ()
    (define lx (- SLING_X 9.0))
    (define ly (- SLING_Y 8.0))
    (define rx (+ SLING_X 9.0))
    (define ry (- SLING_Y 6.0))
    (Gfx.fill_circle (sxi lx) (syi ly) (ssz 3.0) 96 60 34)
    (Gfx.fill_circle (sxi rx) (syi ry) (ssz 3.0) 96 60 34)))

;; 瞄准提示：按同样的抛物线公式预演（含重力与阻尼近似），画成一串小点
(define draw_aim
  (lambda ()
    (define vx 0.0)
    (define vy 0.0)
    (define t 0.0)
    (define i 0)
    (set! vx (* (* (- SLING_X bird_x) LAUNCH_K) bird_mult))
    (set! vy (* (* (- SLING_Y bird_y) LAUNCH_K) bird_mult))
    (while (< i 20) {
      (set! t (* 0.055 (+ i 1)))
      (Gfx.fill_circle (sxi (+ bird_x (* vx t)))
                       (syi (+ (+ bird_y (* vy t)) (* 0.5 (* GRAV (* t t)))))
                       (ssz 1.0) 255 255 255)
      (set! i (+ i 1)) })))

(define draw_particles
  (lambda ()
    (define i 0)
    (define c 0)
    (define r 200)
    (define g 130)
    (define bl 70)
    (while (< i PN) {
      (if (> (get_item p_life i) 0.0)
          {
            (set! c (get_item p_c i))
            (set! r 190) (set! g 122) (set! bl 62)
            (if (== c 1) { (set! r 158) (set! g 166) (set! bl 176) } #f)
            (if (== c 2) { (set! r 118) (set! g 200) (set! bl 66) } #f)
            (if (== c 3) { (set! r 240) (set! g 120) (set! bl 120) } #f)
            (if (== c 4) { (set! r 255) (set! g 186) (set! bl 70) } #f)
            (if (== c 5) { (set! r 170) (set! g 232) (set! bl 248) } #f)
            (Gfx.fill_rect (sxi (- (get_item p_x i) 1.5))
                           (syi (- (get_item p_y i) 1.5)) (ssz 3.0) (ssz 3.0) r g bl) })
      (set! i (+ i 1)) })))

;; 爆炸闪光：外圈迅速扩张的亮环 + 中心的橙色火球（0.35s 内淡出）
(define draw_boom
  (lambda ()
    (define k 0.0)
    (define rr 0)
    (define g 0)
    (if (> boom_t 0.0)
        {
          (set! k (/ boom_t BOOM_T))
          (set! rr (Math.round (* RS (* BLAST_R (- 1.0 k)))))
          (Gfx.fill_circle_aa (sxi boom_x) (syi boom_y)
                              (Math.round (* RS (+ 2.0 (* 26.0 k)))) 255 232 150 1)
          (if (> rr (ssz 2.0))
              {
                (set! g (Math.round (* 210.0 k)))
                (Gfx.draw_circle (sxi boom_x) (syi boom_y) rr 255 g 90) }
              #f) }
        #f)))

(define draw_hud
  (lambda ()
    (define i 0)
    (define bx 0.0)
    (Gfx.rounded_rect 0 0 W (ssz HUD_H) 0 0 0 0 18 26 40 200)
    ;; 分数（字符串只在分数变化时重建，避免每帧制造短串垃圾）
    (if (not (== score score_shown))
        {
          (set! score_shown score)
          (set! score_str (String.atom_to_string score)) })
    ;; 文字位置、字号都按设计坐标 × RS（与 12px 字模下的间距印象一致，高分辨率等比放大）
    (dtxt "分数" 6.0 4.0 170 190 214)
    (dtxt score_str 36.0 4.0 250 250 230)
    (dtxt level_str 108.0 4.0 170 190 214)
    ;; 剩余小鸟（未发射的）
    (set! i birds_used)
    (set! bx 182.0)
    (while (< i birds_total) {
      (Gfx.fill_circle_aa (sxi bx) (syi 10.0) (ssz 5.0) 230 72 64 1)
      (Gfx.fill_circle (+ (sxi bx) (ssz 2.0)) (syi 8.0) (ssz 1.0) 255 255 255)
      (set! bx (+ bx 14.0))
      (set! i (+ i 1)) })
    ;; 操作提示（深色胶囊底，压在白云上也看得清）
    (if (and (== mode 0) (== bird_state 0) (== aim 0) (== birds_used 0))
        {
          (Gfx.rounded_rect (sxi 90.0) (syi 26.0) (ssz 132.0) (ssz 18.0)
                            (ssz 8.0) (ssz 8.0) (ssz 8.0) (ssz 8.0) 20 30 46 190)
          (dtxtc "按住小鸟向后拉" 156.0 35.0 250 250 250) }
        #f)))

(define draw_overlay
  (lambda ()
    (define txt "")
    (define sub "")
    (if (> overlay_t 0.5)
        {
          (Gfx.rounded_rect (sxi 56.0) (syi 84.0) (ssz 208.0) (ssz 68.0)
                            (ssz 12.0) (ssz 12.0) (ssz 12.0) (ssz 12.0) 14 18 30 215)
          (if (== mode 1) (set! txt "胜利！") (set! txt "失败了"))
          (if (== mode 1) (set! sub "点按进入下一关") (set! sub "点按重试"))
          (dtxtc16 txt 160.0 104.0 255 236 130)
          (dtxtc sub 160.0 126.0 220 232 246)
          (dtxtc score_str 160.0 144.0 250 232 150) }
        #f)))

(define draw_all
  (lambda ()
    (define i 0)
    (define ty 0)
    (draw_sky)
    (draw_ground)
    (draw_sling_back)
    ;; 物体（先画矩形、后画圆，保证猪和鸟在最上层）
    (set! i LV_BASE)
    (while (< i NB) {
      (if (== (get_item b_ac i) 1)
          (if (== (get_item b_sh i) SH_BOX) (draw_block i) #f)
          #f)
      (set! i (+ i 1)) })
    (set! i LV_BASE)
    (while (< i NB) {
      (if (== (get_item b_ac i) 1)
          {
            (set! ty (get_item b_ty i))
            (if (== ty TY_PIG) (draw_pig i) #f) }
          #f)
      (set! i (+ i 1)) })
    ;; 小鸟：弹弓上（未发射）或飞行中
    (if (== bird_state 0)
        {
          ;; 注意参数顺序 (cx cy rr ang id)：弹弓上/拉弓时朝向 = 发射方向
          (if (== aim 1)
              (draw_bird bird_x bird_y bird_r
                         (Math.atan2 (- SLING_Y bird_y) (- SLING_X bird_x))
                         bird_species)
              (draw_bird SLING_X SLING_Y bird_r 0.0 bird_species))
          (if (== aim 1) (draw_aim) #f) }
        (if (== bird_state 1)
            (draw_bird (get_item b_x BIRD_I) (get_item b_y BIRD_I)
                       bird_r (get_item b_a BIRD_I) bird_species)
            #f))
    (draw_sling_front)
    (draw_particles)
    (draw_boom)
    (draw_hud)
    (draw_overlay)
    (EX.draw_button)))

;; ============================================================================
;; 每拍
;; ============================================================================

(define tick
  (lambda ()
    (define now 0)
    (define d 0)
    (define dt 0.0)
    (set! now (System.timestamp))
    (set! d (- now last_ts))
    (if (< d 0) (set! d (+ d 134217728)))   ; wasm32 的 27 位时间戳回绕
    (if (< d 1) (set! d 1))
    (if (> d DT_MAX_MS) (set! d DT_MAX_MS))
    (set! last_ts now)
    (set! dt (/ d 1000.0))
    (set! anim_t (+ anim_t dt))
    (if (> boom_t 0.0) (set! boom_t (- boom_t dt)) #f)
    (set! ft_t0 (Diag.ms))
    (input_update)
    (step_physics dt)
    (update_game dt)
    (update_particles dt)
    (draw_all)
    (EX.check)
    (Gfx.refresh)
    (set! ft_sum (+ ft_sum (- (Diag.ms) ft_t0)))
    (set! ft_n (+ ft_n 1))
    (if (> (- (Diag.ms) ft_t0) ft_max) (set! ft_max (- (Diag.ms) ft_t0)) #f)
    (if (>= ft_n 240)
        (if (> ft_sum 0)
            {
              (display "[angrybirds] frame_ms avg=")
              (display (Math.to_fixed (/ ft_sum ft_n) 2))
              (display " max=") (display ft_max)
              (display " fps=") (display (Math.to_fixed (/ 120000.0 ft_sum) 1))
              (newline)
              (set! ft_sum 0) (set! ft_n 0) (set! ft_max 0) }
            { (set! ft_sum 0) (set! ft_n 0) (set! ft_max 0) })
        #f)
    0))

;; ============================================================================
;; 启动
;; ============================================================================

(define main
  (lambda ()
    (layout_init)              ;; 分辨率自适应：缩放/偏置/字号（必须在任何绘制之前）
    (init_bodies)
    (init_contacts)
    (init_particles)
    (init_sky)
    (build_level 0)
    (set! last_ts (System.timestamp))
    (EX.install_with draw_all)
    (draw_all)
    (Gfx.refresh)
    (System.set_interval TICK_MS (lambda () (tick)))
    (display "[angrybirds] start") (newline)
    0))

(main)
