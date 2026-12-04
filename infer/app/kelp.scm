;@id=kelp
;@title=发光水草
;@version=2026-12-04
;; ============================================================================
;; 发光水草（kelp）—— 灵机 App：34 条 Verlet 光丝（每条 22 节）在水流里摆动，可用手指搅动
;;
;; 一、物理内核
;;   每条水草是 NN=22 个质点的**位置型 Verlet 链**（布料/绳索模拟的标准做法）：
;;       x' = x + (x − x_prev)·damp + a·dt²
;;     a  = 流场拖拽（低频大弯 + 高频小弯两层正弦，"涡量流"的廉价近似）
;;        + 向上浮力（它就是链的**张力**：浮力越大草越挺、扰动后回得越快）
;;        + 抗弯刚度：一条把节点拉回"根部竖直线"的弱弹簧 −(x−x_root)·KR
;;          （真实水草有刚度，不是无矩绳；没有它被拨一下会一直歪着）
;;        + 逐链相位差 / 逐链增益 / 逐链水流偏置（34 条各摆各的，画面才像一片草
;;          而不是一块板）
;;    damp = e^{−DR·dt}：阻尼写成**每秒速率**（DR=5/s），换帧率时摆动速度不变
;;    （旧的常数 damp=0.86 是按 30fps 调的，换 60fps 会整体慢一半）。
;;
;;  约束：从根向梢**单向**解（只动上端点），把每段长度拉回 L0=9。
;;    单向解对「根固定」的链是精确解（实测残差 ~1.5e-5）；两边各让一半的对称
;;    Gauss–Seidel 反而会破坏刚解好的下一段 —— 实测 6 遍仍留 4% 残差。
;;    修正量必须**同时**写进 x_prev，否则下一拍的 Verlet 会把修正量当成速度吃掉，
;;    链条自己抖起来（这个坑踩过一次）。
;;  两条**数值保护**（也是物理约束）：上端点不许跑到下端点下方很多（浮力把草拉直，
;;    深度折叠是不稳定中间态），节点不许穿过海底。没有它们，被手指一划整条链会翻折
;;    到海底以下、画面直接空掉。
;;
;;  配色：一条链一个颜色，直接在 RGB 里做**三锚点插值**（青 → 蓝紫 → 洋红）。
;;    不用 hsv 是因为蓝紫段在 RGB 里天然偏暗，34 条铺开时中段会"看着发灰"。
;;    亮度沿链向梢部递增，并被应变再次加亮（颜色乘 k ⇒ 绷紧的段更亮）。
;;
;; 二、交互（Touch）
;;   ① **拖动 = 搅棒**：手指是水里的搅棒 —— 把附近节点按**位移**顺着手指运动方向
;;      带走（FVX·DTX），再轻轻径向推开 + 切向卷一下 + 略微上抬。
;;      用位移而不是力：加速度会在 1 秒多的拖动里累积成巨大速度，把整片草按平，
;;      松手后要很久才"展开"回来（看起来像断掉的长条）；位移是自限的。
;;   ② **点按 = 激波**：从触点发出一个**扩张光环**，被环带扫过的节点沿径向被推出去；
;;      光环半径 0→235px（约 0.95s 扫完全屏）并随扩张淡出。涟漪就是这样传播的。
;;   交互的可见反馈：手指下一团柔光、激波是一圈 AA 加色线段拼的软环。
;;
;; 三、画法：为什么水草用 mode 1（按覆盖率不透明混合），以及两个坑
;;   原先用 `Gfx.draw_line_aa`（mode 3 加色）+ 线宽 1.6。加色下**每个接缝都是一个亮点**：
;;   宽线路径（width>1）把线段当成「胶囊」——两端是半径 half_w 的实心半圆帽、且端帽
;;   没有淡出（AA 只沿垂直方向做）；相邻两段在接缝处重叠一个圆盘，两份覆盖率相加
;;   ⇒ 接缝像素精确 **2 倍**亮（探针实测 joint/mid = 2.00），亮到撞 255 削顶就丢色相
;;   变白。每条 21 段 ⇒ 每 9px 一个白点 ⇒ 整根像链条。
;;   改用 mode 1 后 alpha 就是覆盖率：接缝最多合成到"一个满覆盖"（不叠加），铆钉消失；
;;   代价是交叉/重叠处不再加法增亮（画得更"实"）。
;;
;;   两个坑（都在探针里量过，别踩回去）：
;;    ① 粗线路径**不能**配 mode 1：`gfx_draw_line_anti_aliasing` 里算距离时把端点坐标
;;       截断成整数（`int32_t px = x - x1`），近竖直的段会横向错位 1~2px。加法下两段的
;;       晕还能互相糊住，mode 1 就直接露成虚线（实测）。
;;       ⇒ 改走**吴小林路径（w=1.0）**，它是浮点几何、没有截断。
;;    ② 吴小林两个端点各只有 0.5 覆盖率，相邻两段合成 0.75 ⇒ 接缝留 25% 暗缝
;;       （实测 113 vs 150）。⇒ 每段两端各**延伸 0.6px**，让两端帽完全重叠（mode 1
;;       重叠=后者覆盖前者，不叠加）。
;;    体量：并排两笔 1px（第二笔固定横偏 (0.5,0)）。注意**不能**用"按方向算的垂直偏移"：
;;       相邻两段的偏移方向不一致，接缝处会叠成锯齿暗缝（实测又变虚线）；固定横偏
;;       不随方向变化，两段的带子在接缝处是对齐的。

;; 四、性能（本机 wasm/chromium 实测，同机对比）
;;   消融测出**约束松弛**曾是唯一热点（240 节点 / NPASS=3 时 5.63ms 里它占 ~3.8ms）。
;;   三步优化：
;;     ① 单向解一遍即精确 ⇒ NPASS 3→1；
;;     ② **把积分/约束/绘制融进同一次遍历**（单向解只依赖下一端点的最终位置），
;;        省掉一遍全链遍历和 ~8 次列表访问/节点；
;;     ③ 柔光第二笔只在够亮的段上画（下半截很暗，白花钱）。
;;   结果（同时把规模从 240 节点提到 **748 节点** = 34×22）：
;;     改前 5.63ms @30fps（240 节点，加色粗线，接缝是亮点）
;;     改后 ~6.9ms @60fps 节拍（748 节点，mode 1 细线，无接缝），实测 **~50~54fps**
;;     （60fps 上限由浏览器的 rAF/推屏路径决定；拖动时多算交互节点，瞬时 ~7.6~8.3ms）
;;   注：单笔模式（只画一笔 1px）只要 ~5.5ms，但线条太"发丝"；并排两笔换回一点体量。
;;
;; 五、可断言量（诊断行，每 60 拍）
;;   strain   约束解完后的实际段长误差（~1.5e-5，约束成立的证据）
;;   tipspeed 草梢平均位移/拍（静置 ~0.4，搅动 ~2~5）
;;   stir     手指按住的拍数累计（交互是否真的接上了）
;;   nodes    本窗口内落在手指半径内的节点数**峰值**（打印时刻通常已松手，
;;            所以取窗口峰值而不是瞬时值；0 = 这一秒没扰动到任何东西）
;;   ms       每拍实际干活时长
;;
;; 解释器约束（manual.md + doc/AGENTS.md）：算术恒二元（`(+ a b c)` 是编译期错误）；
;; 无 list/let/map/append；局部量在 lambda 体首部一次声明、循环里 set!；cond 子句只容
;; 一个表达式（多句用 {}）；只有 #f 是假；一元取负写 (- 0.0 x)；热路径不写 define；
;; 运行期不造字符串（颜色走全局寄存器）。
;; ============================================================================

(native Gfx)
(native Math)
(native Diag)
(native System)
(native Touch)

(import EX "app/lib/exit.scm")

(define SW (Gfx.width))            ; 320
(define SH (Gfx.height))           ; 240
(define TICK_MS 16)                ; 60fps 节拍（dt 实测，物理与帧率无关）
(define NB 34)                     ; 水草条数
(define NN 22)                     ; 每条节点数（含根）—— 分节越细，弯曲越顺滑
(define L0 9.0)                    ; 段长（px）⇒ 每条约 189px 长（草梢停在 y≈47）
(define DR 5.0)                    ; 阻尼率（1/s）：每帧 damp = e^{−DR·dt}
(define HST (/ 1.0 (- NB 1)))        ; 相邻两条水草的调色位置步长
(define INVN (/ 1.0 (- NN 1)))      ; 1/(NN−1)：热路径里用乘代替除
(define FA 150.0)                  ; 流场加速度幅值（px/s²）
(define FB 360.0)                  ; 浮力加速度（px/s²）：它同时是链的**张力**，
                                   ; 越大草越挺（倾斜 ≈ 水平力/张力），扰动后也回得越快

;; ---- 交互参数 ------------------------------------------------------------
(define FR 56.0)                   ; 手指影响半径（px）
(define FR2I (/ 1.0 (* FR FR)))     ; 1/R²：热路径里用乘法代替除法
;; 手指（位移式搅棒）：下面五个都是「每单位系数 ⇒ 每帧位移」的比例，全部自限
(define DTX 0.004)                 ; 沿手指运动方向携带（FVX≤700 ⇒ ≤2.8px/帧）
(define DTY 0.0016)                ; 竖直只带 40%
(define DPK 0.030)                 ; 径向推开（距手指 56px ⇒ ~1.7px/帧）
(define DSW 0.010)                 ; 切向卷动
(define DUP 0.22)                  ; 上抬（px/帧）
(define KR 9.0)                    ; 抗弯刚度（1/s²）：把节点拉回根部竖直线的弱弹簧
(define PW 20.0)                   ; 激波环半宽（px）
(define PWI (/ 1.0 PW))
(define PRMAX 235.0)               ; 激波最大半径
(define PSPD 250.0)                ; 激波扩张速度（px/s）
(define PACC 1800.0)               ; 激波推力（px/s²）

;; ---- 状态 ----------------------------------------------------------------
(define T 0.0)
(define LASTMS 0)
(define FRAMES 0)
(define TICKS 0)
(define ACC 0.0)
(define STRAIN 0.0)
(define TIPV 0.0)
(define PX '())
(define PY '())
(define OX '())                    ; 上一帧位置（Verlet 的 x_prev）
(define OY '())

;; 手指
(define FT #f)                     ; 本拍是否按住
(define FPV #f)                    ; 上一拍是否按住（判上升沿，避免速度尖峰）
(define FX 0.0)
(define FY 0.0)
(define PFX 0.0)
(define PFY 0.0)
(define FVX 0.0)
(define FVY 0.0)
(define STIR 0)                    ; 按住拍数（诊断累计）
(define NODES 0)                   ; 本窗口内受扰节点数峰值（诊断）
(define NMAX 0)

;; 激波
(define PA 0)                      ; 1 = 有活动激波
(define PX0 0.0)
(define PY0 0.0)
(define PR 0.0)                    ; 当前半径
(define PLO 0.0)                   ; (PR−PW)²
(define PHI 0.0)                   ; (PR+PW)²
(define IACT 0)                    ; 1 = 本拍需要做交互计算

;; ---- 颜色寄存器 ----------------------------------------------------------
(define HR 0.0)
(define HG 0.0)
(define HB 0.0)
(define _h6 0.0)
(define _hi 0.0)
(define _hf 0.0)
(define _p 0.0)
(define _q 0.0)
(define _w 0.0)

(define hsv
  (lambda (h s v)
    (set! _h6 (* (mod (+ h 64.0) 1.0) 6.0))
    (set! _hi (Math.floor _h6))
    (set! _hf (- _h6 _hi))
    (set! _p (* v (- 1.0 s)))
    (set! _q (* v (- 1.0 (* s _hf))))
    (set! _w (* v (- 1.0 (* s (- 1.0 _hf)))))
    (cond ((< _hi 1.0) { (set! HR (* v 255.0)) (set! HG (* _w 255.0)) (set! HB (* _p 255.0)) })
          ((< _hi 2.0) { (set! HR (* _q 255.0)) (set! HG (* v 255.0)) (set! HB (* _p 255.0)) })
          ((< _hi 3.0) { (set! HR (* _p 255.0)) (set! HG (* v 255.0)) (set! HB (* _w 255.0)) })
          ((< _hi 4.0) { (set! HR (* _p 255.0)) (set! HG (* _q 255.0)) (set! HB (* v 255.0)) })
          ((< _hi 5.0) { (set! HR (* _w 255.0)) (set! HG (* _p 255.0)) (set! HB (* v 255.0)) })
          (else       { (set! HR (* v 255.0)) (set! HG (* _p 255.0)) (set! HB (* _q 255.0)) }))))

;; 加色抗锯齿线（mode 3）：给背景波光、激波光环用 —— 加法让重叠处自然发亮
(define seg
  (lambda (x1 y1 x2 y2 w k)
    (Gfx.draw_line_aa x1 y1 x2 y2 w (* HR k) (* HG k) (* HB k))))

;; 水草本体用 **mode 1（按覆盖率不透明混合）**：
;;   加法（mode 3）下，粗线路径两端是半径 half_w 的**实心圆帽且不淡出**，相邻两段在
;;   接缝处重叠一个圆盘 ⇒ 接缝像素收到两份贡献 = 精确 2 倍亮度（实测 joint/mid = 2.00，
;;   亮到撞 255 削顶就变白，于是整根像链条）。
;;   mode 1 的 alpha 就是覆盖率：接缝处两次覆盖最多合成到"一个满覆盖"（不叠加），
;;   铆钉消失；代价是交叉/重叠处不再加法增亮（画得更"实"）。
(define segm
  (lambda (x1 y1 x2 y2 w k)
    (Gfx.draw_line_aa_mode x1 y1 x2 y2 w (* HR k) (* HG k) (* HB k) 1)))

;; ---- 初始化 --------------------------------------------------------------
(define build
  (lambda ()
    (define lx (cons 0 '()))
    (define ly (cons 0 '()))
    (define lox (cons 0 '()))
    (define loy (cons 0 '()))
    (pop lx) (pop ly) (pop lox) (pop loy)
    (define b 0)
    (define n 0)
    (define rx 0.0)
    (define sx 0.0)
    (define sy 0.0)
    (define ry 0.0)
    (while (< b NB) {
      ;; 根部沿一条浅浅起伏的海床铺开（带抖动，避免机械感）
      (set! rx (+ (+ 10.0 (* b (/ 300.0 (- NB 1)))) (* 5.0 (- (Math.random) 0.5))))
      (set! ry (+ (- SH 4.0) (* 3.0 (Math.sin (* b 0.7)))))
      (set! n 0)
      (while (< n NN) {
        (set! sx (+ rx (* 2.0 (- (Math.random) 0.5))))
        (set! sy (- ry (* n L0)))
        (push lx sx)
        (push ly sy)
        (push lox sx)
        (push loy sy)
        (set! n (+ n 1))
      })
      (set! b (+ b 1))
    })
    (set! PX lx) (set! PY ly) (set! OX lox) (set! OY loy)))

;; ---- 背景：只留水面波光（清屏 + 一条被正弦调制的高光带）------------------
(define bg
  (lambda (t)
    (Gfx.clear)
    (hsv 0.52 0.16 1.0)
    (set! _i 0)
    (while (< _i 10) {
      (set! _x (* _i 32.0))
      (set! _y (+ 9.0 (* 3.5 (Math.sin (+ (* _x 0.075) (* t 1.9))))))
      (set! _y2 (+ 9.0 (* 3.5 (Math.sin (+ (* (+ _x 32.0) 0.075) (* t 1.9))))))
      (seg _x _y (+ _x 32.0) _y2 2.2 0.42)
      (set! _i (+ _i 1))
    })))

;; bg 用的寄存器（避免在热路径里 define）
(define _i 0)
(define _x 0.0)
(define _y 0.0)
(define _y2 0.0)

;; ---- 手指 / 激波的状态推进 ----------------------------------------------
(define interact
  (lambda (t dt)
    (define idt 0.0)
    ;; 点按 → 起一个激波（take_press 只被消费一次；EX 退出按钮走宿主的
    ;; 事件级热区，不吃这个调用，所以两者不冲突）
    (if (Touch.take_press)
        { (set! PA 1) (set! PX0 (Touch.x)) (set! PY0 (Touch.y)) (set! PR 0.0) }
        #f)
    ;; 手指电平
    (set! FT (Touch.is_pressed))
    (if FT
        {
          (set! FX (Touch.x))
          (set! FY (Touch.y))
          (if FPV
              {
                (set! idt (/ 1.0 (+ dt 0.0001)))
                (set! FVX (* (- FX PFX) idt))
                (set! FVY (* (- FY PFY) idt))
                ;; 限幅：一帧内的抖动不该变成几百 px/s 的"飓风"
                (if (> FVX 700.0) (set! FVX 700.0) #f)
                (if (< FVX (- 0.0 700.0)) (set! FVX (- 0.0 700.0)) #f)
                (if (> FVY 700.0) (set! FVY 700.0) #f)
                (if (< FVY (- 0.0 700.0)) (set! FVY (- 0.0 700.0)) #f)
              }
              { (set! FVX 0.0) (set! FVY 0.0) })
          (set! PFX FX)
          (set! PFY FY)
          (set! STIR (+ STIR 1))
        }
        #f)
    (set! FPV FT)
    ;; 激波环扩张
    (if (== PA 1)
        {
          (set! PR (+ PR (* PSPD dt)))
          (set! PLO (- PR PW))
          (set! PLO (* PLO PLO))
          (set! PHI (+ PR PW))
          (set! PHI (* PHI PHI))
          (if (> PR PRMAX) (set! PA 0) #f)
        }
        #f)
    (set! IACT 0)
    (if FT (set! IACT 1) #f)
    (if (== PA 1) (set! IACT 1) #f)))

;; ---- 每拍：积分 → 约束（单向一遍，顺带画）→ 交互 → 背景 ----------------
(define draw
  (lambda (t dt)
    (define b 0)
    (define n 0)
    (define i 0)
    (define x 0.0)
    (define y 0.0)
    (define ox 0.0)
    (define oy 0.0)
    (define ax 0.0)
    (define ay 0.0)
    (define nx 0.0)
    (define ny 0.0)
    (define xp 0.0)
    (define yp 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define d 0.0)
    (define fr 0.0)
    (define hf 0.0)
    (define gb 0.0)
    (define bb 0.0)
    (define xr 0.0)
    (define iv 0.0)
    (define ex 0.0)
    (define ey 0.0)
    (define sex 0.0)
    (define sey 0.0)
    (define dt2 0.0)
    (define dmp 0.0)
    (define tv 0.0)
    (define tvx 0.0)
    (define tvy 0.0)
    (define kk 0.0)
    (define ddx 0.0)
    (define ddy 0.0)
    (define rr2 0.0)
    (define f 0.0)
    (define sg 0.0)
    (define srr 0.0)
    (define irr 0.0)
    (define ncnt 0)
    (set! dt2 (* dt dt))
    (set! dmp (Math.exp (* (- 0.0 DR) dt)))
    (bg t)
    (set! ncnt 0)
    ;; ---- ①+② 一遍遍历：积分 → 约束（只动上端）→ 画 ---------------------
    ;; 单向解只依赖「下一端点」的最终位置，因此可以与积分**融进同一次遍历**：
    ;; 省掉一遍全链遍历，以及 8 次列表访问/节点（实测 ~1ms/拍）。
    (set! tv 0.0)
    (set! b 0)
    (while (< b NB) {
      (set! i (* b NN))
      ;; 调色：一条链一次，直接写颜色寄存器 HR/HG/HB（青 → 蓝紫 → 洋红）。
      ;; 不用 hsv 是因为蓝紫段在 RGB 里天然偏暗，34 条铺开时中段会"看着发灰"。
      (set! hf (* b HST))
      (if (< hf 0.5)
          { (set! HR (+ 60.0 (* 120.0 hf)))
            (set! HG (+ 235.0 (* (- 0.0 190.0) hf)))
            (set! HB 255.0) }
          { (set! hf (- (* 2.0 hf) 1.0))
            (set! HR (+ 130.0 (* 125.0 hf)))
            (set! HG (+ 140.0 (* (- 0.0 45.0) hf)))
            (set! HB (+ 255.0 (* (- 0.0 40.0) hf))) })
      (set! gb (* FA (+ 0.35 (* 0.85 (Math.abs (Math.sin (+ (* b 0.9) (* t 0.45))))))))
      (set! bb (* 34.0 (Math.sin (+ (* b 1.7) (* t 0.23)))))   ; 逐链的水流偏置
      (set! xp (get_item PX i))            ; 根节点：链的起点
      (set! yp (get_item PY i))
      (set! xr xp)                         ; 根节点的 x：抗弯弹簧的基准线
      (set! n 1)
      (while (< n NN) {
        (set! i (+ i 1))
        (set! x (get_item PX i))
        (set! y (get_item PY i))
        (set! ox (get_item OX i))
        (set! oy (get_item OY i))
        ;; 流场拖拽（两条低频谱正弦）+ 向上浮力 + 逐链相位差
        ;; 低频（大弯）+ 高频（草身多处小弯）两层流场
        (set! ax (+ (* (+ (Math.sin (+ (* y 0.021) (* t 1.10)))
                          (+ (Math.cos (+ (* x 0.013) (- (* t 0.80) (* b 0.42))))
                             (* 0.85 (Math.sin (+ (* y 0.058) (- (* b 0.29) (* t 1.70)))))))
                        gb)
                     bb))
        (set! ay (- (* (Math.cos (+ (* x 0.017) (+ (* t 0.95) (* b 0.31)))) (* FA 0.6)) FB))
        ;; ---- 交互：手指搅水 / 激波环 ------------------------------------
        (if (== IACT 1)
            {
              (if (== PA 1)
                  {
                    (set! ddx (- x PX0))
                    (set! ddy (- y PY0))
                    (set! rr2 (+ (* ddx ddx) (* ddy ddy)))
                    (if (and (> rr2 PLO) (< rr2 PHI))
                        {
                          (set! srr (Math.sqrt rr2))
                          (set! f (* (- 1.0 (* (Math.abs (- srr PR)) PWI)) PACC))
                          (set! irr (/ 1.0 (+ srr 0.001)))
                          (set! ax (+ ax (* (* ddx irr) f)))
                          (set! ay (+ ay (* (* ddy irr) f)))
                          (set! ay (- ay (* f 0.25)))
                        }
                        #f)
                  }
                  #f)
            }
            #f)
        ;; 抗弯刚度：偏离根节点竖直线越远，回正力越大（真实水草有刚度，不是无矩绳）
        (set! ax (- ax (* (- x xr) KR)))
        ;; Verlet 步
        (set! nx (+ (+ x (* (- x ox) dmp)) (* ax dt2)))
        (set! ny (+ (+ y (* (- y oy) dmp)) (* ay dt2)))
        ;; ---- 手指 = 水里的搅棒：按**位移**把附近的水（和草）带走 -----------------
        ;; 不用力（加速度）：加速度会在一秒多的拖动里累积成巨大速度，把整片草按平；
        ;; 位移是自限的 —— 手指停，节点就跟上停下来。
        (if FT
            {
              (set! ddx (- x FX))
              (set! ddy (- y FY))
              (set! f (- 1.0 (* (+ (* ddx ddx) (* ddy ddy)) FR2I)))
              (if (> f 0.0)
                  {
                    (set! nx (+ nx (* (* FVX f) DTX)))      ; 顺着手指的运动方向带走
                    (set! ny (+ ny (* (* FVY f) DTY)))
                    (set! nx (+ nx (* (* ddx f) DPK)))      ; 轻轻推开
                    (set! nx (- nx (* (* ddy f) DSW)))      ; 切向卷一下
                    (set! ny (+ ny (* (* ddx f) DSW)))
                    (set! ny (- ny (* f DUP)))              ; 略微上抬（不往下压）
                    (set! ncnt (+ ncnt 1))
                  }
                  #f)
            }
            #f)
        ;; 折叠保护：浮力把草拉直，所以「上端点跑到下端点下方很多」是不稳定的中间态，
        ;; 直接钳住（不加这条，被手指扫一下整条链会翻折到海底以下，画面就空了）。
        (if (> ny (+ yp (* 0.05 L0))) (set! ny (+ yp (* 0.05 L0))) #f)
        ;; 地板：节点不许穿过海底
        (if (> ny (- SH 3.0)) (set! ny (- SH 3.0)) #f)
        ;; 约束 (n−1, n)：把段长拉回 L0，只移动上端点（单向解）
        ;; 修正量同时写进 x_prev，否则下一拍 Verlet 会把它当成速度。
        (set! dx (- nx xp))
        (set! dy (- ny yp))
        (set! d (+ (Math.sqrt (+ (* dx dx) (* dy dy))) 0.0001))
        (set! fr (/ (- d L0) d))
        (set! nx (- nx (* dx fr)))
        (set! ny (- ny (* dy fr)))
        (set_item! PX i nx)
        (set_item! PY i ny)
        (set_item! OX i (- x (* dx fr)))
        (set_item! OY i (- y (* dy fr)))
        ;; 画这一段：梢部更亮，被拉伸处更亮（加法混合下加亮即趋白 = "绷紧"）
        (set! kk (+ (+ 0.58 (* 0.42 (* n INVN))) (* 3.0 (Math.abs fr))))
        (if (> kk 1.0) (set! kk 1.0) #f)
        ;; mode 1（覆盖率不透明混合）下画水草本体：
        ;;  · 走 **吴小林路径（w=1.0）**：粗线路径的距离计算把端点坐标截断成整数
        ;;    （graphics.c 的 `int32_t px = x - x1`），近竖直的段会横向错位 1~2px；
        ;;    additive 时两段的晕还能互相糊住，mode 1 就露成虚线（实测截图）。
        ;;  · 吴小林两端点各只有 0.5 覆盖率，相邻两段合成 0.75，会留 25% 的暗缝；
        ;;    所以每段两端各**延伸 0.6px** 让它们完全重叠（mode 1 重叠=取后者，不叠加）。
        (set! iv (/ 1.0 (+ d 0.0001)))
        (set! ex (* dx iv))
        (set! ey (* dy iv))
        (set! sex (* ex 0.6))
        (set! sey (* ey 0.6))
        (segm (- xp sex) (- yp sey) (+ nx sex) (+ ny sey) 1.0 kk)
        ;; 第二笔：**固定的 (0.5,0) 横偏**（不是"垂直偏移"）。垂直偏移要按每段的
        ;; 方向算，相邻两段在接缝处的偏移方向不一致 ⇒ mode 1 下叠成锯齿暗缝（实测
        ;; 出虚线）；固定横偏则不随方向变化，两段的带子在接缝处是对齐的。
        (segm (- (+ xp 0.5) sex) (- yp sey) (+ (+ nx 0.5) sex) (+ ny sey) 1.0 kk)
        (if (== n (- NN 1))
            { (set! tvx (- nx x)) (set! tvy (- ny y))
              (set! tv (+ tv (Math.sqrt (+ (* tvx tvx) (* tvy tvy))))) }
            #f)
        (set! xp nx)
        (set! yp ny)
        (set! n (+ n 1))
      })
      (set! b (+ b 1))
    })
    (set! TIPV (/ tv NB))
    (if (> ncnt NMAX) (set! NMAX ncnt) #f)
    ;; 海底：一条极暗的底边（"水草扎根"这件事有着落）
    (Gfx.fill_rect 0.0 (- SH 4.0) SW 4.0 14.0 30.0 38.0)
    ;; ---- ③ 交互的可见反馈 ------------------------------------------------
    (if (== PA 1)
        {
          (set! kk (* 0.9 (- 1.0 (/ PR PRMAX))))
          (ring PX0 PY0 PR kk)
          (ring PX0 PY0 (* PR 0.88) (* 0.45 kk))
        }
        #f)
    (if FT
        (Gfx.fill_glow_aa_add FX FY 26.0 110.0 210.0 255.0 0.22)
        #f)))


;; 一个会淡出的光环（24 段 AA 加色线；半径/亮度由调用方给）
(define ring
  (lambda (cx cy r kk)
    (define k 0)
    (define a 0.0)
    (define a2 0.0)
    (hsv 0.52 0.35 1.0)
    (set! k 0)
    (while (< k 24) {
      (set! a (* k 0.26179939))
      (set! a2 (+ a 0.26179939))
      (seg (+ cx (* r (Math.cos a))) (+ cy (* r (Math.sin a)))
           (+ cx (* r (Math.cos a2))) (+ cy (* r (Math.sin a2))) 2.0 kk)
      (set! k (+ k 1))
    })))

(define hud
  (lambda ()
    (Gfx.draw_text "发光水草" 6 222 150 255 215)
    (Gfx.draw_text "拖动搅水 · 点按激波" 6 24 84 150 170)))

;; ---- 每拍 ----------------------------------------------------------------
(define tick
  (lambda ()
    (define now 0)
    (define dt 0.0)
    (define w0 0)
    (define b 0)
    (define n 0)
    (define i 0)
    (define ddx 0.0)
    (define ddy 0.0)
    (define dd 0.0)
    (define st 0.0)
    (set! w0 (Diag.ms))
    (set! now w0)
    (set! dt (/ (- now LASTMS) 1000.0))
    (set! LASTMS now)
    (if (> dt 0.2) (set! dt 0.0167) #f)
    (if (< dt 0.0001) (set! dt 0.0167) #f)
    (set! T (+ T dt))
    (interact T dt)
    (EX.check)
    (draw T dt)
    (hud)
    (EX.draw_button)
    (Gfx.refresh)
    (set! TICKS (+ TICKS 1))
    (set! ACC (+ ACC (- (Diag.ms) w0)))
    (set! FRAMES (+ FRAMES 1))
    (if (>= FRAMES 60)
        {
          ;; 应变：约束解完之后的实际段长误差（每秒测一次，不进热路径）
          (set! st 0.0)
          (set! b 0)
          (while (< b NB) {
            (set! i (* b NN))
            (set! n 0)
            (while (< n (- NN 1)) {
              (set! ddx (- (get_item PX (+ i 1)) (get_item PX i)))
              (set! ddy (- (get_item PY (+ i 1)) (get_item PY i)))
              (set! dd (Math.sqrt (+ (* ddx ddx) (* ddy ddy))))
              (set! st (+ st (/ (Math.abs (- dd L0)) L0)))
              (set! i (+ i 1))
              (set! n (+ n 1))
            })
            (set! b (+ b 1))
          })
          (set! STRAIN (/ st (* NB (- NN 1))))
          (display "[fx] kelp strain=") (display STRAIN)
          (display " tipspeed=") (display TIPV)
          (display " stir=") (display STIR)
          (display " nodes=") (display NMAX)
          (display " ms=") (display (/ ACC 60.0))
          (newline)
          (set! FRAMES 0)
          (set! ACC 0.0)
          (set! NMAX 0)
        }
        #f)))

;; ---- 启动 ----------------------------------------------------------------
(define _timer 0)

(EX.install)
(build)
(set! LASTMS (Diag.ms))
(set! T 0.0)
(interact T 0.0167)
(draw T 0.0167)
(hud)
(EX.draw_button)
(Gfx.refresh)
(set! _timer (System.set_interval TICK_MS tick))
