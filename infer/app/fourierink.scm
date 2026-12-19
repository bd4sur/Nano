;@id=fourierink
;@title=傅里叶笔迹
;@version=2026-12-20
;; ============================================================================
;; 傅里叶笔迹（fourierink）—— 灵机应用程序：自动签字机
;;
;; 运行环境：灵机（Animac）Scheme 解释器 + Nano Gfx 本地库 + Touch 本地库
;;
;; 做什么：把一条手写签名看成复平面上的参数曲线 z(t) = x(t) + i·y(t)，做 FFT 得到
;; 一串复系数 c_k；按 |c_k| 从大到小排序后，用 K 条**旋转矢量**（本轮 epicycle）
;;      z(t) ≈ c_0 + Σ_{j<K} c_j · e^{i·2π·f_j·t}
;; 一条接一条地首尾相连，笔尖扫出的轨迹就是原签名——这就是"自动签字机"。
;; K 越大越像，越小越抽象；频谱条与百分比实时显示每个谐波吃掉了多少能量。
;;
;; 分辨率的两个旋钮（"笔画保真"就靠它们）：
;;   · N = 512（FFT 点数）——决定**最多能表示多少细节**：折线的全部谐波是 k=0..N/2
;;     （正频率）+ 其余（负频率），N 越大、能装下的高频分量越多；
;;   · K（可调，1..511）——当前实际用上的矢量条数；因为实信号的一个频率是**一对
;;     共轭矢量**，K 条矢量 ≈ K/2 个频率。本 App 默认 192（≈96 个频率）。
;;   实测（误差 = 相对均方根残差 sqrt(1−已用能量/全部能量)）：
;;     · 平滑签名（弧长 557px）：N=256/K=32（旧默认）2.65% → N=256/K=96（旧满档）1.48%
;;       → N=512/K=192（新默认）1.04% → N=512/K=482 0.25%
;;     · 尖角密集的签名（弧长 1231px）：旧满档 8.58% → 新默认 6.15% → K=482 1.54%
;;   尖角笔画的尾谐波很长，正是"频率分量不够"最伤的地方。
;;
;; 数据流程（写一笔 → 松手 → 自动重算 → 动画重放）：
;;   ① 采样：每拍（25ms）读一次触屏电平，触点移动 ≥2px 就追加一个点（提笔分段记
;;      "跳笔"标记）。触屏只有电平没有事件（见 am_native_Touch.h），所以采样率就是
;;      帧率，25ms 一个点对手写足够。
;;   ② 重采样：沿折线累计弧长，按**等弧长**取 N=512 个点（FFT 要求等间隔；
;;      500px 量级的签名约合 1px 一个点，笔画细节不被采样拖累）。
;;      多笔签名把"提笔移动"的直线段也算进路径里（签字机本来就这么走笔）。
;;   ③ FFT：原地基 2 迭代（DIT + 位反转重排），与 app/lib/fft.scm 同一套蝶形，
;;      只是本 App 需要的是**复指数系数**本身（幅度+初相+带符号频率），不再走
;;      加窗→对数幅度的声谱那条路，所以自建一张 N=512 的旋转因子表。
;;   ④ 选谐波：全部 KM=511 个非直流 bin 按幅度**分档排序**（对数幅度 64 档，
;;      O(N) 而非 O(N²)——精确插入排序在 KM=511 时会吃掉 4 个时间片、卡掉点按），
;;      频率落成带符号整数：0..N/2 取正、其余取 k−N（保证 t 连续时曲线连续）。
;;   ⑤ 动画：t 从 0 走到 1（约 4.6s 一圈，循环）。每拍用 c_0 起步，逐条把矢量
;;      接上去——同时画圆（半径 = |c_j|）与矢量本身，笔尖位置就是重建曲线上的点；
;;      笔尖轨迹累积成金色曲线，与暗蓝色的"原线（重采样结果）"对照。
;;
;; 频谱与谐波贡献：
;;   · 底部频谱条 = bin 1..256 的 |c_k|（幅度 60dB 对数压缩、对最大值归一化），
;;     横轴是**对数频率轴**：低次谐波占的宽度大、高次窄，于是"主导谐波"和长尾
;;     一屏都看得清（线性轴会把 256 根挤成左边缘一团）。
;;     **亮金色 = 当前 K 条矢量里用到的谐波**，暗蓝 = 还没用上。
;;   · 「误差 x.x%」= 相对均方根残差 sqrt(1 − 已用能量/全部能量)。Parseval 保证
;;     Σ|c_k|² 就是信号方差，所以这个数就是"这 K 条矢量平均偏了多少"的诚实度量
;;     （与频谱条的亮/暗是同一份数据）。诊断行里同时打印未开方的能量占比。
;;   · 矢量颜色随幅度变亮（大矢量更亮），一眼能看出谁在主导笔迹。
;;   · 点按频谱条 = 直接把 K 设成该处 bin 的序号（对数轴查边界表），比连按快。
;;
;; 交互（触屏；无实体键盘依赖）：
;;   · 在画框里写任意笔迹（可多笔，逐笔追加；最后一笔松手即重算并重放）
;;   · 底栏「清除」清空所有笔迹；「暂停/继续」冻结动画；「K−」「K＋」每次 ±16 条矢量
;;   · 点按频谱条 → K = 2 × 该处 bin 序号（一个频率 = 一对共轭矢量；右端 ≈511）
;;   · 右上角「退出」/ 硬 A/ESC → 全局退出确认框（app/lib/exit.scm）
;;
;; 解释器约束（manual.md 与 doc/AGENTS.md，逐条遵守）：算术/比较恒二元（多元会静默
;; 丢参污染操作数栈）；无 let/list/append/map；局部变量在 lambda 体首部声明、循环里
;; set!；块内不 define；cond 每子句只接受单个表达式；`'()` 是模块级静态槽，需要可变
;; 空表一律 (cdr '(0)) 现造；只有 #f 是假；索引类浮点由 get_item/set_item! 四舍五入。
;;
;; 诊断行（端到端脚本断言用，只在"重算完/改 K"时打印，不刷屏）：
;;   [fink] fft N=512 pts=<原始采样点> len=<弧长> harmonics=<有效谐波数>
;;   [fink] k=<矢量条数> energy=<能量占比 0..1> rmserr=<相对均方根误差>
;; ============================================================================

(native Gfx)
(native Touch)
(native Math)
(native String)
(native System)

(import EX "app/lib/exit.scm")
(import BTN "app/lib/button.scm")

;; ---- 布局：320×240 设计基准 → 任意分辨率 / 字号 ---------------------------
;; 基准（320×240 + 中号 12px；行高一律问宿主字模，矢量 MiSans 12px 为 16）：
;;   · 顶栏 / 底栏高度 = 1.6 × 中号字体实际行高（行高 15 的预置字模为 24、
;;     行高 16 的矢量字模为 26）；栏内文字按墨迹盒、按钮按矩形在栏内垂直居中；
;;   · 画框占顶栏与信息行之间全部剩余高度；频谱条宽 = 屏宽 − 2×4 设计 px，
;;     高 = 38 设计 px × LK；信息行在频谱条上方 1 行中号字高；
;;   · 底栏四枚按钮等宽，左右留 4 设计 px、按钮间距 6 设计 px，高度占满底栏
;;     上下各留 3 设计 px 后的中间区域并在底栏内垂直居中。
;; 两类比例分工：厚度/控件量跟 LK = min(max(SC, KS), SY)（SC=min(W/320,H/240)，
;; KS=中号px/12）；竖向行距量跟字体实际行高/墨高。字号取宿主语义中号
;; (Gfx.font_role_px 1)，极端放不下时逐 px 收小（下限 8）。
(define DW 320.0)
(define DH 240.0)
(define SW 320)
(define SH 240)
(define SX 1.0)
(define SY 1.0)
(define SC 1.0)
(define KS 1.0)
(define LK 1.0)
(define PMW 12)
(define PM 12)
(define LH 15)
(define IH 11)
(define BAR_H 24)
(define TOP_H 24)
(define BOT_H 24)
(define BOT_Y 216)
(define CAN_TOP 24)
(define CAN_H 133)
(define CAN_B 157)
(define INFO_Y 159)
(define SPEC_X0 4)
(define SPEC_TOP 175)
(define SPEC_B 213)
(define SPEC_H 38)
(define SPEC_W 312)
(define BTN_Y 219)
(define BTN_H 18)
(define BTN_X0 4)
(define BTN_GAP 6)
(define BTN_W 72)
(define BTN_M 3)
(define TITLE_X 6)
(define TITLE_Y 6)
(define STAT_X 202)
(define STAT_Y 6)
(define TICK_MS 25)

;; ---- 版面小工具 -----------------------------------------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* (* 1.0 n) LK))))))
(define tw (lambda (s) (Gfx.text_width_px PM s)))
(define line_h_of
  (lambda (px fb)
    {
      (define fi (Gfx.font_info_px px))
      (if (list? fi) (max2 1 (rnd (get_item fi 2))) fb)
    }))
(define ink_h_of
  (lambda (px fb)
    {
      (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; U+4E2D「中」
      (if (list? gm) (max2 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) fb)
    }))
;; 在 [y, y+h) 内按墨迹盒垂直居中 → draw_text_px 要的墨迹顶
(define vcen (lambda (y h) (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))

;; ---- 算法参数 ------------------------------------------------------------
;; N 决定"最多能表示多少细节"：N 点采样能精确表示折线的全部谐波（k=0..N/2 为正频率、
;; 其余为负频率），所以 N 越大、可用的频率分量越多。KM 是实际保留/可调用的谐波条数
;; （= N/2，即全部正频率 + 拐点处的高次谐波），笔画保真度就取决于 K 能开多大。
(define N 512)                   ; FFT 点数（2 的幂）
;; 保留**全部**非直流 bin（N-1 个）。实信号的频谱共轭对称（|c_k| = |c_{N-k}|），
;; 一个"频率"由一对共轭矢量表示，所以 K 条矢量 ≈ K/2 个频率；KM=N-1 才能让 K 开到
;; 511（= 255 个频率对 + Nyquist），把拐点处的高次谐波也装得下。
(define KM 511)                  ; 最多保留/可用的谐波条数（= N-1）
(define NBIN 256)                ; 频谱显示的 bin 数（1..256，跳过直流）
(define LOGK0 6.0)               ; 频谱横轴为**对数频率轴**：bin 1..256 按
                                 ; ln(1+(k-1)/LOGK0) 铺开（低次谐波不挤在左边缘）
(define PERIOD_MS 4600.0)        ; 扫完一圈的毫秒数
(define TAU 6.283185307179586)
(define LN10 2.302585092994046)
(define KSTEP 16)                ; 「K-」「K+」每次增减的矢量条数

;; ---- 小工具 --------------------------------------------------------------
;; 可变空表一律现造（'() 是模块级静态槽，就地 push 不安全）
(define elist (lambda () (cdr '(0))))

;; 造一个 n 元的列表（全部填 x）
(define mkzeros
  (lambda (n x)
    (define l (elist))
    (define i 0)
    (while (< i n)
      { (push l x) (set! i (+ i 1)) })
    l))

;; ---- 状态 ----------------------------------------------------------------
;; MODE: 0=空（只显示提示）/ 1=正在写一笔 / 2=动画重放
(define MODE 0)
(define PLAY 1)                  ; 动画是否在走
(define DIRTY 0)                 ; 下一拍需要整屏重绘
(define K 192)                   ; 当前旋转矢量条数（≈96 个频率对）
(define NKEEP 0)                 ; 有效谐波数（= 可调 K 的上限）
(define T 0.0)                   ; 动画参数 [0,1)
(define DCX 160.0)               ; 质心（c_0）
(define DCY 82.0)
(define MAGMAX 0.0)              ; 频谱归一化用
(define AMAX 1.0)                ; 矢量亮度归一化用
(define ETOTAL 0.0)              ; 全部谐波能量
(define EFRAC 0.0)               ; 已用谐波能量占比
(define ERR 0.0)                 ; 相对均方根残差 sqrt(1-EFRAC)
(define TICKS 0)

;; 已提交的笔迹（PX/PY 点序列；PJ=1 表示"本点与前一点之间是提笔移动"）
(define PX (elist))
(define PY (elist))
(define PJ (elist))

;; 正在写的一笔（松手时长度够才提交）
(define TSX (elist))
(define TSY (elist))
(define SLX 0.0)
(define SLY 0.0)
(define SLEN 0.0)
(define PREVDOWN 0)

;; 笔尖轨迹（每圈清空）
(define TLX (elist))
(define TLY (elist))
(define TLN 0)

;; 状态文本（只在变化时重建，避免每拍造短串）
(define STR_K "K=192")
(define STR_ERR "误差 --")

;; ---- FFT / 分析用的定长表（启动时分配，之后原地改写）---------------------
(define RE (elist))              ; N：实部（也是重采样的 x）
(define IM (elist))              ; N：虚部（重采样的 y）
(define MAG (elist))             ; N：|c_k|
(define INC (elist))             ; N：该 bin 是否已被当前 K 条矢量使用
(define BINX (elist))            ; NBIN+2：频谱条各 bin 的左边界像素（对数频率轴）
(define BREV (elist))            ; N：位反转表
(define TWR (elist))             ; N/2：旋转因子实部
(define TWI (elist))             ; N/2：旋转因子虚部
(define TRX (elist))             ; N：重采样后的原线（画"底图"用）
(define TRY (elist))
(define AMP (elist))             ; KM：按幅度降序的振幅 |c_j|
(define PHS (elist))             ; KM：初相
(define FRQ (elist))             ; KM：带符号频率
(define TOPI (elist))            ; KM：按幅度降序排好的 bin 序号
(define BUC (elist))             ; NBM：分档桶（每档一个 bin 序号列表）

;; ---- 按钮 ----------------------------------------------------------------
(define b_clear (BTN.make "清除" 4 BTN_Y 74 BTN_H))
(define b_play (BTN.make "暂停" 84 BTN_Y 74 BTN_H))
(define b_kd (BTN.make "K-" 164 BTN_Y 74 BTN_H))
(define b_ku (BTN.make "K+" 244 BTN_Y 74 BTN_H))

(define style_btn
  (lambda (b x y w h)
    {
      (BTN.set_rect b x y w h)
      (BTN.set_font b (+ 512 PM))       ; 显式 px 字号，不跟宿主字模单例
      (BTN.set_radius b (u 6))
      #t
    }))
(define style_buttons
  (lambda ()
    (define x1 0)
    (define x2 0)
    (define x3 0)
    (set! x1 (+ (+ BTN_X0 BTN_W) BTN_GAP))
    (set! x2 (+ (+ x1 BTN_W) BTN_GAP))
    (set! x3 (+ (+ x2 BTN_W) BTN_GAP))
    (style_btn b_clear BTN_X0 BTN_Y BTN_W BTN_H)
    (style_btn b_play x1 BTN_Y BTN_W BTN_H)
    (style_btn b_kd x2 BTN_Y BTN_W BTN_H)
    (style_btn b_ku x3 BTN_Y BTN_W BTN_H)
    #t))

;; ---- 位反转（位数 = log2(N)，启动时算出来）------------------------------
(define bitrev
  (lambda (v bits)
    (define r 0)
    (define i 0)
    (while (< i bits)
      {
        (set! r (* r 2))
        (if (== 0 (Math.bit_and v 1)) #f (set! r (+ r 1)))
        (set! v (Math.bit_ashr v 1))
        (set! i (+ i 1))
      })
    r))

;; ---- 原地基 2 迭代 FFT（DIT，先位反转重排）------------------------------
(define fft_run
  (lambda ()
    (define i 0)
    (define j 0)
    (define tmp 0.0)
    (define len 2)
    (define half 1)
    (define step 1)
    (define blk 0)
    (define kk 0)
    (define tw 0)
    (define wr 0.0)
    (define wi 0.0)
    (define p 0)
    (define q 0)
    (define ar 0.0)
    (define ai 0.0)
    (define br 0.0)
    (define bi 0.0)
    (define t1 0.0)
    (define t2 0.0)
    ;; 1) 位反转重排（每对只换一次）
    (set! i 0)
    (while (< i N)
      {
        (set! j (get_item BREV i))
        (if (> j i)
            {
              (set! tmp (get_item RE i)) (set_item! RE i (get_item RE j)) (set_item! RE j tmp)
              (set! tmp (get_item IM i)) (set_item! IM i (get_item IM j)) (set_item! IM j tmp)
            }
            #f)
        (set! i (+ i 1))
      })
    ;; 2) 蝶形：长度 2,4,8,...,N
    (set! len 2)
    (while (<= len N)
      {
        (set! half (Math.floor (/ len 2)))
        (set! step (Math.floor (/ N len)))
        (set! blk 0)
        (while (< blk N)
          {
            (set! kk 0)
            (while (< kk half)
              {
                (set! tw (* kk step))
                (set! wr (get_item TWR tw))
                (set! wi (get_item TWI tw))
                (set! p (+ blk kk))
                (set! q (+ (+ blk kk) half))
                (set! br (get_item RE q))
                (set! bi (get_item IM q))
                (set! t1 (- (* br wr) (* bi wi)))
                (set! t2 (+ (* br wi) (* bi wr)))
                (set! ar (get_item RE p))
                (set! ai (get_item IM p))
                (set_item! RE q (- ar t1))
                (set_item! IM q (- ai t2))
                (set_item! RE p (+ ar t1))
                (set_item! IM p (+ ai t2))
                (set! kk (+ kk 1))
              })
            (set! blk (+ blk len))
          })
        (set! len (* len 2))
      })
    #t))

;; ---- 按幅度分档排序（对数幅度 64 档，O(N) 不排序）------------------------
;; 为什么不精确排序：KM = N-1（511）时"插入有序表"退化成 O(N²)——511²/2 次搬移，实测
;; 要吃掉 4 个以上时间片（一笔写完卡 4~6 帧，连刚落笔后的第一次点按都会被吞掉）。
;; 分档排序只做一次 log + 一次 push：同档内幅度差 <11%（矢量链顺序、配色、频谱着色
;; 都看不出差别），成本 O(N)，全程在一个时间片内。
(define NBM 64)                  ; 档数（对数幅度）
(define rank_bins
  (lambda ()
    (define k 1)
    (define m 0.0)
    (define u 0.0)
    (define b 0)
    (define i 0)
    (define lst (elist))
    ;; 清桶
    (set! i 0)
    (while (< i NBM)
      { (set_item! BUC i (elist)) (set! i (+ i 1)) })
    ;; 分档：u 与频谱条的高度用同一个 60dB 对数映射
    (set! k 1)
    (while (< k N)
      {
        (set! m (get_item MAG k))
        (if (> m 0.0)
            {
              (set! u (/ (Math.log (+ 1.0 (* 999.0 (/ m MAGMAX)))) (* 3.0 LN10)))
              (set! b (Math.floor (* u NBM)))
              (if (>= b NBM) (set! b (- NBM 1)) #f)
              (if (< b 0) (set! b 0) #f)
              (push (get_item BUC b) k)
            }
            #f)
        (set! k (+ k 1))
      })
    ;; 从高档到低档拼成降序表（同档内按 bin 序，无所谓）
    (set! NKEEP 0)
    (set! i (- NBM 1))
    (while (>= i 0)
      {
        (set! lst (get_item BUC i))
        (set! k 0)
        (while (< k (length lst))
          {
            (set_item! TOPI NKEEP (get_item lst k))
            (set! NKEEP (+ NKEEP 1))
            (set! k (+ k 1))
          })
        (set! i (- i 1))
      })
    #t))

;; ---- 扫描/重采样/FFT/选谐波：一笔写完就重算一次 -------------------------
(define analyze
  (lambda ()
    (define n 0)
    (define i 0)
    (define j 0)
    (define jmax 0)
    (define dx 0.0)
    (define dy 0.0)
    (define d 0.0)
    (define acc 0.0)
    (define total 0.0)
    (define cl (elist))
    (define s 0.0)
    (define seg0 0.0)
    (define seg1 0.0)
    (define u 0.0)
    (define x0 0.0)
    (define y0 0.0)
    (define x1 0.0)
    (define y1 0.0)
    (define xv 0.0)
    (define yv 0.0)
    (define kk 0)
    (define k2 0)
    (define m 0.0)
    (define etot 0.0)
    (set! n (length PX))
    (if (< n 2)
        #f
        {
          ;; ① 累计弧长（把提笔移动也算进去：签字机本来就要空走这一笔）
          (push cl 0.0)
          (set! acc 0.0)
          (set! i 1)
          (while (< i n)
            {
              (set! dx (- (get_item PX i) (get_item PX (- i 1))))
              (set! dy (- (get_item PY i) (get_item PY (- i 1))))
              (set! d (Math.sqrt (+ (* dx dx) (* dy dy))))
              (set! acc (+ acc d))
              (push cl acc)
              (set! i (+ i 1))
            })
          (set! total acc)
          (if (< total 2.0)
              #f
              {
                ;; ② 等弧长重采样到 N 点（j 单调前进，整体 O(n+N)）
                (set! j 0)
                (set! jmax (- n 2))
                (set! i 0)
                (while (< i N)
                  {
                    (set! s (* total (/ i N)))
                    (while (and (< j jmax) (<= (get_item cl (+ j 1)) s))
                      (set! j (+ j 1)))
                    (set! seg0 (get_item cl j))
                    (set! seg1 (get_item cl (+ j 1)))
                    (set! u 0.0)
                    (if (> (- seg1 seg0) 0.0001)
                        (set! u (/ (- s seg0) (- seg1 seg0)))
                        #f)
                    (set! x0 (get_item PX j))
                    (set! y0 (get_item PY j))
                    (set! x1 (get_item PX (+ j 1)))
                    (set! y1 (get_item PY (+ j 1)))
                    (set! xv (+ x0 (* u (- x1 x0))))
                    (set! yv (+ y0 (* u (- y1 y0))))
                    (set_item! RE i xv)
                    (set_item! IM i yv)
                    (set_item! TRX i xv)
                    (set_item! TRY i yv)
                    (set! i (+ i 1))
                  })
                ;; ③ FFT
                (fft_run)
                ;; ④ 质心（c_0）与幅度谱 |c_k| = |X_k| / N
                (set! DCX (/ (get_item RE 0) N))
                (set! DCY (/ (get_item IM 0) N))
                (set! etot 0.0)
                (set! MAGMAX 0.0)
                (set_item! MAG 0 0.0)
                (set! kk 1)
                (while (< kk N)
                  {
                    (set! m (Math.sqrt (+ (* (get_item RE kk) (get_item RE kk))
                                          (* (get_item IM kk) (get_item IM kk)))))
                    (set! m (/ m N))
                    (set_item! MAG kk m)
                    (set! etot (+ etot (* m m)))
                    (if (> m MAGMAX) (set! MAGMAX m) #f)
                    (set! kk (+ kk 1))
                  })
                (set! ETOTAL etot)
                ;; ⑤ 按幅度分档排序（降序，近似但成本 O(N)）
                (rank_bins)
                ;; ⑥ 派生振幅/初相/带符号频率（k>N/2 视为负频率 k-N，曲线才连续）
                (set! kk 0)
                (set! AMAX 0.0)
                (while (< kk NKEEP)
                  {
                    (set! k2 (get_item TOPI kk))
                    (set! m (get_item MAG k2))
                    (set_item! AMP kk m)
                    (set_item! PHS kk (Math.atan2 (get_item IM k2) (get_item RE k2)))
                    (if (<= k2 (Math.floor (/ N 2)))
                        (set_item! FRQ kk k2)
                        (set_item! FRQ kk (- k2 N)))
                    (if (> m AMAX) (set! AMAX m) #f)
                    (set! kk (+ kk 1))
                  })
                (if (< AMAX 0.0001) (set! AMAX 0.0001) #f)
                (if (< K 1) (set! K 1) #f)
                (if (> K NKEEP) (set! K NKEEP) #f)
                (set! T 0.0)
                (set! TLX (elist))
                (set! TLY (elist))
                (set! TLN 0)
                (update_inc)
                (set! DIRTY 1)
                (display "[fink] fft N=") (display N)
                (display " pts=") (display n)
                (display " len=") (display (Math.round total))
                (display " harmonics=") (display NKEEP)
                (display " maxamp=") (display (/ AMAX 1.0))
                (newline)
              })
        })))

;; ---- K / 能量占比 / 状态文本 --------------------------------------------
;; 百分比文本（一位小数）。
;; 不用 (Math.to_fixed x 1)：它返回的浮点 4.1 二进制下是 4.0999999…，atom_to_string
;; 按 %g 打出来会变成 "4.09999"。这里改成先把"千分位整数"取整、再手工拼 "整数.十分位"。
(define pct_str
  (lambda (x)
    (define v 0)
    (define ip 0.0)
    (define fp 0.0)
    (set! v (Math.round (* 1000.0 x)))
    (set! ip (Math.floor (/ v 10.0)))
    (set! fp (- v (* ip 10.0)))
    (String.concat (String.atom_to_string ip)
                   (String.concat "." (String.atom_to_string fp)))))

(define update_inc
  (lambda ()
    (define i 0)
    (define j 0)
    (define kk 0)
    (define lim 0)
    (define e 0.0)
    (define a 0.0)
    ;; 频谱条着色标记
    (set! i 0)
    (while (< i N)
      { (set_item! INC i 0) (set! i (+ i 1)) })
    ;; 用到的前 K 条谐波（= 幅度最大的 K 个）
    (set! lim (if (> K NKEEP) NKEEP K))
    (set! j 0)
    (set! e 0.0)
    (while (< j lim)
      {
        (set! kk (get_item TOPI j))
        (if (>= kk 0) (set_item! INC kk 1) #f)
        (set! a (get_item AMP j))
        (set! e (+ e (* a a)))
        (set! j (+ j 1))
      })
    (set! EFRAC 0.0)
    (if (> ETOTAL 0.0) (set! EFRAC (/ e ETOTAL)) #f)
    ;; 页眉右上：K=已用/可用（可用 = 有效谐波数；没有笔迹时只显示 K）
    (if (> NKEEP 0)
        (set! STR_K (String.concat "K="
                     (String.concat (String.atom_to_string K)
                       (String.concat "/" (String.atom_to_string NKEEP)))))
        (set! STR_K (String.concat "K=" (String.atom_to_string K))))
    ;; 「误差」= 相对均方根残差 sqrt(1 − 已用能量/全部能量)：K 条矢量还原不出来的
    ;; 那部分能量的开方，读作"平均偏了多少"（0 = 完全重合）
    (set! ERR 1.0)
    (if (> ETOTAL 0.0) (set! ERR (Math.sqrt (- 1.0 EFRAC))) #f)
    (if (> ETOTAL 0.0)
        (set! STR_ERR (String.concat "误差 " (String.concat (pct_str ERR) "%")))
        (set! STR_ERR "误差 --"))
    (set! DIRTY 1)
    (display "[fink] k=") (display K) (display " energy=") (display EFRAC)
    (display " rmserr=") (display ERR) (newline)
    #t))

;; ---- 笔迹状态操作 --------------------------------------------------------

;; 把"正在写的一笔"并入已提交路径（第一点若是接着旧路径就标提笔跳段）
(define commit_stroke
  (lambda ()
    (define n (length TSX))
    (define i 0)
    (define had 0)
    (if (> (length PX) 0) (set! had 1) #f)
    (while (< i n)
      {
        (push PX (get_item TSX i))
        (push PY (get_item TSY i))
        (if (and (== i 0) (== had 1))
            (push PJ 1)
            (push PJ 0))
        (set! i (+ i 1))
      })
    (set! TSX (elist))
    (set! TSY (elist))
    #t))

(define do_clear
  (lambda ()
    {
      (set! PX (elist))
      (set! PY (elist))
      (set! PJ (elist))
      (set! TSX (elist))
      (set! TSY (elist))
      (set! TLX (elist))
      (set! TLY (elist))
      (set! TLN 0)
      (set! MODE 0)
      (set! NKEEP 0)
      (set! MAGMAX 0.0)
      (set! T 0.0)
      (set! EFRAC 0.0)
      (set! ERR 0.0)
      (set! STR_ERR "误差 --")
      (set! DIRTY 1)
      (update_inc)
    }))

(define do_toggle
  (lambda ()
    {
      (set! PLAY (if (== PLAY 1) 0 1))
      (if (== PLAY 1)
          (BTN.set_label b_play "暂停")
          (BTN.set_label b_play "继续"))
      (set! DIRTY 1)
    }))

(define do_k
  (lambda (delta)
    (define nk 0)
    (set! nk (+ K delta))
    (if (< nk 1) (set! nk 1) #f)
    (if (> nk KM) (set! nk KM) #f)
    (if (> nk NKEEP) (set! nk NKEEP) #f)
    (if (< nk 1) (set! nk 1) #f)
    (set! K nk)
    (update_inc)))

;; 点按频谱条：谐波数 = 2 × 该处的 bin 序号。
;; 为什么乘 2：频谱条画的是**正频率半边**（bin 1..256），而实信号的一个频率在矢量链里
;; 是**一对共轭矢量**（k 与 N−k 幅度相同）；按幅度降序取前 2b 条，恰好就是"最强的 b 个
;; 频率对"，所以"点第 b 根 → 用 b 个频率（2b 条矢量）"既直观又精确。
(define pick_k
  (lambda (px)
    (define bi 1)
    (define k 1)
    (while (< k NBIN)
      {
        (if (and (>= px (get_item BINX k)) (< px (get_item BINX (+ k 1))))
            (set! bi (* 2 k))
            #f)
        (set! k (+ k 1))
      })
    ;; 钳到 1..NKEEP（px 恰在 BINX[1]=SPEC_X0 时上面已命中 bin 1 → K=2）
    (if (> bi NKEEP) (set! bi NKEEP) #f)
    (if (< bi 1) (set! bi 1) #f)
    (set! K bi)
    (update_inc)))

;; ---- 触屏：画框内写字 / 频谱条选区 --------------------------------------
(define inside_canvas
  (lambda (px py)
    (and (and (>= px 0) (<= px (- SW 1)))
         (and (>= py CAN_TOP) (< py CAN_B)))))

(define inside_spec
  (lambda (px py)
    (and (and (>= px SPEC_X0) (< px (+ SPEC_X0 SPEC_W)))
         (and (>= py SPEC_TOP) (< py SPEC_B)))))

(define on_press
  (lambda (px py)
    (if (inside_canvas px py)
        {
          (set! MODE 1)
          (set! TSX (elist))
          (set! TSY (elist))
          (push TSX px)
          (push TSY py)
          (set! SLX px)
          (set! SLY py)
          (set! SLEN 0.0)
          (set! DIRTY 1)
        }
        (if (and (inside_spec px py) (> NKEEP 0))
            (pick_k px)
            #f))))

(define on_release
  (lambda ()
    (define n 0)
    (if (== MODE 1)
        {
          (set! n (length TSX))
          (if (and (>= n 5) (>= SLEN 18.0))
              {
                (commit_stroke)
                (analyze)
                (set! MODE 2)
              }
              (set! MODE (if (> (length PX) 0) 2 0)))
          (set! DIRTY 1)
        }
        #f)))

(define sample_input
  (lambda ()
    ;; 注意：Touch.is_pressed 是**布尔值**（#t/#f），不是 1/0 —— 用真值判定，
    ;; 写 (== p 1) 会恒假（本 App 第一版就踩了这个坑：手指怎么画都没反应）。
    (define p (Touch.is_pressed))
    (define px (Touch.x))
    (define py (Touch.y))
    (define dx 0.0)
    (define dy 0.0)
    (define d 0.0)
    (if (and p (== PREVDOWN 0))
        (on_press px py)
        #f)
    (if (and p (== PREVDOWN 1) (== MODE 1))
        {
          (set! dx (- px SLX))
          (set! dy (- py SLY))
          (set! d (Math.sqrt (+ (* dx dx) (* dy dy))))
          (if (>= d 2.0)
              {
                (push TSX px)
                (push TSY py)
                (set! SLEN (+ SLEN d))
                ;; 只画在画框内：页眉/频谱/按钮是上一拍画的，墨迹不能压上去
                (Gfx.set_clip 0 CAN_TOP SW CAN_H)
                (Gfx.draw_line_aa_mode SLX SLY px py 3.0 255 226 160 1)
                (Gfx.reset_clip)
                (set! SLX px)
                (set! SLY py)
              }
              #f)
        }
        #f)
    (if (and (not p) (== PREVDOWN 1))
        (on_release)
        #f)
    (set! PREVDOWN (if p 1 0))
    #t))

;; ---- 绘制 ----------------------------------------------------------------

;; 已提交笔迹的"底稿"（暗蓝；提笔跳段更暗）
(define draw_ghost
  (lambda ()
    (define n (length PX))
    (define i 1)
    (while (< i n)
      {
        (if (== (get_item PJ i) 1)
            (Gfx.draw_line (get_item PX (- i 1)) (get_item PY (- i 1))
                           (get_item PX i) (get_item PY i) 40 52 70)
            (Gfx.draw_line (get_item PX (- i 1)) (get_item PY (- i 1))
                           (get_item PX i) (get_item PY i) 62 92 128))
        (set! i (+ i 1))
      })
    #t))

;; 正在写的这一笔（暖白墨水；实时增量绘制，另在整屏重绘时补画）
(define draw_temp
  (lambda ()
    (define n (length TSX))
    (define i 1)
    (while (< i n)
      {
        (Gfx.draw_line_aa_mode (get_item TSX (- i 1)) (get_item TSY (- i 1))
                               (get_item TSX i) (get_item TSY i) 3.0 255 226 160 1)
        (set! i (+ i 1))
      })
    (if (> n 0)
        (Gfx.fill_dot_aa (get_item TSX (- n 1)) (get_item TSY (- n 1)) 1.8 255 236 190)
        #f)
    #t))

(define draw_hint
  (lambda ()
    {
      ;; 没有触屏的设备（tty 键盘/无 HID 的板子）也不能给一句"用手指写"了事
      (Gfx.draw_text_centered_px PM
                              (if (Touch.is_available)
                                  "用手指在框内写下签名"
                                  "此设备没有触屏，无法书写")
                              (Math.floor (/ (+ 0.0 SW) 2.0))
                              (+ CAN_TOP (Math.floor (* (* 1.0 CAN_H) (/ 58.0 128.0))))
                              130 152 184 1)
      (Gfx.draw_text_centered_px PM "松手即做 FFT，用旋转矢量重建"
                              (Math.floor (/ (+ 0.0 SW) 2.0))
                              (+ CAN_TOP (Math.floor (* (* 1.0 CAN_H) (/ 80.0 128.0))))
                              96 114 144 1)
      (Gfx.draw_text_centered_px PM "矢量越多越像 · 频谱条可点"
                              (Math.floor (/ (+ 0.0 SW) 2.0))
                              (+ CAN_TOP (Math.floor (* (* 1.0 CAN_H) (/ 100.0 128.0))))
                              74 92 120 1)
    }))

;; 旋转矢量链 + 笔尖轨迹（重建动画）
(define draw_anim
  (lambda ()
    (define j 0)
    (define lim 0)
    (define a 0.0)
    (define ang 0.0)
    (define cx DCX)
    (define cy DCY)
    (define nx 0.0)
    (define ny 0.0)
    (define u 0.0)
    (define rr 0)
    (define gg 0)
    (define bb 0)
    ;; ① 原线（重采样后的目标折线）：暗蓝底稿
    (set! j 0)
    (while (< j (- N 1))
      {
        (Gfx.draw_line (get_item TRX j) (get_item TRY j)
                       (get_item TRX (+ j 1)) (get_item TRY (+ j 1))
                       36 54 82)
        (set! j (+ j 1))
      })
    ;; ② 旋转矢量：从质心 c_0 出发逐条首尾相连
    (set! lim (if (> K NKEEP) NKEEP K))
    (set! j 0)
    (while (< j lim)
      {
        (set! a (get_item AMP j))
        (set! ang (+ (* TAU (* (get_item FRQ j) T)) (get_item PHS j)))
        (set! nx (+ cx (* a (Math.cos ang))))
        (set! ny (+ cy (* a (Math.sin ang))))
        (if (> a 0.6)
            {
              (set! u (Math.sqrt (/ a AMAX)))
              (set! rr (Math.floor (+ 110.0 (* 145.0 u))))
              (set! gg (Math.floor (+ 150.0 (* 76.0 u))))
              (set! bb (Math.floor (- 214.0 (* 124.0 u))))
              (if (> a 3.0) (Gfx.draw_circle cx cy a 32 46 72) #f)
              (Gfx.draw_line_aa_mode cx cy nx ny 1.0 rr gg bb 1)
            }
            #f)
        (set! cx nx)
        (set! cy ny)
        (set! j (+ j 1))
      })
    ;; ③ 笔尖轨迹（金色）：本圈已扫过的重建曲线
    (if (== PLAY 1)
        {
          (push TLX cx)
          (push TLY cy)
          (set! TLN (+ TLN 1))
        }
        #f)
    (set! j 1)
    (while (< j TLN)
      {
        (Gfx.draw_line_aa_mode (get_item TLX (- j 1)) (get_item TLY (- j 1))
                               (get_item TLX j) (get_item TLY j) 3.0 255 196 96 1)
        (set! j (+ j 1))
      })
    (Gfx.fill_dot_aa cx cy 2.6 255 240 190)
    #t))

;; 频谱条 + 说明行（右侧「误差」= 未还原能量的开方，Parseval）
(define draw_spec
  (lambda ()
    (define k 0)
    (define m 0.0)
    (define h 0)
    (define px 0)
    (define bw 1)
    (define sv 0.0)
    (define rr 0)
    (define gg 0)
    (define bb 0)
    (Gfx.fill_rect SPEC_X0 SPEC_TOP SPEC_W (- SPEC_B SPEC_TOP) 12 16 26)
    (Gfx.fill_rect SPEC_X0 SPEC_B SPEC_W 1 44 58 84)
    (if (> MAGMAX 0.0)
        {
          (set! k 1)
          (while (< k NBIN)
            {
              (set! m (get_item MAG k))
              ;; 幅度：60dB 对数压缩（1 ~ 1/1000 满幅都能看见一根）
              (set! sv (/ (Math.log (+ 1.0 (* 999.0 (/ m MAGMAX)))) (* 3.0 LN10)))
              (set! h (Math.floor (* SPEC_H sv)))
              ;; 横轴：对数频率轴，条宽 = 相邻 bin 边界之差（低次谐波宽、高次窄）
              (set! px (get_item BINX k))
              (set! bw (- (get_item BINX (+ k 1)) px))
              (if (> bw 1) (set! bw (- bw 1)) (set! bw 1))
              (if (> h 0)
                  {
                    (if (== (get_item INC k) 1)
                        { (set! rr 255) (set! gg 198) (set! bb 96) }
                        { (set! rr 44) (set! gg 62) (set! bb 92) })
                    (Gfx.fill_rect px (- SPEC_B h) bw h rr gg bb)
                  }
                  #f)
              (set! k (+ k 1))
            })
        }
        #f)
    (Gfx.draw_text_px PM "频谱 |c_k| 对数轴 1..256" SPEC_X0 INFO_Y 96 116 148)
    (Gfx.draw_text_px PM STR_ERR
                       (- (+ SPEC_X0 SPEC_W) (rnd (tw STR_ERR)))
                       INFO_Y 255 198 96)
    #t))

(define draw_buttons
  (lambda ()
    {
      (BTN.draw_state b_clear (BTN.armed b_clear))
      (BTN.draw_state b_play (BTN.armed b_play))
      (BTN.draw_state b_kd (BTN.armed b_kd))
      (BTN.draw_state b_ku (BTN.armed b_ku))
    }))

(define draw_top
  (lambda ()
    {
      (Gfx.draw_text_px PM "傅里叶笔迹" TITLE_X TITLE_Y 150 255 215)
      ;; 右上角「退出」按钮左侧，与标题同一垂直中线
      (set! STAT_X (- (- (rnd (EX.bx)) (u 5)) (rnd (tw STR_K))))
      (if (< STAT_X (+ (+ TITLE_X (rnd (tw "傅里叶笔迹"))) (u 4)))
          (set! STAT_X (+ (+ TITLE_X (rnd (tw "傅里叶笔迹"))) (u 4)))
          #f)
      (Gfx.draw_text_px PM STR_K STAT_X STAT_Y 190 210 235)
      #t}))

(define draw_all
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW SH 10 12 20)
      (Gfx.fill_rect 0 0 SW TOP_H 14 18 30)
      (Gfx.fill_rect 0 BOT_Y SW BOT_H 14 18 30)
      (Gfx.draw_rect 0 CAN_TOP SW CAN_H 32 44 66)
      (draw_top)
      (Gfx.set_clip 0 CAN_TOP SW CAN_H)
      (if (== MODE 2)
          (draw_anim)
          {
            ;; 写字态：先是的已提交笔迹底稿（没有就什么都不画——提示只在**空态**显示，
            ;; 否则第一笔时提示文字会和墨迹叠在一起）
            (if (> (length PX) 0) (draw_ghost) #f)
            (if (== MODE 1)
                (draw_temp)
                (if (== MODE 0) (draw_hint) #f))
          })
      (Gfx.reset_clip)
      (draw_spec)
      (draw_buttons)
      (EX.draw_button)
      #t}))

;; ---- 版面现算（启动与从后台恢复时各跑一次）-------------------------------
(define layout_calc
  (lambda ()
    (define ok 1)
    (define exw 0)
    (define exh 0)
    (define exx 0)
    (define titlew 0)
    (define statw 0)
    (define speclabw 0)
    (define errw 0)
    (define lblmax 0)
    (define tmp 0)
    (set! KS (/ (+ 0.0 PM) 12.0))
    (set! LK (min2 (max2 SC KS) SY))
    (if (< LK 0.05) (set! LK 0.05) #f)
    (set! LH (line_h_of PM 15))
    (set! IH (ink_h_of PM 11))

    ;; 顶栏 / 底栏：高 = round(1.6 × 中号行高)；只有「退出」按钮更高时才撑开
    (set! BAR_H (rnd (* 1.6 LH)))
    (set! exh (rnd EX.btn_h))
    (if (< BAR_H exh) (set! BAR_H exh) #f)
    (if (< BAR_H 1) (set! BAR_H 1) #f)
    (set! TOP_H BAR_H)
    (set! BOT_H BAR_H)
    (set! BOT_Y (- SH BOT_H))
    (if (< BOT_Y 1) (set! BOT_Y 1) #f)

    ;; 顶栏：标题左对齐、K 状态右对齐到退出按钮左侧；文字按墨迹盒在栏内居中
    (set! TITLE_X (u 6))
    (set! TITLE_Y (vcen 0 TOP_H))
    (set! STAT_Y TITLE_Y)
    (set! exx (rnd (EX.bx)))
    (set! exw (rnd EX.btn_w))
    (set! titlew (rnd (tw "傅里叶笔迹")))
    (set! statw (rnd (tw "K=511/511")))
    (if (< exx (+ (+ TITLE_X titlew) (u 4))) (set! ok 0) #f)
    (if (< (- exx (u 5)) (+ (+ TITLE_X titlew) (+ (u 4) statw))) (set! ok 0) #f)
    (if (> (+ exx exw) SW) (set! ok 0) #f)

    ;; 频谱条 / 信息行 / 画框：自底栏向上排，画框吃掉剩余全部高度
    (set! SPEC_X0 (u 4))
    (set! SPEC_W (max2 1 (- SW (* 2 SPEC_X0))))
    (set! SPEC_H (max2 1 (rnd (* 38.0 LK))))
    (set! SPEC_B (- BOT_Y (u 3)))
    (set! SPEC_TOP (- SPEC_B SPEC_H))
    (set! INFO_Y (- (- SPEC_TOP LH) (u 1)))
    (set! CAN_TOP TOP_H)
    (set! CAN_B (- INFO_Y (u 2)))
    (set! CAN_H (- CAN_B CAN_TOP))

    ;; 底栏四枚按钮：等宽、左右对称、在底栏内垂直居中
    (set! BTN_GAP (u 6))
    (set! tmp (- (- SW (* 2 (u 4))) (* 3 BTN_GAP)))
    (if (< tmp 4) (set! tmp 4) #f)
    (set! BTN_W (max2 1 (rnd (/ (+ 0.0 tmp) 4.0))))
    (set! BTN_X0 (Math.floor (/ (- SW (+ (* 4 BTN_W) (* 3 BTN_GAP))) 2.0)))
    (set! BTN_M (min2 (u 3) (max2 1 (Math.floor (/ (* 1.0 BOT_H) 6.0)))))
    (set! BTN_H (max2 1 (- BOT_H (* 2 BTN_M))))
    (set! BTN_Y (+ BOT_Y (Math.floor (/ (- BOT_H BTN_H) 2.0))))

    ;; 可行性检查（放不下 → layout_init 逐 px 收小有效字号，下限 8）
    (set! lblmax (max2 (rnd (tw "暂停")) (rnd (tw "继续"))))
    (if (< BTN_X0 0) (set! ok 0) #f)
    (if (<= BTN_W 8) (set! ok 0) #f)
    (if (> lblmax (- BTN_W 8)) (set! ok 0) #f)
    (if (< BTN_H IH) (set! ok 0) #f)
    (set! speclabw (rnd (tw "频谱 |c_k| 对数轴 1..256")))
    (set! errw (rnd (tw "误差 100.0%")))
    (if (> (+ (+ speclabw errw) (u 8)) SPEC_W) (set! ok 0) #f)
    (if (< SPEC_TOP (+ CAN_TOP (u 8))) (set! ok 0) #f)
    (if (< CAN_H (max2 (u 16) IH)) (set! ok 0) #f)
    (if (<= INFO_Y CAN_TOP) (set! ok 0) #f)
    (if (> (* 2 BAR_H) (- SH 1)) (set! ok 0) #f)
    ok))

(define diag_layout
  (lambda ()
    {
      (display "[fink] layout screen=") (display SW) (display "x") (display SH)
      (display " sx=") (display (Math.to_fixed SX 3))
      (display " sy=") (display (Math.to_fixed SY 3))
      (display " sc=") (display (Math.to_fixed SC 3))
      (display " ks=") (display (Math.to_fixed KS 3))
      (display " k=") (display (Math.to_fixed LK 3))
      (display " pmw=") (display PMW) (display " pm=") (display PM)
      (display " lh=") (display LH) (display " ih=") (display IH)
      (display " bar=") (display BAR_H)
      (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
      (display " boty=") (display BOT_Y)
      (display " canvas=") (display 0) (display ",") (display CAN_TOP)
      (display ",") (display SW) (display ",") (display CAN_H)
      (display " info=") (display SPEC_X0) (display ",") (display INFO_Y)
      (display " spec=") (display SPEC_X0) (display ",") (display SPEC_TOP)
      (display ",") (display SPEC_W) (display ",") (display SPEC_H)
      (display ",") (display SPEC_B)
      (display " btn=") (display BTN_X0) (display ",") (display BTN_Y)
      (display ",") (display BTN_W) (display ",") (display BTN_H)
      (display ",") (display BTN_GAP)
      (display " ex=") (display (rnd (EX.bx))) (display ",")
      (display (rnd EX.btn_y)) (display ",")
      (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
      (display " title=") (display TITLE_X) (display ",") (display TITLE_Y)
      (display ",") (display (rnd (tw "傅里叶笔迹")))
      (display " statw=") (display (rnd (tw "K=511/511")))
      (newline)
      #t}))

(define layout_init
  (lambda ()
    {
      (define done 0)
      (set! SW (max2 1 (rnd (Gfx.width))))
      (set! SH (max2 1 (rnd (Gfx.height))))
      (set! SX (/ (+ 0.0 SW) DW))
      (set! SY (/ (+ 0.0 SH) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! PMW (clampv (rnd (Gfx.font_role_px 1)) 8 48))
      (set! PM PMW)
      ;; 先让 exit.scm 按当前字号重算「退出」按钮几何（拿 btn_h/btn_w 作栏高约束）
      (EX.set_bar_h 0)
      (set! done 0)
      (while (== done 0)
        {
          (set! done (layout_calc))
          (if (== done 1)
              #f
              (if (> PM 8)
                  (set! PM (- PM 1))
                  (set! done 1)))
        })
      (EX.set_bar_h BAR_H)
      (style_buttons)
      (diag_layout)
      #t}))

(define relayout
  (lambda ()
    {
      (layout_init)
      (build_binx)
      (set! DIRTY 1)
      (draw_all)
      (EX.draw_button)
      (Gfx.refresh)
      #t}))

;; ---- 动画推进 ------------------------------------------------------------
;; 每拍固定推进 TICK_MS/PERIOD_MS（一拍 = 一个定时器周期）。不用墙钟差值：
;; 定时器本身就把"一拍"定义为 TICK_MS，固定步长让动画在慢帧/快帧下都匀速。
(define advance
  (lambda ()
    (set! T (+ T (/ TICK_MS PERIOD_MS)))
    (if (>= T 1.0)
        {
          (set! T (- T 1.0))
          (set! TLX (elist))
          (set! TLY (elist))
          (set! TLN 0)
        }
        #f)
    #t))

;; ---- 每拍（25ms 定时器）-------------------------------------------------
(define tick
  (lambda ()
    ;; 退出按钮 / 硬 A → 全局确认框（必须在绘制之前）
    (EX.check)
    ;; 底栏按钮（BTN.track 会吞掉落在自己身上的那一下手势）
    (if (BTN.track b_clear) (do_clear) #f)
    (if (BTN.track b_play) (do_toggle) #f)
    (if (BTN.track b_kd) (do_k (- 0 KSTEP)) #f)
    (if (BTN.track b_ku) (do_k KSTEP) #f)
    ;; 触屏采样（写字 / 频谱选区）
    (sample_input)
    ;; 动画推进
    (if (and (== MODE 2) (== PLAY 1))
        (advance)
        #f)
    ;; 重绘：动画每拍全画；写字时只画增量（墨迹不能丢）；其余等 DIRTY
    (if (or (and (== MODE 2) (== PLAY 1)) (== DIRTY 1))
        (draw_all)
        #f)
    (set! DIRTY 0)
    (Gfx.refresh)
    (set! TICKS (+ TICKS 1))
    (if (>= TICKS 240)
        {
          (display "[fink] alive ticks=") (display TICKS)
          (display " k=") (display K) (display " mode=") (display MODE)
          (newline)
          (set! TICKS 0)
        }
        #f)
    #t))

;; ---- 启动 ----------------------------------------------------------------
(define _timer 0)

(define build_binx
  (lambda ()
    (define i 0)
    (define lgd 0.0)
    (define uu 0.0)
    ;; 频谱条的对数频率轴边界：bin 1..NBIN 铺满 [SPEC_X0, SPEC_X0+SPEC_W]
    (set! lgd (Math.log (+ 1.0 (/ NBIN LOGK0))))
    (set! i 1)
    (while (<= i (+ NBIN 1))
      {
        (set! uu (/ (Math.log (+ 1.0 (/ (- i 1) LOGK0))) lgd))
        (set_item! BINX i (Math.floor (+ SPEC_X0 (* SPEC_W uu))))
        (set! i (+ i 1))
      })
    #t))

(define init_tables
  (lambda ()
    (define i 0)
    (define bits 0)
    (define p 1)
    (define half (Math.floor (/ N 2)))
    (define a 0.0)
    (set! RE (mkzeros N 0.0))
    (set! IM (mkzeros N 0.0))
    (set! MAG (mkzeros N 0.0))
    (set! INC (mkzeros N 0))
    (set! BREV (mkzeros N 0))
    (set! TRX (mkzeros N 0.0))
    (set! TRY (mkzeros N 0.0))
    (set! TWR (mkzeros half 0.0))
    (set! TWI (mkzeros half 0.0))
    (set! AMP (mkzeros KM 0.0))
    (set! PHS (mkzeros KM 0.0))
    (set! FRQ (mkzeros KM 0))
    (set! TOPI (mkzeros KM 0))
    (set! BUC (mkzeros NBM (elist)))
    (set! BINX (mkzeros (+ NBIN 2) 0))
    ;; 位反转位数 = log2(N)
    (set! bits 0)
    (set! p 1)
    (while (< p N)
      { (set! p (* p 2)) (set! bits (+ bits 1)) })
    (set! i 0)
    (while (< i N)
      {
        (set_item! BREV i (bitrev i bits))
        (set! i (+ i 1))
      })
    (build_binx)
    (set! i 0)
    (while (< i half)
      {
        (set! a (* (- 0.0 TAU) (/ i N)))
        (set_item! TWR i (Math.cos a))
        (set_item! TWI i (Math.sin a))
        (set! i (+ i 1))
      })
    #t))

(EX.install_with draw_all)
(EX.on_resume relayout)
(layout_init)
(init_tables)
(update_inc)
(set! DIRTY 1)
(draw_all)
(Gfx.refresh)
(set! _timer (System.set_interval TICK_MS tick))
