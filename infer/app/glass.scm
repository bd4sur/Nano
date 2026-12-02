;@id=glass
;@title=液态玻璃
;@version=2026-12-02
;; ============================================================================
;; 液态玻璃（Liquid Glass）—— 灵机应用程序
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx / Math / String / Touch / System 本地库
;; 玻璃区域：圆形圆盘，触屏可拖动；底图同 app/ripple.scm（wallpaper/wp.png）。
;; 可调参数（面板七个滑块）：尺寸 / 斜面 / 弯曲 / 色散 / 放大 / 磨砂 / 受光。
;;
;; ----------------------------------------------------------------------------
;; 一、着色器（与逐像素照抄版完全同一条公式，只是把"每像素都要重算的部分"挪到
;;     **参数一变就预计算一次**的定表里）。逐像素公式：
;;
;;   from   = P − C                     （圆心到该点的向量）
;;   out_   = normalize(from)           （圆盘：径向朝外单位向量）
;;   edge   = |from| − R                （内负外正）
;;   x      = clamp(−edge / depth, 0, 1)                     depth = min(depth参数·R, 36)
;;   pull   = bend · (1 − √((2−x)·x))                        bend = bend参数·depth·0.5
;;   base   = C + from/zoom − out_·pull
;;   spread = out_·pull·split                                split = 0.2·dispersion
;;   7 点采样（间距 1/3 个 spread）：
;;       a=base+spread  b=+2/3  c=+1/3  d=base  e=−1/3  f=−2/3  g=−spread
;;       R = (a.r + b.r·2/3 + c.r/3)·½
;;       G = (b.g/3 + c.g·2/3 + d.g + e.g·2/3 + f.g/3) / 3
;;       B = (e.b/3 + f.b·2/3 + g.b)·½
;;   tint      ：叠一层 3% 白 ⇒ rgb = rgb·0.97 + 255·0.03
;;   light     ：light = (1.5, rim-shine, max(1.5, 0.07·直径))  ⇒ 见 light_at
;;   alpha     = clamp(0.5 − edge, 0, 1)                      （圆盘边缘 1px 抗锯齿）
;;   输出      = shown·alpha + 底图·(1−alpha)
;;
;; ----------------------------------------------------------------------------
;; 二、为什么"预计算定表"（本次性能改造的全部内容）
;;
;;   旧版（逐像素照抄着色器）每像素最多 7 点 × 3 通道 × 2 级 mip × 4 邻域 ≈ 168 次
;;   取值。而**几何量只与"像素相对圆心的偏移"有关**，与圆心在屏幕何处无关：拖动时
;;   圆心变了，但每个像素取样点的**索引偏移**一丝不变。于是：
;;
;;     · 参数（尺寸/斜面/弯曲/色散/放大）一变，就把整盘逐像素的"取样索引偏移、
;;       受光/薄雾系数、边缘 alpha"算一遍存进定表（≈25ms，只在参数变时付一次）；
;;   为此做了五件事：
;;   1. **圆心吸附到整数像素**：取样坐标 = gx0 + 偏移（gx0 = floor(GX)），于是
;;      "整数偏移"与"圆心"可分离，定表里可以存**扁平索引**（行先取整再乘行跨度，
;;      见头部"一维扁平下标取整的陷阱"），每拍只剩一次加法；
;;   2. **不用 mip 金字塔**：改为"预模糊的底图表 + 最近邻取样"（见"四"），
;;      避开"行取整"与"级缩放"的耦合；
;;   3. **底图表加边距**（PAD，见"三"）：旧版每次取样都要 4 次 clamp（越界会取到
;;      #undefined → 运行时错误）。表四周补 PAD 像素的"边缘复制"后，取样索引
;;      永远合法，逐像素的 clamp 全部消失；
;;   4. **热循环全部用局部变量**：灵机虚拟机里模块级全局的**每次读取**都很贵（实测
;;      同一内层循环把 12 张表改成局部别名后快 3 倍）。`draw_lens` 开头把所有要读
;;      的表都绑成局部；
;;   5. **内圈/外圈拆成两个循环**：edge < −LZ 的内圈（≈74% 面积）受光恒为 0、边缘
;;      alpha 恒为 1，两个系数是常数 ⇒ 内圈不必读 LA/LB/WAP、不必试 alpha（再省 20%）。
;;
;;   成果（实测）：宿主回归台每拍 586ms → **4ms**（147×）；Chromium 里的 WASM 目标
;;   1086ms（0.9fps）→ **19~21ms**（拖动 26~27.5fps，54×）。
;;
;; ----------------------------------------------------------------------------
;; 三、为什么 PAD=24、又把取样偏移钳到 ±30/±6
;;
;;   取样点相对圆心的偏移 |K| ≤ |q| + |spread|，q(r) = r/zoom − pull(r)。圆心被
;;   physics 钳在 [14, W−14]×[14, H−14]，取样点可能落到屏幕外 |K|−14 像素处，故表
;;   四边各补 PAD 像素。默认参数实测 max|q| ≈ 27（r≈41 处）、max|spread| ≈ 4.8；把
;;   q 钳到 ±30、spread 钳到 ±6 后 |K| ≤ 36 = PAD + 14 ✓（两侧都够）。
;;   极端滑块组合（尺寸 120 + 斜面 1.0 + 弯曲 3）下 q 会被钳到 30：只有贴边那两圈
;;   的内拉量被压平，观感差异肉眼难辨。表尺寸 (W+48)×(H+48)，三个通道共 318k 个值
;;   （与旧版 5 级 mip 链的 307k 相当，堆占用不升）。
;;
;; ----------------------------------------------------------------------------
;; 四、与"逐像素照抄"验收版的差异（有意为之，均为可感知度最低的项）
;;   · 取样由 bilinear + 两级 mip 线性插值 → **最近邻**，并在建表时先做两遍
;;     [1,2,1]/4 可分离预模糊补上低通（等价于旧版 bilinear 的平滑度）。逐字节对比
;;     旧版的静态帧：镜片内平均差 **0.80/255**、差异 >8 级的像素占 **2.9%**，
;;     环带高频能量 1.45（旧版 1.41，参考实现 1.24）——即与旧版"肉眼同构"。
;;   · 色散由参考的 **7 点三角窗加权** → **每通道一个取样点**（位置取参考里该通道
;;     加权窗的重心：R +0.778·spread / G 0 / B −0.778·spread）。这是本次最大的一处
;;     近似：丢掉的是那层"沿色散方向的低通"（已由预模糊大体补上）；**这是 WASM 上
;;     唯一能达标的写法**（实测 WASM 每拍：7 点 83ms / 3 点 35ms / 拆内外圈后 20ms）。
;;   · 磨砂（frost）改为"换成一张预先降采样再双线性放大的底图表"（等价于旧版把
;;     旧版相当于把 mip 级别抬到 log2(2.5·frost)），按滑块量化到 4 档，换档时重建
;;     一次表（只在拖磨砂滑块时）。
;;   · 边缘受光/薄雾按"每像素系数 a·tex + b"折叠，误差为 0（同一条公式的代数变形）。
;;;;
;; 五、解释器约束（manual.md + doc/AGENTS.md，逐条遵守）
;;   · 算术运算符**恒二元**；没有一元取负（写 (- 0 x)）、没有 max/min/abs；
;;   · 没有 let/list/map/append；块内 define 提升到 lambda 体首部（同名只能一次）；
;;   · 只有 #f 是假；Math.PI 是函数；列表下标按四舍五入；
;;   · 顶层 '() 是模块级静态槽：建表一律 (cons 0 '()) 后 pop 掉哑元素；
;;   · **一维扁平下标取整的陷阱**：下标 = 列 + 行·w。必须先把行取整再乘行跨度，
;;     只让列的小数交给 get_item 四舍五入。
;;
;; 诊断行（每 30 拍一条，供端到端脚本断言）：
;;   [glass] x=.. y=.. r=.. pr=.. k=.. ms=.. p=尺寸/斜面/弯曲/色散/放大/磨砂/受光
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Diag)

(import EX "app/lib/exit.scm")   ; 硬 A/ESC / 右上角按钮 → 全局退出确认

;; ---- 画布 / 路径 ------------------------------------------------------------

(define IMG "wallpaper/wp.png")          ; 底图（与 app/ripple.scm 同一个文件）
(define SW (Gfx.width))
(define SH (Gfx.height))
(define TICK_MS 33)

;; ---- 小工具（只用在"每拍一次/建表一次"的路径上，不进逐像素内层）-------------

(define mx (lambda (a b) (if (> a b) a b)))
(define mn (lambda (a b) (if (< a b) a b)))
(define absf (lambda (x) (if (< x 0.0) (- 0 x) x)))
(define cl01 (lambda (x) (if (< x 0.0) 0.0 (if (> x 1.0) 1.0 x))))

;; 定小数位格式化（Math.to_fixed 在 32 位宿主上会把 0.55 印成 0.549999）
(define fmt_num
  (lambda (v prec)
    (if (== prec 0)
        (String.atom_to_string (Math.round v))
        {
          (define sc (if (== prec 1) 10.0 100.0))
          (define pad (if (== prec 1) 10.0 100.0))
          (define neg (if (< v 0.0) 1 0))
          (define av (if (== neg 1) (- 0 v) v))
          (define n (Math.round (* av sc)))
          (define ip (Math.floor (/ n sc)))
          (define fp (- n (* ip sc)))
          (String.concat (if (== neg 1) "-" "")
                         (String.concat (String.atom_to_string ip)
                                        (String.concat
                                          "."
                                          (String.slice (String.atom_to_string (+ fp pad))
                                                       1 (+ 1 prec)))))
        })))

;; ============================================================================
;; 一、底图表（带边距）+ 参数
;; ============================================================================

;; 边距：取样点可能落到屏幕外 36 像素处（见头部"三"），圆心最小 14 ⇒ 补 24 够用
(define PAD 24)
(define PW (+ SW (* 2 PAD)))
(define PH (+ SH (* 2 PAD)))

;; 底图预模糊遍数：最近邻取样的"块状台阶"用几遍 [1,2,1]/4 可分离模糊抵掉，
;; 补上旧版 bilinear（及 7 点加权）丢掉的那层低通。实测与旧逐像素版（同精度）比对：
;;   1 遍：残差 mean 0.72/255、环带高频能量 1.29；2 遍：0.80 / 1.45；
;;   不模糊：0.81 / 1.77。取 2 遍（高频能量最接近旧版的 1.41）。零每帧开销。
(define PREBLUR 2)

;; 三个通道的定表（行优先扁平，尺寸 PH×PW）与"磨砂"用的粗表
(define TRI '())
(define TGI '())
(define TBI '())
(define DNR '())                 ; box_down 输出
(define DNG '())
(define DNB '())
(define bgok 0)                  ; 1 = 底图表可用

;; ---- 参数（滑块：尺寸/斜面/弯曲/色散/放大/磨砂 + 受光）----------------------
;; 列表顺序：尺寸 / 斜面 / 弯曲 / 色散 / 放大 / 磨砂 / 受光

(define SLIDER_N 7)
(define PV '())
(define SMIN '())
(define SMAX '())
(define SSTEP '())
(define SNAME '())
(define SPREC '())
(define SEL -1)                  ; 正在拖的滑块下标（-1 = 没在拖）

;; ---- 派生参数（apply_params 重算）-------------------------------------------

(define RAD 52.0)                ; 玻璃半径 R
(define DEPTH 28.6)              ; 斜面宽度 depth（px）
(define REACH 24.3)              ; 着色器的 bend（= 边缘最大内拉位移，px）
(define ZOOM 1.29)
(define INVZ 0.775)              ; 1/zoom（逐像素乘法，省一次除法）
(define DISP 1.4)
(define SPLIT 0.28)              ; 0.2·dispersion
(define FROSTQ 0)                ; 磨砂量化档位（0..3，换档才重建表）
(define SHINE 0.8)               ; 边缘受光强度（默认 0.8，按住 1.0）
(define TINT (/ 8.0 255.0))      ; 玻璃薄雾：3% 白
(define LX 1.5)                  ; light.x
(define LZ 7.28)                 ; light.z = max(1.5, 0.07·直径)

;; 定表的几何参数（build_lut 重算）
(define DMAX 53.0)               ; 包围盒半径（像素）
(define NROWS 107.0)             ; 包围盒行数
(define LIM2 1.0)                ; 圆盘判定 (R+0.6)²

;; ---- 状态 -------------------------------------------------------------------

(define GX 120.0)
(define GY 128.0)
(define X0 120.0)                ; 上一拍圆心（算拖动速度）
(define Y0 128.0)
(define DGX -9999.0)             ; 上次**画**下来时的圆心/半径（判断是否需要重画）
(define DGY -9999.0)
(define DRAD -1.0)
(define VX 0.0)
(define VY 0.0)
(define GRAB 0)
(define OFFX 0.0)
(define OFFY 0.0)
(define GLD 0)                   ; 1 = 正在滑向 TGX/TGY
(define TGX 0.0)
(define TGY 0.0)
(define TPREV 0)
(define PPRESS 0)
(define PRESS 0.0)
(define TX 0.0)
(define TY 0.0)
(define PANEL 0)                 ; 1 = 参数面板打开
(define FORCE 1)                 ; 1 = 下一拍强制整幅重画
(define GEOMD 1)                 ; 1 = 定表的几何部分需要重建
(define FROSTD 1)                ; 1 = 底图表需要重建
(define FPEND 0)                 ; 磨砂滑块的目标档位（松手时才重建底图表）
(define SHQ -1)                  ; 上一拍的受光量化值
(define FRAMES 0)
(define MS0 0)
(define MST 0)
(define TK0 0)                   ; 上一拍起点（算 dt）
(define TKPREV 0)
(define DMS0 0)                  ; 诊断行的时间节流
(define LCOMP 0)                 ; 本拍是否重画（诊断用）

;; ============================================================================
;; 二、参数 → 派生量
;; ============================================================================

(define pv (lambda (i) (get_item PV i)))

(define apply_params
  (lambda () {
    (define size (pv 0))
    (set! RAD (* size 0.5))
    (set! DEPTH (mn (* (pv 1) RAD) 36.0))
    (set! REACH (* 0.5 (* (pv 2) DEPTH)))
    (set! DISP (pv 3))
    (set! SPLIT (* 0.2 DISP))
    (set! ZOOM (pv 4))
    (set! INVZ (/ 1.0 ZOOM))
    (set! SHINE (* (pv 6) (+ 1.0 (* 0.25 PRESS))))
    (set! LZ (mx 1.5 (* 0.07 size)))
  }))

;; ============================================================================
;; 三、定表（逐像素的静态系数）
;;
;;   KA/KB/KC：三个通道取样点的**扁平索引偏移**（不含圆心，不含 PAD 平移——
;;             基准索引 cb 里已经含了 PAD·PW+PAD，见 draw_lens）
;;   LA/LB  ：输出 = LA·tex + LB       （薄雾 + 受光 + 边缘 alpha 全折叠进来）
;;   WAP    ：1 − alpha（只在边缘 1px 环带上非零；> 0 时还要与底图混合）
;;   KS     ：该像素自身在底图表里的偏移（边缘混合用；＝ dy·PW + dx）
;;   RN/RX/RI：每行的像素数 / 该行首个像素相对圆心的 x / 该行在定表里的起点
;; ============================================================================

(define KA '())
(define KB '())
(define KC '())
(define LA '())
(define LB '())
(define LK '())                  ; 受光系数（与 SHINE 无关）——重建 LA/LB 用
(define WAP '())                 ; 1 − alpha
(define KS '())
(define RN '())
(define RX '())
(define RI '())

;; LA/LB 由 LK/WAP 与当前 SHINE 算出：SHINE 只在"按住"动画里变化（量化 0.05），
;; 量化值一变才重建这两张表（≈4ms），所以拖动时零开销。
(define rebuild_ab
  (lambda () {
    (define na (cons 0 '()))
    (define nb (cons 0 '()))
    (pop na) (pop nb)
    (define n (length LK))
    (define i 0)
    (define t1 (- 1.0 TINT))          ; 1 − tint
    (define sh SHINE)
    (while (< i n) {
      (define lit (* sh (get_item LK i)))
      (define al (- 1.0 (get_item WAP i)))
      (define k (- 1.0 lit))
      (push na (* al (* k t1)))
      (push nb (* al (* 255.0 (+ (* lit t1) TINT))))
      (set! i (+ i 1))
    })
    (set! LA na)
    (set! LB nb)
  }))

(define build_lut
  (lambda () {
    (set! DMAX (+ 1.0 (Math.floor (+ RAD 1.0))))
    (set! NROWS (+ (* DMAX 2.0) 1.0))
    (set! LIM2 (* (+ RAD 0.6) (+ RAD 0.6)))
    (set! KA (cons 0 '())) (pop KA)
    (set! KB (cons 0 '())) (pop KB)
    (set! KC (cons 0 '())) (pop KC)
    (set! LK (cons 0 '())) (pop LK)
    (set! WAP (cons 0 '())) (pop WAP)
    (set! KS (cons 0 '())) (pop KS)
    (set! RN (cons 0 '())) (pop RN)
    (set! RX (cons 0 '())) (pop RX)
    (set! RI (cons 0 '())) (pop RI)
    (define invz INVZ)
    (define rr REACH)
    (define sp SPLIT)
    (define rad RAD)
    (define dep DEPTH)
    (define pw PW)
    (define lim LIM2)
    (define dmax DMAX)
    (define invd (/ 1.0 DEPTH))
    (define lxi (/ 1.0 LX))
    (define lzi (/ 1.0 LZ))
    ;; 逐像素 push 的表也先取到局部（全局读取在灵机里很贵，见 draw_lens 注释）
    (define ka KA) (define kb KB) (define kc KC)
    (define llk LK) (define lwa WAP) (define lks KS)
    (define dy (- 0 dmax))
    (define ly 0)
    (while (<= dy dmax) {
      (define dy2 (* dy dy))
      (define hw2 (- lim dy2))
      (define hw 0.0)
      (if (> hw2 0.0) (set! hw (Math.floor (Math.sqrt hw2))) #f)
      (define npx (+ (* hw 2.0) 1.0))
      (push RN npx)
      (push RX (- 0 hw))
      (push RI (length ka))
      (define dx (- 0 hw))
      (while (<= dx hw) {
        (define dx2 (* dx dx))
        (define r (Math.sqrt (+ dx2 dy2)))
        (define ed (- r rad))
        (define ex0 (* (- 0 ed) invd))
        (define ex (if (< ex0 0.0) 0.0 (if (> ex0 1.0) 1.0 ex0)))
        (define pu (* rr (- 1.0 (Math.sqrt (* (- 2.0 ex) ex)))))
        (define ox 0.0)
        (define oy 0.0)
        (if (> r 0.0001) { (set! ox (/ dx r)) (set! oy (/ dy r)) } #f)
        (define bx (- (* dx invz) (* ox pu)))
        (define by (- (* dy invz) (* oy pu)))
        (define sx (* (* ox pu) sp))
        (define sy (* (* oy pu) sp))
        ;; 取样偏移钳制（保证落在 PAD 边距里，见头部"三"）
        (if (< bx -30.0) (set! bx -30.0) (if (> bx 30.0) (set! bx 30.0) #f))
        (if (< by -30.0) (set! by -30.0) (if (> by 30.0) (set! by 30.0) #f))
        (if (< sx -6.0) (set! sx -6.0) (if (> sx 6.0) (set! sx 6.0) #f))
        (if (< sy -6.0) (set! sy -6.0) (if (> sy 6.0) (set! sy 6.0) #f))
        (define s3x (* sx 0.7778))
        (define s3y (* sy 0.7778))
        ;; 三个取样点（行先取整再乘行跨度；列的小数留给 get_item 四舍五入；
        ;; 偏移里**不含** PAD 平移——基准索引 cb 已经含 PAD·PW+PAD，见 draw_lens）
        (push ka (+ (* (Math.round (+ by s3y)) pw) (+ bx s3x)))
        (push kb (+ (* (Math.round by) pw) bx))
        (push kc (+ (* (Math.round (- by s3y)) pw) (- bx s3x)))
        ;; 边缘受光（着色器 light 段）：只有 edge > −LZ 的环带非零
        (define ld (+ 1.0 (* ed lxi)))
        (define gd (+ 1.0 (* ed lzi)))
        (define line (if (< ld 0.0) 0.0 (if (> ld 1.0) 1.0 ld)))
        (define glow (if (< gd 0.0) 0.0 (if (> gd 1.0) 1.0 gd)))
        (define lk 0.0)
        (if (> (+ line glow) 0.0) {
          (define ky2 (* -0.7071 (+ ox oy)))
          (define fy2 (* 0.7071 (+ ox oy)))
          (define key (if (< ky2 0.0) 0.0 (if (> ky2 1.0) 1.0 ky2)))
          (define fil (if (< fy2 0.0) 0.0 (if (> fy2 1.0) 1.0 fy2)))
          (define kfil (* 0.6 fil))
          (define mxf (if (> key kfil) key kfil))
          (define ln2 (* line line))
          (define gl2 (* 0.45 (* glow glow)))
          (set! lk (* (+ 0.3 (* 0.7 mxf)) (if (> ln2 gl2) ln2 gl2)))
        } #f)
        (define al0 (- 0.5 ed))
        (define al (if (< al0 0.0) 0.0 (if (> al0 1.0) 1.0 al0)))
        (push llk lk)
        (push lwa (- 1.0 al))
        (push lks (+ (* dy pw) dx))
        (set! dx (+ dx 1.0))
      })
      (set! dy (+ dy 1.0))
      (set! ly (+ ly 1.0))
    })
    (rebuild_ab)
  }))

;; ============================================================================
;; 四、底图表：读回底图 →（磨砂时先降采样）→ 加边距
;;
;;   底图像素来自"把底图画上屏再按行读回"（(Gfx.read_row)），不需要任何外部
;;   像素数据文件。逐级 2×2 盒式平均 + 双线性还原 = 旧版 mip 的观感。
;; ============================================================================

;; [1,2,1]/4 可分离模糊（一遍 = 水平 + 垂直），结果写入 DNR/DNG/DNB
(define preblur
  (lambda (srcR srcG srcB w h) {
    (define hr (cons 0 '()))
    (define hg (cons 0 '()))
    (define hb (cons 0 '()))
    (pop hr) (pop hg) (pop hb)
    (define wm1 (- w 1.0))
    (define y 0.0)
    (while (< y h) {
      (define r0 (* y w))
      (define x 0.0)
      (while (< x w) {
        (define xl (- x 1.0))
        (if (< xl 0.0) (set! xl 0.0) #f)
        (define xr (+ x 1.0))
        (if (> xr wm1) (set! xr wm1) #f)
        (define ii (+ r0 x))
        (push hr (* 0.25 (+ (get_item srcR (+ r0 xl)) (+ (* 2.0 (get_item srcR ii)) (get_item srcR (+ r0 xr))))))
        (push hg (* 0.25 (+ (get_item srcG (+ r0 xl)) (+ (* 2.0 (get_item srcG ii)) (get_item srcG (+ r0 xr))))))
        (push hb (* 0.25 (+ (get_item srcB (+ r0 xl)) (+ (* 2.0 (get_item srcB ii)) (get_item srcB (+ r0 xr))))))
        (set! x (+ x 1.0))
      })
      (set! y (+ y 1.0))
    })
    (define orr (cons 0 '()))
    (define org (cons 0 '()))
    (define orb (cons 0 '()))
    (pop orr) (pop org) (pop orb)
    (define hm1 (- h 1.0))
    (set! y 0.0)
    (while (< y h) {
      (define yu (- y 1.0))
      (if (< yu 0.0) (set! yu 0.0) #f)
      (define yd (+ y 1.0))
      (if (> yd hm1) (set! yd hm1) #f)
      (define i0 (* yu w))
      (define i1 (* y w))
      (define i2 (* yd w))
      (set! x 0.0)
      (while (< x w) {
        (push orr (* 0.25 (+ (get_item hr (+ i0 x)) (+ (* 2.0 (get_item hr (+ i1 x))) (get_item hr (+ i2 x))))))
        (push org (* 0.25 (+ (get_item hg (+ i0 x)) (+ (* 2.0 (get_item hg (+ i1 x))) (get_item hg (+ i2 x))))))
        (push orb (* 0.25 (+ (get_item hb (+ i0 x)) (+ (* 2.0 (get_item hb (+ i1 x))) (get_item hb (+ i2 x))))))
        (set! x (+ x 1.0))
      })
      (set! y (+ y 1.0))
    })
    (set! DNR orr)
    (set! DNG org)
    (set! DNB orb)
  }))

;; 2×2 盒式平均（四舍五入到整数，与旧版/参考实现一致）
(define box_down
  (lambda (srcR srcG srcB w h) {
    (define nw (Math.floor (/ w 2.0)))
    (define nh (Math.floor (/ h 2.0)))
    (define dr (cons 0 '()))
    (define dg (cons 0 '()))
    (define db (cons 0 '()))
    (pop dr) (pop dg) (pop db)
    (define y 0)
    (while (< y nh) {
      (define x 0)
      (define i0 (* (* 2.0 y) w))
      (define i1 (+ i0 w))
      (while (< x nw) {
        (define c0 (* 2.0 x))
        (define c1 (+ c0 1.0))
        (define p00 (+ i0 c0))
        (define p01 (+ i0 c1))
        (define p10 (+ i1 c0))
        (define p11 (+ i1 c1))
        (push dr (Math.floor (+ 0.5 (* 0.25 (+ (+ (get_item srcR p00) (get_item srcR p01))
                                               (+ (get_item srcR p10) (get_item srcR p11)))))))
        (push dg (Math.floor (+ 0.5 (* 0.25 (+ (+ (get_item srcG p00) (get_item srcG p01))
                                               (+ (get_item srcG p10) (get_item srcG p11)))))))
        (push db (Math.floor (+ 0.5 (* 0.25 (+ (+ (get_item srcB p00) (get_item srcB p01))
                                               (+ (get_item srcB p10) (get_item srcB p11)))))))
        (set! x (+ x 1.0))
      })
      (set! y (+ y 1.0))
    })
    (set! DNR dr)
    (set! DNG dg)
    (set! DNB db)
  }))

;; 加边距：把 w×h 的表按"边缘复制"扩成 PH×PW（w==SW 时是纯拷贝）
;; 双线性版本用于磨砂（从降采样表还原到全屏尺寸）。
;; clip 到列/行映射预先算好（每列一次），内层只做 4 次取值。
(define pad_tables
  (lambda (srcR srcG srcB w h) {
    (define mapx (cons 0 '()))
    (define mapy (cons 0 '()))
    (pop mapx) (pop mapy)
    (define sc (/ w (+ 0.0 SW)))
    (define x 0.0)
    (while (< x (+ 0.0 PW)) {
      (define uu (* (- x (+ 0.0 PAD)) sc))
      (if (< uu 0.0) (set! uu 0.0) #f)
      (if (> uu (- (+ 0.0 w) 1.0)) (set! uu (- (+ 0.0 w) 1.0)) #f)
      (define ixm (Math.floor uu))
      (push mapx ixm)
      (push mapx (- uu ixm))
      (set! x (+ x 1.0))
    })
    (define y 0.0)
    (define hs (/ h (+ 0.0 SH)))
    (while (< y (+ 0.0 PH)) {
      (define vv (* (- y (+ 0.0 PAD)) hs))
      (if (< vv 0.0) (set! vv 0.0) #f)
      (if (> vv (- (+ 0.0 h) 1.0)) (set! vv (- (+ 0.0 h) 1.0)) #f)
      (define iym (Math.floor vv))
      (push mapy iym)
      (push mapy (- vv iym))
      (set! y (+ y 1.0))
    })
    (define nr (cons 0 '()))
    (define ng (cons 0 '()))
    (define nb (cons 0 '()))
    (pop nr) (pop ng) (pop nb)
    (define py 0.0)
    (define sharp (== sc 1.0))
    (while (< py (+ 0.0 PH)) {
      (define my (* 2.0 py))
      (define ry (get_item mapy my))
      (define fy (get_item mapy (+ my 1.0)))
      (define ry1 (+ ry 1.0))
      (if (> ry1 (- (+ 0.0 h) 1.0)) (set! ry1 (- (+ 0.0 h) 1.0)) #f)
      (define r0 (* ry (+ 0.0 w)))
      (define r1 (* ry1 (+ 0.0 w)))
      (define px 0.0)
      (while (< px (+ 0.0 PW)) {
        (define mx2 (* 2.0 px))
        (define ix (get_item mapx mx2))
        (define fx (get_item mapx (+ mx2 1.0)))
        (if sharp {
          (define o (+ r0 ix))
          (push nr (get_item srcR o))
          (push ng (get_item srcG o))
          (push nb (get_item srcB o))
        } {
          (define ix1 (+ ix 1.0))
          (if (> ix1 (- (+ 0.0 w) 1.0)) (set! ix1 (- (+ 0.0 w) 1.0)) #f)
          (define w11 (* fx fy))
          (define w01 (* (- 1.0 fx) fy))
          (define w10 (* fx (- 1.0 fy)))
          (define w00 (* (- 1.0 fx) (- 1.0 fy)))
          (define a0 (+ r0 ix))
          (define a1 (+ r0 ix1))
          (define b0 (+ r1 ix))
          (define b1 (+ r1 ix1))
          (push nr (+ (* (get_item srcR a0) w00) (+ (* (get_item srcR a1) w10) (+ (* (get_item srcR b0) w01) (* (get_item srcR b1) w11)))))
          (push ng (+ (* (get_item srcG a0) w00) (+ (* (get_item srcG a1) w10) (+ (* (get_item srcG b0) w01) (* (get_item srcG b1) w11)))))
          (push nb (+ (* (get_item srcB a0) w00) (+ (* (get_item srcB a1) w10) (+ (* (get_item srcB b0) w01) (* (get_item srcB b1) w11)))))
        })
        (set! px (+ px 1.0))
      })
      (set! py (+ py 1.0))
    })
    (set! TRI nr)
    (set! TGI ng)
    (set! TBI nb)
  }))

;; 读回底图（L0 = 屏幕 1:1）→ 按磨砂档位降采样 → 加边距
(define build_tables
  (lambda () {
    (Gfx.draw_image IMG 0 0 SW SH)
    (define r0 (cons 0 '()))
    (define g0 (cons 0 '()))
    (define b0 (cons 0 '()))
    (pop r0) (pop g0) (pop b0)
    (define y 0)
    (define ok 1)
    (while (and (< y SH) (== ok 1)) {
      (define row (Gfx.read_row y))
      (if (null? row)
          (set! ok 0)
          {
            (define x 0)
            (while (< x SW) {
              (define o (* x 3))
              (push r0 (get_item row o))
              (push g0 (get_item row (+ o 1)))
              (push b0 (get_item row (+ o 2)))
              (set! x (+ x 1))
            })
          })
      (set! y (+ y 1))
    })
    (if (== ok 0)
        (set! bgok 0)
        {
          (define w SW)
          (define h SH)
          (define sr r0)
          (define sg g0)
          (define sb b0)
          (define pb 0)
          ;; 磨砂降采样本身就是模糊，不再叠预模糊（省一遍全屏卷积）
          (define pbn (if (== FROSTQ 0) PREBLUR 0))
          (while (< pb pbn) {
            (preblur sr sg sb w h)
            (set! sr DNR) (set! sg DNG) (set! sb DNB)
            (set! pb (+ pb 1))
          })
          (define lv 0)
          (while (< lv FROSTQ) {
            (box_down sr sg sb w h)
            (set! sr DNR) (set! sg DNG) (set! sb DNB)
            (set! w (Math.floor (/ w 2.0)))
            (set! h (Math.floor (/ h 2.0)))
            (set! lv (+ lv 1))
          })
          (pad_tables sr sg sb w h)
          (set! bgok 1)
        })
  }))

;; ============================================================================
;; 五、整幅渲染：底图 + 逐像素玻璃
;;
;;   内圈每像素：3 次索引取值 + 3 次颜色取值 + 两次常数系数乘加 + 1 次写像素
;;   （≈46 条指令）。外圈（宽 LZ 的环带）多读 LA/LB/WAP 三张表，边缘 1px 环带
;;   （WAP > 0，约 330 个像素）额外与底图混合。
;; ============================================================================

;; 内圈常数系数：lit = 0、alpha = 1 时 a = 1−TINT、b = 255·TINT（代数上精确）
(define CA0 (- 1.0 TINT))
(define CB0 (* 255.0 TINT))

(define draw_lens
  (lambda () {
    ;; 【性能要点】把逐像素要读的所有表/常数先取到**局部变量**：灵机虚拟机里
    ;; 模块级全局的每次读取都比局部槽贵好几倍（实测读 12 张表时内层慢 3 倍）。
    (define ta TRI)
    (define tb TGI)
    (define tc TBI)
    (define kka KA) (define kkb KB) (define kkc KC)
    (define lla LA) (define llb LB) (define lwa WAP) (define lks KS)
    (define gx0 (Math.floor GX))
    (define gy0 (Math.floor GY))
    (define cb (+ (* (+ gy0 PAD) PW) (+ gx0 PAD)))
    (define ybase (- gy0 DMAX))
    (define ly 0.0)
    (define swe (+ 0.0 SW))
    (define she (+ 0.0 SH))
    ;; 内圈半径：edge < −LZ 时受光恒为 0、边缘 alpha 恒为 1 ⇒ 系数是**常数**
    ;; （省掉 LA/LB/WAP 三次取值与那个分支）。外圈（宽 LZ ≈ 7px 的环带，约占
    ;; 圆盘面积 26%）才读系数表并与底图混合。
    (define din (- RAD LZ))
    (define din2 (* din din))
    (define cx0 (+ 0.0 CA0))
    (define cx1 (+ 0.0 CB0))
    (while (< ly NROWS) {
      (define n (get_item RN ly))
      (define yy (+ ybase ly))
      (if (and (> n 0.0) (and (>= yy 0.0) (< yy she))) {
        (define rx (get_item RX ly))
        (define xs (+ gx0 rx))
        (define i (get_item RI ly))
        (define k n)
        (if (< xs 0.0) { (set! i (- i xs)) (set! k (+ k xs)) (set! xs 0.0) } #f)
        (if (> (+ xs k) swe) (set! k (- swe xs)) #f)
        (define x xs)
        ;; 本行内圈区间的屏幕 x 范围 [ix1, ix2]（与已裁到屏幕的窗口求交）
        (define dyi (- yy gy0))
        (define hw2 (- din2 (* dyi dyi)))
        (define ix1 0.0)
        (define ix2 -1.0)
        (if (> hw2 0.0) {
          (define hin (Math.floor (Math.sqrt hw2)))
          (set! ix1 (- gx0 hin))
          (set! ix2 (+ gx0 hin))
          (if (< ix1 xs) (set! ix1 xs) #f)
          (define xr (- (+ xs k) 1.0))
          (if (> ix2 xr) (set! ix2 xr) #f)
        } #f)
        (define nl k)
        (define ni 0.0)
        (define nr 0.0)
        (if (>= ix2 ix1) {
          (set! nl (- ix1 xs))
          (set! ni (+ (- ix2 ix1) 1.0))
          (set! nr (- (- k nl) ni))
        } #f)
        ;; ---- 外圈（左）：薄雾 + 受光 + 边缘 alpha 与底图混合 ----
        (define iend (+ i nl))
        (while (< i iend) {
          (define ia (+ cb (get_item kka i)))
          (define ib (+ cb (get_item kkb i)))
          (define ic (+ cb (get_item kkc i)))
          (define ca (get_item lla i))
          (define cbb (get_item llb i))
          (define orr (+ (* (get_item ta ia) ca) cbb))
          (define org (+ (* (get_item tb ib) ca) cbb))
          (define orb (+ (* (get_item tc ic) ca) cbb))
          (define wap (get_item lwa i))
          (if (> wap 0.0) {
            (define sb2 (+ cb (get_item lks i)))
            (set! orr (+ orr (* wap (get_item ta sb2))))
            (set! org (+ org (* wap (get_item tb sb2))))
            (set! orb (+ orb (* wap (get_item tc sb2))))
          } #f)
          (Gfx.set_pixel x yy orr org orb)
          (set! x (+ x 1.0))
          (set! i (+ i 1.0))
        })
        ;; ---- 内圈：三点取样 + 两个常数系数（最热的一段）----
        (define jend (+ i ni))
        (while (< i jend) {
          (define ja (+ cb (get_item kka i)))
          (define jb (+ cb (get_item kkb i)))
          (define jc (+ cb (get_item kkc i)))
          (Gfx.set_pixel x yy
                         (+ (* (get_item ta ja) cx0) cx1)
                         (+ (* (get_item tb jb) cx0) cx1)
                         (+ (* (get_item tc jc) cx0) cx1))
          (set! x (+ x 1.0))
          (set! i (+ i 1.0))
        })
        ;; ---- 外圈（右）----
        (define kend (+ i nr))
        (while (< i kend) {
          (define ka2 (+ cb (get_item kka i)))
          (define kb2 (+ cb (get_item kkb i)))
          (define kc2 (+ cb (get_item kkc i)))
          (define ca3 (get_item lla i))
          (define cb3 (get_item llb i))
          (define orr3 (+ (* (get_item ta ka2) ca3) cb3))
          (define org3 (+ (* (get_item tb kb2) ca3) cb3))
          (define orb3 (+ (* (get_item tc kc2) ca3) cb3))
          (define wap3 (get_item lwa i))
          (if (> wap3 0.0) {
            (define sb3 (+ cb (get_item lks i)))
            (set! orr3 (+ orr3 (* wap3 (get_item ta sb3))))
            (set! org3 (+ org3 (* wap3 (get_item tb sb3))))
            (set! orb3 (+ orb3 (* wap3 (get_item tc sb3))))
          } #f)
          (Gfx.set_pixel x yy orr3 org3 orb3)
          (set! x (+ x 1.0))
          (set! i (+ i 1.0))
        })
      } #f)
      (set! ly (+ ly 1.0))
    })
  }))

(define draw
  (lambda () {
    (Gfx.draw_image IMG 0 0 SW SH)     ; 底图（玻璃外的区域 + 边缘 1px 由它托底）
    (if (== bgok 1) (draw_lens) #f)
    (if (== PANEL 1) (draw_panel) (draw_param_button))
  }))

;; ============================================================================
;; 六、参数面板（七个滑块）
;; ============================================================================

(define PANEL_Y 112)
(define ROW_Y0 130)
(define ROW_H 15)
(define TX0 84.0)
(define TX1 236.0)

(define draw_param_button
  (lambda () {
    (Gfx.rounded_rect 4 216 46 19 6 6 6 6 0 0 0 120)
    (Gfx.draw_text "参数" 12 220 235 240 248)
  }))

(define draw_slider
  (lambda (i y) {
    (define v (pv i))
    (define lo (get_item SMIN i))
    (define hi (get_item SMAX i))
    (define f (cl01 (/ (- v lo) (- hi lo))))
    (define kx (+ TX0 (* f (- TX1 TX0))))
    (Gfx.draw_text (get_item SNAME i) 8 (+ y 1) 210 216 226)
    (Gfx.draw_line TX0 (+ y 8) TX1 (+ y 8) 76 82 96)
    (Gfx.draw_line TX0 (+ y 8) kx (+ y 8) 118 176 236)
    (Gfx.fill_dot_aa_mode kx (+ y 8) 4.0 226 236 250 255)
    (Gfx.draw_text (fmt_num v (get_item SPREC i)) 244 (+ y 1) 226 232 244)
  }))

(define draw_panel
  (lambda () {
    (Gfx.rounded_rect 0 PANEL_Y SW (- SH PANEL_Y) 8 8 0 0 12 14 18 226)
    (Gfx.draw_text "液态玻璃 · 参数" 8 (+ PANEL_Y 2) 150 196 240)
    (Gfx.rounded_rect 268 (+ PANEL_Y 1) 46 15 4 4 4 4 60 62 74 255)
    (Gfx.draw_text "收起" 277 (+ PANEL_Y 2) 225 228 235)
    (define i 0)
    (while (< i SLIDER_N) {
      (draw_slider i (+ ROW_Y0 (* i ROW_H)))
      (set! i (+ i 1))
    })
  }))

;; 滑块 x → 值（按 step 量化）
(define slider_set
  (lambda (i tx) {
    (define lo (get_item SMIN i))
    (define hi (get_item SMAX i))
    (define st (get_item SSTEP i))
    (define f (cl01 (/ (- tx TX0) (- TX1 TX0))))
    (define v (+ lo (* f (- hi lo))))
    (define q (* st (Math.round (/ v st))))
    (if (< q lo) (set! q lo) #f)
    (if (> q hi) (set! q hi) #f)
    (if (not (== q (pv i))) {
      (set_item! PV i q)
      (apply_params)
      ;; 磨砂只换底图表；受光只影响 LA/LB（不必重建几何定表）；其余参数改动重建定表
      (if (== i 5)
          {
            ;; 磨砂只换底图表，且重建一张全屏表在浏览器里要 ~1s：拖动中只记目标档位，
            ;; 松手（或点按）时再重建一次，滑块跟手不会被建表卡住。
            (define fq (Math.round (Math.log2 (mx 1.0 (* 2.5 q)))))
            (if (< fq 0.0) (set! fq 0.0) #f)
            (if (> fq 3.0) (set! fq 3.0) #f)
            (set! FPEND fq)
          }
          (if (== i 6)
              {
                (rebuild_ab)
                (set! SHQ (Math.round (* SHINE 20.0)))
              }
              (set! GEOMD 1)))
      (set! FORCE 1)
    } #f)
  }))

;; ============================================================================
;; 七、输入：拖玻璃 / 点空白滑过去 / 参数面板
;; ============================================================================

(define dist2
  (lambda (px py)
    (+ (* (- px GX) (- px GX)) (* (- py GY) (- py GY)))))

(define row_of
  (lambda (y)
    (if (< y (- ROW_Y0 2))
        -1
        {
          (define i (Math.floor (/ (- y ROW_Y0) ROW_H)))
          (if (and (>= i 0) (< i SLIDER_N)) i -1)
        })))

;; 触屏：**边沿用锁存**（Touch.take_press / take_release），电平用于"按住拖动"。
(define handle_touch
  (lambda () {
    (define tx (Touch.x))
    (define ty (Touch.y))
    (define lvl (Touch.is_pressed))
    (define pe (Touch.take_press))
    (define re (Touch.take_release))
    (define press_edge (or pe (and lvl (== TPREV 0))))
    (define release_edge (or re (and (not lvl) (== TPREV 1))))
    (if press_edge { (set! TX tx) (set! TY ty) } #f)

    ;; ---- 按下沿 ----
    (if press_edge
        (if (== PANEL 1)
            (if (>= ty PANEL_Y)
                (if (and (>= tx 268) (< tx 314) (< ty (+ PANEL_Y 18)))
                    { (set! PANEL 0) (set! SEL -1) }
                    {
                      (set! SEL (row_of ty))
                      (if (>= SEL 0) (slider_set SEL tx) #f)
                    })
                { (set! PANEL 0) (set! SEL -1) })
            (if (and (>= tx 4) (< tx 50) (>= ty 216) (< ty 235))
                {
                  (set! PANEL 1)
                  (set! SEL -1)
                  (set! GRAB 0)
                  (if (> (+ GY RAD) (- PANEL_Y 4.0))
                      { (set! TGX GX) (set! TGY (- PANEL_Y (+ RAD 6.0))) (set! GLD 1) }
                      #f)
                }
                (if (< (dist2 tx ty) (* (+ RAD 10.0) (+ RAD 10.0)))
                    {
                      (set! GRAB 1)
                      (set! OFFX (- GX tx))
                      (set! OFFY (- GY ty))
                      (set! GLD 0)
                      (set! VX 0.0)
                      (set! VY 0.0)
                      (set! GX tx)
                      (set! GY ty)
                    }
                    {
                      (set! GRAB 0)
                      (set! TGX tx)
                      (set! TGY ty)
                      (set! GLD 1)
                    })))
        #f)

    ;; ---- 按住：跟手 / 拖滑块 ----
    (if lvl
        (if (== SEL -1)
            (if (== GRAB 1) { (set! GX (+ tx OFFX)) (set! GY (+ ty OFFY)) } #f)
            (slider_set SEL tx))
        #f)

    ;; ---- 松开沿 ----
    (if release_edge
        {
          (if (== GRAB 1) { (set! VX (* VX 0.7)) (set! VY (* VY 0.7)) } #f)
          (if (not (== FPEND (+ 0.0 FROSTQ))) { (set! FROSTQ FPEND) (set! FROSTD 1) } #f)
          (set! GRAB 0)
          (set! SEL -1)
          (set! TPREV 0)
        }
        (set! TPREV (if lvl 1 0)))
  }))

(define physics
  (lambda () {
    ;; 滑行/惯性按**真实毫秒**推进（视角觉帧率而变）。
    (define dms (mx 1.0 (mn 120.0 (- (Diag.ms) TK0))))
    (define kk (Math.exp (* -0.0166667 dms)))       ; e^(-dt/60ms)
    (define sk (* 0.0333333 dms))
    (define damp (Math.pow 0.9 sk))
    (if (== TPREV 0)
        {
          (if (== GLD 1)
              {
                (define ddx (- TGX GX))
                (define ddy (- TGY GY))
                (if (and (< (absf ddx) 0.7) (< (absf ddy) 0.7))
                    { (set! GX TGX) (set! GY TGY) (set! GLD 0) }
                    {
                      (set! GX (+ GX (* ddx (- 1.0 kk))))
                      (set! GY (+ GY (* ddy (- 1.0 kk))))
                    })
              }
              #f)
          (if (or (> (absf VX) 0.35) (> (absf VY) 0.35))
              {
                (set! GX (+ GX (* VX sk)))
                (set! GY (+ GY (* VY sk)))
                (set! VX (* VX damp))
                (set! VY (* VY damp))
              }
              { (set! VX 0.0) (set! VY 0.0) })
        }
        #f)
    ;; 速度归一到"每 33ms 的像素数"
    (if (== GRAB 1)
        {
          (define vr (/ 33.0 dms))
          (set! VX (+ (* VX 0.55) (* 0.45 (* (- GX X0) vr))))
          (set! VY (+ (* VY 0.55) (* 0.45 (* (- GY Y0) vr))))
        }
        #f)
    (define m 14.0)
    (if (< GX m) { (set! GX m) (set! VX 0.0) } #f)
    (if (> GX (- SW m)) { (set! GX (- SW m)) (set! VX 0.0) } #f)
    (if (< GY m) { (set! GY m) (set! VY 0.0) } #f)
    (if (> GY (- SH m)) { (set! GY (- SH m)) (set! VY 0.0) } #f)
    (define pt (if (and (== TPREV 1) (== SEL -1) (== GRAB 1)) 1.0 0.0))
    (set! PRESS (+ PRESS (* (- pt PRESS) (- 1.0 kk))))
    (if (< (absf (- pt PRESS)) 0.01) (set! PRESS pt) #f)
  }))

;; ============================================================================
;; 八、一拍
;; ============================================================================

(define force_redraw (lambda () (set! FORCE 1)))

(define tick
  (lambda () {
    (set! MS0 (Diag.ms))
    (define dnow (Diag.ms))
    (set! TK0 TKPREV)
    (set! TKPREV dnow)
    (EX.check)
    (set! X0 GX)
    (set! Y0 GY)
    (handle_touch)
    (physics)
    (apply_params)
    ;; ---- 定表维护：几何/受光/磨砂各自按需重建（拖动时只走"受光量化"分支）----
    (define shq (Math.round (* SHINE 20.0)))
    (if (not (== shq SHQ))
        {
          (set! SHQ shq)
          (if (== GEOMD 0) (rebuild_ab) #f)
        }
        #f)
    (if (== GEOMD 1) { (build_lut) (set! GEOMD 0) } #f)
    (if (== FROSTD 1) { (set! FROSTD 0) (build_tables) } #f)
    (define touched TPREV)
    (if (or (== FORCE 1)
            (== touched 1)
            (== PPRESS 1)
            (> PRESS 0.004)
            (== GLD 1)
            (> (absf VX) 0.001)
            (> (absf VY) 0.001)
            (not (== GX DGX))
            (not (== GY DGY))
            (not (== RAD DRAD)))
        {
          (draw)
          (EX.draw_button)
          (Gfx.refresh)
          (set! DGX GX)
          (set! DGY GY)
          (set! DRAD RAD)
          (set! FORCE 0)
        }
        #f)
    (set! PPRESS touched)
    (set! MST (- (Diag.ms) MS0))
    (set! FRAMES (+ FRAMES 1))
    (if (> (- (Diag.ms) DMS0) 400)
        {
          (set! DMS0 (Diag.ms))
          (display "[glass] x=") (display (Math.round GX))
          (display " y=") (display (Math.round GY))
          (display " r=") (display (Math.round RAD))
          (display " pr=") (display (Math.round (* 100.0 PRESS)))
          (display " k=") (display PANEL)
          (display " ms=") (display MST)
          (display " p=") (display (Math.round (pv 0)))
          (display "/") (display (fmt_num (pv 1) 2))
          (display "/") (display (fmt_num (pv 2) 2))
          (display "/") (display (fmt_num (pv 3) 2))
          (display "/") (display (fmt_num (pv 4) 2))
          (display "/") (display (fmt_num (pv 5) 1))
          (display "/") (display (fmt_num (pv 6) 2))
          (newline)
        }
        #f)
  }))

;; ============================================================================
;; 九、底图读不到时的错误画面（文案风格同 ripple）
;; ============================================================================

(define draw_error
  (lambda () {
    (Gfx.clear)
    (Gfx.set_font 2)
    (Gfx.draw_text "液态玻璃" 6 2 255 255 255)
    (Gfx.set_font 1)
    (Gfx.draw_text (String.concat "读取 " (String.concat IMG " 失败")) 6 100 255 80 80)
    (Gfx.draw_text "请将图片放入资源根目录" 6 120 180 180 180)
    (Gfx.draw_text "A返回" 6 220 180 180 180)
    (EX.draw_button)
    (Gfx.refresh)
  }))

(define error_tick
  (lambda () {
    (EX.check)
    (draw_error)
  }))

;; ============================================================================
;; 十、启动
;; ============================================================================

(define _timer 0)

(define sliders_init
  (lambda () {
    (define lo (cons 0 '()))
    (define hi (cons 0 '()))
    (define st (cons 0 '()))
    (define nm (cons 0 '()))
    (define pr (cons 0 '()))
    (define vv (cons 0 '()))
    (pop lo) (pop hi) (pop st) (pop nm) (pop pr) (pop vv)
    ;;          尺寸            斜面            弯曲             色散            放大             磨砂            受光
    (push lo 60.0)  (push hi 120.0) (push st 2.0)  (push nm "尺寸") (push pr 0.0) (push vv 104.0)
    (push lo 0.05)  (push hi 1.0)   (push st 0.01) (push nm "斜面") (push pr 2.0) (push vv 0.55)
    (push lo -1.0)  (push hi 3.0)   (push st 0.05) (push nm "弯曲") (push pr 2.0) (push vv 1.7)
    (push lo 0.0)   (push hi 3.0)   (push st 0.05) (push nm "色散") (push pr 2.0) (push vv 1.4)
    (push lo 1.0)   (push hi 2.0)   (push st 0.01) (push nm "放大") (push pr 2.0) (push vv 1.29)
    (push lo 0.0)   (push hi 12.0)  (push st 0.5)  (push nm "磨砂") (push pr 1.0) (push vv 0.0)
    (push lo 0.0)   (push hi 1.0)   (push st 0.05) (push nm "受光") (push pr 2.0) (push vv 0.8)
    (set! SMIN lo) (set! SMAX hi) (set! SSTEP st) (set! SNAME nm) (set! SPREC pr) (set! PV vv)
  }))

(EX.install_with force_redraw)

(if (null? (Gfx.image_size IMG))
    {
      (draw_error)
      (set! _timer (System.set_interval 200 error_tick))
    }
    {
      (sliders_init)
      (apply_params)
      (set! FROSTQ 0)
      (build_tables)
      (build_lut)
      (set! GEOMD 0)
      (set! FROSTD 0)
      (set! SHQ (Math.round (* SHINE 20.0)))
      (draw)
      (EX.draw_button)
      (Gfx.refresh)
      (set! DGX GX) (set! DGY GY) (set! DRAD RAD)
      (set! _timer (System.set_interval TICK_MS tick))
    })
