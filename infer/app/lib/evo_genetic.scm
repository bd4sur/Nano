;; ============================================================================
;; 演化算法（Genetic Algorithm）：“基因组 → 图像”的六档编码
;; —— 《演化算法》合集 app/evolution.scm 的「图像演化」页
;;
;; 本文件原本是独立 App（app/genetic.scm）。2026-11-30 与 app/tsp.scm 合并为一个
;; App《演化算法》（app/evolution.scm）后**降格为库**：
;;   · 不再自己装定时器、不再刷屏、不再管退出按钮与时间片——节拍/推屏/退出由宿主
;;     App 负责（与 app/lib/alife_*.scm 被 app/emergence.scm 并入后的分工完全相同）；
;;   · 对外入口：init / tick / draw / budget / steps / feed_key
;;     （键盘由宿主统一分发——(Key.take_press) 只能被一方取走；触屏（模式钮、
;;      「重新演化」按钮）仍由本库自己采样）；
;;   · 屏幕自适应（≥320×240）：页眉 / 图像 / 按钮带 / 页签栏四条带，128×128 的
;;     图像按**整数倍** MS 放大块内居中（见"画布与布局"段）；
;;   · 「退出」按钮归宿主，画在**右上角**；本库的模式钮在它左侧（同一页眉行）；
;;   · 「重新演化」用通用按钮控件（app/lib/button.scm）画在页签栏之上的按钮带里，
;;     不再是"一行文字 + 一条隐形热区"。
;;
;; 右上角切换钮（或 g/G）**循环六档**：16×16 → 32×32 → 64×64 → 三角 → 频域 → 四叉树。
;; 前三档是 C 版 ui_genetic.h 的逐格基因（原实现原样保留，三通道各自一个伊甸园）；
;; 后三档是本版新增的三种编码，共用同一个 GA 核（精英保留 / 5 元锦标赛 / 四切点段交叉 /
;; 单点变异）但换一套基因组与一套渲染器：
;;   · 三角（tri）   ：TRI_N=32 个三角形的 3 顶点 + RGB（9 基因/个，共 288 基因）——经典
;;                    "少量参数拟合图像"：适应度强耦合、非凸、局部极值多，GA 在真搜索；
;;   · 频域（dct）   ：16×16 图像的 6×6 低频 DCT 系数（每通道 36 个，共 108 基因）——
;;                    只能表达"低频/平滑"内容，画面是逐步成形的色块；
;;   · 四叉树（quad）：**变长基因组**，每个叶子一条记录 (depth, idx, r, g, b)，变异含
;;                    分裂 / 合并两种结构算子——这是 GA 独有的一类问题（变长染色体、
;;                    搜索空间本身随个体变化），逐格档与三角/频域档都做不到。
;; 三种新编码都用 **RGB 联合适应度**（单种群，误差 = 三通道逐像素 MSE 的平均）；
;; 三通道独立那套只属于逐格档（原实现的语义，不动）。
;; 三种新编码的"基因组 → 图像"都落在同一张 RES×RES 的重构缓冲 (buf-r/g/b) 上，因此
;; **适应度评的就是最后显示的那张图**（显示走 blit-buf，逐块 fill_rect）。
;;
;; 逐格三档（16/32/64）的历史说明、实测参数与踩坑见下面 ①~③ 与 doc/AGENTS.md 的四轮记录。
;;
;; ## 三种新编码：设计要点与实测（浏览器 wasm32 + 宿主回归台）
;;
;; 共同点：单种群、**RGB 联合适应度**（误差 = 三通道逐像素 MSE 的平均；四档口径一致，
;; 页眉 e: 可以直接横比）；渲染都落在 RES×RES 缓冲上，显示（blit-buf）就是评分的那张图。
;;
;; 速率（浏览器 wasm32，本版管线；逐格三档的速率见 ① 的表）：
;;     三角   ≈40 代/秒（32×32 重构 / 288 基因 / POP=4 / DRAW_EVERY=8）
;;     频域   ≈22 代/秒（16×16 重构 / 108 基因 / POP=4 / DRAW_EVERY=8）
;;     四叉树 ≈17 代/秒（64×64 重构 / 初始 256 叶 / POP=6 / DRAW_EVERY=8）
;; 收敛（宿主回归台 + 虚拟时钟，e: = 每像素每通道 MSE）：
;;     三角   250 代 2508 → 1250 代 1632（≈30 s：看得出人脸的三角形拼贴）
;;     频域   250 代 3199 → 2100 代 1113（≈50 s，之后压在表达式的下限上）
;;     四叉树 250 代 1578 → 500 代 802 → 1000 代 468（叶子 256 → 481 → 799 → 1024 顶格）
;; 误差量级参照（同一张目标图）：全图填均值 ≈4550/5154/5635（16/32/64 分辨率）；
;; 256 格的**均匀**马赛克 ≈1085。四叉树的 468 远好于它（细分落在需要的地方）；
;; 三角档 1632 对 32 个三角形也接近这类表达式的极限（再多就要加三角形数）。
;;
;; ### 三角档（tri）
;;   · 初始化：4×4 的格子、每格 2 个三角形 —— 32 个三角形**无缝铺满**画布（无黑洞）。
;;     随机撒的版本互相重叠、留下大片空洞，同样代数下误差差约 50%。
;;   · 交叉：切点对齐到"一个三角形的 9 个基因"（逐基因切会把 A 的顶点与 B 的颜色拼在
;;     一起，实测收敛慢一个量级）。
;;   · 变异：几何（挪一个顶点 ±6，1/8 概率全量程重掷）与颜色（朝重心处的参考色走
;;     65%）各占一半。混在一个子代里时，几何改动几乎总让子代变差，连带的"本来会更
;;     好"的改色也一起被淘汰。
;;
;; ### 频域档（dct）
;;   · 基：B_0(x)=1、B_u(x)=cos(πu(x+0.5)/16)（u≥1）。于是 DC 系数就是图像均值、
;;     细节系数落在 ±255 内，不需要另设标度；重构 img(x,y)=Σ_uΣ_v C[v][u]B_u(x)B_v(y)
;;     分离变量算（行缓存 + 逐像素），比全 2D 逐个求和快约 3 倍。
;;   · 只能表达 6×6 个低频 → 画面天生是"模糊色块"；实测在 e≈1110 处触底，那是这个
;;     表达式的下限（不是算法没收敛）。
;;   · 变异：一次改一个系数（±30，1/10 概率全量程重掷；DC 钳在 0..255）。
;;
;; ### 四叉树档（quad）—— 变长基因组
;;   · 基因组 = 扁平记录序列（stride 5）：(depth, idx, r, g, b)；叶子恰好**划分**画布。
;;     初始化是均匀深度 4（16×16 = 256 个叶子）。
;;   · **格号算术**：深度 d 的行宽 W = 2^d、格号 = cy*W + cx，所以孩子不是 4i+j（要把
;;     cy、cx 各自乘 2，位交错）、父亲也不是 floor(i/4)（要去掉两者最低位）。按 4i+j 写
;;     会在"行边界"处错位（d=4 的 idx=16 父亲应是 0 却被算成 4），分裂/合并于是同时
;;     产生空洞与重叠（各 32~128 px），细分彻底失效（叶子数卡在 280、误差卡在 1550）。
;;   · 交叉：**子树交换**——取 A 的随机一个叶子那块，用 B 中覆盖该块的子树替换，方向
;;     随机。不用段交叉：两个完整划分拼出来会重叠 + 留空洞（实测空洞占三成面积，
;;     误差里全是"没画到的黑格"）。方向必须随机：只往一个方向换会单调膨胀（实测
;;     250 代从 174 叶涨到 1723 叶，直接把堆吃光）。
;;   · 变异：**改色与结构分开**（各一半）——改色是 8 次"朝该叶中心处参考色走 65%"的
;;     定向步骤；结构是"分裂一个叶（偏向最差叶）/ 合并四兄弟"。混在一起时结构改动
;;     往往让子代变差，把连带的改色一起拖死（实测 600 代才降 25% 误差）。
;;   · 分裂时子叶颜色按参考色定向初始化（不是原样继承父色）：否则"分裂"对图像几乎
;;     没有改变、子代总被淘汰，叶子数永远长不上去（实测 1100 代停在 286 叶、误差 1550）。
;;   · 诊断行带 `n=`（精英叶子数），可以直接看细分发生。
;;
;; 参考实现：infer/ui_genetic.h（C 版，STATE_GENETIC，"小游戏 → 遗传算法拟合图像"）。
;; 结构逐条对应（三通道各自独立的伊甸园）：基因 = 网格上一个通道的亮度；适应度 = 1/MSE
;; （MSE 为 0 时取 1e30）；精英保留（最优个体进新种群第 0 位）；k 切点排序交叉（落在
;; [p0,p1] 与 [p2,p3] 内取父 A，其余取父 B）；随机单点变异；画面 = 三通道最优个体合成，
;; 居中、每格 4×4 像素；页眉 "演化算法 | 代数:N"；底部 "点此重新演化" 热区。
;;
;; ## 与 C 版的差异（三条，都有实测依据，见 doc/AGENTS.md 的 2026-11-28 条目；只管逐格三档）
;;
;; ① **算子参数按"墙钟进化速度"实测重选**（不是拍脑袋）：用 C 仿真复刻本算法的每个算子，
;;    以"评估一个基因的 VM 指令量"为统一成本、按实测吞吐（≈630k 基因评估/秒，wasm32）
;;    折算成墙钟时间，扫了 网格 × 种群 × 交叉/变异概率 × 变异量程 × 选择算子：
;;      · 变异量程：C 版 `gene[pos] = random_float()` 写的是 [0,1)，渲染时截断成近黑——
;;        等于把像素抹黑而不是重新取值，变异因此**不提供任何探索**：45 秒后重建误差仍
;;        停在 7800（满分约 11000），几乎不进化。改为全量程 [0,255) 后同一时间降到 1100。
;;      · 选择算子：1/MSE 轮盘赌在种群内只差几个百分点（压力极弱）→ 改 5 元锦标赛；
;;        同样是 45 秒，误差 7800 → 1100（约 7× 差距）。
;;      · 变异概率：1.0 > 0.6 > 0.3 > 0.1（变异是唯一的取值探索手段）。
;;      · 种群：**6**（不是 64）——每代成本正比于 POP，而每代进度在 POP≈6 后饱和，
;;        所以小种群反而更快；交叉概率 0.5/0.9/0.3 差异在噪声内，保留 C 版的 0.5。
;;      · 网格：**16×16 / 32×32 / 64×64** 三档（现在挂在同一个模式钮的前三位上）
;;        （C 版固定 64×64 = 4096 基因）。浏览器 wasm32 实测（本版管线）：
;;          16×16   256 基因  POP=4  ≈290 代/秒   收敛 ≈3 s    每格 8 px（默认，最快）
;;          32×32  1024 基因  POP=4  ≈175 代/秒   收敛 ≈41 s   每格 4 px
;;          64×64  4096 基因  POP=6   ≈36 代/秒   err≈2e3 @2 min，≈6.7e2 @4 min  每格 2 px
;;        64×64 就是 C 版的分辨率，但它天生慢一个量级：每代成本 ∝ 基因数，而"每代进度"
;;        并不随基因数变快——同一套算子在 4096 基因上要跑几千代才收敛。64 档的搜索结论
;;        与另两档略不同（见下面 ① 的表：POP=6、变异位点仍取 1；位点取 3~4 时前 60 s 更快
;;        但 4 分钟后误差反而高 2 倍）。像素边界由 (build-grid) 的边界表算出来，
;;        不要求 GRID 整除 128。
;; ② **全力计算、低频绘制**：一拍连续推进 BATCH 代（三通道各一代算一代），只每
;;    DRAW_EVERY 代画一帧（默认 24 代 → 16×16 档 ≈12 帧/秒、32×32 档 ≈7.5 帧/秒）。同时把本 App 的解释器
;;    时间片提到上限 (App.set_timeslice 1250000)，减少 JS↔wasm 的帧边界开销，
;;    同样的 VM 时间全部用来进化。
;;    实测 16×16 档 **≈290 代/秒**、32×32 档 ≈175 代/秒（浏览器 wasm32；旧版"每拍一代
;;    三通道 + 每拍推屏"只有 8.8 代/秒，前者 33×），画面上一次还是一片雪花、下一次已经
;;    显出五官（16×16 档 ≈3 s 收敛）。
;;    C 版是每帧 10 代 × 三通道 + 每帧推屏。
;;    顺带实测：绘制本身几乎不占算力——DRAW_EVERY 取 24 / 64 / 128（8 / 3 / 1.5 帧/秒）
;;    时 16×16 档都是 ≈290~300 代/秒（VM 才是瓶颈）。取 24 是为了画面够跟手。
;; ③ **输入采样与计算解耦**：触摸每**代**采样一次（≈10 ms 粒度），而不是每帧一次。
;;    (native Touch) 的边沿是电平采样差分派生的，一拍 >~100 ms 时一次 ~150 ms 的点按
;;    会被整段漏掉（见 am_native_Touch.h）；把采样塞进计算循环内部即可彻底避免。
;;    键盘不在这里：宿主 App 每拍取一次按下沿并经 feed_key 转发（键沿是锁存的，不会丢）。
;;    退出走灵机 App 的统一出口（宿主 app/lib/exit.scm：底部页签栏右下的「退出」按钮 +
;;    硬 A/ESC 弹宿主全局确认框），而不是 C 版直接切回游戏菜单。字体统一用 12px 抗锯齿。
;;
;; ## 其它
;;   · 内联图与 C 版 image_rgb888 逐字节相同（64×64 RGB888，12288 个分量），加载时按
;;     GRID 网格做盒式平均降采样（本版 4×4 → 16×16）；解析期 VM 峰值约 7 MB，
;;     最小可用池 ≈14 MB（WASM 宿主 56/80 MB；ESP32 的 2 MB 池装不下这张表）。
;;   · 精英（种群第 0 位）的适应度上代已算过，`eval-rest` 跳过重算（省 1/POP 评估量）。
;;   · 书写约定（本解释器的坑，详见 app/turtle.scm 头部）：算术/比较恒二元；没有一元取负
;;     （写 (- 0 x)）；/ 与 mod 恒浮点 → 下标一律 Math.floor 收口；不用 let/list/map/append；
;;     define 只写在 lambda 体顶层（循环体的 define 会被提升，可复用同名临时量）；
;;     '() 是模块级静态槽 → 空表一律 (cdr (cons 0 '())) 现造；cond 每子句一个表达式。
;; ============================================================================

;; 运行环境：灵机（Animac）解释器 + Nano Gfx / Touch / App 本地库。
;; 注意：本库**不** import exit.scm——退出按钮归宿主 App（页签栏右下角）。
(native Gfx)
(native Math)
(native String)
(native Touch)
(import BTN "app/lib/button.scm") ; 通用按钮控件（右上角模式钮：三种网格 + 三种新编码）

;; ---- 画布与布局（**相对尺寸**：以 320×240 为设计基准，启动时现算）--------------
;; 四条横向带（自上而下）：
;;   ① 页眉     y 0..BAR_H        （"图像演化 | 代数:N | e:N"；右上角是宿主画的
;;                                  「退出」按钮 + 本页的模式钮）
;;   ② 图像     剩余高度里**按最大可行比例 MS 缩放并居中**的 128×128 图
;;   ③ 按钮带   y BAND_Y..TAB_Y    （「重新演化」通用按钮，水平居中）
;;   ④ 页签栏   y TAB_Y..SH        （宿主画）
;;
;; 量出来的相对比例（320×240 + 中号 12px：行高 15 / 墨高 11 基准）：
;;   页眉 12                → **round(1.6 × 中号行高)**（需求；栏内文字/按钮垂直居中）→ 24
;;   页眉字 12px@(0,0)       → 中号语义档位（放不下时逐 px 收小）                12@(2,6)
;;   模式钮 52×16 @(212,2)   → 高 = 按钮高 BTH（栏内居中）、宽 = max(52K, 最长标签 + 2×8K)；
;;                             右缘 = 屏宽 − 退出钮宽 − 退出钮边距 − 6K；@(214,4) 52×16
;;   按钮带 26              → BTH + 2×5K（BTH = max(16K, 行高 + 2K)）                26
;;   「重新演化」钮 72×16      → 宽 = max(72K, 标签实测宽 + 2×12K)，带内水平垂直居中   72×16
;;   图像 128 逻辑边长       → 不变；屏上按最大可行比例 MS 缩放并居中            166（MS≈1.3）
;;
;; 图像比例 MS = min(W/128, 图像可用高/128) 是**小数**（与 vcodec 的图形窗口同一口径）：
;; 逐格边界 = round(逻辑边界×MS)，相邻格共用同一取整边界，因此既不留缝也不相叠
;; （块宽最多相差 1px）。整数倍在任意分辨率下做不到“填满可用区且不越界”。
;; BAR_H / TAB_H / 右上角「退出」按钮的宽与边距都由宿主 app/evolution.scm 经
;; (set_layout 页眉高 页签栏高 退出钮宽 退出钮边距) 交付（两条栏高都 =
;; round(1.6 × 中号行高)，单一事实来源）。

;; 本解释器没有 min/max/rnd（manual.md），且顶层 define 的初值按书写顺序求值，
;; 故这些小工具放在**用到它们的语句之前**（下面"小工具"段不再重复定义）。
(define mini (lambda (a b) (if (< a b) a b)))
(define maxi (lambda (a b) (if (> a b) a b)))
(define rnd (lambda (x) (Math.round x)))

(define SW 320)                            ; 画布宽（layout 现测）
(define SH 240)                            ; 画布高
(define SC 1.0)                            ; min(SW/320, SH/240)
(define K 1.0)                             ; 设计→屏幕比例（跟字号走，上限 SH/240）
(define PM 12)                             ; 中号有效字号（px）
(define LM 15)                             ; 中号行高
(define IM 11)                             ; 中号墨高

(define IMG_W 128)                         ; 合成图的**逻辑**边长（与 C 版 64×2 相同）
;; 三档基因网格（模式钮循环切换）：边长 16 / 32 / 64 → 基因数 256 / 1024 / 4096。
;; 每格在屏幕上的像素边界由 (build-grid) 算成边界表 bx/by（GRID+1 项），因此不要求整除 128。
(define grids   '(16 32 64))
(define GRID 16)                           ; 当前网格边长（由 load-grid 设置）
(define N 256)                             ; 当前单通道基因数（GRID²）
(define bx (cdr (cons 0 '())))
(define by (cdr (cons 0 '())))
(define BAR_H 24)                          ; 页眉高（宿主交付 = round(1.6 × 中号行高)）
(define TAB_H 24)                          ; 宿主页签栏高（宿主交付）
(define TAB_Y 216)                         ; 页签栏顶边
(define BAND_H 26)                         ; 页签栏之上的按钮带
(define BAND_Y 190)                        ; 按钮带顶边
(define IMG_AREA_H 160)                    ; 图像可用高
(define MS 1)                              ; 图像缩放比例（小数，见 layout）
(define IMG_PX 128)                        ; 图像实际像素边长（= 128×MS）
(define OX 0)                              ; 图像左上角 x（居中）
(define OY 24)                             ; 图像左上角 y（块内居中）
(define HF 12)                             ; 页眉字号（px）
(define HY 6)                              ; 页眉文字墨迹顶（栏内垂直居中）
(define BH 16)                             ; 栏内按钮高（模式钮 / 重新演化）
(define BF 12)                             ; 按钮标签字号（px）
(define MB_W 52)                           ; 模式钮宽
(define MB_X 214)                          ; 模式钮左上角 x
(define MB_Y 4)                            ; 模式钮左上角 y（页眉内居中）
(define RB_W 72)                           ; 「重新演化」钮宽
(define RB_X 124)                          ; 「重新演化」钮左上角 x
(define RB_Y 195)                          ; 「重新演化」钮左上角 y
(define EX_W 46)                           ; 宿主「退出」钮宽（宿主交付，排版让位用）
(define EX_M 4)                            ; 其右缘边距（宿主交付）

(define u (lambda (n) (if (<= n 0) 0 (maxi (rnd (* n K)) 1))))
(define twp (lambda (px s) (Gfx.text_width_px px s)))
(define line_h_of
  (lambda (px fb) {
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (maxi (rnd (get_item fi 2)) 1) fb) }))
(define ink_h_of
  (lambda (px fb) {
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
    (if (list? gm) (maxi (rnd (+ (get_item gm 1) (get_item gm 2))) 1) fb) }))
;; 能放进 maxw 的最大字号（下限 8px）
(define fit_px
  (lambda (s maxw px) {
    (define p px)
    (while (and (> p 8) (> (twp p s) maxw)) (set! p (- p 1)))
    p }))

;; 模式钮最宽的标签（"16×16" / "32×32" / "64×64" / "四叉树" 里取最宽）
(define widest_label
  (lambda () {
    (define w (twp BF "四叉树"))
    (if (> (twp BF "32×32") w) (set! w (twp BF "32×32")) #f)
    (if (> (twp BF "16×16") w) (set! w (twp BF "16×16")) #f)
    w }))

;; 版面现算（启动时；(set_layout) 也会调）。draw_* 只读这里的模块级变量。
(define layout
  (lambda ()
    (define kx 0.0)
    (define ky 0.0)
    (define kf 0.0)
    (define pxm 12)
    (define pxl 16)
    {
      (set! SW (maxi (rnd (Gfx.width)) 1))
      (set! SH (maxi (rnd (Gfx.height)) 1))
      (set! kx (/ (* 1.0 SW) 320.0))
      (set! ky (/ (* 1.0 SH) 240.0))
      (set! SC (maxi (mini kx ky) 0.01))
      (set! pxm (maxi (rnd (Gfx.font_role_px 1)) 8))
      (set! pxl (maxi (rnd (Gfx.font_role_px 2)) 8))
      (if (< pxl pxm) (set! pxl pxm) #f)
      (set! kf (maxi (/ (* 1.0 pxm) 12.0) (/ (* 1.0 pxl) 16.0)))
      (set! K (mini (maxi (mini kx ky) kf) ky))
      (if (< K 0.35) (set! K 0.35) #f)
      (set! PM (mini pxm (maxi (rnd (* 12.0 K)) 8)))
      (set! LM (line_h_of PM 15))
      (set! IM (ink_h_of PM 11))
      ;; ---- ① 按钮：高 = max(16K, 行高 + 2K)，但不能超过页眉可用高 ----
      (set! BF PM)
      (set! BH (maxi (rnd (* 16.0 K)) (+ LM (u 2))))
      (if (> BH (- BAR_H (* 2 (u 2)))) (set! BH (maxi 1 (- BAR_H (* 2 (u 2))))) #f)
      ;; ---- ② 四条带 ----
      (set! TAB_Y (- SH TAB_H))
      (set! BAND_H (+ BH (* 2 (u 5))))
      (set! BAND_Y (- TAB_Y BAND_H))
      (set! IMG_AREA_H (- BAND_Y BAR_H))
      ;; 图像比例 MS 是**小数**（能放进图像区、且不超出屏宽的最大比例，同 vcodec 的
      ;; 图形窗口口径）：逐格边界各自取整，相邻格共用同一取整边界，因此不会留缝；
      ;; 块宽最多相差 1px。整数倍做不到“任意分辨率”——比如 480×360 的可用高 250/128
      ;; = 1.95，取整只能 1 倍（图只占 2/7 屏高）。
      ;; 图形块与页眉/按钮带之间各留 u(3) 的呼吸位
      (set! MS (mini (/ (* 1.0 (- SW (* 2 (u 3)))) IMG_W)
                     (/ (* 1.0 (- IMG_AREA_H (* 2 (u 3)))) IMG_W)))
      (set! IMG_PX (Math.floor (* IMG_W MS)))
      (set! OX (Math.floor (/ (- SW IMG_PX) 2)))
      (set! OY (+ BAR_H (Math.floor (/ (- IMG_AREA_H IMG_PX) 2))))
      ;; ---- ③ 页眉右上角的模式钮（宿主「退出」钮左侧，栏内垂直居中）----
      (set! MB_W (maxi (rnd (* 52.0 K)) (+ (widest_label) (* 2 (u 8)))))
      (set! MB_X (- (- (- SW EX_M) EX_W) (+ (u 6) MB_W)))
      (set! MB_Y (maxi 0 (Math.floor (/ (- BAR_H BH) 2.0))))
      ;; ---- ④ 按钮带里的「重新演化」（带内水平 + 垂直居中）----
      (set! RB_W (maxi (rnd (* 72.0 K)) (+ (twp BF "重新演化") (* 2 (u 12)))))
      (set! RB_X (Math.floor (/ (- SW RB_W) 2)))
      (set! RB_Y (+ BAND_Y (Math.floor (/ (- BAND_H BH) 2.0))))
      ;; ---- ⑤ 页眉文字：墨迹盒居中，且不得压到模式钮 ----
      (set! HF (fit_px "图像演化 | 代数:888888 | e:8888" (- (- MB_X (u 2)) (u 4)) PM))
      (set! HY (maxi 0 (Math.floor (/ (- BAR_H IM) 2.0))))
      (style_btns)
      (diag_layout)
    }))

;; 两枚通用按钮（模式钮 / 重新演化）的样式与几何：字号取**显式 px**（512+BF），
;; 这样按钮内标签跟本页字号一致（BTN 的裁剪/墨迹补偿也按同一字号算）。
(define style_btns
  (lambda () {
    (BTN.set_font gbtn (+ 512 BF))
    (BTN.set_text_color gbtn 225 228 235)
    (BTN.set_bg gbtn 60 62 74)
    (BTN.set_active_bg gbtn 116 172 226)
    (BTN.set_border gbtn 120 124 140)
    (BTN.set_radius gbtn (u 4))
    (BTN.set_pos gbtn MB_X MB_Y)
    (BTN.set_size gbtn MB_W BH)
    (BTN.set_font rbtn (+ 512 BF))
    (BTN.set_text_color rbtn 225 228 235)
    (BTN.set_bg rbtn 60 62 74)
    (BTN.set_active_bg rbtn 116 172 226)
    (BTN.set_border rbtn 120 124 140)
    (BTN.set_radius rbtn (u 4))
    (BTN.set_pos rbtn RB_X RB_Y)
    (BTN.set_size rbtn RB_W BH)
    (BTN.set_label rbtn "重新演化")
    #t }))

;; 宿主 app/evolution.scm 交付版面参数（页眉高 / 页签栏高 / 右上角退出钮宽与边距）
(define set_layout
  (lambda (bar tab exw exm)
    {
      (set! BAR_H (maxi (rnd bar) 1))
      (set! TAB_H (maxi (rnd tab) 1))
      (set! EX_W (maxi (rnd exw) 1))
      (set! EX_M (maxi (rnd exm) 0))
      (layout)
    }))

;; 诊断行（e2e 探针据此断言版面；每次 layout 一条）
(define diag_layout
  (lambda () {
    (display "[genetic] layout screen=") (display SW) (display "x") (display SH)
    (display " k=") (display (Math.to_fixed K 3))
    (display " pm=") (display PM)
    (display " lh=") (display LM)
    (display " im=") (display IM)
    (display " barh=") (display BAR_H)
    (display " tabh=") (display TAB_H) (display " taby=") (display TAB_Y)
    (display " bh=") (display BH)
    (display " band=") (display BAND_Y) (display ",") (display BAND_H)
    (display " img=") (display OX) (display ",") (display OY)
    (display ",") (display IMG_PX) (display " ms=") (display MS)
    (display " mb=") (display MB_X) (display ",") (display MB_Y)
    (display ",") (display MB_W) (display ",") (display BH)
    (display " rb=") (display RB_X) (display ",") (display RB_Y)
    (display ",") (display RB_W) (display ",") (display BH)
    (display " hf=") (display HF) (display " hy=") (display HY)
    (display " exw=") (display EX_W) (display " exm=") (display EX_M)
    (newline) }))

;; ---- 计算/绘制节拍（见头部 ②③）--------------------------------------------

(define budget 1250000)                    ; 本页需要的单帧时间片（宿主的 (App.set_timeslice budget) 取它）
(define BATCH 6)                           ; 每拍推进的完整代数（逐格档 = 三通道各一代）
(define DRAW_EVERY 24)                     ; 每多少代画一帧（逐格档 24、新编码档 8，见 load-*）
(define STAT_EVERY 1000)                   ; 每多少代打一行诊断（GENETIC stat ...）

;; ---- 算子参数（**逐网格**实测重选，见头部 ① 的两张表）---------------------------
;; 下表下标与 grids 一一对应（16 / 32 / 64）。搜索结论：
;;   16/32 档：POP=4、tour5、pc=0.5、pm=1.0、位点 1（两档完全相同）
;;   64 档  ：POP=6、其余同上（POP 4/5/6/8 × 位点 1/2/3/4 实测，见 doc/AGENTS.md）
;; （POP=4、锦标赛 5 元、交叉 0.5、每子代 1 个变异位点、变异取值全量程 255），
;; 差别只在网格本身（→ 代速率与收敛时间）。若以后某一档要单独调，改对应元素即可。

(define cfg-pop   '(4 4 6))                  ; 种群规模（C 版 64）；64 档实测 6 最快
(define cfg-tour  '(5 5 5))                  ; 锦标赛选择规模（C 版是轮盘赌）
(define cfg-pc    '(0.5 0.5 0.5))            ; 交叉概率（同 C 版 G_CROSSOVER_PROB）
(define cfg-pm    '(1.0 1.0 1.0))            ; 变异概率（C 版 0.1）
(define cfg-sites '(1 1 1))                  ; 每个子代的变异位点数（C 版固定 1）
(define MUT_RANGE 255)                     ; 变异取值上界（C 版写 [0,1)，见头部 ①）

(define POP 4)                             ; 当前种群规模（由 load-grid 按 cfg-pop 设置）
(define TOUR_K 5)                          ; 当前锦标赛规模
(define P_CROSS 0.5)                       ; 当前交叉概率
(define P_MUT 1.0)                         ; 当前变异概率
(define MUT_SITES 1)                       ; 当前变异位点数

;; ---- 模式表（切换钮循环的六档）----------------------------------------------
;; 下标 0..5 = 钮上的标签；KIND 是该档的编码类型：
;;   0 = 逐格基因（原实现，三通道独立）   1 = 三角形   2 = 频域（DCT）   3 = 四叉树
;; 前三档共用 ``逐格'' 那套代码，差别只有网格边长（grids 表按 msel 下标取）。
(define kinds  '(0 0 0 1 2 3))
(define labels '("16×16" "32×32" "64×64" "三角" "频域" "四叉树"))
(define tags   '("g" "g" "g" "tri" "dct" "quad"))   ; 诊断行用的 ASCII 名
(define nmodes 6)
(define msel 0)                            ; 当前在模式表里的下标（0..5）
(define KIND 0)                            ; 当前编码类型（见上）

;; ---- 三种新编码的常量 --------------------------------------------------------
;; 重构分辨率 RES：每格在 128×128 图像区的像素边长 = 128/RES（由 (build-grid) 算边界表）。
;; 选值都是按"每个个体一次求值"的 VM 指令量估的（见 doc/AGENTS.md 的五轮条目）：
;;   三角 32×32（1024 格 + 三角形光栅化）、频域 16×16（256 格 × 可分离 IDCT）、
;;   四叉树 64×64（= 源图分辨率，叶子直接落在源像素上）。
(define TRI_RES 32)                        ; 三角档重构网格边长
(define TRI_N 32)                          ; 三角形个数（基因数 = 32×9 = 288）
(define TRI_STRIDE 9)                      ; 每个三角形的基因：x1 y1 x2 y2 x3 y3 r g b
(define TRI_LEN 288)
(define DCT_RES 16)                        ; 频域档重构网格边长
(define DCT_N 6)                           ; 每维取 6 个低频 → 36 个系数/通道
(define DCT_K 36)                          ; DCT_N²
(define DCT_LEN 108)                       ; 3 通道 × 36
(define Q_RES 64)                          ; 四叉树档重构网格边长（= SRCW）
(define Q_STRIDE 5)                        ; 每条叶子记录：(depth idx r g b)
(define Q_MAXD 6)                          ; 最深深度（64 = 2⁶）
(define Q_MAXL 1024)                       ; 叶子数上限（限制变长基因组与交叉代价）
(define Q_INITD 4)                         ; 初始四叉树深度（256 个叶子 = 16×16 马赛克）

;; 三种新编码的 GA 参数（下标 = KIND；逐格档的同类参数在 cfg-* 里）
(define gen-pop   '(4 4 4 6))
(define gen-tour  '(5 5 5 5))
(define gen-pc    '(0.5 0.5 0.5 0.5))
(define gen-pm    '(1.0 1.0 1.0 1.0))
(define gen-sites '(1 1 1 1))              ; 每子代的变异次数（四叉树的"多次"在算子内部）

;; ---- 模块级状态 -------------------------------------------------------------
;; 三个"伊甸园"各自：参考向量 ref / 种群 pop（POP 个个体的表）/ 适应度 fit（POP 个浮点）
;; 约定：pop 的第 0 个个体永远是上一代的最优个体（精英保留，同 C 版 next_generation），
;; 其适应度缓存在 bfit-* 里（避免每代重算）。

(define gen 0)                             ; 代数（逐格档三通道各一代算一代；新编码档一代 = 一个联合种群）
(define draw-gen 0)                        ; 上次绘制时的代数（控制绘制节流）
(define ref-r '()) (define ref-g '()) (define ref-b '())
(define pop-r '()) (define pop-g '()) (define pop-b '())
(define fit-r '()) (define fit-g '()) (define fit-b '())
(define bfit-r 0.0) (define bfit-g 0.0) (define bfit-b 0.0)   ; 精英适应度缓存
(define out-total 0.0)                     ; 求值输出：适应度总和
(define out-best 0)                        ; 求值输出：最优个体下标
(define out-max 0.0)                       ; 求值输出：最优适应度
(define dirty 1)                           ; 画面脏标记（见 take_dirty）

;; 当前重构分辨率（逐格档 = GRID；三角 32 / 频域 16 / 四叉树 64）与像素边界表 bx/by
(define RES 16)

;; 参考向量缓存：每档分辨率一份三通道表 (r g b)，首次用到时降采样并记住
(define refs16 '()) (define refs32 '()) (define refs64 '())
(define ref-j '())                        ; 三种新编码当前用的三通道参考表（= refs-at RES）

;; 三种新编码的联合种群（单一 RGB 基因组）
(define gpop '())                         ; POP 个基因组（第 0 位永远是精英）
(define gfit '())                         ; POP 个适应度（1/MSE）
(define gbfit 0.0)                        ; 精英适应度缓存

;; 重构缓冲：RES×RES 的三张通道表（与屏幕上的 128×128 图像逐格对应）
(define zero-buf '())                     ; RES² 个 0 的模板（渲染前整表拷贝清空）
(define buf-r '()) (define buf-g '()) (define buf-b '())
(define drow '())                         ; 频域档可分离 IDCT 的行缓存（3×DCT_N×DCT_RES）
(define bas '())                          ; 频域档余弦基表（DCT_N×DCT_RES）

;; 交叉用的四个切点表（模块级、只在加载时建一次；每次交叉原地覆写 + 冒泡排序）
(define cuts (cdr (cons 0 '(0 0 0 0))))

;; 右上角的模式切换钮（样式/几何由 (style_btns) 在 layout 里设）
(define gbtn (BTN.new))
;; 按钮带里的「重新演化」（通用按钮控件；几何同上）
(define rbtn (BTN.new))

;; ---- 随机数 ---------------------------------------------------------------
;; (Math.random) 返回 [0,1) 且由宿主按时间播种，够用且无需自造 LCG。
;; rnd-int 与 C 版 g_random_int(n) 同义：返回 [0,n) 的整数（浮点经 Math.floor 收口）。

(define rnd-int (lambda (n) (Math.floor (* n (Math.random)))))

;; ---- 小工具（本解释器没有 let/list/append；min/max 已在布局段定义）------------

(define clampf (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
;; 整表拷贝：cons/cdr 是 C 侧 memcpy，两条 VM 指令就完成一次拷贝（各 App 通用手法）
(define copy-list (lambda (l) (cdr (cons 0 l))))
;; n 个 0 的模板表（渲染前整表拷贝当"清屏"用，比 n 次 set_item! 便宜）
(define mk-zero
  (lambda (n) {
    (define l (cdr (cons 0 '())))
    (define i 0)
    (while (< i n) { (push l 0) (set! i (+ i 1)) })
    l}))

;; ---- 每格的像素边界表 ------------------------------------------------------
;; bx/by 的边长 = 当前重构分辨率 RES（逐格档 = GRID，三角 32、频域 16、四叉树 64）。
;; 边界表使 RES 不必整除 128（不必是 2 的幂）：bx[i] = floor(i×128/RES)。

(define build-grid
  (lambda () {
    (define i 0)
    (set! bx (cdr (cons 0 '())))
    (set! by (cdr (cons 0 '())))
    (while (<= i RES) {
      (push bx (Math.floor (/ (* i IMG_W) RES)))
      (push by (Math.floor (/ (* i IMG_W) RES)))
      (set! i (+ i 1)) })
  }))

;; ---- 参考向量：64×64 RGB888 → 三张 R×R 的盒式平均通道表 ---------------------
;; 映射与绘制端**同一套**：像素 (x,y) 属于格子 (floor(y*R/64), floor(x*R/64))。
;; 因此 R 不必整除 64（16/32/64 是整块），每个格子取其覆盖像素的平均值，
;; 整幅参考图始终覆盖完整的 64×64（早期版本用 FAC=floor(64/GRID) 采样，GRID=24 时只覆盖
;; 左上 48×48 的一块——画出来是"被裁掉一角的图"，与仿真对不上）。
;; 代价：一次 4096 像素 × (3 读图 + 3 读累加表 + 3 写累加表) ≈ 5 万次本地库/内建调用
;; （≈50 ms）；本版把三档（16/32/64）都**缓存**起来（refs-at），切档不再重建。

;; 原图边长（内联数据的 64×64）；三张参考表 / 四叉树的源像素都按它算
(define SRCW 64)

;; (refs-at R) → 三元素表 (r g b)，每个元素是 R² 长的浮点通道表；首次用到时现算并缓存。
;; 为什么要缓存：三种新编码的分辨率固定（32/16/64），逐格档又可以在 16/32/64 之间切；
;; 一次降采样 ≈50 ms，切档时重建会卡一下（帧间隔明显变长）。

(define refs-at
  (lambda (R) {
    (define v '())
    (if (== R 16) (set! v refs16)
        (if (== R 32) (set! v refs32)
            (set! v refs64)))
    (if (null? v) {
      (set! v (refs-of R))
      (if (== R 16) (set! refs16 v)
          (if (== R 32) (set! refs32 v)
              (set! refs64 v)))
    } #f)
    v}))

(define refs-of
  (lambda (R) {
    (define sr (cdr (cons 0 '())))
    (define sg (cdr (cons 0 '())))
    (define sb (cdr (cons 0 '())))
    (define cnt (cdr (cons 0 '())))
    (define nn (* R R))
    (define y 0) (define x 0) (define i 0)
    (define c 0) (define idx 0) (define n 0)
    ;; 先铺 R² 个 0（累加器 + 计数）
    (while (< i nn) {
      (push sr 0.0) (push sg 0.0) (push sb 0.0) (push cnt 0)
      (set! i (+ i 1)) })
    (while (< y SRCW) {
      (set! x 0)
      (while (< x SRCW) {
        (set! c (+ (* (Math.floor (/ (* y R) SRCW)) R)
                   (Math.floor (/ (* x R) SRCW))))
        (set! idx (* (+ (* y SRCW) x) 3))
        (set_item! sr c (+ (get_item sr c) (get_item image_rgb888 idx)))
        (set_item! sg c (+ (get_item sg c) (get_item image_rgb888 (+ idx 1))))
        (set_item! sb c (+ (get_item sb c) (get_item image_rgb888 (+ idx 2))))
        (set_item! cnt c (+ (get_item cnt c) 1))
        (set! x (+ x 1)) })
      (set! y (+ y 1)) })
    ;; 求平均
    (set! i 0)
    (while (< i nn) {
      (set! n (get_item cnt i))
      (set_item! sr i (/ (get_item sr i) n))
      (set_item! sg i (/ (get_item sg i) n))
      (set_item! sb i (/ (get_item sb i) n))
      (set! i (+ i 1)) })
    (cons sr (cons sg (cons sb '()))) }))

;; 把当前分辨率的参考表装进 ref-r/g/b（逐格三通道档的直接比较用）
(define build-refs
  (lambda () {
    (define v (refs-at RES))
    (set! ref-r (get_item v 0))
    (set! ref-g (get_item v 1))
    (set! ref-b (get_item v 2))
  }))

;; ---- 种群：POP 个个体，每个个体是 N 个 [0,255) 的整数（同 g_individual_init）----

(define new-pop
  (lambda () {
    (define pop (cdr (cons 0 '())))
    (define g '())
    (define j 0)
    (define k 0)
    (while (< j POP) {
      (set! g (cdr (cons 0 '())))
      (set! k 0)
      (while (< k N) {
        (push g (rnd-int 255))
        (set! k (+ k 1)) })
      (push pop g)
      (set! j (+ j 1)) })
    pop}))

(define new-fits
  (lambda () {
    (define f (cdr (cons 0 '())))
    (define j 0)
    (while (< j POP) { (push f 0.0) (set! j (+ j 1)) })
    f}))

;; ---- 适应度：MSE（同 g_mse / g_individual_decode）---------------------------

(define mse
  (lambda (ref g) {
    (define k 0)
    (define s 0.0)
    (define d 0.0)
    (while (< k N) {
      (set! d (- (get_item ref k) (get_item g k)))
      (set! s (+ s (* d d)))
      (set! k (+ k 1)) })
    s}))

;; 完整求值（首次/重开时用）：填满 fit、累加总适应度、记下最优；返回最优适应度
(define eval-all
  (lambda (ref pop fit) {
    (define j 0)
    (define mv -1.0)
    (define mi 0)
    (define tot 0.0)
    (define m 0.0)
    (define f 0.0)
    (while (< j POP) {
      (set! m (mse ref (get_item pop j)))
      (set! f (if (<= m 0.0) 1e30 (/ 1.0 m)))
      (set_item! fit j f)
      (set! tot (+ tot f))
      (if (>= f mv) { (set! mv f) (set! mi j) } #f)
      (set! j (+ j 1)) })
    (set! out-total tot)
    (set! out-best mi)
    (set! out-max mv)
    mv}))

;; 常规求值：pop[0] 是精英（上代最优，基因表原样搬过来的），其适应度已知（bfit），
;; 只算 1..POP-1 —— 省 1/POP 的评估量（POP=6 时约 15% 的每代成本）。
(define eval-rest
  (lambda (ref pop fit bfit) {
    (define j 1)
    (define mv bfit)
    (define mi 0)
    (define tot bfit)
    (define m 0.0)
    (define f 0.0)
    (set_item! fit 0 bfit)
    (while (< j POP) {
      (set! m (mse ref (get_item pop j)))
      (set! f (if (<= m 0.0) 1e30 (/ 1.0 m)))
      (set_item! fit j f)
      (set! tot (+ tot f))
      (if (>= f mv) { (set! mv f) (set! mi j) } #f)
      (set! j (+ j 1)) })
    (set! out-total tot)
    (set! out-best mi)
    (set! out-max mv)
  }))

;; ---- 选择：k 元锦标赛（C 版是 1/MSE 轮盘赌；实测锦标赛快约 7 倍，见头部 ①）------

(define pick
  (lambda (fit) {
    (define b (rnd-int POP))
    (define t 1)
    (define c 0)
    (while (< t TOUR_K) {
      (set! c (rnd-int POP))
      (if (> (get_item fit c) (get_item fit b)) (set! b c) #f)
      (set! t (+ t 1)) })
    b}))

;; ---- 基因复制：把 src 的 [k0,k1) 段追加到 dst 尾部 -------------------------
;; 用 push 逐项搬（表只能顺序追加）；整段复制用 (cdr (cons 0 lst)) —— cons/cdr 是
;; C 侧整表拷贝，两条 VM 指令就完成一次 memcpy（各 App 通用手法）。

(define copyseg
  (lambda (dst src k0 k1) {
    (define k k0)
    (while (< k k1) {
      (push dst (get_item src k))
      (set! k (+ k 1)) })
  }))

;; ---- 交叉（同 g_individual_crossover）-------------------------------------
;; 四个随机切点排序后：落在 [p0,p1] 或 [p2,p3] 内的基因取父 a，其余取父 b。
;; 展开成五段顺序拷贝（B, A, B, A, B），每段一次 while 循环，避免逐格分支判断。

(define cut-sort
  (lambda () {
    (define i 0)
    (define j 0)
    (define t 0)
    (while (< i 3) {
      (set! j 0)
      (while (< j (- 3 i)) {
        (if (> (get_item cuts j) (get_item cuts (+ j 1)))
            { (set! t (get_item cuts j))
              (set_item! cuts j (get_item cuts (+ j 1)))
              (set_item! cuts (+ j 1) t) }
            #f)
        (set! j (+ j 1)) })
      (set! i (+ i 1)) })
  }))

(define crossover
  (lambda (a b) {
    (define child (cdr (cons 0 '())))
    (set_item! cuts 0 (rnd-int N))
    (set_item! cuts 1 (rnd-int N))
    (set_item! cuts 2 (rnd-int N))
    (set_item! cuts 3 (rnd-int N))
    (cut-sort)
    (define p0 (get_item cuts 0))
    (define p1 (+ (get_item cuts 1) 1))   ; C 版上界是闭区间
    (define p2 (get_item cuts 2))
    (define p3 (+ (get_item cuts 3) 1))
    (copyseg child b 0 p0)
    (copyseg child a p0 p1)
    (copyseg child b p1 p2)
    (copyseg child a p2 p3)
    (copyseg child b p3 N)
    child}))

;; ---- 繁殖一代（同 g_eden_next_generation；算子参数见头部 ①）-------------------

(define breed
  (lambda (pop fit) {
    (define np (cdr (cons 0 '())))
    (define c 1)
    (define pa '())
    (define pb '())
    (define ch '())
    (define pos 0)
    (define m 0)
    (push np (get_item pop out-best))            ; 精英保留（共享同一张基因表：后代只读）
    (while (< c POP) {
      (set! pa (get_item pop (pick fit)))
      (if (<= (Math.random) P_CROSS)
          { (set! pb (get_item pop (pick fit)))
            (set! ch (crossover pa pb)) }
          (set! ch (cdr (cons 0 pa))))          ; 不交叉：整份复制一份再交给变异
      (if (<= (Math.random) P_MUT)
          { (set! m 0)
            (while (< m MUT_SITES) {
              (set! pos (rnd-int N))
              (set_item! ch pos (* MUT_RANGE (Math.random)))
              (set! m (+ m 1)) }) }
          #f)
      (push np ch)
      (set! c (+ c 1)) })
    np}))

;; 一个通道推进一代：求值（跳过精英）+ 繁殖，返回新种群（第 0 位即本代最优）
(define evolve
  (lambda (ref pop fit bfit) {
    (eval-rest ref pop fit bfit)
    (breed pop fit)}))

;; ============================================================================
;; 三种新编码（三角 / 频域 / 四叉树）—— 共用一套"基因组 → RES×RES 缓冲"的接口
;;
;; 为什么要新编码：逐格档的基因与像素一一对应（buf[k] = gene[k]），且适应度按格可分离，
;; 于是那 N 维搜索其实是 N 个互不相干的 1 维搜索——"抄写"，不是搜索。下面三种编码把
;; "基因 ≪ 像素自由度"或"基因强耦合"这一条补回来：
;;   · 三角：一个三角形的 3 个顶点同时决定上千个像素的归属（强耦合、非凸、局部极值多）；
;;   · 频域：一个低频系数影响整幅图（全局耦合），且只能表达平滑内容；
;;   · 四叉树：基因组**长度可变**，变异可以改结构（分裂/合并）而不只是改数值。
;;
;; 三者的统一约定（也是"看到的 = 被评分的"这一条）：
;;   (g-render g) —— 把基因组渲染进 buf-r/g/b（RES×RES 三通道缓冲）
;;   (buf-mse)    —— 缓冲对 ref-j 的逐像素 MSE（三通道平均）；适应度 = 1/MSE
;;   (blit-buf)   —— 把缓冲逐块 fill_rect 上屏（块边界来自 bx/by 边界表）
;; 绘制时先 (g-render 精英) 再 (blit-buf)，所以屏幕上那张图就是评分用的那张图。
;; ============================================================================

;; ---- 三角档：TRI_N 个三角形的顶点 + 颜色（画家算法）-----------------------------
;; 基因布局（每 9 个一个三角形）：x1 y1 x2 y2 x3 y3 r g b，坐标在 [0,RES) 网格内。
;; 渲染：按基因顺序逐个光栅化（后画的覆盖先画的），只用顶点包围盒 + 三条边函数的符号
;; 判定像素是否在内——不需要 Z 序、不需要 alpha；C 版没有这一档，是本版新增的"小参数拟合"。

(define tri-init
  (lambda () {
    (define g (cdr (cons 0 '())))
    (define t 0)
    (define cs (Math.floor (/ TRI_RES 4)))    ; 4×4 格子的边长（RES=32 → 8）
    (define c 0) (define cx 0) (define cy 0)
    (define x0 0) (define y0 0) (define x1 0) (define y1 0)
    ;; 初始：4×4 的格子、每格两个三角形 —— TRI_N 个三角形**无缝铺满**画布（没有黑洞），
    ;; 初始画面是一张 4×4 彩色马赛克（≈2600 的误差），GA 在此基础上挪顶点、换颜色。
    ;; 为什么铺满而不是随机撒：随机撒的三角形互相重叠、留下大片背景，误差里全是
    ;; "没被盖住的洞"，选择压力全花在挪覆盖上（实测同样代数下误差差约 50%）。
    (while (< t TRI_N) {
      (set! c (Math.floor (/ t 2)))                    ; 格子序号 0..15
      (set! cx (* cs (- c (* 4 (Math.floor (/ c 4))))))
      (set! cy (* cs (Math.floor (/ c 4))))
      (set! x0 cx) (set! x1 (+ x0 cs))
      (set! y0 cy) (set! y1 (+ y0 cs))
      (if (== (mod t 2) 0)
          { (push g x0) (push g y0) (push g x1) (push g y0) (push g x0) (push g y1) }
          { (push g x1) (push g y0) (push g x1) (push g y1) (push g x0) (push g y1) })
      (push g (rnd-int 256))                ; r
      (push g (rnd-int 256))                ; g
      (push g (rnd-int 256))                ; b
      (set! t (+ t 1)) })
    g}))

(define tri-render
  (lambda (g) {
    (define t 0)
    (define k 0)
    (define x1 0) (define y1 0) (define x2 0) (define y2 0) (define x3 0) (define y3 0)
    (define rr 0) (define gg 0) (define bb 0)
    (define area 0.0) (define sg 0.0)
    (define lo-x 0) (define hi-x 0) (define lo-y 0) (define hi-y 0)
    (define px 0) (define py 0) (define idx 0)
    (define e1 0.0) (define e2 0.0) (define e3 0.0)
    (set! buf-r (copy-list zero-buf))
    (set! buf-g (copy-list zero-buf))
    (set! buf-b (copy-list zero-buf))
    (while (< t TRI_N) {
      (set! k (* t TRI_STRIDE))
      (set! x1 (get_item g k))
      (set! y1 (get_item g (+ k 1)))
      (set! x2 (get_item g (+ k 2)))
      (set! y2 (get_item g (+ k 3)))
      (set! x3 (get_item g (+ k 4)))
      (set! y3 (get_item g (+ k 5)))
      (set! rr (get_item g (+ k 6)))
      (set! gg (get_item g (+ k 7)))
      (set! bb (get_item g (+ k 8)))
      ;; 2×有向面积；退化三角形（三点共线）直接跳过
      (set! area (- (* (- x2 x1) (- y3 y1)) (* (- x3 x1) (- y2 y1))))
      (if (not (== area 0.0)) {
        (set! sg (if (> area 0.0) 1.0 (- 0.0 1.0)))
        (set! lo-x (maxi 0 (mini x1 (mini x2 x3))))
        (set! hi-x (mini (- RES 1) (maxi x1 (maxi x2 x3))))
        (set! lo-y (maxi 0 (mini y1 (mini y2 y3))))
        (set! hi-y (mini (- RES 1) (maxi y1 (maxi y2 y3))))
        (set! py lo-y)
        (while (<= py hi-y) {
          (set! px lo-x)
          (while (<= px hi-x) {
            ;; 三条边函数的符号一致（乘以面积符号后恒为正）→ 在内
            (set! e1 (* sg (- (* (- x2 x1) (- (+ py 0.5) y1))
                              (* (- y2 y1) (- (+ px 0.5) x1)))))
            (set! e2 (* sg (- (* (- x3 x2) (- (+ py 0.5) y2))
                              (* (- y3 y2) (- (+ px 0.5) x2)))))
            (set! e3 (* sg (- (* (- x1 x3) (- (+ py 0.5) y3))
                              (* (- y1 y3) (- (+ px 0.5) x3)))))
            (if (and (>= e1 0.0) (>= e2 0.0) (>= e3 0.0)) {
              (set! idx (+ (* py RES) px))
              (set_item! buf-r idx rr)
              (set_item! buf-g idx gg)
              (set_item! buf-b idx bb) } #f)
            (set! px (+ px 1)) })
          (set! py (+ py 1)) })
      } #f)
      (set! t (+ t 1)) })
  }))

;; 三角档的两个变异算子（各 50%，见 mut-tri）：
;;   ① 几何（mut-tri-geo）：改一个顶点的 x 或 y（±6，1/8 概率全量程重掷）；
;;   ② 颜色（mut-tri-col）：把某个三角形的**三个通道一起**朝"该三角形重心处的参考色"
;;      走 65%（再叠 ±12 噪声）。
;; 为什么要把两类分开、且颜色给方向：只做"随机改一位"时，颜色从随机值漂到目标要做
;; 几十次随机游走，而每次都只有一半概率被接受——实测 1500 代才勉强看出人脸轮廓。
;; 定向着色后颜色部分变成局部爬山，几何部分专心挪顶点。
(define mut-tri-geo
  (lambda (g) {
    (define pos (+ (* (rnd-int TRI_N) TRI_STRIDE) (rnd-int 6)))   ; 只动 6 个顶点坐标
    (define old 0)
    (define lim 0)
    (define v 0.0)
    (set! old (get_item g pos))
    (set! lim (- TRI_RES 1))
    (if (< (Math.random) 0.125)
        (set! v (* (+ lim 1.0) (Math.random)))
        (set! v (+ old (* 12.0 (- (Math.random) 0.5)))))
    (set_item! g pos (Math.floor (clampf v 0.0 lim)))
    g}))

(define mut-tri-col
  (lambda (g) {
    (define t (rnd-int TRI_N))
    (define k (* t TRI_STRIDE))
    (define cx 0.0) (define cy 0.0) (define ch 0)
    (define px 0) (define py 0) (define p 0)
    (define cur 0.0) (define tgt 0.0) (define part 0.0)
    ;; 重心（三个顶点的平均）→ 缓冲/参考表里的下标
    (set! cx (/ (+ (+ (get_item g k) (get_item g (+ k 2))) (get_item g (+ k 4))) 3.0))
    (set! cy (/ (+ (+ (get_item g (+ k 1)) (get_item g (+ k 3))) (get_item g (+ k 5))) 3.0))
    (set! px (Math.floor (clampf cx 0.0 (- RES 1))))
    (set! py (Math.floor (clampf cy 0.0 (- RES 1))))
    (set! p (+ (* py RES) px))
    (set! ch 0)
    (while (< ch 3) {
      (set! cur (get_item g (+ k (+ 6 ch))))
      (set! tgt (get_item (get_item ref-j ch) p))
      (set_item! g (+ k (+ 6 ch))
                 (Math.floor (clampf (+ (+ cur (* 0.65 (- tgt cur)))
                                        (* 12.0 (- (Math.random) 0.5))) 0.0 255.0)))
      (set! ch (+ ch 1)) })
    g}))

(define mut-tri
  (lambda (g) {
    (if (< (Math.random) 0.5)
        (mut-tri-geo g)
        (mut-tri-col g))
    g}))

;; ---- 频域档：16×16 图像的 6×6 低频 DCT 系数 -----------------------------------
;; 基：B_0(x) = 1，B_u(x) = cos(π·u·(x+0.5)/N)（u ≥ 1）。于是 DC 系数就是图像均值，
;; 其余系数按其自身的量级变化（对 0..255 的图，最优系数落在 ±255 内，不用另设标度）。
;; 重构：img(x,y) = Σ_u Σ_v C[v][u]·B_u(x)·B_v(y) —— 分离变量，先算行缓存再算像素，
;; 每个个体 ≈ 3×(96×6 + 256×6) ≈ 6.3k 次乘加（比全 2D 逐个求和快 3 倍）。
(define DROW_CH (* DCT_N DCT_RES))         ; 行缓存每通道长（96）

(define build-basis
  (lambda () {
    (define v 0) (define x 0)
    (set! bas (cdr (cons 0 '())))
    (while (< v DCT_N) {
      (set! x 0)
      (while (< x DCT_RES) {
        (if (== v 0)
            (push bas 1.0)
            (push bas (Math.cos (* (/ (* 3.14159265358979 v) DCT_RES) (+ x 0.5)))))
        (set! x (+ x 1)) })
      (set! v (+ v 1)) })
  }))

(define dct-init
  (lambda () {
    (define g (cdr (cons 0 '())))
    (define ch 0) (define uv 0)
    (while (< ch 3) {
      (set! uv 0)
      (while (< uv DCT_K) {
        (if (== uv 0)
            (push g (rnd-int 256))                       ; DC ≈ 平均色
            (push g (* 80.0 (- (Math.random) 0.5))))     ; 细节系数 ±40
        (set! uv (+ uv 1)) })
      (set! ch (+ ch 1)) })
    g}))

(define dct-render
  (lambda (g) {
    (define ch 0) (define v 0) (define u 0) (define x 0) (define y 0)
    (define s 0.0) (define a 0.0)
    ;; 第一遍：行变换 drow[ch][v][x] = Σ_u C[v][u]·B_u(x)
    (set! drow (cdr (cons 0 '())))
    (set! ch 0)
    (while (< ch 3) {
      (set! v 0)
      (while (< v DCT_N) {
        (set! x 0)
        (while (< x DCT_RES) {
          (set! s 0.0)
          (set! u 0)
          (while (< u DCT_N) {
            (set! s (+ s (* (get_item g (+ (* ch DCT_K) (+ (* v DCT_N) u)))
                            (get_item bas (+ (* u DCT_RES) x)))))
            (set! u (+ u 1)) })
          (push drow s)
          (set! x (+ x 1)) })
        (set! v (+ v 1)) })
      (set! ch (+ ch 1)) })
    ;; 第二遍：列变换 + 钳位，逐像素写三张缓冲
    (set! buf-r (cdr (cons 0 '())))
    (set! buf-g (cdr (cons 0 '())))
    (set! buf-b (cdr (cons 0 '())))
    (set! y 0)
    (while (< y DCT_RES) {
      (set! x 0)
      (while (< x DCT_RES) {
        (set! ch 0)
        (while (< ch 3) {
          (set! s 0.0)
          (set! v 0)
          (while (< v DCT_N) {
            (set! s (+ s (* (get_item drow (+ (* ch DROW_CH) (+ (* v DCT_RES) x)))
                            (get_item bas (+ (* v DCT_RES) y)))))
            (set! v (+ v 1)) })
          (set! a (Math.floor (clampf s 0.0 255.0)))
          (if (== ch 0) (push buf-r a)
              (if (== ch 1) (push buf-g a)
                  (push buf-b a)))
          (set! ch (+ ch 1)) })
        (set! x (+ x 1)) })
      (set! y (+ y 1)) })
  }))

;; 频域档变异：DC 大步（改整体明暗）、细节系数中等步长；1/10 概率全量程重掷。
(define mut-dct
  (lambda (g) {
    (define pos (rnd-int DCT_LEN))
    (define uv (- pos (* DCT_K (Math.floor (/ pos DCT_K)))))
    (define old (get_item g pos))
    (define v 0.0)
    (if (< (Math.random) 0.1)
        (if (== uv 0)
            (set! v (* 256.0 (Math.random)))
            (set! v (* 511.0 (- (Math.random) 0.5))))
        (set! v (+ old (* 60.0 (- (Math.random) 0.5)))))
    (if (== uv 0)
        (set_item! g pos (Math.floor (clampf v 0.0 255.0)))
        (set_item! g pos (Math.floor (clampf v (- 0.0 512.0) 512.0))))
    g}))

;; ---- 四叉树档：**变长基因组** --------------------------------------------------
;; 基因组 = 扁平的定长记录序列（stride 5）：(depth idx r g b)。idx 是该深度下的
;; 行优先格号（n = 2^depth 格每边），叶子覆盖源图 64×64 的一块 rect。
;; 交叉按**记录边界**取切点（stride=5），变异含三种算子：改色 / 分裂 / 合并——这正是
;; 逐格、三角、频域三档都做不到的"改结构"。叶子上限 Q_MAXL、深度上限 Q_MAXD 防爆。

(define quad-init
  (lambda () {
    (define g (cdr (cons 0 '())))
    (define n (Math.pow 4 Q_INITD))
    (define i 0)
    (while (< i n) {
      (push g Q_INITD)
      (push g i)
      (push g (rnd-int 256))
      (push g (rnd-int 256))
      (push g (rnd-int 256))
      (set! i (+ i 1)) })
    g}))

;; 某个叶子的矩形内、某通道的参考**均值**（改色/分裂的定向目标）
;; 为什么不用"叶中心那一个像素"：照片在 4×4 块内的方差很大，单点采样会把每个叶子
;; 拉向局部噪声，误差停在高位（实测用中心点时 48 s 只到 1511，而同样的叶子划分
;; 本可以更低）。一个叶子最多 64×64 像素（深度 0），代价可忽略。
(define quad-ref-mean
  (lambda (d idx ch) {
    (define side (Math.pow 2 d))
    (define span (Math.floor (/ RES side)))
    (define cy (Math.floor (/ idx side)))
    (define cx (- idx (* cy side)))
    (define x0 (* cx span)) (define y0 (* cy span))
    (define rj (get_item ref-j ch))
    (define x 0) (define y 0) (define s 0.0)
    (set! y y0)
    (while (< y (+ y0 span)) {
      (set! x x0)
      (while (< x (+ x0 span)) {
        (set! s (+ s (get_item rj (+ (* y RES) x))))
        (set! x (+ x 1)) })
      (set! y (+ y 1)) })
    (/ s (* span span))}))

;; 叶子 → 屏幕/缓冲 rect 的左上角与边长（缓冲边长 = RES / 2^depth）
(define quad-render
  (lambda (g) {
    (define n (Math.floor (/ (length g) Q_STRIDE)))
    (define r 0) (define k 0) (define d 0) (define idx 0)
    (define side 0.0) (define span 0) (define cx 0) (define cy 0)
    (define x0 0) (define x1 0) (define y0 0) (define y1 0)
    (define x 0) (define y 0) (define p 0)
    (define rr 0) (define gg 0) (define bb 0)
    (set! buf-r (copy-list zero-buf))
    (set! buf-g (copy-list zero-buf))
    (set! buf-b (copy-list zero-buf))
    (while (< r n) {
      (set! k (* r Q_STRIDE))
      (set! d (get_item g k))
      (set! idx (get_item g (+ k 1)))
      (set! rr (get_item g (+ k 2)))
      (set! gg (get_item g (+ k 3)))
      (set! bb (get_item g (+ k 4)))
      (set! side (Math.pow 2 d))
      (set! cy (Math.floor (/ idx side)))
      (set! cx (- idx (* cy side)))
      (set! span (Math.floor (/ RES side)))     ; RES = SRCW = 64 → span = 64/2^d
      (set! x0 (* cx span)) (set! x1 (+ x0 span))
      (set! y0 (* cy span)) (set! y1 (+ y0 span))
      (set! y y0)
      (while (< y y1) {
        (set! p (* y RES))
        (set! x x0)
        (while (< x x1) {
          (set_item! buf-r (+ p x) rr)
          (set_item! buf-g (+ p x) gg)
          (set_item! buf-b (+ p x) bb)
          (set! x (+ x 1)) })
        (set! y (+ y 1)) })
      (set! r (+ r 1)) })
  }))

;; 把第 r 条叶子分裂成 4 个子叶，返回新基因组。
;; 子叶颜色 = **朝各自中心处的参考色走 65%**（再叠 ±8 噪声），不是原样继承父色。
;; 为什么：原样继承时"分裂"这一步对图像几乎没有改变（只多了一点抖动），子代因此
;; 几乎总被淘汰，叶子数永远长不上去（实测 1100 代停在 286 个叶子、误差卡在 1550）。
;; 定向着色之后，分裂在"需要细节的地方"立刻就是一步改进，细分才会真的发生。
(define quad-split
  (lambda (g r) {
    (define n (Math.floor (/ (length g) Q_STRIDE)))
    (define out (cdr (cons 0 '())))
    (define i 0) (define k 0) (define d 0) (define idx 0) (define j 0)
    (define rr 0.0) (define gg 0.0) (define bb 0.0)
    (define side 0.0) (define ci 0)
    (define cr 0.0) (define cg 0.0) (define cb 0.0)
    (while (< i n) {
      (set! k (* i Q_STRIDE))
      (if (== i r)
          { (set! d (+ (get_item g k) 1))
            (set! side (Math.pow 2 d))
            (set! span (Math.floor (/ RES side)))
            (set! rr (get_item g (+ k 2)))
            (set! gg (get_item g (+ k 3)))
            (set! bb (get_item g (+ k 4)))
            (set! j 0)
            (while (< j 4) {
              (set! ci (quad-child (get_item g k) (get_item g (+ k 1)) j))
              (set! cr (+ rr (* 0.65 (- (quad-ref-mean d ci 0) rr))))
              (set! cg (+ gg (* 0.65 (- (quad-ref-mean d ci 1) gg))))
              (set! cb (+ bb (* 0.65 (- (quad-ref-mean d ci 2) bb))))
              (push out d) (push out ci)
              (push out (Math.floor (clampf (+ cr (* 8.0 (- (Math.random) 0.5))) 0.0 255.0)))
              (push out (Math.floor (clampf (+ cg (* 8.0 (- (Math.random) 0.5))) 0.0 255.0)))
              (push out (Math.floor (clampf (+ cb (* 8.0 (- (Math.random) 0.5))) 0.0 255.0)))
              (set! j (+ j 1)) }) }
          { (push out (get_item g k))
            (push out (get_item g (+ k 1)))
            (push out (get_item g (+ k 2)))
            (push out (get_item g (+ k 3)))
            (push out (get_item g (+ k 4))) })
      (set! i (+ i 1)) })
    out}))

;; 把第 r 条叶子所在的四兄弟合并成父叶（四兄弟必须都是叶子，否则原样返回）
(define quad-merge
  (lambda (g r) {
    (define n (Math.floor (/ (length g) Q_STRIDE)))
    (define k (* r Q_STRIDE))
    (define d (get_item g k))
    (define idx (get_item g (+ k 1)))
    (define pd 0) (define pidx 0) (define found 0) (define done 0)
    (define i 0) (define k2 0) (define j 0) (define hit 0)
    (define out '())
    (define sr 0.0) (define sg 0.0) (define sb 0.0)
    (if (== d 0)
        (set! out g)
        { (set! pd (- d 1))
          (set! pidx (quad-parent d idx))
          ;; 先数一遍四兄弟是否都在（同深度 d、父下标 pidx），
          ;; 再逐个确认 4 个孩子下标各出现一次（防"重复记录"被当成四兄弟合并掉，
          ;; 那会在画面上留下空洞）
          (set! i 0)
          (while (< i n) {
            (set! k2 (* i Q_STRIDE))
            (if (and (== (get_item g k2) d)
                     (== (quad-parent d (get_item g (+ k2 1))) pidx))
                (set! found (+ found 1))
                #f)
            (set! i (+ i 1)) })
          (if (== found 4)
              { (set! j 0)
                (while (< j 4) {
                  (set! i 0)
                  (set! hit 0)
                  (while (< i n) {
                    (set! k2 (* i Q_STRIDE))
                    (if (and (== (get_item g k2) d)
                             (== (get_item g (+ k2 1)) (quad-child pd pidx j)))
                        (set! hit 1)
                        #f)
                    (set! i (+ i 1)) })
                  (if (== hit 0) (set! found 0) #f)
                  (set! j (+ j 1)) }) }
              #f)
          (if (< found 4)
              (set! out g)
              { (set! out (cdr (cons 0 '())))
                ;; 父叶颜色 = 四兄弟平均
                (set! i 0)
                (while (< i n) {
                  (set! k2 (* i Q_STRIDE))
                  (if (and (== (get_item g k2) d)
                           (== (quad-parent d (get_item g (+ k2 1))) pidx))
                      { (set! sr (+ sr (get_item g (+ k2 2))))
                        (set! sg (+ sg (get_item g (+ k2 3))))
                        (set! sb (+ sb (get_item g (+ k2 4)))) }
                      #f)
                  (set! i (+ i 1)) })
                ;; 重建：父叶插在第一个子叶处，四个子叶丢掉
                (set! i 0)
                (while (< i n) {
                  (set! k2 (* i Q_STRIDE))
                  (if (and (== (get_item g k2) d)
                           (== (quad-parent d (get_item g (+ k2 1))) pidx))
                      (if (== done 0)
                          { (set! done 1)
                            (push out pd) (push out pidx)
                            (push out (Math.floor (/ sr 4.0)))
                            (push out (Math.floor (/ sg 4.0)))
                            (push out (Math.floor (/ sb 4.0))) }
                          #f)
                      { (push out (get_item g k2))
                        (push out (get_item g (+ k2 1)))
                        (push out (get_item g (+ k2 2)))
                        (push out (get_item g (+ k2 3)))
                        (push out (get_item g (+ k2 4))) })
                  (set! i (+ i 1)) }) })
        })
    out}))

;; ---- 四叉树的格号算术 --------------------------------------------------------
;; 深度 d 的一行有 W = 2^d 格，格号 = cy*W + cx（行优先）。所以
;;   · 孩子不是 4i+j：孩子要把 cy、cx **各自**乘 2（位交错），
;;   · 父亲也不是 floor(i/4)：要去掉 cy、cx 的最低位。
;; 首版按 4i+j 写，父子关系在"行边界"处错位（如 d=4 的 idx=16，父亲应是 0 而不是 4），
;; 于是分裂/合并会在画面上留下空洞与重叠（实测两者像素数相等，各 32~128 px）。
(define quad-child
  (lambda (d idx j) {
    (define w (Math.pow 2 d))
    (define cy (Math.floor (/ idx w)))
    (define cx (- idx (* cy w)))
    (define w2 (* 2 w))
    (define cy2 (* 2 cy))
    (define cx2 (* 2 cx))
    (if (== j 0) (+ (* cy2 w2) cx2)
        (if (== j 1) (+ (* cy2 w2) (+ cx2 1))
            (if (== j 2) (+ (* (+ cy2 1) w2) cx2)
                (+ (* (+ cy2 1) w2) (+ cx2 1)))))}))

(define quad-parent
  (lambda (d idx) {
    (define w (Math.pow 2 d))
    (define cy (Math.floor (/ idx w)))
    (define cx (- idx (* cy w)))
    (define w2 (Math.floor (/ w 2)))
    (+ (* (Math.floor (/ cy 2)) w2) (Math.floor (/ cx 2)))}))

;; (d, idx) 在深度 da（da ≤ d）的祖先格号
(define quad-anc
  (lambda (d idx da) {
    (define dd d)
    (define i idx)
    (while (> dd da) {
      (set! i (quad-parent dd i))
      (set! dd (- dd 1)) })
    i}))

;; 一条叶子记录 (d, idx) 是否覆盖节点 (da, ia) 的像素区域
;; （d ≤ da：往浅里回溯到 d 层看是不是同一个格；d > da：往深里回溯到 da 层）
(define quad-covers?
  (lambda (d idx da ia) {
    (if (== d da)
        (== idx ia)
        (if (< d da)
            (== (quad-anc da ia d) idx)
            (== (quad-anc d idx da) ia)))}))

;; 节点 (d, ia) 是否被基因组 g **原样铺满**（g 里没有更浅的叶子盖住它）。
;; 四叉树的格子要么嵌套要么不相交，所以"没有更浅的叶子"等价于"这块被它的后代精确覆盖"。
;; 交叉时必须查这一条：否则被换出的那一片会被一块**更浅**的叶子连着旁边的区域一起带走，
;; 换完之后画面上同时出现空洞与重叠（实测两者像素数相等，正是这个错法）。
(define quad-exact?
  (lambda (g d ia) {
    (define n (Math.floor (/ (length g) Q_STRIDE)))
    (define i 0) (define k 0) (define dd 0) (define ok 1)
    (while (< i n) {
      (set! k (* i Q_STRIDE))
      (set! dd (get_item g k))
      (if (< dd d)
          (if (== (quad-anc d ia dd) (get_item g (+ k 1)))
              (set! ok 0)
              #f)
          #f)
      (set! i (+ i 1)) })
    ok}))

;; 四叉树档的交叉：**子树交换（粒度方向随机）**。
;; 取"供体"的随机一个叶子当换出块，(g-render 意义上的) 覆盖该块的子树从"受体"里
;; 搬过来；两边都是画布的一个**完整划分**，所以换完仍是完整划分——画面上不会出现
;; 空洞。按记录切段（别的编码用的那套）会把两个划分拼出重叠与空洞：实测空洞占三成
;; 面积，误差里全是"没画到的黑格"，收敛被拖慢。
;; 方向随机是**必须的**：从粗的供体换出（换进细的子树）会让叶子数变多、从细的供体
;; 换出会让它变少；只往一个方向换会单调膨胀（实测 250 代内从 174 个叶子涨到 1723，
;; 直接把堆吃光）。
(define quad-swap
  (lambda (recv donor) {
    (define nr (Math.floor (/ (length recv) Q_STRIDE)))
    (define nd (Math.floor (/ (length donor) Q_STRIDE)))
    (define r 0) (define kd 0)
    (define d 0) (define ia 0)
    (define child (cdr (cons 0 '())))
    (define i 0) (define k 0)
    (define tries 0) (define ok 0)
    ;; 挑一块"受体也原样铺满"的供体叶子（最多试 6 次；都不行就退化成整份复制受体）
    (while (and (< tries 6) (== ok 0)) {
      (set! r (rnd-int nd))
      (set! kd (* r Q_STRIDE))
      (set! d (get_item donor kd))
      (set! ia (get_item donor (+ kd 1)))
      (if (quad-exact? recv d ia) (set! ok 1) #f)
      (set! tries (+ tries 1)) })
    (if (== ok 0)
        (set! child (copy-list recv))
        {
          ;; ① 受体里**不覆盖**这一块的叶子原样留下
          (set! i 0)
          (while (< i nr) {
            (set! k (* i Q_STRIDE))
            (if (quad-covers? (get_item recv k) (get_item recv (+ k 1)) d ia)
                #f
                { (push child (get_item recv k))
                  (push child (get_item recv (+ k 1)))
                  (push child (get_item recv (+ k 2)))
                  (push child (get_item recv (+ k 3)))
                  (push child (get_item recv (+ k 4))) })
            (set! i (+ i 1)) })
          ;; ② 供体里覆盖这一块的子树整段搬过来（供体也是完整划分 → 恰好铺满这块）
          (set! i 0)
          (while (< i nd) {
            (set! k (* i Q_STRIDE))
            (if (quad-covers? (get_item donor k) (get_item donor (+ k 1)) d ia)
                { (push child (get_item donor k))
                  (push child (get_item donor (+ k 1)))
                  (push child (get_item donor (+ k 2)))
                  (push child (get_item donor (+ k 3)))
                  (push child (get_item donor (+ k 4))) }
                #f)
            (set! i (+ i 1)) })
        })
    child}))

;; 交叉（方向随机）：多数时候叶子数一涨一落互相抵消。万一超过叶子上限（两侧都特别
;; 细的时候可能连涨几代），退化成"整份复制受体"——保守但不会吃爆堆。
(define quad-crossover
  (lambda (a b) {
    (define child '())
    (if (< (Math.random) 0.5)
        (set! child (quad-swap a b))
        (set! child (quad-swap b a)))
    (if (> (Math.floor (/ (length child) Q_STRIDE)) Q_MAXL)
        (set! child (copy-list a))
        #f)
    child}))

;; 误差最大的叶子（用"叶中心像素对参考色"的差当代理——不重新扫一遍整幅图，
;; 每次 O(叶子数) 次 get_item）。四叉树档的分裂/改色用它当**偏向**：
;; 单纯随机挑叶子时，分裂大多落在已经很好的区域，误差下降得慢（实测同样 250 代
;; 里误差是偏向版的 1.4 倍）。
(define quad-worst
  (lambda (g) {
    (define n (Math.floor (/ (length g) Q_STRIDE)))
    (define rr (get_item ref-j 0))
    (define gg (get_item ref-j 1))
    (define bb (get_item ref-j 2))
    (define i 0) (define k 0) (define d 0) (define idx 0)
    (define side 0.0) (define span 0) (define cx 0) (define cy 0) (define p 0)
    (define e 0.0) (define be -1.0) (define bi 0)
    (define dr 0.0) (define dg 0.0) (define db 0.0)
    (while (< i n) {
      (set! k (* i Q_STRIDE))
      (set! d (get_item g k))
      (set! side (Math.pow 2 d))
      (set! span (Math.floor (/ RES side)))
      (set! idx (get_item g (+ k 1)))
      (set! cy (Math.floor (/ idx side)))
      (set! cx (- idx (* cy side)))
      (set! p (+ (* (+ (* cy span) (Math.floor (/ span 2))) RES)
                 (+ (* cx span) (Math.floor (/ span 2)))))
      (set! dr (- (get_item rr p) (get_item g (+ k 2))))
      (set! dg (- (get_item gg p) (get_item g (+ k 3))))
      (set! db (- (get_item bb p) (get_item g (+ k 4))))
      (set! e (+ (+ (* dr dr) (* dg dg)) (* db db)))
      (if (> e be) { (set! be e) (set! bi i) } #f)
      (set! i (+ i 1)) })
    bi}))

;; ---- 四叉树档的两个变异算子（交替使用，见 mut-quad）------------------------
;; ① 定向改色（quad-recolor）：连着做 Q_COLOR_OPS 次，"朝该叶中心处的参考色走 65%"、
;;    一次只改一个通道。**每个子代要么全是改色、要么只改一处结构**——把两类混在一个
;;    子代里时，结构改动几乎总让子代变差，于是连带的那些"本来会更好"的改色也一起被
;;    淘汰（实测：混着来的 600 代误差才降 25%，分开后 200 代就到同一水平）。
;; ② 结构变异（quad-struct）：分裂一个叶（70%，偏向"最差叶"）或合并四兄弟（30%）。
;;    分裂时子叶继承父色 + 少量抖动，尺寸刷新技术天然就是"哪里需要细节就往哪里细"。
(define Q_COLOR_OPS 8)

(define quad-recolor
  (lambda (g) {
    (define n (Math.floor (/ (length g) Q_STRIDE)))
    (define s 0)
    (define r 0) (define k 0) (define d 0) (define idx 0) (define ch 0)
    (define cur 0.0) (define tgt 0.0)
    (while (< s Q_COLOR_OPS) {
      (set! r (rnd-int n))
      (set! k (* r Q_STRIDE))
      (set! d (get_item g k))
      (set! idx (get_item g (+ k 1)))
      (set! ch (rnd-int 3))
      (set! cur (get_item g (+ k (+ 2 ch))))
      (set! tgt (quad-ref-mean d idx ch))
      (set_item! g (+ k (+ 2 ch))
                 (Math.floor (clampf (+ (+ cur (* 0.65 (- tgt cur)))
                                        (* 12.0 (- (Math.random) 0.5))) 0.0 255.0)))
      (set! s (+ s 1)) })
    g}))

(define quad-struct
  (lambda (g) {
    (define n (Math.floor (/ (length g) Q_STRIDE)))
    (define r (rnd-int n))
    (define out g)
    ;; 分裂偏向"最差叶"（误差加权）；合并均匀随机
    (if (and (< (Math.random) 0.7) (< (Math.random) 0.5)) (set! r (quad-worst g)) #f)
    (if (< (Math.random) 0.7)
        { (if (and (< n Q_MAXL) (< (get_item g (* r Q_STRIDE)) Q_MAXD))
              (set! out (quad-split g r))
              #f) }
        { (if (> (get_item g (* r Q_STRIDE)) 0)
              (set! out (quad-merge g r))
              #f) })
    out}))

(define mut-quad
  (lambda (g) {
    (define out g)
    (if (< (Math.random) 0.5)
        (quad-recolor g)
        (set! out (quad-struct g)))
    out}))

;; ---- 三种新编码的公共部分：渲染 / 适应度 / 繁殖 --------------------------------

(define g-render
  (lambda (g) {
    (if (== KIND 1) (tri-render g)
        (if (== KIND 2) (dct-render g)
            (quad-render g)))
  }))

;; 缓冲对参考表的逐像素 MSE（三通道平均，跨档可比）
(define buf-mse
  (lambda () {
    (define nn (* RES RES))
    (define rr (get_item ref-j 0))
    (define gg (get_item ref-j 1))
    (define bb (get_item ref-j 2))
    (define k 0) (define d 0.0) (define s 0.0)
    (while (< k nn) {
      (set! d (- (get_item rr k) (get_item buf-r k)))
      (set! s (+ s (* d d)))
      (set! d (- (get_item gg k) (get_item buf-g k)))
      (set! s (+ s (* d d)))
      (set! d (- (get_item bb k) (get_item buf-b k)))
      (set! s (+ s (* d d)))
      (set! k (+ k 1)) })
    (/ s (* 3.0 nn))}))

(define g-mse
  (lambda (g) {
    (g-render g)
    (buf-mse)}))

;; 交叉：切点按 stride 对齐（stride=1 → 定长基因组；stride=5 → 四叉树的记录边界）。
;; 两亲本长度不同时（四叉树）按较短者取切点，并保证五段长度之和恰为 len。
(define crossover-v
  (lambda (a b stride) {
    (define la (length a))
    (define lb (length b))
    (define len (if (< la lb) la lb))
    (define nrec (Math.floor (/ len stride)))
    (define child (cdr (cons 0 '())))
    (define p0 0) (define p1 0) (define p2 0) (define p3 0)
    (set_item! cuts 0 (* stride (rnd-int nrec)))
    (set_item! cuts 1 (* stride (rnd-int nrec)))
    (set_item! cuts 2 (* stride (rnd-int nrec)))
    (set_item! cuts 3 (* stride (rnd-int nrec)))
    (cut-sort)
    (set! p0 (get_item cuts 0))
    (set! p1 (+ (get_item cuts 1) stride))
    (set! p2 (get_item cuts 2))
    (set! p3 (+ (get_item cuts 3) stride))
    (if (> p1 p2) (set! p1 p2) #f)         ; 两切点相邻时退化成空段（避免重复片段）
    (copyseg child b 0 p0)
    (copyseg child a p0 p1)
    (copyseg child b p1 p2)
    (copyseg child a p2 p3)
    (copyseg child b p3 len)
    child}))

(define mutate-g
  (lambda (g) {
    (define s 0)
    (define r g)
    (while (< s MUT_SITES) {
      (if (== KIND 1) (set! r (mut-tri r))
          (if (== KIND 2) (set! r (mut-dct r))
              (set! r (mut-quad r))))
      (set! s (+ s 1)) })
    r}))

(define breed-g
  (lambda (pop fit) {
    (define np (cdr (cons 0 '())))
    (define c 1)
    (define stride 1)
    (define pa '()) (define pb '()) (define ch '())
    ;; 切点对齐到"记录"边界：三角 = 一个三角形的 9 个基因（频域档的系数彼此独立，
    ;; 逐基因切即可）。逐基因切三角形会把顶点坐标与别的三角形的颜色拼在一起
    ;; （实测收敛慢一个量级）。四叉树不走段交叉，另走子树交换（见 quad-crossover）。
    (if (== KIND 1) (set! stride TRI_STRIDE) #f)
    (push np (get_item pop out-best))            ; 精英保留（共享同一张基因组：后代只读）
    (while (< c POP) {
      (set! pa (get_item pop (pick fit)))
      (if (<= (Math.random) P_CROSS)
          { (set! pb (get_item pop (pick fit)))
            (if (== KIND 3)
                (set! ch (quad-crossover pa pb))
                (set! ch (crossover-v pa pb stride))) }
          (set! ch (copy-list pa)))
      (if (<= (Math.random) P_MUT)
          (set! ch (mutate-g ch))
          #f)
      (push np ch)
      (set! c (+ c 1)) })
    np}))

(define eval-all-g
  (lambda (pop fit) {
    (define j 0)
    (define mv -1.0)
    (define mi 0)
    (define tot 0.0)
    (define m 0.0)
    (define f 0.0)
    (while (< j POP) {
      (set! m (g-mse (get_item pop j)))
      (set! f (if (<= m 0.0) 1e30 (/ 1.0 m)))
      (set_item! fit j f)
      (set! tot (+ tot f))
      (if (>= f mv) { (set! mv f) (set! mi j) } #f)
      (set! j (+ j 1)) })
    (set! out-total tot)
    (set! out-best mi)
    (set! out-max mv)
    mv}))

(define eval-rest-g
  (lambda (pp fit bfit) {
    (define j 1)
    (define mv bfit)
    (define mi 0)
    (define tot bfit)
    (define m 0.0)
    (define f 0.0)
    (set_item! fit 0 bfit)
    (while (< j POP) {
      (set! m (g-mse (get_item pp j)))
      (set! f (if (<= m 0.0) 1e30 (/ 1.0 m)))
      (set_item! fit j f)
      (set! tot (+ tot f))
      (if (>= f mv) { (set! mv f) (set! mi j) } #f)
      (set! j (+ j 1)) })
    (set! out-total tot)
    (set! out-best mi)
    (set! out-max mv)}))

(define evolve-g
  (lambda (pp fit bfit) {
    (eval-rest-g pp fit bfit)
    (breed-g pp fit)}))

;; ---- 三种新编码的绘制：缓冲逐块上屏（块边界 = 当前分辨率的 bx/by）----------------

(define blit-buf
  (lambda () {
    (define gy 0) (define gx 0) (define k 0)
    (define x0 0) (define x1 0) (define y0 0) (define y1 0)
    (while (< gy RES) {
      (set! y0 (+ OY (rnd (* MS (get_item by gy)))))
      (set! y1 (+ OY (rnd (* MS (get_item by (+ gy 1))))))
      (set! gx 0)
      (while (< gx RES) {
        (set! x0 (+ OX (rnd (* MS (get_item bx gx)))))
        (set! x1 (+ OX (rnd (* MS (get_item bx (+ gx 1))))))
        (set! k (+ (* gy RES) gx))
        (Gfx.fill_rect x0 y0 (- x1 x0) (- y1 y0)
                       (get_item buf-r k) (get_item buf-g k) (get_item buf-b k))
        (set! gx (+ gx 1)) })
      (set! gy (+ gy 1)) })
  }))

;; 新编码的一帧：先把精英渲染进缓冲，再整块上屏
(define draw-genome
  (lambda () {
    (g-render (get_item gpop 0))
    (blit-buf)
  }))

;; ---- 当前最优误差（页眉 e:）--------------------------------------------------
;; 逐格档存的是 1/MSE（每通道），这里还原成 SSE 再除以 3N，与新编码档的
;; buf-mse（每像素每通道的 MSE）同一口径——四档的 e: 因此可以直接横比。
(define inv-fit (lambda (f) (if (>= f 1e29) 0.0 (/ 1.0 f))))

(define err-best
  (lambda () {
    (if (== KIND 0)
        (/ (+ (+ (inv-fit bfit-r) (inv-fit bfit-g)) (inv-fit bfit-b)) (* 3.0 N))
        (inv-fit gbfit))}))

;; ---- 绘制 ------------------------------------------------------------------

;; 合成图：三个通道的最优个体逐格取色，每格 CELL×CELL 像素（同 C 版 2×2 逐点写，
;; 这里改用一次 fill_rect —— 解释器里 4 次 set_pixel 要 4 次本地库调用，不划算）
(define draw-image
  (lambda () {
    (define gr (get_item pop-r 0))
    (define gg (get_item pop-g 0))
    (define gb (get_item pop-b 0))
    (define gy 0)
    (define gx 0)
    (define k 0)
    (define x0 0) (define x1 0) (define y0 0) (define y1 0)
    (while (< gy RES) {
      (set! y0 (+ OY (rnd (* MS (get_item by gy)))))
      (set! y1 (+ OY (rnd (* MS (get_item by (+ gy 1))))))
      (set! gx 0)
      (while (< gx RES) {
        (set! x0 (+ OX (rnd (* MS (get_item bx gx)))))
        (set! x1 (+ OX (rnd (* MS (get_item bx (+ gx 1))))))
        (set! k (+ (* gy RES) gx))
        (Gfx.fill_rect x0 y0 (- x1 x0) (- y1 y0)
                       (get_item gr k) (get_item gg k) (get_item gb k))
        (set! gx (+ gx 1)) })
      (set! gy (+ gy 1)) })
  }))

;; 整屏一帧：清屏 → 合成图 → 页眉（深灰底 + 12px 抗锯齿字）→ 底部提示 → 右上角「退出」
;; → 推屏。clear 是必须的：图像区只占中间 128×128，启动画面（"正在启动…请稍候"）与宿主
;; 退出确认框都会在图像区之外的像素上留痕，靠每帧清屏擦掉（一次本地库调用，C 侧整屏填）。
(define draw-frame
  (lambda () {
    (Gfx.clear)
    (if (== KIND 0) (draw-image) (draw-genome))   ; 逐格档画三通道精英；新编码画缓冲
    (Gfx.fill_rect 0 0 SW BAR_H 39 39 39)
    (Gfx.draw_text_px HF
      (String.concat "图像演化 | 代数:" (String.concat (String.atom_to_string gen)
                    (String.concat " | e:" (String.atom_to_string (Math.round (err-best))))))
      (u 2) HY 255 255 255)
    (BTN.draw_state rbtn (BTN.armed rbtn))   ; 按钮带里的「重新演化」（通用按钮控件）
    (BTN.draw_state gbtn (BTN.armed gbtn))   ; 页眉右上角的模式钮（16×16/32×32/64×64/三角/频域/四叉树）
    (set! dirty 1)                       ; 告诉宿主"画面变了，需要重画页签栏 + 推屏"
  }))

;; 只重绘（切页回来 / 模态框关闭后的补帧）；推屏由宿主 App 统一做
(define draw
  (lambda () (draw-frame)))

;; 本拍是否画过（读后清零）。宿主据此决定要不要重画页签栏并推屏：本页按代数节流绘制
;; （每 DRAW_EVERY 代一帧），故大多数拍返回 0——这样页数虽只有十几帧/秒，画面不会每帧
;; 白推一次；与 evo_tsp.scm 的同名入口同一契约（那边每拍都画，恒为 1）。
(define take_dirty
  (lambda () {
    (define d dirty)
    (set! dirty 0)
    d}))

;; ---- 装载：逐格档（16/32/64）→ 参考向量 / 种群 / 算子参数 --------------------
;; 说明：各档各自独立演化，**切过去就是重新撒种**（不保留上一次的进度），与"重新演化"同义；
;; 参考向量走 refs-at 的缓存（首次降到该分辨率时算一次 ≈50 ms，之后切档不再重建），
;; 像素边界表（bx/by）按 RES 重建。

;; ── 逐格档（kind 0）：16×16 / 32×32 / 64×64，三通道各自一个伊甸园（原实现）──────

(define load-grid
  (lambda (idx) {
    (set! GRID (get_item grids idx))
    (set! RES GRID)
    (set! N (* GRID GRID))
    (set! POP (get_item cfg-pop idx))
    (set! TOUR_K (get_item cfg-tour idx))
    (set! P_CROSS (get_item cfg-pc idx))
    (set! P_MUT (get_item cfg-pm idx))
    (set! MUT_SITES (get_item cfg-sites idx))
    (set! STAT_EVERY 1000)
    (set! DRAW_EVERY 24)
    (build-grid)
    (build-refs)
    (set! pop-r (new-pop))
    (set! pop-g (new-pop))
    (set! pop-b (new-pop))
    (set! fit-r (new-fits))
    (set! fit-g (new-fits))
    (set! fit-b (new-fits))
    (set! bfit-r (eval-all ref-r pop-r fit-r))
    (set! bfit-g (eval-all ref-g pop-g fit-g))
    (set! bfit-b (eval-all ref-b pop-b fit-b))
    (set! gen 0)
    (set! draw-gen 0)
    (display "GENETIC grid=") (display GRID) (newline)   ; 诊断行（回归脚本断言用）
  }))

;; ── 三种新编码（kind 1/2/3）：按 KIND 定分辨率、参数、种群 ---------------------
;; 种群规模/锦标赛/交叉/变异/变异次数都按 KIND 取（gen-* 表）；分辨率决定清零模板、
;; 边框表与参考表（refs-at 首次用到时降采样，之后走缓存）。

(define new-gpop
  (lambda () {
    (define pop (cdr (cons 0 '())))
    (define j 0)
    (define gg '())
    (while (< j POP) {
      (if (== KIND 1) (set! gg (tri-init))
          (if (== KIND 2) (set! gg (dct-init))
              (set! gg (quad-init))))
      (push pop gg)
      (set! j (+ j 1)) })
    pop}))

(define load-genome
  (lambda () {
    (if (== KIND 1) (set! RES TRI_RES)
        (if (== KIND 2) (set! RES DCT_RES)
            (set! RES Q_RES)))
    (set! POP (get_item gen-pop KIND))
    (set! TOUR_K (get_item gen-tour KIND))
    (set! P_CROSS (get_item gen-pc KIND))
    (set! P_MUT (get_item gen-pm KIND))
    (set! MUT_SITES (get_item gen-sites KIND))
    (set! STAT_EVERY 250)
    (set! DRAW_EVERY 8)                 ; 新编码档代/秒低（40~90），画勤一点才跟手
    (build-grid)
    (set! ref-j (refs-at RES))
    (set! zero-buf (mk-zero (* RES RES)))
    (set! buf-r (copy-list zero-buf))
    (set! buf-g (copy-list zero-buf))
    (set! buf-b (copy-list zero-buf))
    (if (== KIND 2) (build-basis) #f)
    (set! gpop (new-gpop))
    (set! gfit (new-fits))
    (set! gbfit (eval-all-g gpop gfit))
    (set! gen 0)
    (set! draw-gen 0)
    (display "GENETIC mode=") (display (get_item tags msel))
    (display " res=") (display RES)
    (display " genes=") (display (length (get_item gpop 0)))
    (display " mse0=") (display (Math.round (inv-fit gbfit)))
    (newline)

  }))

;; ── 模式切换（钮标签 + 分发 + 首帧）--------------------------------------------

(define load-mode
  (lambda (idx) {
    (set! msel idx)
    (set! KIND (get_item kinds idx))
    (if (== KIND 0) (load-grid idx) (load-genome))
    (BTN.set_label gbtn (get_item labels msel))
    (draw-frame)
  }))

;; 循环切换 16 → 32 → 64 → 三角 → 频域 → 四叉树 → 16
(define cycle-mode
  (lambda () {
    (define i (+ msel 1))
    (if (>= i nmodes) (set! i 0) #f)
    (load-mode i)
  }))

;; 每代采样一次：模式钮（(BTN.track) 吞掉落在按钮内的按下/松开沿）
(define handle-mode
  (lambda () {
    (if (BTN.track gbtn) (cycle-mode) #f)
  }))

;; ---- 交互 ------------------------------------------------------------------
;; 退出：硬 A/ESC 与右上角按钮 → 宿主全局确认框（app/lib/exit.scm）。
;; 重新演化：回车 / D 键（同 C 版的 NANO_KEY_enter 与"D 重新演化"）、或点按底部热区。

(define restart
  (lambda () {
    ;; 诊断行（回归脚本按它断言"重新演化"生效，风格同 EXBTN / [tetris] 各诊断行）
    (display "GENETIC restart") (newline)
    (set! gen 0)
    (set! draw-gen 0)
    (if (== KIND 0)
        { (set! pop-r (new-pop))
          (set! pop-g (new-pop))
          (set! pop-b (new-pop))
          (set! bfit-r (eval-all ref-r pop-r fit-r))
          (set! bfit-g (eval-all ref-g pop-g fit-g))
          (set! bfit-b (eval-all ref-b pop-b fit-b)) }
        { (set! gpop (new-gpop))
          (set! gbfit (eval-all-g gpop gfit)) })
    (draw-frame)
  }))

;; 键盘：宿主 App 把本拍未消费的按下沿逐个转发进来（见 app/evolution.scm 的 read_key；
;; (Key.take_press) 是"取走即清零"的锁存，只能由一方消费）。
;;   13 / 100 / 68 = Enter / d / D → 重新演化（同 C 版 NANO_KEY_enter 与"D 重新演化"）
;;   103 / 71      = g / G         → 模式钮六档循环
(define feed_key
  (lambda (k) {
    (if (or (== k 13) (or (== k 100) (== k 68))) (restart) #f)
    (if (or (== k 103) (or (== k 71))) (cycle-mode) #f)
  }))

;; 「重新演化」按钮：用通用按钮控件（app/lib/button.scm）——它自己做"电平 → 边沿"
;; 判定、自己吞掉按下/松开沿、自己维护按下高亮，并把"按下落在按钮内、又在按钮内松开"
;; 作为一次点按返回 #t（按住后划出按钮即取消，与其它 App 的按钮同一口径）。
;; 比原来的"文字 + 一条 22px 热区"好在：有可见边界与按下反馈；且不再需要
;; press-seen 那层兜底——控件只认自己吞过的那一手，别人的松开沿与它无关。
(define handle-button
  (lambda () {
    (if (BTN.track rbtn) (restart) #f)
  }))

;; ---- 一代：逐格档 = 三通道各一代；新编码档 = 联合种群的一代 ----------------

(define step-one
  (lambda () {
    (if (== KIND 0)
        { (set! pop-r (evolve ref-r pop-r fit-r bfit-r))
          (set! bfit-r out-max)
          (set! pop-g (evolve ref-g pop-g fit-g bfit-g))
          (set! bfit-g out-max)
          (set! pop-b (evolve ref-b pop-b fit-b bfit-b))
          (set! bfit-b out-max) }
        { (set! gpop (evolve-g gpop gfit gbfit))
          (set! gbfit out-max) })
    (set! gen (+ gen 1))
    ;; 进度诊断行：新编码档每 250 代、逐格档每 1000 代一行（gen 单调，用 mod 判准）
    (if (== (mod gen STAT_EVERY) 0)
        { (display "GENETIC stat gen=") (display gen)
          (display " err=") (display (Math.round (err-best)))
          (if (== KIND 3)
              { (display " n=") (display (Math.floor (/ (length (get_item gpop 0)) Q_STRIDE))) }
              #f)
          (newline) }
        #f)
  }))

;; ---- 每一拍：连续算 BATCH 代，输入每代采样，绘制按代数节流 --------------------
;; 顺序（每代）：模式钮 → 「重新演化」按钮 → 一代（逐格档 = 三通道各一代；新编码档 =
;; 联合种群的一代）；拍尾若距上次绘制已过 DRAW_EVERY 代，则整屏重绘（推屏由宿主做）。
;; 退出检查（(EX.check)）与键盘不在这里：宿主每拍各做一次（键盘经 feed_key 转发）。
;; 为什么触屏采样塞在代循环里：一拍要算 BATCH 代（数十 ms），触摸边沿靠电平差分派生，
;; 采样粒度必须远小于一次点按（~150 ms）——每代一次（≈10 ms）就完全够了。

(define tick
  (lambda () {
    (define i 0)
    (while (< i BATCH) {
      (handle-mode)
      (handle-button)
      (step-one)
      (set! i (+ i 1)) })
    (if (>= (- gen draw-gen) DRAW_EVERY)
        { (draw-frame) (set! draw-gen gen) }
        #f)
  }))

;; 已推进的代数（宿主切页时打诊断行，e2e 据此断言"切页不重置状态"）
(define steps
  (lambda () gen))

;; ---- 内联参考图 -------------------------------------------------------------
;; 与 infer/ui_genetic.h 的 image_rgb888 逐字节相同的 64×64 RGB888 数据（每行 24 个
;; 分量）。加载时由 (build-refs) 按 2×2 盒式平均降采样成 32×32 的三张通道表。
(define image_rgb888 '(
  63 60 161 63 60 161 63 60 161 63 59 161 63 63 169 70 84 200 73 92 211 59 67 151
  52 49 114 54 52 122 57 60 141 59 69 157 73 90 204 72 90 209 71 87 205 68 77 190
  75 77 173 172 181 220 174 186 249 210 216 246 199 147 135 174 54 39 170 50 39 129 46 37
  119 45 37 140 69 52 160 89 65 127 54 43 119 45 37 120 47 38 120 46 37 126 46 37
  152 48 38 171 51 38 176 51 38 178 52 38 178 53 38 178 53 38 178 53 38 178 53 38
  178 53 38 178 53 38 178 53 38 178 53 37 178 52 38 161 55 45 132 69 58 122 52 43
  119 45 37 111 43 37 119 44 36 165 50 37 177 52 38 178 53 39 176 52 39 126 44 35
  122 46 37 150 48 38 177 52 38 178 52 38 178 52 38 172 51 37 164 49 38 177 51 39
  63 60 161 63 60 161 63 60 161 63 60 161 64 67 175 71 90 209 72 93 212 62 73 167
  62 72 167 68 84 192 71 89 203 63 76 175 64 74 168 63 68 167 63 64 169 62 60 163
  74 72 165 175 184 219 194 206 250 213 218 246 237 190 161 188 87 61 176 53 40 156 49 37
  122 46 37 124 50 40 181 106 75 193 116 81 145 70 53 122 49 39 120 46 37 120 46 37
  121 45 38 132 47 38 151 49 38 167 51 38 176 52 39 178 52 39 178 52 39 179 53 39
  179 53 39 179 53 39 179 53 39 179 53 39 179 52 39 175 52 39 158 79 63 159 110 92
  110 48 40 108 43 36 120 46 37 136 47 36 176 52 39 179 53 39 178 52 38 143 46 37
  120 45 37 137 47 38 172 51 39 178 52 39 178 52 39 177 52 39 162 49 37 175 51 38
  63 61 162 63 61 162 63 61 162 63 60 162 65 69 177 72 93 212 72 93 212 66 82 184
  71 88 200 65 76 176 59 64 149 54 54 124 50 46 109 56 52 131 62 60 160 63 61 162
  72 70 164 168 177 214 210 223 252 224 231 247 247 198 165 230 139 95 182 75 53 175 51 38
  143 48 38 121 45 37 133 61 45 222 139 95 227 142 97 178 101 71 129 57 43 120 46 38
  120 47 38 120 46 37 122 45 37 131 46 38 145 47 37 162 50 38 175 52 39 178 52 39
  179 53 39 179 53 39 179 53 39 179 53 39 179 53 39 178 53 39 164 53 39 155 105 88
  138 99 83 119 52 42 121 46 38 121 45 37 158 49 38 178 53 39 178 52 38 162 50 38
  117 44 36 127 46 37 162 50 38 178 52 38 179 53 39 178 52 39 162 49 38 174 52 38
  63 61 162 63 61 162 63 61 162 63 60 161 65 68 175 73 94 212 72 93 211 63 78 177
  54 54 126 53 50 117 53 48 113 52 47 109 48 44 101 55 51 126 61 59 157 63 61 162
  69 69 164 156 164 207 214 227 254 234 242 251 247 197 164 251 159 106 219 130 88 174 60 43
  172 51 38 134 47 37 120 46 37 142 73 54 248 159 106 248 157 105 220 136 93 150 79 58
  118 46 37 120 46 37 120 46 37 120 46 37 122 46 37 125 46 37 138 47 38 163 50 38
  177 52 38 178 52 38 179 52 39 179 52 39 179 53 39 179 53 39 175 52 39 108 45 37
  199 163 137 168 118 98 119 47 38 121 46 37 134 46 36 175 52 39 178 52 39 174 52 40
  115 43 34 121 46 37 152 49 38 177 52 39 179 53 39 179 53 39 163 49 37 172 52 39
  63 61 162 63 62 164 63 65 168 65 72 180 69 84 199 72 93 212 72 93 211 65 81 182
  51 47 110 52 48 112 53 48 112 51 47 107 68 66 122 54 50 121 61 58 152 63 61 162
  67 64 161 141 146 197 214 227 254 236 242 251 248 217 190 251 166 114 253 162 108 208 121 82
  174 58 42 161 50 38 127 46 37 119 45 37 170 106 78 247 164 114 253 162 108 251 160 107
  202 124 85 140 70 52 124 51 40 120 47 38 121 46 37 121 46 37 121 46 37 121 46 37
  134 47 37 159 50 38 173 51 38 178 52 38 178 52 39 178 52 39 153 47 36 147 48 37
  148 90 74 220 184 154 143 81 68 121 46 37 124 46 38 162 49 38 178 52 39 178 53 39
  120 45 35 121 46 38 139 47 38 175 52 38 178 53 39 179 52 39 166 49 37 170 52 39
  66 75 184 68 80 194 71 88 205 71 91 208 70 87 204 71 89 206 72 91 210 69 85 194
  50 46 109 53 48 111 53 48 112 52 48 108 111 114 179 53 48 115 59 56 147 63 60 161
  63 60 159 120 124 185 212 225 252 235 242 252 250 231 207 251 191 146 253 165 111 252 162 108
  209 118 80 175 63 46 152 48 38 124 46 37 124 56 46 199 146 115 248 178 130 252 164 111
  253 161 107 237 150 101 190 112 77 149 76 55 125 52 40 120 46 37 121 46 38 121 47 37
  121 46 37 123 46 37 136 47 37 154 49 38 169 51 38 172 51 38 149 47 36 172 51 38
  144 59 47 207 168 139 189 145 121 124 53 44 122 46 37 147 48 37 177 52 39 179 52 40
  124 45 37 121 46 38 129 46 38 172 51 39 178 52 39 179 53 39 168 50 38 166 50 38
  72 89 207 70 86 201 68 79 192 64 69 175 64 66 171 67 75 185 70 83 199 72 89 202
  49 46 109 53 48 111 53 48 112 63 61 122 141 149 224 58 55 118 58 54 140 62 59 160
  62 59 159 104 106 177 199 211 240 236 242 251 250 233 210 253 213 173 251 181 133 253 162 108
  250 158 105 211 118 81 173 64 46 146 48 37 121 46 38 141 81 67 220 177 144 250 195 151
  251 172 121 253 162 107 252 160 107 233 146 99 203 121 84 160 86 61 126 55 42 120 46 37
  121 46 38 121 46 37 121 46 37 123 46 37 134 47 38 140 47 37 154 49 37 176 51 38
  161 52 39 167 112 92 231 196 163 141 85 70 120 45 37 136 47 38 171 51 38 178 52 40
  126 45 37 121 45 38 122 46 37 165 51 38 178 52 39 179 53 39 163 49 37 167 51 40
  64 64 169 63 62 165 62 62 163 59 56 152 62 60 160 64 66 171 67 75 185 70 83 196
  51 51 118 53 48 111 53 48 111 76 75 136 151 162 241 83 84 149 55 52 130 62 59 159
  63 60 160 88 88 170 182 193 227 235 241 251 250 233 210 253 218 181 252 210 170 249 172 119
  254 161 108 250 159 106 211 122 84 170 59 43 141 48 38 122 47 39 151 96 79 240 204 168
  251 212 171 250 190 143 250 166 115 253 161 108 252 161 106 244 155 103 223 140 95 169 97 68
  126 57 43 119 46 38 120 47 37 121 46 37 120 46 37 115 44 36 124 45 36 155 49 38
  170 51 39 147 72 59 210 172 143 181 145 121 114 45 37 127 46 38 163 50 38 178 52 39
  126 45 36 121 45 37 121 46 38 154 49 38 178 52 39 179 53 39 156 48 36 171 52 40
  63 61 162 63 61 162 63 61 162 59 55 148 61 58 154 62 60 163 65 70 176 66 70 177
  54 57 129 52 47 111 52 46 109 84 84 143 144 153 229 104 108 173 53 50 113 57 55 142
  59 55 146 65 63 142 135 141 181 215 220 228 215 200 182 208 176 147 223 190 158 232 192 154
  239 158 108 246 157 105 251 160 107 215 130 88 168 63 46 135 47 37 119 46 37 160 111 91
  244 209 173 253 218 181 252 211 170 249 187 142 251 170 120 252 164 111 253 162 108 253 162 107
  243 155 104 191 116 79 144 73 54 126 54 42 120 48 39 111 44 36 119 46 38 121 46 37
  131 46 36 118 46 38 77 47 41 104 84 73 100 53 45 119 45 36 156 49 38 176 52 40
  124 45 37 121 46 38 121 47 38 147 49 38 178 52 39 178 52 39 152 47 37 172 51 38
  63 61 162 63 61 162 63 61 162 60 56 146 59 55 146 63 60 161 63 61 164 63 60 163
  55 57 133 52 46 109 51 45 106 107 109 153 158 168 243 137 146 221 71 70 136 59 56 146
  63 60 160 62 60 155 140 146 198 232 238 247 233 217 198 207 176 147 184 154 128 175 147 122
  186 146 116 192 132 96 197 126 86 215 137 93 211 129 89 170 77 56 131 49 39 119 46 37
  163 112 94 234 199 165 253 218 181 254 219 181 252 213 174 251 196 152 251 181 133 251 170 119
  252 162 110 253 161 108 247 158 106 211 131 88 174 107 80 146 90 74 130 66 54 121 50 41
  102 43 38 66 37 33 59 37 34 60 40 38 56 35 33 87 40 35 145 48 38 175 53 39
  118 44 35 121 46 37 121 47 38 144 48 37 178 52 39 176 52 39 149 47 38 172 51 38
  63 61 162 63 61 162 63 61 162 60 56 147 56 53 135 62 60 161 63 60 162 63 60 161
  55 53 134 52 47 110 53 47 112 125 129 168 178 191 249 154 167 247 98 101 169 57 53 129
  63 60 161 63 60 160 106 108 176 225 231 242 250 233 210 254 220 181 254 219 181 254 219 181
  247 212 176 223 183 147 203 141 102 197 127 89 172 108 75 161 97 70 147 78 61 123 49 40
  121 50 41 163 111 92 233 196 163 254 219 181 254 219 182 254 218 181 253 215 176 251 205 164
  251 194 150 250 179 130 252 166 114 253 162 108 250 165 113 233 174 133 201 159 130 168 127 107
  67 36 34 73 38 34 95 43 37 149 111 102 82 59 53 59 35 33 123 44 37 166 51 39
  118 55 46 121 46 37 121 47 38 144 48 38 178 52 39 172 51 39 147 47 38 174 51 39
  63 61 162 63 61 162 63 61 162 60 56 150 54 49 123 62 60 160 63 60 161 63 61 162
  58 56 144 51 46 109 53 48 112 130 135 173 201 214 251 159 171 250 138 147 223 61 59 124
  61 56 151 63 60 161 72 70 155 215 219 235 250 233 210 255 220 182 255 220 181 255 219 181
  254 219 181 254 218 180 251 205 164 247 167 118 239 151 102 208 134 93 133 84 63 94 51 42
  111 44 37 121 50 41 153 100 83 238 202 168 254 219 181 254 219 182 254 219 182 254 219 181
  254 218 180 253 215 176 253 209 169 250 193 148 249 173 123 243 161 111 230 172 131 115 89 75
  68 36 33 87 40 33 90 40 34 138 92 84 201 160 145 64 43 40 106 41 35 159 64 50
  160 113 95 120 46 37 121 47 38 144 47 38 179 52 39 163 50 39 147 48 37 175 51 38
  63 61 162 63 61 162 63 61 162 60 57 149 53 47 116 61 57 154 63 60 161 63 61 162
  61 58 153 51 46 110 53 48 112 130 136 174 210 223 253 173 185 250 158 170 253 107 112 179
  57 52 128 62 59 159 62 59 158 175 176 203 250 233 210 255 220 182 255 220 182 255 220 182
  255 220 182 254 220 181 254 218 181 251 211 171 249 174 124 252 162 109 252 162 108 234 167 123
  175 139 115 129 79 66 117 51 43 137 83 68 228 191 158 252 216 179 254 219 181 255 220 181
  255 220 182 254 219 181 254 219 180 254 219 181 254 218 180 245 204 165 192 145 112 74 46 38
  86 40 34 89 40 34 90 40 34 86 40 34 215 171 154 137 106 97 100 42 35 177 112 91
  159 118 98 117 46 38 121 47 38 144 47 38 177 51 39 148 48 38 137 46 37 175 51 39
  63 61 162 63 61 162 63 61 162 60 57 151 53 48 115 59 55 144 63 60 162 63 61 162
  61 58 155 53 49 119 52 47 112 128 133 172 212 226 253 189 203 250 160 172 252 155 166 246
  83 85 153 60 57 146 63 60 161 167 165 204 250 233 210 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 253 219 181 252 212 173 250 185 138 251 166 113 252 162 107
  250 185 137 234 195 159 182 139 116 141 83 69 131 74 61 201 159 132 244 209 173 254 219 181
  255 220 182 255 219 182 255 219 182 255 220 182 254 220 181 252 218 180 151 123 104 107 75 69
  89 40 34 89 41 34 90 41 34 89 40 34 177 149 141 181 151 142 108 51 42 212 168 140
  151 104 88 113 44 37 121 46 38 147 48 38 174 51 38 134 46 37 122 44 36 168 50 38
  63 61 162 63 61 162 63 61 162 61 58 155 52 48 113 56 52 133 63 60 161 63 61 162
  62 59 158 55 51 129 52 47 109 124 127 166 214 227 253 204 218 251 170 182 250 158 170 253
  140 149 227 76 77 152 62 58 157 168 165 205 248 230 208 254 219 181 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 254 219 181 245 206 168 241 183 138 249 169 118 251 167 114
  251 163 109 250 183 135 250 209 170 226 189 157 190 146 121 146 96 80 171 125 104 234 198 165
  253 219 181 254 219 181 255 220 182 255 220 182 255 219 181 248 213 176 161 128 108 162 137 134
  83 39 35 76 38 33 87 40 34 89 41 34 163 145 143 194 181 178 136 88 75 240 202 169
  143 91 76 112 44 37 121 46 38 151 48 38 165 50 39 134 46 37 131 46 37 153 48 38
  63 61 162 63 61 162 63 61 162 62 59 156 52 47 113 55 51 125 61 59 157 63 61 162
  62 60 160 58 55 140 52 47 110 117 119 161 214 227 254 213 226 253 189 202 249 161 172 252
  158 169 252 126 133 209 71 68 156 167 164 205 208 187 170 253 217 181 255 219 182 255 220 182
  255 220 182 255 220 182 255 220 182 254 219 182 250 215 178 232 182 144 239 158 108 250 200 154
  250 189 143 250 167 116 250 179 130 252 213 172 251 216 179 237 201 167 190 151 125 138 94 75
  201 166 138 249 215 178 254 219 181 255 220 182 255 219 181 253 218 180 186 149 124 118 79 72
  68 37 33 58 35 32 80 38 33 89 40 33 160 142 141 199 186 182 179 141 120 249 214 178
  130 75 62 113 44 37 121 46 38 156 50 38 146 48 38 148 48 37 149 48 37 133 46 37
  63 61 162 63 61 162 63 61 162 63 59 159 52 48 114 53 49 118 60 56 149 62 60 161
  63 61 162 59 57 148 53 48 116 108 110 153 214 227 255 214 228 255 211 225 253 175 187 248
  158 170 252 158 169 250 114 120 198 171 171 205 195 146 137 224 184 153 244 210 174 238 204 169
  232 199 165 228 196 162 228 196 162 230 198 164 236 203 168 235 200 165 234 172 128 248 197 154
  253 218 180 252 211 172 249 188 142 248 181 132 251 208 167 252 216 178 253 218 181 250 216 180
  194 160 132 178 148 122 231 198 165 248 212 176 254 218 181 255 220 182 182 146 121 110 69 62
  63 36 33 53 35 33 74 38 33 89 40 34 161 145 143 227 216 205 228 195 164 253 218 182
  118 59 49 113 44 37 121 45 37 153 50 39 125 44 36 168 50 38 166 50 38 123 45 36
  63 61 162 63 61 162 63 61 162 63 60 161 53 48 117 53 48 113 58 55 140 62 59 161
  63 61 162 61 58 155 53 49 122 98 100 144 214 227 254 214 228 255 214 228 254 207 221 251
  171 183 250 158 170 251 151 161 237 190 193 220 172 131 126 131 91 78 130 107 92 99 77 67
  79 57 51 72 50 44 71 50 44 76 56 49 95 73 64 167 141 119 236 199 163 249 204 164
  254 220 182 253 219 181 253 219 181 253 213 174 249 199 155 249 204 163 250 212 173 254 218 180
  254 219 181 250 216 178 226 194 161 224 191 159 251 217 179 255 220 182 190 154 127 97 49 41
  64 36 33 53 35 34 71 37 33 89 41 33 170 154 152 250 236 219 252 218 181 250 216 181
  111 47 39 113 44 36 122 45 38 127 47 37 144 47 37 178 52 39 177 52 38 130 45 36
  63 61 162 63 61 162 63 61 162 63 60 160 54 49 123 53 48 112 56 52 129 62 59 158
  63 61 162 62 60 160 55 52 130 86 86 134 214 228 254 214 228 255 214 228 255 214 228 254
  197 210 245 127 136 191 80 83 127 168 169 183 134 121 119 54 34 33 54 35 33 58 35 33
  63 36 33 67 37 33 71 43 39 93 68 61 77 53 50 101 78 69 195 166 139 249 214 178
  255 220 182 255 220 182 255 220 182 255 219 182 254 219 181 252 215 177 250 213 174 253 218 180
  255 220 182 255 220 182 254 220 182 254 220 182 255 220 182 255 220 182 210 176 146 101 54 45
  75 38 32 52 34 34 76 38 33 116 61 42 179 167 163 252 235 216 254 219 181 240 206 172
  110 44 36 112 44 36 120 46 37 125 45 36 172 51 38 179 53 39 178 52 38 149 47 36
  63 61 162 63 61 162 63 61 162 63 60 161 56 51 129 53 48 112 53 48 117 61 58 154
  63 61 162 63 60 161 58 54 142 71 68 123 214 228 254 214 228 255 212 228 254 203 217 242
  104 108 132 47 46 71 39 37 60 156 155 164 136 121 119 73 37 33 83 40 34 86 39 34
  87 40 33 88 40 33 87 41 33 177 133 120 230 183 165 191 152 137 155 126 108 222 190 157
  255 220 182 255 220 182 255 220 182 255 220 182 254 219 181 254 219 181 254 219 181 254 219 181
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 241 207 172 121 74 56
  120 56 38 61 34 31 104 41 31 169 94 56 187 174 169 251 234 214 254 219 182 230 194 158
  112 44 36 112 43 36 118 44 36 159 50 39 178 52 39 179 53 39 178 53 39 172 52 39
  63 61 162 63 61 162 63 61 162 63 60 161 57 53 134 53 48 112 53 47 111 59 54 142
  63 60 161 63 60 162 61 58 155 53 50 109 208 221 248 213 227 254 198 210 235 119 126 149
  51 51 73 37 37 59 39 37 59 157 156 166 150 125 120 89 41 34 89 41 34 90 41 34
  90 41 34 90 41 34 90 41 33 99 55 47 241 193 175 252 205 185 250 211 181 248 216 177
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 253 219 181 156 114 86
  200 118 79 169 75 60 177 63 36 227 125 68 196 169 161 251 233 211 254 218 181 230 181 140
  109 44 34 112 43 36 138 47 37 174 51 38 178 52 39 179 53 39 179 53 39 178 53 39
  63 60 162 63 60 162 63 61 162 63 60 161 58 55 143 52 47 112 53 48 111 54 50 123
  62 60 160 63 60 162 63 60 161 53 50 122 177 186 215 211 225 251 186 197 222 132 139 162
  38 36 59 39 37 59 49 46 73 169 168 179 151 124 120 90 40 34 90 41 34 90 41 34
  90 41 34 90 41 34 90 41 34 88 40 33 173 146 139 250 234 226 251 225 207 253 219 184
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 254 219 181 195 160 131
  241 229 215 237 208 191 229 149 87 235 146 96 187 161 156 251 234 212 253 216 178 238 177 134
  101 42 34 112 44 37 145 48 37 177 52 38 179 53 39 179 53 39 179 53 39 179 53 39
  63 60 161 63 60 162 63 61 162 63 60 161 60 58 150 52 47 112 53 48 111 53 48 113
  59 57 150 63 60 162 63 61 162 58 56 144 138 144 178 213 227 254 196 208 233 68 69 92
  38 36 59 40 37 62 105 103 125 222 222 225 150 124 119 89 40 33 82 39 33 75 38 32
  85 40 34 90 41 34 90 41 34 89 41 33 130 101 98 253 253 253 252 249 244 252 222 191
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 254 219 181 242 209 174
  246 240 233 242 204 181 237 122 67 215 129 105 156 136 132 241 224 204 249 207 167 249 201 160
  105 56 47 114 44 37 136 47 37 174 52 38 179 53 39 179 53 39 179 53 39 179 53 39
  63 59 155 63 60 162 63 61 162 63 61 161 61 58 155 53 48 116 53 48 111 53 48 112
  55 51 130 63 60 161 63 61 162 62 59 159 102 104 150 214 227 254 147 155 181 47 46 68
  39 37 59 41 39 66 77 75 103 207 207 212 161 141 137 84 41 35 62 36 33 54 35 33
  60 36 33 85 40 34 90 41 34 89 41 33 105 68 62 247 246 246 253 253 252 251 229 204
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 254 219 182
  207 182 158 131 73 62 163 54 34 121 58 45 151 118 100 245 214 179 249 210 170 250 216 179
  111 62 49 119 45 37 125 46 37 171 52 39 179 53 39 179 53 39 179 53 39 179 53 39
  57 53 140 62 60 161 63 61 162 63 61 162 62 59 157 54 50 122 53 48 112 53 48 112
  53 49 117 60 58 152 63 60 162 62 60 161 77 77 146 207 219 246 110 114 139 40 38 61
  43 41 64 68 68 94 49 48 84 159 158 173 201 190 187 81 48 43 54 35 33 53 36 34
  53 35 33 70 36 33 89 40 34 89 41 33 102 61 54 225 221 221 254 254 254 251 236 216
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  244 210 173 191 157 131 218 185 155 248 215 180 254 219 181 255 220 182 255 220 182 254 220 182
  166 118 99 120 46 38 122 45 37 163 50 38 179 52 38 179 53 39 179 53 39 179 53 39
  54 51 128 62 60 161 63 61 162 63 61 162 62 60 159 56 51 128 53 48 111 53 48 112
  53 48 113 57 53 137 62 60 160 62 60 161 73 72 161 162 170 204 125 130 154 46 43 66
  46 44 67 87 90 117 55 55 91 159 159 173 150 125 120 74 38 33 54 35 33 54 36 34
  53 35 33 63 36 33 85 39 34 104 52 39 101 55 50 207 200 199 254 254 254 251 239 222
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 254 219 182 254 219 181
  254 219 181 254 219 181 254 219 181 254 219 181 255 220 182 255 220 182 255 220 182 255 220 182
  197 156 130 118 46 38 121 46 38 153 49 38 179 52 39 179 53 39 179 53 39 179 53 39
  51 47 116 63 60 160 63 61 162 63 61 162 62 60 160 57 53 136 53 48 112 53 48 112
  52 47 111 54 50 123 61 58 154 63 60 161 65 63 161 125 129 183 146 153 178 50 49 72
  46 45 67 97 100 126 63 62 97 159 159 173 151 125 121 79 38 33 56 35 33 54 36 34
  54 36 34 67 37 33 104 41 31 161 96 61 98 51 45 192 179 178 254 254 254 252 241 226
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 253 219 181 252 216 178
  253 217 179 253 219 181 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  226 187 156 115 47 38 121 46 38 142 48 38 179 52 39 179 53 39 179 53 39 179 53 39
  51 47 112 60 57 150 63 61 162 63 61 162 63 60 161 59 55 143 53 48 113 53 48 112
  53 48 111 52 47 114 59 54 143 63 60 162 63 60 161 98 99 174 150 158 189 95 98 122
  43 41 63 94 97 122 77 78 111 159 158 172 151 124 121 89 39 34 66 37 32 53 35 32
  53 35 33 70 37 31 130 46 27 218 141 83 97 49 39 176 160 157 254 254 254 252 240 226
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 254 219 181 245 204 164
  246 171 125 251 205 165 255 219 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  237 200 165 125 61 50 121 46 38 134 47 37 178 52 39 179 53 39 179 53 39 179 53 39
  53 47 111 56 52 133 62 60 161 63 60 162 62 60 161 60 56 148 53 49 117 53 48 112
  53 48 112 53 48 112 55 50 126 62 58 158 63 60 161 70 68 159 161 167 211 206 217 243
  116 121 145 91 94 119 89 90 120 160 161 174 163 134 123 133 64 42 124 45 30 76 37 32
  68 35 32 108 40 31 171 66 37 240 162 95 100 45 33 160 139 137 254 253 253 252 238 221
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 254 219 182 251 218 182
  202 154 120 239 190 152 255 219 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  240 203 169 136 75 63 121 47 38 127 46 36 176 52 39 179 53 39 179 53 39 179 53 39
  107 107 156 75 73 138 62 59 157 63 60 162 62 60 162 60 58 153 54 50 121 53 48 112
  53 48 112 53 48 112 52 48 113 58 55 145 62 60 161 62 59 160 114 117 181 205 217 246
  213 227 254 195 206 232 161 169 196 178 181 192 167 138 126 202 141 103 190 119 103 178 65 46
  169 51 32 191 65 37 224 125 70 240 136 76 128 47 34 147 122 118 251 251 250 251 233 212
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  250 215 178 237 203 169 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  241 205 169 141 82 69 121 47 38 122 45 37 172 51 39 179 52 39 179 53 39 179 53 39
  209 220 243 140 145 185 71 67 150 74 71 162 74 71 161 73 70 157 67 62 129 65 59 115
  64 59 115 64 59 115 64 59 115 66 61 125 74 71 159 75 71 162 82 81 158 187 195 226
  215 228 251 215 229 251 214 228 250 221 226 234 164 141 136 214 200 190 250 245 242 228 159 113
  229 132 74 234 144 80 243 151 84 230 83 46 183 135 126 162 143 139 243 240 236 252 225 195
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  254 219 181 254 219 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  241 204 169 141 83 69 121 47 38 121 46 38 164 50 39 179 52 39 179 53 39 179 53 39
  249 250 246 239 240 237 227 226 230 229 226 229 228 225 230 228 226 229 227 225 228 226 224 228
  226 223 229 226 223 229 226 224 229 226 224 227 228 225 232 229 226 230 229 226 228 239 239 237
  248 249 245 249 250 245 248 250 246 251 251 249 214 200 186 219 211 207 251 251 247 246 187 132
  251 171 98 242 136 76 232 79 43 178 52 33 103 60 53 125 93 84 224 200 175 252 219 181
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  238 203 168 136 76 63 121 47 38 121 46 38 155 50 39 178 52 39 178 52 39 179 53 39
  245 235 126 222 211 124 151 116 56 154 103 27 158 106 27 158 106 27 138 89 28 114 70 29
  113 69 29 113 69 29 113 69 29 113 69 30 118 72 28 155 102 28 158 106 27 147 99 29
  229 222 150 254 251 170 254 252 170 252 252 215 250 233 210 236 209 182 167 135 126 173 59 44
  209 57 33 202 57 34 152 53 38 110 59 48 147 111 91 241 208 174 254 219 181 255 219 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  236 199 165 124 60 49 121 47 38 120 46 38 149 48 38 178 52 39 178 52 39 179 53 39
  224 203 84 214 195 80 154 122 52 149 98 26 159 106 25 159 106 25 148 96 26 116 71 29
  113 69 29 113 69 28 113 69 28 113 69 28 114 70 28 138 88 27 157 105 26 158 105 26
  176 149 82 252 250 169 255 252 170 253 252 214 251 233 211 251 217 180 188 152 126 141 98 83
  143 99 83 150 108 90 174 139 115 235 203 168 253 218 181 255 219 181 255 219 181 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 219 182
  219 181 151 115 46 37 121 47 38 120 47 38 142 48 37 179 53 39 179 53 39 179 53 39
  253 234 86 237 219 86 180 155 65 139 91 31 159 106 25 159 106 26 156 103 26 120 73 27
  113 69 30 113 69 30 113 69 30 113 69 30 113 69 29 123 76 28 151 99 27 159 106 26
  159 114 41 226 217 142 255 253 170 253 253 215 251 233 210 254 220 181 251 217 179 243 209 173
  245 211 176 252 217 181 254 219 181 254 219 182 255 220 181 255 220 181 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 254 219 182
  173 128 107 119 45 38 121 47 38 121 46 38 138 47 36 179 53 39 179 53 39 179 53 39
  249 230 85 227 209 82 232 212 82 125 84 32 156 103 26 159 106 26 158 105 26 131 83 28
  113 69 30 113 69 30 113 69 30 113 69 29 109 66 28 113 69 28 137 88 27 158 105 25
  156 106 28 186 159 89 251 249 168 253 252 215 251 233 210 255 220 182 254 219 181 254 219 181
  254 219 181 254 219 181 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  254 219 181 255 220 181 255 220 182 255 220 182 255 220 182 255 220 182 254 219 181 241 209 173
  118 56 45 121 46 38 121 47 38 121 46 38 135 47 36 178 52 39 179 53 39 179 53 39
  249 230 86 228 209 84 253 234 86 153 122 51 136 87 27 159 105 26 159 106 26 145 94 26
  113 69 30 113 69 30 113 69 30 113 69 30 108 65 29 107 65 28 117 73 28 152 99 27
  158 105 25 165 122 48 222 212 137 252 252 215 251 233 210 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 219 182 254 219 181 251 217 179 251 218 180
  222 190 156 254 219 182 255 220 182 255 220 182 255 220 182 255 219 182 252 216 180 164 120 100
  111 44 36 120 46 38 121 47 38 120 46 38 133 47 36 178 52 39 178 52 39 179 53 39
  249 230 86 228 209 83 253 235 87 207 185 75 117 71 26 152 101 27 159 106 25 156 104 27
  116 71 27 113 69 30 113 69 30 113 69 30 111 68 29 105 63 28 111 68 29 128 80 28
  157 105 26 155 104 26 187 159 89 246 245 210 251 233 210 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182 255 220 182
  255 220 182 255 220 182 255 220 182 255 220 182 255 219 181 248 213 176 230 197 164 246 213 176
  251 222 186 253 219 182 255 220 182 255 220 182 255 220 182 254 219 182 215 177 148 125 60 49
  108 43 36 121 46 38 121 47 38 120 46 38 131 46 36 176 52 40 178 52 39 179 53 39
  252 233 86 232 213 84 245 226 85 247 229 87 128 90 38 137 87 27 158 105 26 158 106 25
  131 83 27 113 69 30 113 69 30 113 69 30 112 68 29 107 65 28 109 66 28 113 69 29
  141 91 27 158 105 25 158 112 39 218 209 180 251 232 210 254 218 182 254 219 182 254 219 182
  254 219 182 254 219 182 254 219 182 254 219 182 254 219 182 254 219 182 254 219 182 254 219 182
  254 219 182 254 219 182 254 219 182 254 219 182 254 219 182 254 219 182 254 219 182 254 219 182
  254 219 182 254 219 182 254 219 182 254 218 182 254 219 181 247 212 176 245 211 176 253 218 181
  253 218 181 253 218 181 254 219 182 254 219 182 254 219 181 241 205 170 160 108 89 120 48 39
  107 43 36 119 46 38 120 47 37 120 46 37 129 46 36 176 52 40 178 52 39 178 52 39
  254 235 86 242 225 86 243 225 85 253 235 85 178 151 63 123 77 28 152 100 26 159 106 25
  147 97 27 113 69 28 113 69 30 113 69 30 112 69 29 109 66 28 106 64 28 112 68 29
  118 73 27 151 99 26 158 105 26 206 186 152 251 247 240 252 243 233 252 244 232 252 244 233
  252 244 232 252 244 232 252 244 233 252 244 232 252 244 232 252 244 233 252 244 233 252 244 232
  252 244 232 252 244 233 252 244 233 252 244 232 252 244 232 252 244 233 252 244 232 252 244 232
  252 244 233 252 244 232 252 244 232 252 244 232 252 244 232 253 243 233 253 244 233 252 244 232
  252 244 232 252 244 233 252 244 233 252 244 232 252 244 232 243 236 225 222 207 203 217 200 197
  214 198 196 217 199 196 218 199 198 218 199 198 219 200 196 230 200 196 230 199 195 230 199 195
  251 232 86 224 205 82 237 218 88 248 229 87 227 205 82 117 76 30 140 90 27 157 105 27
  154 102 26 121 76 28 113 69 30 113 69 30 113 69 30 112 69 30 105 64 28 111 66 28
  113 69 28 130 81 27 156 103 26 208 185 150 214 239 236 206 251 251 207 251 252 207 251 252
  207 251 252 207 251 252 207 251 252 207 251 252 207 251 252 207 251 252 207 251 252 207 251 252
  207 251 252 207 251 252 207 251 252 207 251 252 207 251 252 207 251 252 207 251 252 207 251 252
  207 251 252 207 251 252 207 251 252 207 251 252 207 251 252 207 251 252 207 251 252 207 251 252
  207 251 252 207 251 252 207 251 252 207 251 251 196 239 238 114 151 136 169 186 176 138 162 134
  79 116 74 83 121 77 84 120 78 84 120 78 83 125 77 88 149 83 87 150 83 87 150 83
  218 197 74 250 231 87 242 223 87 228 209 84 213 192 77 149 117 49 122 76 27 154 101 26
  157 104 25 133 85 27 113 69 29 113 69 30 113 69 30 113 69 30 110 67 28 104 62 27
  112 68 29 117 72 28 142 91 26 207 185 149 143 183 175 171 230 227 193 253 254 193 253 255
  193 253 255 193 253 255 193 253 255 193 253 255 193 253 255 193 253 255 193 253 255 193 253 255
  193 253 255 193 253 255 193 253 255 193 253 255 193 253 255 193 253 255 193 253 255 193 253 255
  193 253 255 193 253 255 193 253 255 193 253 255 193 253 255 193 253 255 193 253 255 193 253 255
  193 253 255 193 253 255 193 253 255 193 253 254 137 191 180 37 89 58 148 171 157 108 142 104
  35 92 28 38 90 31 38 91 31 37 91 31 37 97 31 42 128 36 41 129 36 41 129 36
  135 97 39 178 149 60 230 210 81 253 234 86 253 234 87 204 180 70 122 81 34 138 88 27
  158 105 26 144 94 26 116 72 28 113 69 30 113 69 30 113 69 30 113 69 29 107 65 28
  106 63 28 113 69 29 122 75 28 201 181 151 127 176 162 107 175 160 186 246 246 193 253 254
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 180 237 234 57 108 83 36 88 56 148 172 158 108 143 104
  37 100 30 36 90 31 38 92 32 38 92 31 37 98 31 43 129 37 43 130 36 43 130 36
  136 88 28 115 72 31 126 87 36 153 123 48 218 196 80 234 215 87 147 113 48 115 70 28
  152 101 26 153 101 27 124 78 28 113 69 30 113 69 30 113 69 30 113 69 30 112 68 29
  107 64 29 107 65 27 112 69 29 189 170 151 123 175 160 53 134 110 147 211 203 192 252 254
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 253 255 193 252 253 102 156 142 36 88 55 36 88 56 148 172 157 108 142 104
  38 108 32 36 89 30 38 92 32 37 91 32 38 100 31 43 129 36 43 130 36 43 130 36
  152 101 27 118 73 29 112 68 30 113 68 29 112 68 30 116 76 33 106 68 30 110 67 28
  126 80 27 156 103 26 135 86 26 114 69 30 113 69 29 113 69 30 113 69 30 113 69 30
  112 68 29 105 63 28 110 67 30 189 168 152 122 171 155 37 127 97 68 154 125 158 236 222
  190 252 251 193 253 254 193 253 255 193 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 193 253 254 159 214 208 49 101 70 36 90 56 35 87 55 147 170 156 108 143 103
  40 113 34 36 88 30 38 92 32 37 91 32 39 103 33 43 129 36 43 130 35 43 129 35
  157 104 26 136 87 27 114 70 29 113 69 29 112 69 30 113 69 29 110 66 29 105 63 28
  115 70 29 139 90 26 148 97 26 117 72 28 113 69 29 113 69 30 113 69 30 113 69 30
  112 69 30 109 66 29 106 64 28 187 168 152 121 156 139 37 119 88 37 126 96 83 178 145
  152 247 222 180 251 245 191 253 254 193 253 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 184 243 242 96 149 131 38 91 58 36 89 56 35 86 55 146 169 155 108 148 103
  39 115 33 36 88 31 38 92 32 38 91 32 39 108 33 43 129 36 43 129 35 43 128 35
  158 105 26 151 99 26 122 76 28 113 69 29 113 69 29 113 69 29 112 68 29 104 63 27
  109 65 29 120 74 28 146 95 27 127 80 27 113 68 29 113 69 30 113 69 30 113 69 30
  113 69 30 112 68 30 107 65 29 183 165 150 122 152 135 36 102 70 37 124 93 40 128 97
  99 199 163 141 249 218 167 250 236 190 253 252 193 253 254 193 253 255 194 253 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  193 252 254 149 204 197 52 104 76 36 89 55 35 89 55 34 84 54 147 170 156 109 154 105
  38 112 31 37 90 31 38 92 32 38 91 32 40 114 34 43 129 36 42 129 36 43 125 37
  159 106 26 158 105 25 140 90 27 115 70 29 113 68 29 113 68 29 113 68 29 111 68 29
  103 61 28 113 68 29 124 77 28 144 94 27 113 68 29 113 69 30 113 69 30 113 69 30
  113 69 30 113 69 30 112 68 29 187 168 152 120 151 134 34 90 57 36 110 78 37 126 95
  48 138 106 111 220 182 131 250 212 143 250 219 176 251 243 192 253 253 193 253 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255
  185 243 243 92 144 125 36 90 56 36 90 55 35 88 55 34 83 52 148 171 157 110 162 106
  34 101 29 37 90 32 38 92 32 37 91 32 41 120 35 43 130 36 42 129 36 68 154 63
  159 106 26 159 106 25 157 104 26 127 80 28 112 68 28 118 73 28 119 73 29 112 69 29
  108 66 30 107 63 28 112 68 29 127 80 28 125 77 29 112 68 29 113 69 30 113 69 30
  113 69 30 113 69 30 113 69 30 188 168 152 149 193 175 47 110 76 35 91 58 37 116 84
  37 127 97 66 159 126 120 237 198 127 250 209 130 250 211 148 249 223 177 251 242 189 252 251
  192 252 254 193 253 254 194 254 255 194 253 255 194 253 255 194 254 255 194 254 255 194 254 255
  194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 194 254 255 193 254 255 193 253 254
  154 210 202 39 91 60 36 90 56 36 90 56 34 87 53 33 83 52 148 172 157 111 166 108
  47 110 42 38 90 32 38 92 32 36 92 31 42 126 36 43 129 36 43 126 37 110 208 102
  159 106 26 159 106 26 158 106 25 153 101 27 120 75 27 117 72 29 133 84 28 119 73 28
  111 67 30 105 63 28 110 67 30 112 69 29 120 75 29 112 68 29 113 69 30 113 69 30
  113 69 30 113 69 30 113 69 30 188 168 153 130 164 147 85 168 133 51 116 82 35 94 60
  37 116 84 41 129 98 84 183 148 124 246 205 126 251 209 127 250 209 131 250 212 147 249 223
  166 251 235 178 251 243 187 252 250 191 253 252 193 253 253 193 253 254 193 253 254 193 253 254
  193 253 254 193 253 254 193 253 254 193 253 254 192 253 254 190 253 252 185 252 248 169 238 229
  71 124 100 35 89 55 36 90 56 35 89 56 40 92 63 35 86 54 148 172 157 111 163 108
  69 137 63 38 91 31 38 92 32 38 98 31 42 129 36 42 128 36 65 151 59 129 236 120
  159 106 26 159 106 26 159 106 26 159 106 26 147 95 26 118 72 28 131 83 28 142 91 27
  116 70 28 109 65 29 106 65 28 112 68 29 113 69 29 112 69 29 113 69 30 113 69 30
  113 69 30 113 69 30 113 69 30 188 169 152 125 156 138 84 170 134 106 209 172 52 119 85
  34 94 61 36 115 84 46 133 103 89 187 153 114 226 187 123 240 201 127 248 208 127 250 209
  130 250 211 137 250 215 146 250 222 153 251 226 158 251 229 159 250 230 160 250 230 160 251 230
  161 251 231 160 250 231 160 249 230 158 247 227 148 236 215 130 211 189 103 179 153 74 140 110
  36 90 57 35 89 56 36 90 56 34 88 57 82 141 123 36 88 55 148 171 157 123 174 120
  76 149 71 38 90 32 38 91 32 39 106 33 42 129 36 45 130 39 97 193 90 135 244 125
  159 106 26 159 106 26 159 106 26 159 106 26 157 104 26 137 88 26 117 71 27 150 98 27
  142 91 28 113 69 28 104 63 28 109 67 29 113 69 30 113 69 30 113 69 30 113 69 30
  113 69 30 113 69 30 113 69 30 189 169 152 122 152 134 59 129 95 115 229 189 117 228 190
  55 121 87 35 94 60 37 116 85 44 128 98 107 208 171 119 230 193 115 224 187 111 218 181
  109 213 177 107 209 173 96 189 154 78 162 128 77 160 126 77 160 126 76 160 126 76 156 121
  71 150 115 66 140 107 60 129 96 53 116 85 47 108 76 43 100 66 39 94 61 36 90 56
  36 90 56 36 90 56 36 89 56 68 129 107 98 166 152 36 89 56 147 172 156 160 222 155
  62 130 57 38 90 32 38 91 31 41 116 34 42 128 35 64 151 58 123 228 115 136 247 127
  142 94 27 158 105 25 159 105 25 159 106 25 159 105 26 155 102 26 129 82 27 128 81 27
  156 103 26 136 87 27 113 68 29 103 61 27 112 67 28 112 69 30 112 69 30 113 69 30
  113 69 30 113 69 30 113 69 30 189 169 153 123 152 134 39 96 64 96 191 154 126 249 208
  120 234 195 65 138 104 36 98 64 37 117 86 52 138 106 116 230 191 126 250 209 126 251 210
  127 250 209 122 236 197 66 139 104 36 89 55 36 89 55 36 89 56 36 89 56 34 85 53
  35 89 55 35 89 55 34 85 53 35 86 54 36 90 56 36 90 56 36 90 56 36 90 56
  36 90 56 36 89 55 38 93 63 133 211 204 77 139 119 36 90 57 148 176 161 174 240 167
  42 101 38 37 91 31 37 94 31 41 124 36 45 132 39 95 189 89 136 247 126 137 248 127
  114 70 27 145 95 26 158 105 25 159 105 25 159 106 26 159 106 26 152 100 26 126 79 27
  142 91 26 154 101 26 131 83 27 109 66 29 104 63 27 112 68 29 112 69 29 113 69 30
  113 69 30 113 69 30 113 69 30 189 169 153 122 152 134 35 89 55 59 130 96 120 236 197
  127 251 209 119 233 193 79 163 127 42 105 72 37 112 80 65 154 121 116 230 191 126 250 209
  125 249 208 96 192 155 41 99 66 35 89 56 36 90 55 36 90 56 36 89 56 32 82 51
  36 89 56 35 90 55 33 84 53 36 88 56 36 90 56 36 90 56 36 90 56 36 90 56
  36 90 56 36 90 57 83 148 129 156 241 238 49 105 79 38 97 65 153 187 173 157 216 154
  35 89 30 37 91 31 39 103 32 42 126 35 63 149 58 129 236 120 136 248 126 137 248 127
  112 68 29 120 75 27 149 98 26 159 105 26 159 106 26 159 106 26 159 105 26 151 99 26
  133 85 27 150 98 26 153 101 26 127 80 27 106 64 28 107 65 28 112 69 29 113 69 30
  113 69 30 113 69 30 113 69 30 189 169 153 122 153 134 35 90 56 37 92 59 89 180 143
  127 251 210 127 251 210 123 243 202 97 195 159 53 122 88 39 105 73 70 157 123 121 237 198
  123 242 201 70 147 112 35 88 56 35 89 56 36 90 56 36 90 56 35 89 56 31 80 50
  36 90 56 35 90 56 33 84 53 35 88 55 36 90 56 36 90 56 36 90 56 36 90 56
  35 89 55 54 112 84 132 211 203 143 224 218 35 88 57 55 118 92 178 214 207 132 177 130
  38 91 32 37 93 31 40 113 34 44 127 39 113 212 105 136 247 126 136 248 126 137 248 127
  112 68 29 112 68 28 124 78 26 154 103 26 159 106 26 159 106 26 159 106 26 158 105 26
  153 102 26 142 92 26 155 102 25 154 102 26 121 76 28 105 64 28 109 66 29 113 69 30
  113 69 30 113 69 30 113 69 30 189 169 153 122 153 134 36 90 56 35 89 55 40 99 65
  118 231 191 127 251 210 126 251 210 126 250 208 117 228 190 69 146 112 38 99 67 62 142 109
  116 225 186 49 111 78 36 89 56 36 89 56 36 90 56 36 90 56 34 87 56 40 89 61
  36 90 56 36 90 56 32 82 50 35 88 54 36 90 56 36 90 56 36 90 56 36 90 56
  39 93 61 97 165 150 160 249 247 107 176 164 36 92 60 88 160 144 206 246 244 111 145 109
  37 92 31 38 99 31 41 120 34 86 176 81 135 245 126 136 248 126 136 248 126 137 248 127
  133 84 27 113 69 29 110 67 28 128 82 28 156 103 26 159 106 26 159 106 26 159 106 26
  158 106 26 153 102 25 150 99 25 157 105 25 151 100 27 119 73 27 105 63 28 111 67 29
  113 69 30 113 69 30 113 69 30 189 169 153 122 153 134 36 90 56 35 90 56 35 89 56
  63 138 103 126 244 204 127 251 210 127 252 210 127 251 210 123 242 202 84 172 136 44 106 72
  47 107 76 34 86 54 35 89 55 35 89 56 36 90 56 36 90 56 51 105 78 58 113 88
  36 90 56 36 89 55 44 95 67 37 90 59 36 90 56 36 90 56 36 90 55 36 90 55
  53 109 83 150 232 229 162 250 249 66 126 104 48 110 81 134 216 210 209 252 251 111 145 108
  37 91 31 39 107 33 62 145 56 129 234 119 136 248 127 137 248 127 136 248 126 136 246 126
  155 102 26 129 81 27 114 69 29 110 66 29 130 84 26 155 102 26 159 105 26 159 106 26
  159 106 26 158 105 26 156 103 25 157 105 25 158 105 26 144 94 26 116 70 28 105 63 28
  111 67 29 113 69 29 113 69 30 189 169 153 122 153 134 36 90 56 36 90 56 36 90 56
  39 96 63 87 179 145 118 237 199 126 250 209 126 251 210 127 251 210 126 249 208 108 212 174
  56 122 89 33 81 51 34 83 52 35 87 54 36 89 55 35 89 55 78 141 120 74 135 115
  36 90 56 35 89 57 64 122 98 42 95 65 36 90 56 36 90 56 35 90 55 35 89 55
  109 178 166 163 252 251 142 222 217 45 101 73 95 165 149 163 251 249 209 251 250 111 145 109
  38 94 32 50 127 44 105 202 97 135 246 126 137 248 127 137 248 127 137 247 126 127 231 119
  158 105 25 151 99 26 126 78 27 113 68 29 112 69 28 131 84 26 155 102 26 159 106 26
  159 106 26 159 106 26 159 106 25 159 106 25 159 106 25 157 104 25 139 89 27 111 67 28
  104 63 28 111 67 29 113 69 30 189 169 153 122 153 134 36 90 56 36 90 56 36 90 56
  36 89 56 42 114 85 65 192 173 87 217 191 114 231 195 127 250 209 126 251 210 127 251 210
  76 155 121 34 85 53 32 81 51 31 78 48 33 82 52 37 90 58 109 179 165 98 166 150
  35 89 56 43 97 67 82 144 125 43 99 68 36 90 56 36 90 56 35 90 55 55 112 86
  156 242 238 163 253 251 106 178 164 62 120 97 153 237 234 161 247 245 197 234 231 109 143 105
  42 109 35 84 173 77 131 239 121 136 247 126 137 248 127 137 248 127 137 247 126 113 208 106
  159 106 26 158 105 26 150 98 27 119 72 28 112 68 29 112 69 28 132 85 26 156 104 26
  159 106 26 159 106 26 159 106 26 159 106 26 159 106 25 159 106 25 156 104 26 130 82 27
  109 67 29 105 63 28 111 66 30 189 168 153 122 152 134 36 90 56 36 90 56 36 90 56
  35 90 56 34 91 59 37 149 133 39 220 218 51 215 208 83 210 186 119 239 201 127 250 209
  63 138 103 35 89 55 35 89 55 35 86 54 32 80 51 42 96 67 100 183 159 94 173 148
  35 88 55 45 101 70 78 148 121 42 99 66 36 90 56 36 90 56 34 88 55 103 170 155
  163 252 251 155 241 236 82 145 127 132 209 200 163 252 251 142 223 219 174 204 198 109 146 103
  62 142 57 129 234 119 136 247 126 136 248 126 136 248 127 136 248 126 125 229 116 125 228 118
  159 106 26 158 106 25 158 106 25 148 97 27 116 71 28 113 68 29 110 67 28 133 86 27
  157 104 26 159 105 26 159 106 26 159 106 26 159 106 26 159 106 26 159 106 26 155 103 26
  120 74 28 109 66 29 105 63 29 186 169 153 122 152 134 36 89 56 36 90 56 36 90 56
  36 90 56 35 89 55 33 93 63 38 186 179 34 230 230 37 225 224 57 205 195 103 225 193
  56 126 94 35 89 56 35 89 56 35 89 56 37 92 58 76 159 124 125 246 205 123 234 195
  35 88 56 49 110 76 94 189 152 43 103 70 36 89 56 36 89 55 48 110 76 111 216 181
  126 212 196 130 208 200 119 191 182 160 249 245 163 253 250 119 194 182 153 178 166 118 169 116
  124 226 115 135 248 125 137 248 127 137 248 127 136 248 126 135 245 125 120 220 112 132 242 123
  159 106 26 159 106 25 159 106 25 159 105 26 144 94 27 118 73 28 113 68 29 110 67 29
  131 85 28 154 102 26 159 106 26 159 106 26 159 106 26 159 106 26 159 106 26 159 106 26
  145 95 26 116 71 28 106 65 29 191 180 162 121 152 135 35 89 55 36 90 56 36 90 56
  36 90 56 35 89 55 35 89 55 33 104 78 37 199 194 35 230 230 35 229 230 39 217 212
  39 163 149 35 119 95 34 94 64 35 89 56 49 112 79 112 222 183 126 251 209 128 250 209
  56 124 90 50 112 78 107 210 171 49 116 83 35 89 56 35 88 55 74 154 119 123 243 203
  125 241 203 116 207 183 143 227 220 163 252 250 157 244 241 84 147 129 148 171 157 164 231 160
  136 248 126 136 248 127 137 248 127 137 248 127 136 247 126 130 237 120 128 233 119 136 246 126
  158 105 25 158 106 25 158 106 25 158 106 25 157 104 25 141 91 27 117 72 29 112 69 29
  112 68 28 131 83 27 154 102 26 158 105 26 158 106 25 158 106 25 158 106 25 158 106 25
  156 103 26 132 83 28 112 68 30 188 175 158 123 192 182 34 108 80 35 89 55 35 89 55
  35 89 55 35 89 55 35 89 55 34 89 55 34 121 97 36 209 205 34 231 230 34 231 229
  36 228 227 36 207 203 36 164 152 34 101 73 94 188 151 127 250 209 127 251 210 127 251 210
  91 184 147 48 112 78 107 214 175 76 159 124 35 88 56 37 93 60 94 189 151 126 250 208
  127 251 209 125 243 204 125 226 199 148 233 226 141 222 216 58 114 91 169 198 188 173 245 169
  136 248 126 136 247 126 137 247 126 137 247 126 136 247 126 134 244 124 134 244 124 136 247 126
  140 92 31 156 105 29 157 106 28 157 106 28 157 105 28 155 104 28 137 90 30 113 70 30
  111 68 30 110 69 29 130 85 28 155 104 27 157 106 27 157 106 28 157 106 28 157 106 28
  157 105 28 147 96 29 118 74 30 185 169 151 125 231 230 41 193 187 37 115 91 36 88 56
  36 88 55 36 88 55 35 89 55 36 88 55 36 90 58 36 139 121 39 218 217 39 229 229
  39 229 229 38 229 229 38 225 224 46 193 185 106 214 182 130 248 210 130 248 210 130 248 210
  119 227 189 60 126 94 110 212 176 113 216 179 35 86 55 48 108 75 107 208 172 129 249 210
  130 249 210 130 248 210 128 246 207 124 224 194 83 146 128 101 167 152 205 245 242 176 245 171
  137 246 128 137 246 128 137 246 128 137 246 128 137 246 128 137 246 128 137 246 128 137 246 128
))

;; ---- 启动（由宿主 App 调一次）-----------------------------------------------
;; ① 先现算版面（幂等；宿主通常已通过 set_layout 调过一次）——两枚按钮的
;;    字号/样式/几何都在 (layout) → (style_btns) 里定；
;; ② 降采样参考图、随机撒种三个伊甸园（并做首次完整求值，给精英缓存一个初始值）；
;; ③ 画首屏。时间片（budget）与定时器都归宿主 App（app/evolution.scm）。
(define init
  (lambda () {
    (layout)                                ; 四条带 + 按钮几何/字号现算（幂等）
    (BTN.set_label gbtn (get_item labels msel))
    (load-mode 0)                           ; 建参考向量/种群/边界表 → 画首屏（16×16 档）
  }))

;; ---- 本库作为库被 import 时**不做任何事**（不装定时器、不刷屏、不初始化）------
;;   旧版独立 App 在这一行的位置是 (EX.install_with draw-frame) / 一串 BTN.set_* /
;;   (load-mode 0) / (App.set_timeslice TIMESLICE) / (set! _timer (System.set_interval ...))。
;;   现在这些职责全归宿主 app/evolution.scm。
