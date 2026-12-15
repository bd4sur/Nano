;@id=mlp
;@title=多层感知机
;@version=2026-12-15
;; ============================================================================
;; mlp.scm —— 多层感知机（前馈神经网络）训练与可视化（Nano「灵机应用程序」）
;;
;; 参考页面：https://bd4sur.com/html/mlp.html
;;   （2 维输入、5 类样本、全连接网络 2→6→6→6→5 + ReLU + softmax + 交叉熵，
;;     小批量 SGD；页面画「决策区域 + 样本点」与「损失曲线」两幅图）
;;
;; 本 App 相对参考页面的取舍（320x240 屏幕 + 解释器算力；实测口径见 doc/AGENTS.md：
;; 一次乘加约 30~40 条 VM 指令，单帧预算 31.25 万条指令 ≈ 10~15ms）：
;;   · 网络缩为 **2→6→6→5**（78 次乘加/样本，比参考页少一层）：决策图每一格都要跑
;;     一遍前向，格数才是预算的主要矛盾；
;;   · 决策图 32x32 格（每格 = 边长/32，基准 5px；覆盖输入域 [-2.2, 2.2]）。整图 1024 格一次算完要
;;     200 万条指令（6 帧），故**每拍只算 1 行**、逐拍下滑：32 行 ≈ 两轮 epoch 扫一遍。
;;     训练在同时推进，所以图永远是「最近一轮」的决策面，视觉上像慢慢长出来的
;;     （与 mandelbrot / sky3 的渐进渲染同一哲学，代价是上下相隔几行可能差半轮权重）；
;;   · 每拍 = 1 个批量（16 样本，前向+反向+一次 SGD 更新）+ 1 行决策格（32 格）
;;     + 16 个样本的全量评估 + 局部重绘（只重画变了的行与面板），实测约 26 万条 VM
;;     指令，在单帧预算（31.25 万条）之内；16 拍 = 1 轮 epoch = 256 个样本。
;;     学习率 0.2 / 批 16：约 20 轮（≈5 秒）到 loss≈0.44、准确率≈88%，之后缓慢爬升。
;;
;; 三个可视化（相对参考页面新增了两个）：
;;   · **决策面 + 样本点**（左栏）：32x32 的类别色块 + 256 个白圈彩点，训练中实时变化；
;;   · **权重热图**（右上）：三层权重矩阵并排画成 5px 色块（蓝负 / 暗零 / 红正，全体
;;     权重共用一个 ±max|W| 归一化），每层右侧一列是它的偏置——权重「长出来」的过程
;;     看得见；
;;   · **损失曲线**（底部整幅）：横轴一轮 epoch，纵轴全数据集平均交叉熵（纵轴 [0, 全程
;;     最大值]），同一行文字给出当前 loss / 准确率 / epoch / 学习率。
;;   · 另加**点按或拖动取点**：在决策图上点/拖 → 该点 5 类概率实时显示在右下（深色
;;     四角框标出取点位置），把「决策面」与「softmax 输出」这两层含义连起来。
;;
;; 解释器约束（Animac manual.md + doc/AGENTS.md 的踩坑清单，逐条遵守）：
;;   · 算术/比较恒二参数，多元必须嵌套；没有一元取负（写 (- 0.0 x)）；
;;   · 没有 let / list / append / map；define 无过程简写；define 只写在 lambda 体顶层，
;;     循环变量一律模块级 set!；
;;   · / 与 mod 恒返回浮点 → 下标一律 Math.round/floor 收口；除零与 log(0) 会终止进程，
;;     先判后除（归一化分母、softmax 分母、交叉熵概率都有下限保护）；
;;   · '() 字面量是模块级静态槽（多次 push 会累积）——三个大表（决策格缓存 1024、
;;     损失环 120、洗牌表 256）只在**加载时一次性** push 构建，此后只 set_item!
;;     （「重置」也是原地重写，不新建表）；
;;   · Gfx 的坐标参数是 uint32 —— 一律先钳到合法范围再画（负数会变成天文数字）；
;;   · 模块级临时量不跨函数调用链混用（a1/a2/z3/p5 是 fw/sm 的**输出通道**，
;;     调用方读它们之前不得再调 fw/sm，各调用点均遵守）。
;;
;; **任意分辨率 / 任意字号**（2026-12-15 改造）：改造前本 App 的全部几何都按
;;   **320x240 固定分辨率 + 固定 12px 字模** 写死。现在以 320x240 的版面比例为基准，
;;   由「现测屏尺寸 + 宿主语义字号」现算成屏幕 px（见 layout_init 与「布局」一节的
;;   比例表）；按要求 **顶栏、底栏高度都 = 1.6 × 中号字体行高**，栏内文字与按钮
;;   一律垂直居中。只涉及 Nano-WASM-GUI 目标（infer/build_wasm_gui.sh →
;;   infer/webgui/res/<W>x<H>/），与 infer/web/ 的 LLM-only 路线无关。
;;
;; 随机性：权重初始化与样本洗牌都用本文件里的 LCG（状态 < 2048、乘法 < 2^19，wasm32
;; 的单精度下逐位精确），**种子取宿主当前时间戳的低位**（见 reseed）——每次启动、
;; 每次「重置」都从不同的初始权重开始（这正是想看的：换一次初始化，决策面长成什么样）。
;; 因此本 App 不再逐像素可复现，回归断言只用与种子无关的性质（决策面出现多种类
;; 色块、损失曲线出线、暂停后画面冻结等）；宿主回归台的时间被冻结成虚拟时钟，
;; 那里仍然是确定的。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)

(import EX "app/lib/exit.scm")          ; 硬 A/ESC → 全局退出确认框 + 右上角「退出」按钮
(import D "app/lib/mlp_data.scm")       ; 256 个样本（2 维、5 类），由脚本生成

;; ---- 数据别名（热循环里直接引用，省一层模块成员解析） ----------------------

(define DX D.mlp_x)
(define DY D.mlp_y)
(define DN D.mlp_n)

;; ---- 布局 ----------------------------------------------------------------
;;
;; 设计基准 = **320x240 + 中号 12px / 行高 15**。下面 D_ 开头的是量出来的基准像素值，
;; 屏幕 px 由 (layout_init) 在启动时（以及从后台/设置页返回时经 (EX.on_resume)）现算，
;; 存在不带 D_ 前缀的模块级变量里；draw_* 只读这些量。
;;
;; 量出来的相对比例（基准 px → 相对度量；基准下现值）：
;;   顶栏 18 → **1.6 × 中号行高**（需求；下限 = 右上角「退出」按钮高）      24
;;   底栏（**新增**）→ 同样 1.6 × 中号行高：原挤在损失卡顶部的读数行        24
;;     （损失曲线 / loss / acc / ep / lr）搬到这里，损失卡里只剩图表
;;   决策图 160x160 @(6,20) → 左栏正方形：边长 = min(半屏宽, 损失卡以上可用高) 150
;;     每格 5px → 边长/32（用整格边界取整摊开，不要求边长能被 32 整除）
;;   右栏 x=172 宽 144 → 决策图右 + 6K 起、右边距 4K 铺到屏右                162/154
;;   热图卡 68 高 = 内边距 + 标题墨高 + 6 行格块 + 标签墨高 + 内边距           60
;;     格块 5px（width/height 双向限幅）、色标条 16 段 × 4x8 贴卡右
;;   概率卡 96 高（标题 + 坐标行 + 5 行 12px）                              93
;;   损失卡 53 高（含读数行）→ 高 36 起（只剩图表：上下内缩 3 + 图表 30），         36
;;     且**顶边贴决策图底、底边贴底栏顶**：更高的屏（480x480）多出来的高度全给它
;;   顶栏两枚按钮 34x16 @y=2 → 宽 = 标签实测宽 + 2×5K、高 = 栏高 − 2×2K      34x20
;;   样本点白圈 5x5 / 彩芯 3x3 → 5K / 3K；取点标记角臂 7x2、17x17 → 7K/2K
;;
;; 换算口径：
;;   · 设计比例 K = min(max(min(W/320, H/240), 中号px/12), H/240)：分辨率比例优先，
;;     用户把字号调大时版面跟着字长，但设计高 240 必须放得下（K ≤ H/240）；
;;   · 厚度量（边距/内缩/间距/按钮内边距）一律 ×K：u(n) = max(1, round(n×K))；
;;   · 字号只取宿主语义**中号**（(Gfx.font_role_px 1)），版面装不下时收小到 round(12K)；
;;     文字一律 (Gfx.draw_text_px) **显式字号**（不依赖 (Gfx.set_font) 的宿主单例），
;;     宽度用 (Gfx.text_width_px) 实测（不再假设半角 7 / 全角 12）；
;;   · 顶栏/底栏高 = round(1.6 × 中号行高)；栏内文字按**墨迹盒**居中（draw_text_px 的
;;     y 就是墨迹顶）、按钮按矩形居中、右上角「退出」经 (EX.set_bar_h 栏高) 同样居中；
;;   · 纵向弹性：两条栏由行高定；决策图是正方形且**吃满**两栏之间除损失卡（≥36K）以外的
;;     全部高度，损失卡顶边紧贴图底、底边贴底栏顶 —— 任何屏高下都没有死区；
;;     决策图还受「右栏至少要摆得下坐标行」的宽度约束。4:3 各档与基准版面严格等比，
;;     更高的屏（480x480）多出来的高度由决策图（到右栏最小宽为止）与损失卡瓜分。

(define DW 320)                         ; 设计基准宽
(define DH 240)                         ; 设计基准高
(define D_BAR 1.6)                      ; 栏高 = 1.6 × 中号行高（需求）
(define D_MAPX 6)                       ; 决策图左边距
(define D_MAPGAP 6)                     ; 决策图 → 右栏间距
(define D_RM 4)                         ; 右栏右边距
(define D_TOPAD 2)                      ; 内容区顶 → 决策图顶
(define D_MAPGAPY 4)                    ; 决策图底 → 损失卡
(define D_CHPAD 3)                      ; 图表在损失卡内的内缩
(define D_CARDPAD 2)                    ; 卡内边距
(define D_CARDGAP 3)                    ; 热图卡 → 概率卡
(define D_CELL 5)                       ; 热图格边长
(define D_CBAR_N 16)                    ; 色标条段数
(define D_TX 3)                         ; 顶栏标题左端
(define D_EPGAP 6)                      ; 标题 → 「ep」
(define D_EPDIG 4)                      ; 「ep」后数字的预留位数
(define D_EPBTN 8)                      ; 「ep」组 → 暂停/继续
(define D_BTNPAD 5)                     ; 按钮文字左右内边距
(define D_BTNM 2)                       ; 按钮与栏上下缘的间距
(define D_BTNGAP 4)                     ; 两枚按钮的间距
(define D_PT 5)                         ; 样本点白框边长
(define D_MKARM 7)                      ; 取点标记角臂长
(define D_MKT 2)                        ; 角臂粗细

(define TICK_MS 16)                     ; 约 1 拍/帧（与 60Hz 上屏节奏对齐）

;; ---- 屏幕 px 版面（layout_init 现算；下面的初值 = 320x240 基准版面）-------

(define SW 320)                         ; 屏宽（px）
(define SH 240)                         ; 屏高（px）
(define SC 1.0)                         ; min(SW/320, SH/240)：共用控件（EX）的缩放口径
(define K 1.0)                          ; 设计 → 屏幕比例（跟字号走）
(define PM 12)                          ; 中号有效字号（px）
(define FIDM 524)                       ; 中号字模 id = 512 + PM（GFX_FONT_PX）
(define LM 15)                          ; 中号行高（px）
(define IM 11)                          ; 中号墨高（px，基线上高 + 基线下深）

;; 顶栏 / 底栏 / 内容区
(define TOP_H 24)                       ; 顶栏高 = round(1.6 × 中号行高)
(define BOT_H 24)                       ; 底栏高（同上）
(define BOT_Y 216)                      ; 底栏顶边（贴屏底）
(define TCY 6)                          ; 顶栏文字的**墨迹顶**（栏内垂直居中）
(define BOT_TY 216)                     ; 底栏文字的墨迹顶
(define asc_c 10)                       ; 「中」的基线上高（CJK 墨迹顶到基线）
(define bar_a 10)                       ; 顶栏一行文字的墨迹上伸 / 下伸（取实际字符的并集）
(define bar_d 2)
(define bot_a 10)                       ; 底栏一行文字的墨迹上伸 / 下伸
(define bot_d 2)
(define CT 24)                          ; 内容区顶
(define CBT 216)                        ; 内容区底
(define CH 192)                         ; 内容区高

;; 顶栏：标题 → 「ep N」→ 暂停/继续 → 重置（右上角留给 EX 的「退出」）
(define TITLE_X 3)
(define TITLE_S "MLP 2-6-6-5")
(define ttl_show TITLE_S)               ; 实际绘制用的标题（放不下时以…截断）
(define EP_X 88)
(define EP_W 30)
(define ep_show 1)                      ; 极端字号下标题优先，「ep」组可退让
(define B1X 136)
(define B1W 34)
(define B2X 174)
(define B2W 34)
(define BTN_Y 2)
(define BTN_H 20)

;; 决策图（左栏正方形）：32x32 格覆盖数据域 [-R, R]（样本最远 ±2.07）
(define PX 6)
(define PY 26)
(define PW 150)
(define PH 150)
(define PG 32)
(define R 2.2)
(define STEP (/ (* 2.0 R) PG))          ; 一格对应的数据步长
(define KSCALE 34.0909)                 ; 数据 → 像素的比例（= PW/(2R)，layout_init 现算）
(define LIMW 0)                         ; 决策图边长的宽度上限（右栏至少留 wmin）
(define LIMH 0)                         ; 决策图边长的高度上限（损失卡至少留 36K）

;; 右栏：上半「权重热图」，下半「该点概率」
(define RX 162)
(define RW 154)
(define RY 24)                          ; 右栏顶（= 顶栏底）
(define HEAT_H 60)                      ; 热图卡高
(define HEAT_TY 26)                     ; 卡内标题墨迹顶
(define CELL 5)                         ; 热图格边长
(define MAT_Y 41)                       ; 三层矩阵顶
(define LAB_Y 68)                       ; W1/b1/… 标签墨迹顶
(define CBAR_X 249)                     ; 色标条左端 / 段宽 / 高 / 顶
(define CBAR_S 4)
(define CBAR_H 8)
(define CBAR_Y 27)
(define cbar_show 1)                    ; 色标条是否画（右栏过窄时让给标题）
(define lbl_px 12)                      ; 热图标签字号（默认 = 中号；挤不下时退到小号）
(define lbl_fit 0)                      ; 该字号下 6 个标签是否都摆得下
(define lb1_show 1)                     ; b1/b2/b3 标签是否画（仍挤在一起时让位）
(define lb2_show 1)
(define lb3_show 1)
(define XW1 177)                        ; 三组（矩阵 + 偏置列）的左端
(define XB1 187)
(define XW2 211)
(define XB2 241)
(define XW3 265)
(define XB3 295)
(define LB1X 187)                       ; 偏置标签左端（避开相邻矩阵标签）
(define LB2X 241)
(define LB3X 295)
(define PROB_Y 87)                      ; 概率卡顶 / 高
(define PROB_H 93)
(define PROB_TY 89)                     ; 卡内标题 / 坐标行墨迹顶
(define PROB_XY 102)
(define ROWS_TOP 115)                   ; 5 行概率的顶 / 行高 / 条高
(define PROB_ROW 12)
(define PROB_BARH 8)
(define BAR_X 174)                      ; 概率条左端 / 宽 / 百分比列
(define BAR_W 108)
(define PCT_X 306)
(define P_LEFT 164)                     ; 卡内左内边距处
(define XV_X 173)                       ; 坐标行：x 值 / y 标签 / y 值
(define YL_X 214)
(define YV_X 223)
(define COORD_W 35)                     ; 坐标值预留宽（"-0.00" 实测）

;; 损失曲线卡（底栏之上，只剩图表）
(define LC_X 6)
(define LC_Y 180)
(define LC_W 308)
(define LC_H 36)
(define CH_X 10)                        ; 曲线绘图区
(define CH_Y 183)
(define CH_W 300)
(define CH_H 30)
(define LOSS_N 120)                     ; 曲线保留的 epoch 数

;; 样本点 / 取点标记
(define PT_OUT 5)                       ; 白框边长
(define PT_IN 3)                        ; 彩芯边长
(define MK_ARM 7)                       ; 角臂长
(define MK_T 2)                         ; 角臂粗细
(define MK_HALF 8)                      ; 角臂外端到中心的偏移
(define MK_D 2)                         ; 角臂内端到中心的偏移
(define MK_E 7)                         ; 右下角臂的外缘偏移

;; 实测文本宽缓存（layout 期算一次，热路径不再逐帧调 native 测量）
(define tw_dig 7)
(define tw_ep 30)
(define tw_bt1 24)
(define tw_bt2 24)
(define tw_pct 7)
(define tw_loss 35)
(define tw_acc 28)
(define tw_ep2 21)
(define tw_lr 21)
(define tw_lt 56)
(define tw_p100 21)
(define tw_xl 7)
(define tw_yl 7)

;; ---- 配色 ----------------------------------------------------------------

;; 5 类颜色（取自参考页面：青 / 黄绿 / 紫 / 粉 / 亮黄）
(define CR '(95 207 132 255 245))
(define CG '(199 237 122 126 232))
(define CB '(239 77 218 189 2))

;; ---- 超参数 --------------------------------------------------------------

(define NH 6)                           ; 两个隐层的宽度
(define NCLS 5)                         ; 类别数
(define BATCH 16)                       ; 每拍的样本数（也是 SGD 的批大小）
(define LR 0.2)                         ; 学习率
(define LRB 0.0125)                     ; = LR / BATCH（每拍一次参数更新）
(define WAMP 0.6)                       ; 权重初始化幅度（均匀分布 [-WAMP, WAMP]）
(define ROWS_PER_TICK 1)                ; 每拍推进的决策格行数（32 行约两轮扫完）
(define EVAL_PER_TICK 16)               ; 每拍评估的样本数（256/16 = 16 拍一轮）
(define TICKS_PER_EPOCH 16)             ; 16 拍 = 16 个批量 = 1 轮 epoch（256 样本）

;; ---- 网络参数 ------------------------------------------------------------
;; 权重按行主序平铺：w1[2j+i]（j 是层1 输出单元、i 是输入维）、w2[6j+i]、w3[6j+i]。
;; 这些列表都是模块级静态槽，训练里一律 set_item! 原地改写（重置也是原地重写，
;; 不重新分配）—— 因此没有任何 push/新建表，也就不会踩「'() 静态槽」的坑。

(define w1 '(0 0 0 0 0 0 0 0 0 0 0 0))
(define b1 '(0 0 0 0 0 0))
(define w2 '(0 0 0 0 0 0
             0 0 0 0 0 0
             0 0 0 0 0 0
             0 0 0 0 0 0
             0 0 0 0 0 0
             0 0 0 0 0 0))
(define b2 '(0 0 0 0 0 0))
(define w3 '(0 0 0 0 0 0
             0 0 0 0 0 0
             0 0 0 0 0 0
             0 0 0 0 0 0
             0 0 0 0 0 0))
(define b3 '(0 0 0 0 0))

;; 前向中间量（fw / sm 的输出通道，见文件头「模块级临时量」约定）
(define a1 '(0 0 0 0 0 0))
(define a2 '(0 0 0 0 0 0))
(define z3 '(0 0 0 0 0))
(define p5 '(0 0 0 0 0))
(define pred 0)                         ; sm 给出的 argmax 类别

;; 反向传播的梯度累加器与中间量
(define gw1 '(0 0 0 0 0 0 0 0 0 0 0 0))
(define gb1 '(0 0 0 0 0 0))
(define gw2 '(0 0 0 0 0 0
              0 0 0 0 0 0
              0 0 0 0 0 0
              0 0 0 0 0 0
              0 0 0 0 0 0
              0 0 0 0 0 0))
(define gb2 '(0 0 0 0 0 0))
(define gw3 '(0 0 0 0 0 0
              0 0 0 0 0 0
              0 0 0 0 0 0
              0 0 0 0 0 0
              0 0 0 0 0 0))
(define gb3 '(0 0 0 0 0))
(define d3 '(0 0 0 0 0))                ; dL/dz3
(define d2 '(0 0 0 0 0 0))              ; dL/dz2
(define d1 '(0 0 0 0 0 0))              ; dL/dz1

;; ---- 训练状态 ------------------------------------------------------------

(define lcg 1)                          ; 线性同余伪随机数状态（reset_all 里按时间戳播种）
(define running 1)                      ; 1=训练中 0=暂停
(define epoch 0)                        ; 已完成的 epoch 数
(define tick_in_epoch 0)                ; 本轮内已推进的拍数（0..15）
(define ep_loss 0.0)                    ; 本轮交叉熵累加（全数据集）
(define ep_ok 0)                        ; 本轮预测正确数
(define cur_loss 0.0)                   ; 最近一轮的平均交叉熵
(define cur_acc 0.0)                    ; 最近一轮的准确率
(define perm_pos 0)                     ; 本轮已消费的洗牌位置
(define mrow 0)                         ; 决策图当前扫描行（0..PG-1，逐拍下滑）
(define probe_x 0.0)                    ; 取点坐标（数据域）
(define probe_y 0.0)
(define probe_px 86)                    ; 取点标记的像素位置（拖拽时用于算重画行）
(define probe_py 100)
(define armed 0)                        ; 触屏：「按下时命中的控件」
(define tp 0)                           ; 本拍是否有按下沿
(define tr 0)                           ; 本拍是否有松开沿
(define tx 0)                           ; 触点（像素）
(define ty 0)
(define _timer 0)

;; 决策格类别缓存：32*32 = 1024（加载时一次性 push 构建，此后只 set_item!）
(define map_lab '())
;; 损失曲线的环形缓冲：LOSS_N 项
(define loss_ring '())
(define loss_idx 0)                     ; 下一个写入位置
(define loss_cnt 0)                     ; 已写入的轮数（≤ LOSS_N）
(define loss_max 1.0)                   ; 纵轴上限（全程取的最大值，只增不减，轴不抖）
;; 样本的洗牌表（0..DN-1）
(define perm '())
;; 样本的像素坐标（加载时算一次，绘制时不再做浮点变换；已钳在绘图区内）
(define pt_px '())
(define pt_py '())

;; 建表（**一次性**：'() 是模块级静态槽，push 之后不能再用同一字面量重建）
(define build_i 0)
(while (< build_i 1024) {
  (push map_lab 0)
  (set! build_i (+ build_i 1))
})
(set! build_i 0)
(while (< build_i LOSS_N) {
  (push loss_ring 0.0)
  (set! build_i (+ build_i 1))
})
(set! build_i 0)
(while (< build_i DN) {
  (push perm build_i)
  (push pt_px 0)
  (push pt_py 0)
  (set! build_i (+ build_i 1))
})

;; ---- 小工具 --------------------------------------------------------------

;; ---- 数字绘制（**运行期零字符串分配**） -----------------------------------
;; 解释器把**运行期构造**的短字符串驻留（intern），驻留表是 GC 根、永不释放
;; （doc/AGENTS.md 2026-10-31 条目）。逐帧 `String.concat` / `atom_to_string` 会稳定
;; 涨内存，故本 App 的动态数字一律用 10 个**编译期字面量**字模逐位贴出——运行期
;; 不产生任何字符串（与 callcc.scm 的 draw_num 同一手法）。

(define DGS '("0" "1" "2" "3" "4" "5" "6" "7" "8" "9"))

;; 非负整数的十进制位数
(define ndigits
  (lambda (vv)
    {
      (define n 1)
      (define t 10.0)
      (while (>= vv t) {
        (set! t (* t 10.0))
        (set! n (+ n 1))
      })
      n
    }))

;; 画一个非负整数（pad 大于实际位数时左补零），返回占用的像素宽度。
;; 字模步进逐位向宿主要（(Gfx.text_width_px)），不再写死 12px 字模的 7px：
;; 非基准分辨率下宿主切到矢量字体，ASCII 步进与点阵字模不同，且字号也是现算的。
(define draw_int
  (lambda (vv pad x y r g b)
    {
      (define n (ndigits vv))
      (define nd (if (> pad n) pad n))
      (define t 1.0)
      (define k 1)
      (define i 0)
      (define d 0)
      (define rem vv)
      (define cx x)
      (define cw 0)
      (define dg "0")
      (while (< k nd) {
        (set! t (* t 10.0))
        (set! k (+ k 1))
      })
      (while (< i nd) {
        (set! d (Math.floor (/ rem t)))
        (set! dg (get_item DGS d))
        (set! cw (Gfx.text_width_px PM dg))
        (Gfx.draw_text_px PM dg cx y r g b)
        (set! cx (+ cx cw))
        (set! rem (- rem (* d t)))
        (set! t (/ t 10.0))
        (set! i (+ i 1))
      })
      (- cx x)
    }))

;; 同 draw_int 的宽度（右对齐前先量；不绘制）
(define num_w
  (lambda (vv pad)
    {
      (define n (ndigits vv))
      (define nd (if (> pad n) pad n))
      (define t 1.0)
      (define k 1)
      (define i 0)
      (define d 0)
      (define rem vv)
      (define w 0)
      (while (< k nd) {
        (set! t (* t 10.0))
        (set! k (+ k 1))
      })
      (while (< i nd) {
        (set! d (Math.floor (/ rem t)))
        (set! w (+ w (Gfx.text_width_px PM (get_item DGS d))))
        (set! rem (- rem (* d t)))
        (set! t (/ t 10.0))
        (set! i (+ i 1))
      })
      w
    }))

;; 定点小数的整数/小数部分拆分（draw_fixed / fixed_w 共用；结果写在 ip / fp 上）
(define fx_ip 0.0)
(define fx_fp 0.0)
(define fx_split
  (lambda (a dec)
    {
      (define sc 1.0)
      (define k 0)
      (define tt 0.0)
      (while (< k dec) {
        (set! sc (* sc 10.0))
        (set! k (+ k 1))
      })
      (set! tt (Math.round (* a sc)))
      (set! fx_ip (Math.floor (/ tt sc)))
      (set! fx_fp (- tt (* fx_ip sc)))
    }))

;; 画定点小数（负数带 '-'），返回占用宽度
(define draw_fixed
  (lambda (v dec x y r g b)
    {
      (define neg (if (< v 0.0) 1 0))
      (define a (if (== neg 1) (- 0.0 v) v))
      (define cx x)
      (fx_split a dec)
      (if (== neg 1)
          {
            (Gfx.draw_text_px PM "-" cx y r g b)
            (set! cx (+ cx (Gfx.text_width_px PM "-")))
          }
          #f)
      (set! cx (+ cx (draw_int fx_ip 1 cx y r g b)))
      (Gfx.draw_text_px PM "." cx y r g b)
      (set! cx (+ cx (Gfx.text_width_px PM ".")))
      (set! cx (+ cx (draw_int fx_fp dec cx y r g b)))
      (- cx x)
    }))

;; 同 draw_fixed 的宽度（不绘制）
(define fixed_w
  (lambda (v dec)
    {
      (define neg (if (< v 0.0) 1 0))
      (define a (if (== neg 1) (- 0.0 v) v))
      (fx_split a dec)
      (+ (+ (if (== neg 1) (Gfx.text_width_px PM "-") 0) (num_w fx_ip 1))
         (+ (Gfx.text_width_px PM ".") (num_w fx_fp dec)))
    }))

;; 伪随机数 [0,1)：状态恒 < 2048，乘法 < 2^19（wasm32 单精度下逐位精确）
(define rnd
  (lambda ()
    {
      (set! lcg (mod (+ (* lcg 33) 7) 2048))
      (/ lcg 2048.0)
    }))

;; 用宿主当前时间戳给 LCG 播种（每次启动、每次「重置」都不同）
;; 为什么不用 (mod ts 2048)：`mod` 会把参数转成浮点，而 wasm32 尾数只有 19 位，
;; 27 位的时间戳转成浮点后低位全被抹平，(mod ts 2048) 只剩少数几个可能值（种子退化）。
;; 位运算全程是整数、逐位精确，故用 bit_and / bit_lshr / bit_xor 把低位折叠进来。
(define reseed
  (lambda ()
    {
      (define t 0)
      (define s 0)
      (define i 0)
      (set! t (System.timestamp))
      (set! s (Math.bit_and t 2047))
      (set! s (Math.bit_xor s (Math.bit_and (Math.bit_lshr t 11) 2047)))
      (set! s (Math.bit_xor s (Math.bit_and (Math.bit_lshr t 21) 2047)))
      (if (== s 0) (set! s 1) #f)
      (set! lcg s)
      ;; 空转 8 步：让首个输出与种子的低位去相关（这个 LCG 的乘子很小）
      (set! i 0)
      (while (< i 8) {
        (rnd)
        (set! i (+ i 1))
      })
    }))

(define zero_fill
  (lambda (lst n)
    {
      (define i 0)
      (while (< i n) {
        (set_item! lst i 0.0)
        (set! i (+ i 1))
      })
    }))

(define rand_fill
  (lambda (lst n amp)
    {
      (define i 0)
      (while (< i n) {
        (set_item! lst i (* (- (* (rnd) 2.0) 1.0) amp))
        (set! i (+ i 1))
      })
    }))

(define in_rect
  (lambda (x y bx by bw bh)
    (and (and (>= x bx) (< x (+ bx bw))) (and (>= y by) (< y (+ by bh))))))

;; 数值 → 颜色通道（0..255 的整数，写入颜色通道前先钳）
(define clamp255
  (lambda (v)
    {
      (define r (Math.round v))
      (if (< r 0.0) (set! r 0.0) #f)
      (if (> r 255.0) (set! r 255.0) #f)
      r
    }))

;; ---- 版面工具（设计 px → 屏幕 px、显式字号文本、字模度量）----------------

(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rndi (lambda (x) (Math.round x)))

;; 设计 px → 屏幕 px（尺寸/厚度/间距用；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rndi (* n K))))))

;; 文字一律用**显式字号**（_px 系列），与 (Gfx.set_font) 的宿主单例状态无关：
;; 右上角「退出」按钮会改那个单例，靠它排版会串扰。
;; (Gfx.draw_text_px) 的 y 是**墨迹顶**（宿主已把行框顶空隙补偿掉），因此“在高度 h 的
;; 带上垂直居中”就写成 (h − 墨高)/2。
(define tw (lambda (s) (Gfx.text_width_px PM s)))
(define dt (lambda (s x y r g b) (Gfx.draw_text_px PM s x y r g b)))
;; 以 (cx, cy) 为**墨迹中心**画一行
(define dtc
  (lambda (s cx cy r g b)
    (dt s (- cx (Math.floor (/ (tw s) 2))) (- cy (Math.floor (/ IM 2))) r g b)))
;; 在高度 h 的带内让一行文字的墨迹垂直居中（返回墨迹顶，可为负）
(define tci (lambda (h) (Math.floor (/ (- h IM) 2.0))))

;; 字模度量：行高 / 墨高（= 「中」的基线上高 + 基线下深）。一律向宿主要，
;; 不写死 15/11 —— 字号与字体（预置点阵/矢量）变了版面也能跟上。
(define line_h_of
  (lambda (px fb)
    {
      (define fi (Gfx.font_info_px px))
      (if (list? fi) (max2 (rndi (get_item fi 2)) 1) fb)
    }))
(define ink_h_of
  (lambda (px fb)
    {
      (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; U+4E2D「中」
      (if (list? gm) (max2 (rndi (+ (get_item gm 1) (get_item gm 2))) 1) fb)
    }))

;; 一行文字的墨迹上伸/下伸（取该串实际字形的并集，结果写在 gm_asc / gm_desc 上）。
;; 为什么不能只看「中」：栏内有 ASCII 小写（p 有降部、l 有升部），只按 CJK 墨迹盒居中
;; 会让整行看起来偏低/偏高（960x720 实测偏 2px）。按**实际要画的字符的并集**居中，
;; 视觉上那条中线才是对的。
(define gm_asc 0.0)
(define gm_desc 0.0)
(define ink_span
  (lambda (s)
    {
      (define i 0)
      (define n (String.length s))
      (define gm #null)
      (set! i 0)
      (while (< i n) {
        (set! gm (Gfx.glyph_metrics FIDM (String.charCodeAt i s)))
        (if (list? gm)
            (if (> (get_item gm 3) 0)
                {
                  (if (> (get_item gm 1) gm_asc) (set! gm_asc (get_item gm 1)) #f)
                  (if (> (get_item gm 2) gm_desc) (set! gm_desc (get_item gm 2)) #f)
                }
                #f)
            #f)
        (set! i (+ i 1))
      })
      #t }))

;; 按像素宽裁剪（放得下就原样返回，否则以「…」收尾）：逐字取实测步进
(define clip_px
  (lambda (s maxw)
    {
      (define n (String.length s))
      (define i 0)
      (define w 0)
      (define cw 0)
      (define ell 0)
      (define stop 0)
      (define cut -1)
      (set! ell (tw "…"))
      (if (<= (tw s) maxw)
          s
          {
            (while (and (< i n) (== stop 0))
              {
                (set! cw (tw (String.charAt s i)))
                (if (> (+ (+ w cw) ell) maxw)
                    { (set! cut i) (set! stop 1) }
                    { (set! w (+ w cw)) (set! i (+ i 1)) })
              })
            (if (< cut 0)
                s
                (if (== cut 0) "…" (String.concat (String.slice s 0 cut) "…")))
          })
    }))

;; 热图标签行的摆放（字号可换：中号挤不下时退到小号）。结果写在 LB1X/LB2X/LB3X
;; 与 lbl_fit 上（lbl_fit = 1 表示 6 个标签互不重叠）。
(define lbl_gap 4)
(define place_labels
  (lambda (px gap)
    {
      ;; gap = 标签之间的最小留白（排版端按「先宽后窄」逐级尝试，见 layout_init）
      (set! lbl_gap gap)
      (set! LB1X (max2 XB1 (+ (+ XW1 (Gfx.text_width_px px "W1")) lbl_gap)))
      (set! LB2X (max2 XB2 (+ (+ XW2 (Gfx.text_width_px px "W2")) lbl_gap)))
      (set! LB3X (max2 XB3 (+ (+ XW3 (Gfx.text_width_px px "W3")) lbl_gap)))
      (set! lbl_fit 1)
      (if (> (+ LB1X (Gfx.text_width_px px "b1")) (- XW2 lbl_gap)) (set! lbl_fit 0) #f)
      (if (> (+ LB2X (Gfx.text_width_px px "b2")) (- XW3 lbl_gap)) (set! lbl_fit 0) #f)
      (if (> (+ LB3X (Gfx.text_width_px px "b3")) (- (+ RX RW) (u D_CARDPAD)))
          (set! lbl_fit 0)
          #f)
      #t }))

;; ============================================================================
;; 版面现算（启动一次；从后台/设置页返回时经 (EX.on_resume) 再算一次——
;; 用户可能先在设置里改了字号）。一切屏幕 px 几何都在这里定下来，draw_* 只读。
;; ============================================================================

(define layout_init
  (lambda ()
    {
      (define kx 0.0)
      (define ky 0.0)
      (define pxm 12)
      (define rch 0)
      (define hs 0)
      (define hfix 0)
      (define pmin 0)
      (define slack 0)
      (define wmin 0)
      (define lmin 0)
      (define eg 0)
      (define mg 0)
      (define prow 0)
      (define tmax 0)
      ;; ---- ① 屏尺寸 / 设计比例 K / 有效字号 / 字模度量 ----
      (set! SW (max2 (rndi (Gfx.width)) 1))
      (set! SH (max2 (rndi (Gfx.height)) 1))
      (set! kx (/ (* 1.0 SW) (* 1.0 DW)))
      (set! ky (/ (* 1.0 SH) (* 1.0 DH)))
      (set! SC (max2 (min2 kx ky) 0.01))
      (set! pxm (max2 (rndi (Gfx.font_role_px 1)) 8))
      ;; K：分辨率比例优先；字号比它大时版面跟着字长；但设计高 240 必须放得下
      (set! K (min2 (max2 (min2 kx ky) (/ (* 1.0 pxm) 12.0)) ky))
      (if (< K 0.35) (set! K 0.35) #f)
      ;; 有效字号：宿主字号 ≤ 设计字号 × K 就用宿主的；否则收小到版面装得下
      (set! PM (min2 pxm (max2 (rndi (* 12.0 K)) 8)))
      (set! FIDM (+ 512 PM))
      (set! LM (line_h_of PM 15))
      (set! IM (ink_h_of PM 11))

      ;; ---- ② 顶栏 / 底栏：高 = 1.6 × 中号行高（下限：装得下右上角「退出」按钮）----
      ;; 先 (EX.set_bar_h 0) 让 exit.scm 用**当前字号**重算按钮几何（拿到 btn_h），
      ;; 再定栏高，最后 (EX.set_bar_h 栏高) 让按钮在栏内**垂直居中**。
      (EX.set_bar_h 0)
      (set! TOP_H (max2 (rndi (* D_BAR LM)) EX.btn_h))
      (set! BOT_H TOP_H)
      (set! BOT_Y (- SH BOT_H))
      (set! CT TOP_H)
      (set! CBT BOT_Y)
      (set! CH (- CBT CT))
      (EX.set_bar_h TOP_H)
      ;; 栏内文字垂直居中：按**实际字符墨迹盒的并集**（CJK + ASCII 升降部）求基线，
      ;; 再把「中」的墨迹顶折算回 (Gfx.draw_text_px) 要的 y（= 墨迹顶）。
      (set! gm_asc 0.0)
      (set! gm_desc 0.0)
      (ink_span "MLP 2-6-6-5ep0123456789")
      (set! bar_a (max2 1 (rndi gm_asc)))
      (set! bar_d (max2 0 (rndi gm_desc)))
      (set! gm_asc 0.0)
      (set! gm_desc 0.0)
      (ink_span "损失曲线lossacceplr%0123456789.-")
      (set! bot_a (max2 1 (rndi gm_asc)))
      (set! bot_d (max2 0 (rndi gm_desc)))
      ;; 「中」的基线上高（CJK 墨迹顶到基线）：draw_text_px 的 y 是墨迹顶，折算要用它
      (set! asc_c (max2 1 (rndi (get_item (Gfx.glyph_metrics FIDM 20013) 1))))
      ;; y = 栏中线 − (下伸 − 上伸)/2 − CJK 基线上高
      (set! TCY (max2 0 (Math.floor (- (/ TOP_H 2.0)
                                       (+ (/ (- bar_d bar_a) 2.0) asc_c)))))
      (set! BOT_TY (max2 0 (Math.floor (- (+ BOT_Y (/ BOT_H 2.0))
                                          (+ (/ (- bot_d bot_a) 2.0) asc_c)))))

      ;; ---- ③ 顶栏内：标题 / 「ep N」/ 暂停继续 / 重置（右上角留给「退出」）----
      (set! tw_dig (tw "0"))
      (set! tw_bt1 (max2 (tw "暂停") (tw "继续")))
      (set! tw_bt2 (tw "重置"))
      (set! tw_ep (tw "ep "))
      (set! B1W (+ tw_bt1 (* 2 (u D_BTNPAD))))
      (set! B2W (+ tw_bt2 (* 2 (u D_BTNPAD))))
      (set! BTN_H (max2 (+ IM (* 2 (u 2))) (- TOP_H (* 2 (u D_BTNM)))))
      (set! BTN_Y (max2 0 (Math.floor (/ (- TOP_H BTN_H) 2))))
      (set! TITLE_X (u D_TX))
      (set! EP_W (+ tw_ep (* D_EPDIG tw_dig)))
      (set! ep_show 1)
      ;; 标题可用宽 = 「退出」左缘 − 左边距 − （ep 组 + 两枚按钮及其间隙）
      (set! tmax (- (- (EX.bx) (u D_BTNM)) TITLE_X))
      (set! tmax (- tmax (+ EP_W (u D_EPGAP))))
      (set! tmax (- tmax (+ (+ B1W (u D_EPBTN)) (+ B2W (u D_BTNGAP)))))
      ;; 极端字号下标题与「ep」组放不下：先截标题，仍放不下就丢掉「ep」组
      (if (< tmax (tw "MLP"))
          {
            (set! ep_show 0)
            (set! EP_W 0)
            (set! tmax (- (- (EX.bx) (u D_BTNM)) TITLE_X))
            (set! tmax (- tmax (+ (+ B1W (u D_EPBTN)) (+ B2W (u D_BTNGAP)))))
          }
          #f)
      (set! ttl_show (clip_px TITLE_S (max2 tmax 0)))
      (set! EP_X (+ (+ TITLE_X (tw ttl_show)) (u D_EPGAP)))
      (set! B1X (+ (+ EP_X EP_W) (u D_EPBTN)))
      (set! B2X (+ (+ B1X B1W) (u D_BTNGAP)))

      ;; ---- ④ 决策图（左栏正方形）+ 损失卡（两者纵向首尾相接，不留死区）----
      ;; 决策图边长受三者限幅：① 左栏+右栏都放得下（右栏至少要装得下坐标行）；
      ;; ② 下方给损失卡留够设计高（36K）；③ 正方形。横向铺不完/纵向有多余时，
      ;; 兜底的是右栏（更高）与损失卡（更高），而不是留白。
      (set! tw_xl (tw "x"))
      (set! tw_yl (tw "y"))
      (set! COORD_W (tw "-0.00"))
      (set! PX (u D_MAPX))
      (set! PY (+ CT (u D_TOPAD)))
      (set! RY CT)
      (set! LC_X (u D_MAPX))
      (set! LC_W (- SW (* 2 LC_X)))
      ;; 右栏最小宽：坐标行（x -0.00 / y -0.00）摆得下，且不窄于 0.30 屏宽
      (set! wmin (+ (+ (+ (+ (+ (+ (+ (* 2 (u D_CARDPAD)) tw_xl) (u 2)) COORD_W) (u 6))
                          tw_yl) (u 2)) COORD_W))
      (set! wmin (max2 wmin (rndi (* 0.30 SW))))
      ;; 损失卡设计高（36K）与下限（图表至少 12K 高）
      (set! lmin (max2 (+ (u 12) (* 2 (u D_CHPAD))) (rndi (* 36.0 K))))
      (set! LIMW (max2 16 (- (- (- SW PX) (u D_RM)) (+ (u D_MAPGAP) wmin))))
      (set! LIMH (max2 16 (- (- (- CBT lmin) (u D_MAPGAPY)) PY)))
      (set! PW (min2 LIMW LIMH))
      (set! PH PW)
      (set! KSCALE (/ (* 1.0 PW) (* 2.0 R)))
      (set! RX (+ (+ PX PW) (u D_MAPGAP)))
      (set! RW (max2 16 (- (- SW RX) (u D_RM))))

      ;; 损失卡：顶边贴决策图底（间隔 4K），底边贴底栏顶，高度吃掉剩下的全部
      (set! LC_Y (+ (+ PY PW) (u D_MAPGAPY)))
      (set! LC_H (max2 (+ (u 12) (* 2 (u D_CHPAD))) (- CBT LC_Y)))
      (if (> (+ LC_Y LC_H) CBT) (set! LC_H (- CBT LC_Y)) #f)
      (set! CH_X (+ LC_X (u 4)))
      (set! CH_Y (+ LC_Y (u D_CHPAD)))
      (set! CH_W (- LC_W (* 2 (u 4))))
      (set! CH_H (max2 4 (- LC_H (* 2 (u D_CHPAD)))))

      ;; ---- ⑥ 右栏：热图卡（上半）+ 概率卡（下半）----
      (set! rch (- LC_Y RY))
      ;; 概率卡最小内容高：内边距 + 标题墨高 + 间隙 + 坐标墨高 + 间隙 + 5×(墨高+1) + 内边距
      (set! pmin (+ (+ (+ (* 2 (u D_CARDPAD)) (* 2 IM)) (* 2 (u 2)))
                    (* 5 (+ IM 1))))
      ;; 热图格块 = 5K，受「一排 17 格 + 留白」的宽与剩余高双向限幅
      (set! hfix (+ (+ (* 2 (u D_CARDPAD)) (* 2 IM)) (* 2 (u 2))))
      (set! hs (- (- rch (u D_CARDGAP)) pmin))
      (set! CELL (rndi (* D_CELL K)))
      (set! CELL (min2 CELL (Math.floor (/ (- RW (* 2 (u D_CARDPAD))) 20.0))))
      (set! CELL (min2 CELL (Math.floor (/ (- hs hfix) 6.0))))
      (if (< CELL 2) (set! CELL 2) #f)
      (set! HEAT_H (+ hfix (* 6 CELL)))
      (if (> (+ (+ (+ RY HEAT_H) (u D_CARDGAP)) (u 8)) LC_Y)
          (set! HEAT_H (max2 hfix (- (- (- LC_Y RY) (u D_CARDGAP)) (u 8))))
          #f)
      (set! HEAT_TY (+ RY (u D_CARDPAD)))
      (set! MAT_Y (+ (+ HEAT_TY IM) (u 2)))
      (set! LAB_Y (+ (+ MAT_Y (* 6 CELL)) (u 2)))
      ;; 色标条：贴卡右缘、在标题行内居中；右栏过窄时按「标题之后剩下的宽度」收窄段宽，
      ;; 连 2px 都放不下就不画（480x480 的窄右栏会触发，否则会压到「权重热图」上）
      (set! CBAR_H (max2 3 (u 8)))
      (set! CBAR_S (Math.floor (/ (- (- RW (* 2 (u D_CARDPAD))) (+ (tw "权重热图") (u 4)))
                                  D_CBAR_N)))
      (set! CBAR_S (min2 CBAR_S (max2 2 (u 4))))
      (set! cbar_show (if (>= CBAR_S 2) 1 0))
      (if (== cbar_show 1)
          (set! CBAR_X (- (+ RX RW) (+ (u D_CARDPAD) (* D_CBAR_N CBAR_S))))
          #f)
      (set! CBAR_Y (+ HEAT_TY (tci CBAR_H)))
      ;; 三组「矩阵 + 偏置列」在卡内等距摆开（2c / c / 6c / c / 6c / c = 17 格）
      (set! slack (- (- RW (* 2 (u D_CARDPAD))) (* 17 CELL)))
      (if (< slack 0) (set! slack 0) #f)
      (set! eg (Math.floor (/ slack 5.0)))
      (set! mg (Math.floor (/ (- slack (* 2 eg)) 2.0)))
      (set! XW1 (+ (+ RX (u D_CARDPAD)) eg))
      (set! XB1 (+ XW1 (* 2 CELL)))
      (set! XW2 (+ (+ XB1 CELL) mg))
      (set! XB2 (+ XW2 (* 6 CELL)))
      (set! XW3 (+ (+ XB2 CELL) mg))
      (set! XB3 (+ XW3 (* 6 CELL)))
      ;; 标签行（W1 b1 W2 b2 W3 b3）：先按中号排在各自的列下；右栏很窄（480x480）时
      ;; 标签比列宽还宽，「W1」会和「b1」连成一串 —— 这时整行退到语义**小号**重排，
      ;; 小号仍挤就逐个让位（宁可少一个标签，也不能连成一串）。
      ;; 逐级尝试：①中号 + 0.35em 留白（36px 字下最舒展）→ ②中号 + u(2)（基准 320x240
      ;; 的原始观感）→ ③退到语义小号再试同样两档。都不行就按最后的排法逐个让位。
      (set! lbl_px PM)
      (place_labels PM (max2 (u 2) (rndi (* 0.35 PM))))
      (if (== lbl_fit 0) (place_labels PM (u 2)) #f)
      (if (== lbl_fit 0)
          {
            (set! lbl_px (max2 8 (min2 PM (rndi (Gfx.font_role_px 0)))))
            (place_labels lbl_px (max2 (u 2) (rndi (* 0.35 lbl_px))))
            (if (== lbl_fit 0) (place_labels lbl_px (u 2)) #f)
          }
          #f)
      (set! lb1_show (if (> (+ LB1X (Gfx.text_width_px lbl_px "b1")) (- XW2 lbl_gap)) 0 1))
      (set! lb2_show (if (> (+ LB2X (Gfx.text_width_px lbl_px "b2")) (- XW3 lbl_gap)) 0 1))
      (set! lb3_show (if (> (+ LB3X (Gfx.text_width_px lbl_px "b3")) (- (+ RX RW) (u D_CARDPAD))) 0 1))

      ;; ---- ⑦ 概率卡：标题 / 坐标行 / 5 行（行高由可用高摊开）----
      (set! PROB_Y (+ RY (+ HEAT_H (u D_CARDGAP))))
      (set! PROB_H (max2 8 (- LC_Y PROB_Y)))
      (set! PROB_TY (+ PROB_Y (u D_CARDPAD)))
      (set! PROB_XY (+ (+ PROB_TY IM) (u 2)))
      (set! ROWS_TOP (+ (+ PROB_XY IM) (u 2)))
      (set! prow (Math.floor (/ (- (+ PROB_Y PROB_H) (+ ROWS_TOP (u D_CARDPAD))) 5.0)))
      (set! PROB_ROW (max2 (+ IM 1) prow))
      (set! PROB_BARH (max2 (u 4) (- PROB_ROW (u 4))))
      (set! P_LEFT (+ RX (u D_CARDPAD)))
      (set! BAR_X (+ P_LEFT (+ PROB_BARH (u 2))))
      (set! tw_pct (tw "%"))
      (set! tw_p100 (tw "100"))
      (set! PCT_X (- (+ RX RW) (+ (u D_CARDPAD) tw_pct)))
      (set! BAR_W (max2 (u 8) (- PCT_X (+ (+ (u 3) tw_p100) BAR_X))))
      (set! XV_X (+ P_LEFT (+ tw_xl (u 2))))
      (set! YL_X (+ (+ XV_X COORD_W) (u 6)))
      (set! YV_X (+ YL_X (+ tw_yl (u 2))))

      ;; ---- ⑧ 样本点 / 取点标记 ----------------
      (set! PT_OUT (max2 3 (u D_PT)))
      (set! PT_IN (max2 1 (- PT_OUT 2)))
      (set! MK_ARM (max2 3 (u D_MKARM)))
      (set! MK_T (max2 1 (u D_MKT)))
      (set! MK_HALF (+ MK_ARM (max2 1 (u 1))))
      (set! MK_D (+ (- MK_HALF MK_ARM) 1))
      (set! MK_E (+ (- MK_HALF MK_T) 1))

      ;; ---- ⑨ 底栏各段文本宽（缓存；热路径不再逐帧测量）----
      (set! tw_lt (tw "损失曲线"))
      (set! tw_loss (tw "loss "))
      (set! tw_acc (tw "acc "))
      (set! tw_ep2 (tw "ep "))
      (set! tw_lr (tw "lr "))

      (diag_layout)
      #t }))

;; 版面诊断行（e2e 探针据此断言，不必自己重算公式；每次 layout_init 一条）
(define diag_layout
  (lambda ()
    {
      (display "[mlp] layout=")
      (display SW) (display "x") (display SH)
      (display " k=") (display K)
      (display " sc=") (display SC)
      (display " pm=") (display PM) (display " fid=") (display FIDM)
      (display " lhm=") (display LM) (display " inkm=") (display IM)
      (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
      (display " tcy=") (display TCY) (display ",") (display BOT_TY)
      (display " ink=") (display bar_a) (display ",") (display bar_d)
      (display ",") (display asc_c)
      (display ",") (display bot_a) (display ",") (display bot_d)
      (display " ex=") (display (rndi EX.btn_w)) (display ",") (display (rndi EX.btn_h))
      (display " map=") (display PX) (display ",") (display PY)
      (display ",") (display PW) (display ",") (display PH)
      (display " heat=") (display RX) (display ",") (display RY)
      (display ",") (display RW) (display ",") (display HEAT_H)
      (display " lim=") (display LIMW) (display ",") (display LIMH)
      (display " cell=") (display CELL)
      (display " prob=") (display RX) (display ",") (display PROB_Y)
      (display ",") (display RW) (display ",") (display PROB_H)
      (display " row=") (display PROB_ROW) (display " bar=") (display PROB_BARH)
      (display " loss=") (display LC_X) (display ",") (display LC_Y)
      (display ",") (display LC_W) (display ",") (display LC_H)
      (display " chart=") (display CH_X) (display ",") (display CH_Y)
      (display ",") (display CH_W) (display ",") (display CH_H)
      (display " btn=") (display B1X) (display ",") (display BTN_Y)
      (display ",") (display B1W) (display ",") (display BTN_H)
      (display ",") (display B2X) (display ",") (display B2W)
      (display " ep=") (display EP_X) (display ",") (display EP_W)
      (display ",") (display ep_show)
      (display " lbl=") (display lbl_px) (display ",") (display LB1X)
      (display ",") (display LB2X) (display ",") (display LB3X)
      (display ",") (display lb1_show) (display ",") (display lb2_show)
      (display ",") (display lb3_show) (display ",") (display cbar_show)
      (display ",") (display XW1) (display ",") (display XW2) (display ",") (display XW3)
      (display " title=") (display TITLE_X) (display ",") (display (tw ttl_show))
      (newline)
      #t }))

;; 从后台/设置页返回（可能改过字号）→ 重算版面 + 重投影样本点/取点标记 + 整屏重绘
(define relayout
  (lambda ()
    {
      (layout_init)
      (setup_pts)
      (set! probe_px (Math.round (+ PX (* (+ probe_x R) KSCALE))))
      (set! probe_py (Math.round (+ PY (* (- R probe_y) KSCALE))))
      (draw_all)
    }))

;; ---- 前向 ----------------------------------------------------------------
;; fw：两层 ReLU + 一层线性 logits（决策图只需要 argmax，故不做 softmax）
;; 结果写在 a1 / a2 / z3 上。

(define fw
  (lambda (x0 x1)
    {
      (define j 0)
      (define k 0)
      (define s 0.0)
      ;; 层1：a1[j] = relu(w1[2j]*x0 + w1[2j+1]*x1 + b1[j])
      (set! j 0)
      (while (< j NH) {
        (set! s (+ (get_item b1 j)
                   (+ (* (get_item w1 (* j 2)) x0)
                      (* (get_item w1 (+ (* j 2) 1)) x1))))
        (if (> s 0.0) (set_item! a1 j s) (set_item! a1 j 0.0))
        (set! j (+ j 1))
      })
      ;; 层2：a2[j] = relu(Σ_i w2[6j+i]*a1[i] + b2[j])
      (set! j 0)
      (while (< j NH) {
        (set! s (get_item b2 j))
        (set! k 0)
        (while (< k NH) {
          (set! s (+ s (* (get_item w2 (+ (* j NH) k)) (get_item a1 k))))
          (set! k (+ k 1))
        })
        (if (> s 0.0) (set_item! a2 j s) (set_item! a2 j 0.0))
        (set! j (+ j 1))
      })
      ;; 层3：z3[j] = Σ_i w3[6j+i]*a2[i] + b3[j]（logits，未过 softmax）
      (set! j 0)
      (while (< j NCLS) {
        (set! s (get_item b3 j))
        (set! k 0)
        (while (< k NH) {
          (set! s (+ s (* (get_item w3 (+ (* j NH) k)) (get_item a2 k))))
          (set! k (+ k 1))
        })
        (set_item! z3 j s)
        (set! j (+ j 1))
      })
    }))

;; argmax_z3：只取 logits 的最大类（决策面用；softmax 是单调的，argmax 不变）
(define argmax_z3
  (lambda ()
    {
      (define j 1)
      (define bi 0)
      (define bv (get_item z3 0))
      (while (< j NCLS) {
        (if (> (get_item z3 j) bv)
            {
              (set! bv (get_item z3 j))
              (set! bi j)
            }
            #f)
        (set! j (+ j 1))
      })
      (set! pred bi)
    }))

;; sm：把 z3 变成 softmax 概率 p5，并把 argmax 类写进 pred（数值稳定的减法）
(define sm
  (lambda ()
    {
      (define j 1)
      (define m (get_item z3 0))
      (define s 0.0)
      (define e 0.0)
      (define bi 0)
      (define bv 0.0)
      (while (< j NCLS) {
        (if (> (get_item z3 j) m) (set! m (get_item z3 j)) #f)
        (set! j (+ j 1))
      })
      (set! s 0.0)
      (set! j 0)
      (while (< j NCLS) {
        (set! e (Math.exp (- (get_item z3 j) m)))
        (set_item! p5 j e)
        (set! s (+ s e))
        (set! j (+ j 1))
      })
      ;; 最大项恒为 exp(0)=1 ⇒ s ≥ 1；这里仍作下限保护，杜绝除零终止进程
      (if (< s 0.000001) (set! s 1.0) #f)
      (set! j 0)
      (while (< j NCLS) {
        (set_item! p5 j (/ (get_item p5 j) s))
        (set! j (+ j 1))
      })
      ;; argmax
      (set! bv (get_item z3 0))
      (set! bi 0)
      (set! j 1)
      (while (< j NCLS) {
        (if (> (get_item z3 j) bv)
            {
              (set! bv (get_item z3 j))
              (set! bi j)
            }
            #f)
        (set! j (+ j 1))
      })
      (set! pred bi)
    }))

;; ---- 训练一步：前向 + 反向（逐样本累加到 gw*/gb*，一批结束后统一更新一次） --
;; 损失/准确率的统计不在这里做：小批量口径逐批起伏太大，画成曲线只是噪声带，
;; 改由 eval_samples 的全数据集口径给出（见下）。

(define train_one
  (lambda (sidx)
    {
      (define j 0)
      (define k 0)
      (define s 0.0)
      (define cls (get_item DY sidx))
      (define x0 (get_item DX (* sidx 2)))
      (define x1 (get_item DX (+ (* sidx 2) 1)))
      (fw x0 x1)
      (sm)
      ;; d3[j] = p5[j] - 1{j == cls}（softmax + 交叉熵的经典形式）
      (set! j 0)
      (while (< j NCLS) {
        (if (== j cls)
            (set_item! d3 j (- (get_item p5 j) 1.0))
            (set_item! d3 j (get_item p5 j)))
        (set! j (+ j 1))
      })
      ;; 层3：grad_W3[j*6+k] += d3[j]*a2[k]，grad_b3[j] += d3[j]
      (set! j 0)
      (while (< j NCLS) {
        (set! k 0)
        (while (< k NH) {
          (set_item! gw3 (+ (* j NH) k)
                     (+ (get_item gw3 (+ (* j NH) k))
                        (* (get_item d3 j) (get_item a2 k))))
          (set! k (+ k 1))
        })
        (set_item! gb3 j (+ (get_item gb3 j) (get_item d3 j)))
        (set! j (+ j 1))
      })
      ;; d2[k] = (Σ_j w3[j*6+k]*d3[j]) * relu'(a2[k])
      (set! k 0)
      (while (< k NH) {
        (set! s 0.0)
        (set! j 0)
        (while (< j NCLS) {
          (set! s (+ s (* (get_item w3 (+ (* j NH) k)) (get_item d3 j))))
          (set! j (+ j 1))
        })
        (if (> (get_item a2 k) 0.0) (set_item! d2 k s) (set_item! d2 k 0.0))
        (set! k (+ k 1))
      })
      ;; 层2
      (set! j 0)
      (while (< j NH) {
        (set! k 0)
        (while (< k NH) {
          (set_item! gw2 (+ (* j NH) k)
                     (+ (get_item gw2 (+ (* j NH) k))
                        (* (get_item d2 j) (get_item a1 k))))
          (set! k (+ k 1))
        })
        (set_item! gb2 j (+ (get_item gb2 j) (get_item d2 j)))
        (set! j (+ j 1))
      })
      ;; d1[k] = (Σ_j w2[j*6+k]*d2[j]) * relu'(a1[k])
      (set! k 0)
      (while (< k NH) {
        (set! s 0.0)
        (set! j 0)
        (while (< j NH) {
          (set! s (+ s (* (get_item w2 (+ (* j NH) k)) (get_item d2 j))))
          (set! j (+ j 1))
        })
        (if (> (get_item a1 k) 0.0) (set_item! d1 k s) (set_item! d1 k 0.0))
        (set! k (+ k 1))
      })
      ;; 层1
      (set! j 0)
      (while (< j NH) {
        (set_item! gw1 (* j 2) (+ (get_item gw1 (* j 2)) (* (get_item d1 j) x0)))
        (set_item! gw1 (+ (* j 2) 1)
                   (+ (get_item gw1 (+ (* j 2) 1)) (* (get_item d1 j) x1)))
        (set_item! gb1 j (+ (get_item gb1 j) (get_item d1 j)))
        (set! j (+ j 1))
      })
    }))

;; 参数更新：W ← W - (LR/BATCH)·grad（原地 set_item!，不新建列表）
(define apply_grads
  (lambda ()
    {
      (define i 0)
      (set! i 0)
      (while (< i 12) {
        (set_item! w1 i (- (get_item w1 i) (* LRB (get_item gw1 i))))
        (set! i (+ i 1))
      })
      (set! i 0)
      (while (< i NH) {
        (set_item! b1 i (- (get_item b1 i) (* LRB (get_item gb1 i))))
        (set! i (+ i 1))
      })
      (set! i 0)
      (while (< i 36) {
        (set_item! w2 i (- (get_item w2 i) (* LRB (get_item gw2 i))))
        (set! i (+ i 1))
      })
      (set! i 0)
      (while (< i NH) {
        (set_item! b2 i (- (get_item b2 i) (* LRB (get_item gb2 i))))
        (set! i (+ i 1))
      })
      (set! i 0)
      (while (< i 30) {
        (set_item! w3 i (- (get_item w3 i) (* LRB (get_item gw3 i))))
        (set! i (+ i 1))
      })
      (set! i 0)
      (while (< i NCLS) {
        (set_item! b3 i (- (get_item b3 i) (* LRB (get_item gb3 i))))
        (set! i (+ i 1))
      })
    }))

;; 一拍一个批量：清零梯度 → 逐样本累加 → 一次更新
(define train_batch
  (lambda ()
    {
      (define i 0)
      (zero_fill gw1 12)
      (zero_fill gb1 NH)
      (zero_fill gw2 36)
      (zero_fill gb2 NH)
      (zero_fill gw3 30)
      (zero_fill gb3 NCLS)
      (set! i 0)
      (while (< i BATCH) {
        (train_one (get_item perm (+ perm_pos i)))
        (set! i (+ i 1))
      })
      (set! perm_pos (+ perm_pos BATCH))
      (apply_grads)
    }))

;; ---- 全数据集评估（分摊到 16 拍，每拍 16 个样本） ------------------------
;; 损失曲线/准确率取**全数据集**口径（与参考页面一致）：小批量损失逐批起伏太大，
;; 画出来只是一条噪声带；全量评估每轮扫一遍 256 个样本，曲线才是可读的收敛过程。

(define eval_samples
  (lambda (i0 i1)
    {
      (define i i0)
      (define cls 0)
      (define pv 0.0)
      (while (< i i1) {
        (set! cls (get_item DY i))
        (fw (get_item DX (* i 2)) (get_item DX (+ (* i 2) 1)))
        (sm)
        (if (== pred cls) (set! ep_ok (+ ep_ok 1)) #f)
        (set! pv (get_item p5 cls))
        (if (< pv 0.000001) (set! pv 0.000001) #f)
        (set! ep_loss (+ ep_loss (- 0.0 (Math.log pv))))
        (set! i (+ i 1))
      })
    }))

;; ---- 决策面：每拍只算 ROWS_PER_TICK 行 ----------------------------------

(define map_rows
  (lambda (r0 r1)
    {
      (define gy r0)
      (define gx 0)
      (define xv 0.0)
      (define yv 0.0)
      (while (< gy r1) {
        (set! yv (- R (* STEP (+ gy 0.5))))
        (set! gx 0)
        (while (< gx PG) {
          (set! xv (+ (- 0.0 R) (* STEP (+ gx 0.5))))
          (fw xv yv)
          (argmax_z3)
          (set_item! map_lab (+ (* gy PG) gx) pred)
          (set! gx (+ gx 1))
        })
        (set! gy (+ gy 1))
      })
    }))

;; ---- 绘制 ---------------------------------------------------------------

;; 顶栏内的一枚按钮：底板 + 1px 描边 + 标签（水平、垂直都在按钮矩形里居中）
(define draw_btn
  (lambda (bx bw label)
    {
      (Gfx.fill_rect bx BTN_Y bw BTN_H 52 58 76)
      (Gfx.draw_rect bx BTN_Y bw BTN_H 96 104 128)
      (dtc label (+ bx (Math.floor (/ bw 2))) (+ BTN_Y (Math.floor (/ BTN_H 2)))
           220 226 236)
    }))

(define draw_header
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW TOP_H 22 24 32)
      (if (> (String.length ttl_show) 0) (dt ttl_show TITLE_X TCY 150 200 255) #f)
      (if (== ep_show 1)
          {
            (dt "ep " EP_X TCY 170 180 200)
            (draw_int epoch 1 (+ EP_X tw_ep) TCY 170 180 200)
          }
          #f)
      (draw_btn B1X B1W (if (== running 1) "暂停" "继续"))
      (draw_btn B2X B2W "重置")
      ;; **「退出」按钮必须每次重画顶栏之后补画**：它由 EX 画在栏内，而顶栏在
      ;; 「每轮 epoch 结束」「暂停/继续」时都会被整条重涂，不补画就只剩一条边。
      ;; EX.draw_button 还会顺带重新登记宿主侧的命中矩形，所以每条重画路径都走这里最稳。
      (EX.draw_button)
    }))

;; 决策格坐标 → 屏幕 px（32 格摊开到边长 PW/PH 上，不要求能整除）
(define mapx (lambda (gx) (+ PX (Math.floor (/ (* (* 1.0 gx) PW) PG)))))
(define mapy (lambda (gy) (+ PY (Math.floor (/ (* (* 1.0 gy) PH) PG)))))

;; 决策格：逐行 RLE（同类连续格并成一个矩形），再把落在这些行里的样本点与取点
;; 标记补画回去——局部重绘的关键（整屏 1024 格 → 通常只有几十个矩形）
(define draw_map_rows
  (lambda (r0 r1)
    {
      (define gy r0)
      (define gx 0)
      (define run 1)
      (define c 0)
      (define i 0)
      (define yv 0)
      (define y0 0)
      (define y1 0)
      (define xv 0)
      (define xa 0)
      (define xb 0)
      (define ya 0)
      (define yb 0)
      (define pad 0)
      (set! y0 (mapy r0))
      (set! y1 (mapy r1))
      (while (< gy r1) {
        (set! gx 0)
        (set! ya (mapy gy))
        (set! yb (mapy (+ gy 1)))
        (while (< gx PG) {
          (set! c (get_item map_lab (+ (* gy PG) gx)))
          (set! run 1)
          (while (and (< (+ gx run) PG)
                      (== (get_item map_lab (+ (* gy PG) (+ gx run))) c))
            (set! run (+ run 1)))
          (set! xa (mapx gx))
          (set! xb (mapx (+ gx run)))
          (Gfx.fill_rect xa ya (- xb xa) (- yb ya)
                         (get_item CR c) (get_item CG c) (get_item CB c))
          (set! gx (+ gx run))
        })
        (set! gy (+ gy 1))
      })
      ;; 样本点（白底 + 类色芯，与参考页面的「白圈彩点」同构）
      (set! pad (Math.floor (/ (- PT_OUT PT_IN) 2)))
      (set! i 0)
      (while (< i DN) {
        (set! yv (get_item pt_py i))
        (if (and (>= yv y0) (< yv y1))
            {
              (set! xv (get_item pt_px i))
              (set! c (get_item DY i))
              (Gfx.fill_rect (- xv pad) (- yv pad) PT_OUT PT_OUT 250 250 252)
              (Gfx.fill_rect xv yv PT_IN PT_IN (get_item CR c) (get_item CG c) (get_item CB c))
            }
            #f)
        (set! i (+ i 1))
      })
      ;; 决策图外框：局部重绘只刷几行，而格块会把这几个行段上的外框覆盖掉，故每行重绘
      ;; 之后补一次外框（一次 draw_rect，代价可忽略），外框始终连续。
      (Gfx.draw_rect PX PY PW PH 60 66 78)
      ;; 取点标记（画在样本点之上；每行重绘都补一次，位置不变故幂等）
      (draw_probe_mark)
    }))

(define draw_probe_mark
  (lambda ()
    {
      (define cx (Math.round (+ PX (* (+ probe_x R) KSCALE))))
      (define cy (Math.round (+ PY (* (- R probe_y) KSCALE))))
      (define xl 0)
      (define yt 0)
      (define xr 0)
      (define yb 0)
      (if (< cx (+ PX MK_HALF)) (set! cx (+ PX MK_HALF)) #f)
      (if (> cx (- (+ PX PW) MK_HALF)) (set! cx (- (+ PX PW) MK_HALF)) #f)
      (if (< cy (+ PY MK_HALF)) (set! cy (+ PY MK_HALF)) #f)
      (if (> cy (- (+ PY PH) MK_HALF)) (set! cy (- (+ PY PH) MK_HALF)) #f)
      (set! xl (- cx MK_HALF))
      (set! yt (- cy MK_HALF))
      (set! xr (+ cx MK_D))
      (set! yb (+ cy MK_D))
      ;; 取点标记：深色四角框 + 深色中心点。用近黑而不是白——采样点是白圈、
      ;; 决策面是浅色，只有深色框在两者之上都抢眼（基准 17x17，不遮挡中心内容）。
      (Gfx.fill_rect xl yt MK_ARM MK_T 16 18 24)
      (Gfx.fill_rect xl yt MK_T MK_ARM 16 18 24)
      (Gfx.fill_rect xr yt MK_ARM MK_T 16 18 24)
      (Gfx.fill_rect (+ cx MK_E) yt MK_T MK_ARM 16 18 24)
      (Gfx.fill_rect xl (+ cy MK_E) MK_ARM MK_T 16 18 24)
      (Gfx.fill_rect xl yb MK_T MK_ARM 16 18 24)
      (Gfx.fill_rect xr (+ cy MK_E) MK_ARM MK_T 16 18 24)
      (Gfx.fill_rect (+ cx MK_E) yb MK_T MK_ARM 16 18 24)
      (Gfx.fill_rect (- cx (Math.floor (/ MK_T 2))) (- cy (Math.floor (/ MK_T 2)))
                     MK_T MK_T 16 18 24)
    }))

;; 权重色标：t ∈ [-1,1] → 蓝负 / 暗零 / 红正（结果写 hc_r/g/b）
(define hc_r 0)
(define hc_g 0)
(define hc_b 0)
(define heat
  (lambda (t)
    (if (> t 0.0)
        {
          (set! hc_r (clamp255 (+ 40.0 (* t 205.0))))
          (set! hc_g (clamp255 (- 44.0 (* t 4.0))))
          (set! hc_b (clamp255 (- 56.0 (* t 16.0))))
        }
        {
          (set! hc_r (clamp255 (+ 40.0 (* t 30.0))))
          (set! hc_g (clamp255 (- 44.0 (* t 106.0))))
          (set! hc_b (clamp255 (- 56.0 (* t 190.0))))
        })))

;; 全体权重的最大绝对值（热图共用一个归一化分母；初值 1e-6 杜绝除零）
(define wmax 0.000001)
(define scan_wmax
  (lambda (lst n)
    {
      (define i 0)
      (define v 0.0)
      (while (< i n) {
        (set! v (Math.abs (get_item lst i)))
        (if (> v wmax) (set! wmax v) #f)
        (set! i (+ i 1))
      })
    }))

;; 一个权重矩阵画成 out×in 的色块阵列
(define draw_mat
  (lambda (lst out in x y cell)
    {
      (define j 0)
      (define i 0)
      (while (< j out) {
        (set! i 0)
        (while (< i in) {
          (heat (/ (get_item lst (+ (* j in) i)) wmax))
          (Gfx.fill_rect (+ x (* i cell)) (+ y (* j cell)) cell cell hc_r hc_g hc_b)
          (set! i (+ i 1))
        })
        (set! j (+ j 1))
      })
    }))

(define draw_heat
  (lambda ()
    {
      (define i 0)
      (define t 0.0)
      (Gfx.fill_rect RX RY RW HEAT_H 20 22 30)
      (dt "权重热图" (+ RX (u D_CARDPAD)) HEAT_TY 150 200 255)
      ;; 色标条：蓝(-1) → 暗(0) → 红(+1)，贴卡右缘、在标题行内居中
      (if (== cbar_show 1)
          {
            (set! i 0)
            (while (< i D_CBAR_N) {
              (set! t (- (* (/ (* 1.0 i) 15.0) 2.0) 1.0))
              (heat t)
              (Gfx.fill_rect (+ CBAR_X (* i CBAR_S)) CBAR_Y CBAR_S CBAR_H hc_r hc_g hc_b)
              (set! i (+ i 1))
            })
          }
          #f)
      ;; 三层权重并排（每层右边隔一格是它自己的偏置列），共用 ±max|W| 归一化
      (set! wmax 0.000001)
      (scan_wmax w1 12)
      (scan_wmax w2 36)
      (scan_wmax w3 30)
      (draw_mat w1 NH 2 XW1 MAT_Y CELL)
      (draw_bias_col b1 NH XB1 MAT_Y CELL)
      (draw_mat w2 NH NH XW2 MAT_Y CELL)
      (draw_bias_col b2 NH XB2 MAT_Y CELL)
      (draw_mat w3 NCLS NH XW3 MAT_Y CELL)
      (draw_bias_col b3 NCLS XB3 MAT_Y CELL)
      (Gfx.draw_text_px lbl_px "W1" XW1 LAB_Y 140 146 162)
      (Gfx.draw_text_px lbl_px "W2" XW2 LAB_Y 140 146 162)
      (Gfx.draw_text_px lbl_px "W3" XW3 LAB_Y 140 146 162)
      (if (== lb1_show 1) (Gfx.draw_text_px lbl_px "b1" LB1X LAB_Y 112 118 134) #f)
      (if (== lb2_show 1) (Gfx.draw_text_px lbl_px "b2" LB2X LAB_Y 112 118 134) #f)
      (if (== lb3_show 1) (Gfx.draw_text_px lbl_px "b3" LB3X LAB_Y 112 118 134) #f)
    }))

;; 偏置画成一列色块（与权重同色标、同归一化分母）
(define draw_bias_col
  (lambda (lst n x y cell)
    {
      (define i 0)
      (while (< i n) {
        (heat (/ (get_item lst i) wmax))
        (Gfx.fill_rect x (+ y (* i cell)) cell cell hc_r hc_g hc_b)
        (set! i (+ i 1))
      })
    }))

;; 取点处 5 类概率（顺带把 pred/p5 刷新为「该点」的推理结果）
(define draw_probs
  (lambda ()
    {
      (define j 0)
      (define pv 0.0)
      (define bw 0)
      (define yy 0)
      (define c 0)
      (define ty 0)
      (Gfx.fill_rect RX PROB_Y RW PROB_H 20 22 30)
      (dt "该点概率" P_LEFT PROB_TY 150 200 255)
      ;; 坐标单独一行（"x -1.54" + "y -1.37" 挤在标题行里会顶到右边界）
      (dt "x" P_LEFT PROB_XY 150 156 170)
      (draw_fixed probe_x 2 XV_X PROB_XY 150 156 170)
      (dt "y" YL_X PROB_XY 150 156 170)
      (draw_fixed probe_y 2 YV_X PROB_XY 150 156 170)
      (fw probe_x probe_y)
      (sm)
      (set! j 0)
      (while (< j NCLS) {
        (set! c j)
        (set! yy (+ ROWS_TOP (* j PROB_ROW)))
        (set! ty (+ yy (tci PROB_BARH)))
        (set! pv (get_item p5 j))
        (Gfx.fill_rect P_LEFT yy PROB_BARH PROB_BARH
                       (get_item CR c) (get_item CG c) (get_item CB c))
        (Gfx.fill_rect BAR_X yy BAR_W PROB_BARH 34 38 50)
        (set! bw (Math.round (* pv BAR_W)))
        (if (< bw 1.0) (set! bw 1.0) #f)
        (Gfx.fill_rect BAR_X yy bw PROB_BARH
                       (get_item CR c) (get_item CG c) (get_item CB c))
        (set! c (Math.round (* pv 100.0)))
        (draw_int c 1 (- PCT_X (num_w c 1)) ty 200 206 216)
        (dt "%" PCT_X ty 200 206 216)
        (set! j (+ j 1))
      })
    }))

;; 底栏：损失读数（损失曲线 / loss / acc / ep / lr），栏内文字墨迹居中
(define draw_bottom
  (lambda ()
    {
      (define cx 0)
      (define ty 0)
      (define right 0)
      (define w 0)
      (define pc 0)
      (Gfx.fill_rect 0 BOT_Y SW BOT_H 22 24 32)
      (Gfx.fill_rect 0 BOT_Y SW (max2 1 (u 1)) 52 56 68)
      (set! ty BOT_TY)
      (set! cx (u D_MAPX))
      (set! right (- SW (u D_MAPX)))
      ;; 逐段绘制：放不下的段直接不入（小屏 + 大字号时自然退让，不出界）
      (if (<= (+ cx tw_lt) right)
          { (dt "损失曲线" cx ty 150 200 255)
            (set! cx (+ (+ cx tw_lt) (u 8))) }
          #f)
      (set! w (+ tw_loss (fixed_w cur_loss 3)))
      (if (<= (+ cx w) right)
          { (dt "loss " cx ty 255 150 110)
            (draw_fixed cur_loss 3 (+ cx tw_loss) ty 255 150 110)
            (set! cx (+ (+ cx w) (u 8))) }
          #f)
      (set! pc (Math.round (* cur_acc 100.0)))
      (set! w (+ (+ tw_acc (num_w pc 1)) tw_pct))
      (if (<= (+ cx w) right)
          { (dt "acc " cx ty 130 230 160)
            (draw_int pc 1 (+ cx tw_acc) ty 130 230 160)
            (dt "%" (- (+ cx w) tw_pct) ty 130 230 160)
            (set! cx (+ (+ cx w) (u 8))) }
          #f)
      (set! w (+ tw_ep2 (num_w epoch 1)))
      (if (<= (+ cx w) right)
          { (dt "ep " cx ty 160 170 190)
            (draw_int epoch 1 (+ cx tw_ep2) ty 160 170 190)
            (set! cx (+ (+ cx w) (u 8))) }
          #f)
      (set! w (+ tw_lr (fixed_w LR 2)))
      (if (<= (+ cx w) right)
          { (dt "lr " cx ty 120 128 148)
            (draw_fixed LR 2 (+ cx tw_lr) ty 120 128 148) }
          #f)
    }))

;; 损失曲线卡（底栏之上）：x 轴一轮 epoch，y 轴固定 [0, 全程最大值]
(define draw_loss
  (lambda ()
    {
      (define i 0)
      (define n 0)
      (define v 0.0)
      (define vmax 1.0)
      (define span 1.0)
      (define cxp 0)
      (define cyp 0)
      (define px0 0)
      (define py0 0)
      (Gfx.fill_rect LC_X LC_Y LC_W LC_H 16 18 26)
      (Gfx.draw_rect LC_X LC_Y LC_W LC_H 52 56 68)
      (Gfx.draw_line CH_X (+ CH_Y CH_H) (+ CH_X CH_W) (+ CH_Y CH_H) 44 48 62)
      ;; 纵轴 [0, 全程最大值]（只增不减 → 轴不抖，收敛段贴近底部，与常见 loss 曲线同观感）
      (set! n (if (< loss_cnt LOSS_N) loss_cnt LOSS_N))
      (if (> n 1)
          {
            (set! vmax loss_max)
            (set! span (if (< loss_max 0.000001) 1.0 loss_max))
            (set! i 0)
            (set! px0 0)
            (set! py0 (+ CH_Y CH_H))
            (while (< i n) {
              (set! v (get_item loss_ring (mod (+ (+ (- loss_idx n) i) 240) LOSS_N)))
              (set! cxp (Math.round (+ CH_X (* (/ (* 1.0 i) 119.0) (- CH_W 1)))))
              (set! cyp (Math.round (+ CH_Y (* (/ (- vmax v) span) (- CH_H 1)))))
              (if (< cxp 0) (set! cxp 0) #f)
              (if (< cyp 0) (set! cyp 0) #f)
              (if (> i 0) (Gfx.draw_line px0 py0 cxp cyp 110 170 255) #f)
              (set! px0 cxp)
              (set! py0 cyp)
              (set! i (+ i 1))
            })
          }
          #f)
      (draw_bottom)
    }))

(define draw_all
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW SH 12 14 20)
      (draw_map_rows 0 PG)
      (Gfx.draw_rect PX PY PW PH 60 66 78)
      (draw_header)
      (draw_heat)
      (draw_probs)
      (draw_loss)
    }))

;; ---- 输入 ---------------------------------------------------------------

;; 1=暂停/继续 2=重置 3=图内取点 0=都不是
(define hit_ui
  (lambda (x y)
    (cond ((in_rect x y B1X BTN_Y B1W BTN_H) 1)
          ((in_rect x y B2X BTN_Y B2W BTN_H) 2)
          ((in_rect x y PX PY PW PH) 3)
          (else 0))))

;; 取点标记移动后，只需重画被它覆盖的那几行（旧位置 ∪ 新位置，各外扩标记半径）——
;; 全屏重绘（draw_all）在拖拽时会变成每拍 70k 条指令的额外开销，没必要。
;; 像素 y → 格行号：r = (y − PY) × PG / PH（格高不一定是整数）。
(define redraw_probe_band
  (lambda (oy ny)
    {
      (define lo (if (< oy ny) oy ny))
      (define hi (if (> oy ny) oy ny))
      (define pad (+ MK_HALF 1))
      (define r 0)
      (define r1 0)
      (set! r (Math.floor (/ (* (* 1.0 (- (- lo pad) PY)) PG) PH)))
      (set! r1 (+ 1 (Math.floor (/ (* (* 1.0 (- (+ hi pad) PY)) PG) PH))))
      (if (< r 0) (set! r 0) #f)
      (if (> r1 PG) (set! r1 PG) #f)
      (while (< r r1) {
        (draw_map_rows r (+ r 1))
        (set! r (+ r 1))
      })
    }))

;; 把触点（绘图区像素）换算成数据坐标并落标记；像素移动不足 2px 时不动
(define set_probe
  (lambda (x y)
    {
      (set! probe_x (- (/ (* 1.0 (- x PX)) KSCALE) R))
      (set! probe_y (- R (/ (* 1.0 (- y PY)) KSCALE)))
      (if (< probe_x (- 0.0 R)) (set! probe_x (- 0.0 R)) #f)
      (if (> probe_x R) (set! probe_x R) #f)
      (if (< probe_y (- 0.0 R)) (set! probe_y (- 0.0 R)) #f)
      (if (> probe_y R) (set! probe_y R) #f)
      (redraw_probe_band probe_py y)
      (set! probe_px x)
      (set! probe_py y)
      (draw_probs)
    }))

(define do_action
  (lambda (a)
    (cond ((== a 1) { (set! running (if (== running 1) 0 1)) (draw_header) })
          ((== a 2) { (reset_all) (draw_all) })
          (else #f))))

;; ---- 复位：重新初始化权重、清空统计与决策图 ------------------------------

(define shuffle_perm
  (lambda ()
    {
      (define i 255)
      (define j 0)
      (define t 0)
      (while (> i 0) {
        (set! j (Math.floor (* (rnd) (+ i 1))))
        (set! t (get_item perm i))
        (set_item! perm i (get_item perm j))
        (set_item! perm j t)
        (set! i (- i 1))
      })
    }))

(define reset_all
  (lambda ()
    {
      (define i 0)
      (reseed)
      (rand_fill w1 12 WAMP)
      (rand_fill w2 36 WAMP)
      (rand_fill w3 30 WAMP)
      (zero_fill b1 NH)
      (zero_fill b2 NH)
      (zero_fill b3 NCLS)
      (zero_fill loss_ring LOSS_N)
      (set! loss_idx 0)
      (set! loss_cnt 0)
      (set! loss_max 1.0)
      (set! cur_loss 0.0)
      (set! cur_acc 0.0)
      (set! epoch 0)
      (set! tick_in_epoch 0)
      (set! ep_loss 0.0)
      (set! ep_ok 0)
      (set! perm_pos 0)
      (set! mrow 0)
      (set! probe_x 0.0)
      (set! probe_y 0.0)
      (set! probe_px (Math.round (+ PX (* R KSCALE))))
      (set! probe_py (Math.round (+ PY (* R KSCALE))))
      (set! armed 0)
      (set! running 1)
      (set! i 0)
      (while (< i 1024) {
        (set_item! map_lab i 0)
        (set! i (+ i 1))
      })
      (set! i 0)
      (while (< i DN) {
        (set_item! perm i i)
        (set! i (+ i 1))
      })
      (shuffle_perm)
    }))

;; ---- 每拍 ---------------------------------------------------------------
;; 顺序（预算约 25 万条 VM 指令，在单帧 31.25 万之内）：
;;   1 个批量（16 样本，前向+反向+一次更新） → 决策图 1 行（32 格）
;;   → 局部重绘（该行的格/样本点/取点标记）→ 全量评估 16 个样本
;;   → 权重热图 → 取点概率
;; 16 拍 = 1 轮 epoch = 256 个样本，正好把决策图扫过两遍（32 行/16 拍）。

(define step_all
  (lambda ()
    {
      (train_batch)
      (map_rows mrow (+ mrow ROWS_PER_TICK))
      (draw_map_rows mrow (+ mrow ROWS_PER_TICK))
      (eval_samples (* tick_in_epoch EVAL_PER_TICK)
                    (+ (* tick_in_epoch EVAL_PER_TICK) EVAL_PER_TICK))
      (set! mrow (+ mrow ROWS_PER_TICK))
      (if (>= mrow PG) (set! mrow 0) #f)
      (draw_heat)
      (draw_probs)
      (set! tick_in_epoch (+ tick_in_epoch 1))
      (if (>= tick_in_epoch TICKS_PER_EPOCH)
          {
            ;; 一轮结束：把本轮累计的 loss/准确率写进曲线，刷新文字
            (set! cur_loss (/ ep_loss (* 1.0 DN)))
            (set! cur_acc (/ (* 1.0 ep_ok) (* 1.0 DN)))
            (set_item! loss_ring loss_idx cur_loss)
            (if (> cur_loss loss_max) (set! loss_max cur_loss) #f)
            (set! loss_idx (+ loss_idx 1))
            (if (>= loss_idx LOSS_N) (set! loss_idx 0) #f)
            (if (< loss_cnt LOSS_N) (set! loss_cnt (+ loss_cnt 1)) #f)
            (set! ep_loss 0.0)
            (set! ep_ok 0)
            (set! tick_in_epoch 0)
            (set! perm_pos 0)
            (set! epoch (+ epoch 1))
            (shuffle_perm)
            (draw_header)
            (draw_loss)
          }
          #f)
    }))

(define tick
  (lambda ()
    {
      (EX.check)
      (set! tp (if (Touch.take_press) 1 0))
      (set! tr (if (Touch.take_release) 1 0))
      (set! tx (Touch.x))
      (set! ty (Touch.y))
      ;; 按下沿：记录命中的控件；图内则直接取点
      (if (== tp 1)
          {
            (set! armed (hit_ui tx ty))
            (if (== armed 3) (set_probe tx ty) #f)
          }
          #f)
      ;; 按住拖动：取点跟着手指走（像素移动 ≥2 才重算，避免每拍都做一次前向 + 重绘）
      (if (== armed 3)
          (if (Touch.is_pressed)
              (if (or (> (Math.abs (- tx probe_px)) 2.0)
                      (> (Math.abs (- ty probe_py)) 2.0))
                  (set_probe tx ty)
                  #f)
              #f)
          #f)
      ;; 松开沿：同一控件内松手才生效（避免误触）
      (if (== tr 1)
          {
            (if (> armed 0)
                (if (== (hit_ui tx ty) armed) (do_action armed) #f)
                #f)
            (set! armed 0)
          }
          #f)
      ;; 训练（暂停时只响应输入，不再重绘）
      (if (== running 1) (step_all) #f)
      (Gfx.refresh)
    }))

;; ---- 启动 ---------------------------------------------------------------

;; 样本像素坐标（钳进绘图区，圆点不压到图框上）
(define setup_pts
  (lambda ()
    {
      (define i 0)
      (define v 0.0)
      (define pad 3)
      (set! pad (+ (Math.floor (/ PT_OUT 2)) 1))
      (while (< i DN) {
        (set! v (Math.round (+ PX (* (+ (get_item DX (* i 2)) R) KSCALE))))
        (if (< v (+ PX pad)) (set! v (+ PX pad)) #f)
        (if (> v (+ PX (- PW (+ pad 1)))) (set! v (+ PX (- PW (+ pad 1)))) #f)
        (set_item! pt_px i v)
        (set! v (Math.round (+ PY (* (- R (get_item DX (+ (* i 2) 1))) KSCALE))))
        (if (< v (+ PY pad)) (set! v (+ PY pad)) #f)
        (if (> v (+ PY (- PH (+ pad 1)))) (set! v (+ PY (- PH (+ pad 1)))) #f)
        (set_item! pt_py i v)
        (set! i (+ i 1))
      })
    }))

;; 先算版面（含 (EX.set_bar_h 栏高) → 「退出」按钮在栏内居中），再投影样本点；
;; (EX.install_with) 内部会按当前字号再重算一次按钮几何，并登记重绘函数。
;; (EX.on_resume) 让用户从设置页改完字号回来后重新推导版面（否则字号变了版面不变）。
(layout_init)
(setup_pts)
(reset_all)
(EX.install_with draw_all)
(EX.on_resume relayout)
(draw_all)
(Gfx.refresh)
(set! _timer (System.set_interval TICK_MS tick))