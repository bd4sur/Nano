;@id=llm_nano
;@title=电子鹦鹉
;@version=2026-12-15
;; ============================================================================
;; llm_nano.scm —— 电子鹦鹉：鹦鹉笼（端侧 LLM）的灵机应用程序
;;
;; 定位：本 App 是「鹦鹉笼」的**灵机（Scheme）实现**——推理全部交给 C 语言写的端侧
;; 推理引擎（infer.c：Q80 量化 前向 / KV-Cache / 采样 / 分词器），经新增的本地库
;; (native Chat) 调用（见 infer/am_native_Chat.h）；本文件只写界面与交互：
;;
;;   · 对话式布局：上面是对话记录（自动滚到最新，可拖拽回看），底部是输入框，
;;     点输入框 → 借用宿主现成的文本控件（全键盘拼音 / 16 键九宫格 / 触屏软键盘，
;;     与 C 版鹦鹉笼同一套），提交即收起键盘 → 文字进入对话记录 → 开始生成；
;;   · 流式输出：一拍一次前向（(Chat.step)），每个词元落地就上屏，
;;     预填充阶段画进度条 + 已读词元数，解码阶段显示词元数 / TPS / 上下文占用；
;;   · 推理原理可视化：右上「可视化」开关。打开后按 **app/llm.scm 场景 2 的布局与
;;     样式**（左列变换块框图 + 层条，右列候选概率柱状图，下方是对话文本）用 Scheme
;;     绘制——本地库只提供状态数据（层/相位、(Chat.top_*) 的 top-6 概率、(Chat.pick_prob)），
;;     不做任何绘制。因为引擎一次前向是原子的（不能中途交还控制权），本地库把这一步
;;     经过的**子步骤序列**记成轨迹（(Chat.trace_len)/(Chat.trace_at)），App 每拍推进
;;     若干项逐帧把"算到哪个部件"点亮，观感与 llm.scm 的「一相位一帧」一致。
;;
;; 为什么要拆成「一拍一步」：一次前向在浏览器 WASM 里要几十~上百毫秒，同步跑完
;; 会让界面整段冻死。宿主每帧只给解释器一个时间片，因此 App 每拍只推进一个词元，
;; 期间照常画界面（与 C 版把 generate_sync 的 while 打开成状态机同构）。
;; 代价与取舍：可视化开启时每步还要花几帧回放相位轨迹（llm.scm 的观感是"一相位一帧"，
;; 更慢），实测 Nano-56M 约 3 词元/秒；关掉可视化则全速（约 25 词元/秒）。
;;
;; 交互一览：
;;   模型选择页：本 App 自带一张**模型预设表**（model_defs，逐项对齐 C 版 ui_llm.c 的
;;               preset_model_configs：Nano-168M / Nano-56M / Nano-56M-Neko（LoRA）/
;;               Nano-168M-Q4KS / Nano-56M-Q4KS / Qwen3-0.6B / Qwen3.5-0.8B），
;;               点一行即载入（载入期间显示进度提示）；模型文件缺失的行不列出
;;               （浏览器目标需先在页面「资源」面板预载 llm/*.bin）
;;   对话页    ：点底部输入框 → 宿主文本控件（软键盘/拼音）输入 → Enter 提交；
;;               生成中点「停止」中断；「可视化」开关切换推理可视化；
;;               状态条右端「思考」开关切换思考模式（仅 Qwen3/Qwen3.5 这类有思考模式的
;;               模型才显示，下一轮生效；切换逻辑在本地库，见 (Chat.set_thinking)）；
;;               对话区上下拖拽回看；页眉的模型名可点（回模型页并卸载引擎）；右上「退出」
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数、无一元取负；无 let/map/
;; apply；define 只写在模块顶层或 lambda 体顶层（块内不 define）；'() 是模块级静态槽
;; （空表一律用 (cdr '(0)) 现造）；and/or 恒返回布尔；wasm32 上整数只有 27 位有效宽度。
;; ============================================================================

(native Gfx)
(native Chat)
(native Touch)
(native Key)
(native System)
(native String)
(native Math)
(native Ui)
(native Fs)
(native App)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 全局退出确认框 + 右上角「退出」按钮
(import TXT "app/lib/chat_text.scm") ; 文本排版：硬换行(\n) + 软折行 + 控制字符
(import PICK "app/lib/chat_prompts.scm") ; 预置问题（输入为空时随机取一条，同 C 版实现）

;; ---------------------------------------------------------------- 版面（任意分辨率 / 任意字号）
;;
;; 设计基准 = **320x240 逻辑分辨率 + 12px 中号字**：下面每个变量的初值就是改造前那套
;; 写死的坐标（页眉 16、行距 13、输入框 205/20、状态条 226/14、框图 148 宽 …）。
;; 启动时 (layout_init) 按当前画布与字模把它重算成「相对尺寸」，口径与 app/llm.scm 同一套：
;;
;;   · 几何：K = min(W/320, H/240)，设计 px × K = 屏幕 px。字号档位也是按同一个 K 预置的
;;     （320x240→12、480x360/480x480→18、640x480→24、960x720→36），故版面比例在每一档上
;;     都与基准一致；
;;   · 文字：字号一律取宿主语义档位 (Gfx.font_role_px 1)（本 App 全文只有一档），行高 /
;;     墨迹高 / 全角步进全部问宿主（(Gfx.font_info_px)/(Gfx.glyph_metrics)），不写死 12px。
;;     控件高度取 max(设计高度×K, 墨迹高 + 2×内留白) —— 用户把中号字号调到 24px 时输入框 /
;;     按钮 / 状态条跟着长高，字不会被裁；折行宽度按实测半角步进（UH）折算；
;;   · 竖排：页眉与对话区自上而下排，**输入框 / 状态条贴底**（CONV_BOT 由底栏反推），
;;     所以 480x480 这类「高」屏多出来的高度全部给对话区，不会留一条空底边；
;;   · 横排：对话区宽度随画布变；可视化左列框图按 K 缩放，右列（概率图 + 对话文本）
;;     吃掉剩余宽度。
;;
;; 坐标一律是整数（Gfx 的坐标是无符号整数，先钳位），派生量都经 Math.round/floor 落地。
;; 只依赖画布尺寸与字号，不依赖模型/对话状态；字号与分辨率在 App 生命周期内不变
;; （用户改字号要回设置页，本 App 下次冷启动才重算），故只在 boot 里调一次。

(define SW 320)                 ; 逻辑画布宽（屏幕 px；layout_init 刷新）
(define SH 240)
(define K 1.0)                  ; 设计 px → 屏幕 px 的等比因子（= min(W/320, H/240)）
(define FPX 12)                 ; 正文字号（宿主语义「中号」的 px；全文只有这一档）
(define IHM 11)                 ; 正文字模的墨迹高（垂直居中用）
(define LHP 15)                 ; 正文字模的行高（只用于衡量控件最小高度）
(define ADVF 12)                ; 正文字模的全角步进
(define UH 6)                   ; 半角单位宽（= 全角/2，折行用）
(define PAD 4)                  ; 屏幕边距
(define G1 1)                   ; 最小间隙（1 设计 px）
(define PADX 4)                 ; 控件内左右留白

(define LINE_H 13)              ; 正文字行距（基准 = 12px 字模 + 1px 透气）

(define HEAD_H 16)              ; 页眉
(define CONV_Y 16)              ; 对话区上沿
(define CONV_BOT 200)           ; 对话区下沿（不含）
(define PBAR_Y 201)             ; 预填充进度条
(define PBAR_H 3)
(define INPUT_Y 205)            ; 输入框
(define INPUT_H 20)
(define INPUT_TY 209)           ; 输入框文字墨迹顶
(define STATUS_Y 226)           ; 状态条
(define STATUS_H 14)
(define STATUS_TY 227)          ; 状态条文字墨迹顶

;; 页眉各件（模型摘要夹在标题与「可视化」开关之间；开关与「退出」按钮右对齐）
(define TITLE_X 4)
(define TITLE_Y 2)
(define TITLE_FPX 12)
(define MODEL_X 66)             ; 模型摘要（页眉中部，可点回模型页）
(define MODEL_Y 2)
(define MODEL_FPX 12)
(define MODEL_W 126)            ; 模型摘要可用宽度
(define MODEL_TW 200)           ; 模型页标题可用宽度（页眉右侧没有开关）
(define TOG_X 194)              ; 页眉「可视化」开关
(define TOG_Y 1)
(define TOG_W 46)
(define TOG_H 14)
(define TOG_FPX 12)
(define EXB_X 270)              ; 右上角「退出」按钮左缘（按钮由 EX 模块自己画，这里只借宽度排版）

;; 底栏右侧两枚按钮：输入框里的「停止」、状态条右端的「思考」开关
(define STOP_X 276)
(define STOP_W 40)
(define STOP_H 16)
(define THK_X 274)              ; 状态条右端的「思考」开关（仅对有思考模式的模型绘制）
(define THK_Y 227)
(define THK_W 42)
(define THK_H 13)

;; 对话区滚动条（右缘，宽度 SB_W，轨道高度 = 对话区高度）
(define SB_W 4)
(define SB_X 312)

;; ---- 可视化（viz=1）：**忠实沿用 app/llm.scm 场景 2 的布局与样式** ----
;; 左列是模型框图（设计宽 146，内部坐标纵向 235 → 实际高度，按左列尺寸缩放），
;; 右列是候选概率图 + 对话文本。几何量对齐 llm.scm 的同名常量。
(define VIS_X 0)                ; 框图区（左列）
(define VIS_Y 17)
(define VIS_W 148)
(define VIS_H 183)
(define DG_X 2)                 ; 框图内部坐标原点
(define DG_Y 19)
(define DGKX 1.0)               ; 框图内部坐标 → 屏幕坐标（x / y 分别缩放）
(define DGKY 0.8)
(define DGFS 12)                ; 框图标签字号（按方框高收缩）
(define CH_X 152)               ; 候选概率图左界
(define CH_PTR_Y 31)            ; 指针行（选中柱上方的小三角）
(define CH_BASE 71)             ; 柱基线
(define CH_MAXH 30)             ; 最高柱高
(define CH_LBL_STEP 12)         ; 词元文本行 → 百分数行的间距
(define CH_FPX 12)              ; 概率图标签字号（列太窄时比正文字号更小，免得百分数互相压字）
(define CH_LBL_Y 73)            ; 词元文本行
(define CH_PCT_Y 85)            ; 概率百分数行
(define TXT_Y_VIS 99)           ; 可视化开时文字列首行（概率图之下）

;; 模型选择页的行几何（预设表 7 行：25px/行，正好排得下 7 行 + 两行底部提示）
(define MROW_Y 30)
(define MROW_H 25)
(define MROW_Y0 1)              ; 行内首行文字（名称）相对行顶的偏移（两行字在行内垂直居中）
(define MROW_SH 25)             ; **实际**行高（放不下时退成单行/均分，见 draw_models）
(define MROW_DY1 1)             ; **实际**首行文字相对行顶的偏移（第二行 = 它 + 墨迹高）
(define MROW_TWO 1)             ; 1 = 行内画两行字（名称 + 路径）
(define MROW_TOP 0)             ; 首行可见下标（极端情形下裁行时用）
(define MROW_FIT 7)             ; 可见行数
(define MROW_FPX 12)            ; 列表字号（7 行装不下时先缩它，再退单行，最后才裁行）

;; ---------------------------------------------------------------- 运行参数

(define ST_MODEL 0)             ; 模型选择页
(define ST_CHAT 1)              ; 对话页

;; 生成长度：跑到**模型上下文长度**为止（= max_seq_len − 输入词元数），
;; 或模型自己给出结束词元（EOS）。不设人为的短上限。
(define ctx_limit 512)          ; 上下文上限（载入模型后取模型 max_seq_len）
;; 主循环节拍：可视化开启时**一相位一帧**（20ms ≈ 50 帧/秒，低于 60Hz 合成率，
;; 保证每个相位都真的被画出来、不跳帧——app/llm.scm 的同一取舍）；关闭时用 30ms 尽快推进
;;（生成时每拍跑一整步前向，节拍只影响空闲轮询与 UI 响应）。
(define TICK_VIS 20)
(define TICK_FAST 30)

;; ---------------------------------------------------------------- 模块状态

(define stage ST_MODEL)
(define dirty #t)               ; 需要重绘

;; 模型
;; 预设表（**本 App 的数据，不是本地库的白名单**）：逐项对齐 C 版鹦鹉笼 ui_llm.c 的
;; preset_model_configs——显示名 / 模型文件 / LoRA 文件 / 上下文长度 / 采样参数。
;; 一行 = (显示名 模型文件 LoRA文件 上下文 复读惩罚 温度 top_p top_k 思考)
;;   · 最后一列「思考」= 该模型是否有思考模式（Qwen3/Qwen3.5 这类可开/关思考的模型为 1，
;;     其余 0）。它随 (cdr 行) 作为配置第 8 项交给本地库（模型属性），用户在界面上再用
;;     状态条右端那枚「思考」开关决定本轮开/关（(Chat.set_thinking)）。
;;   · 文件路径与 (native Fs) **同一套规则**：相对业务资源根（桌面/WASM 上是
;;     /home/bd4sur/linglong/llm/*.bin，掌机上是 SD 卡 /llm/*.bin）；
;;   · 空串 = 不挂 LoRA（只有 Nano-56M-Neko 用 LoRA 微调）；
;;   · 模型文件不存在的行**不列出**（与 C 版菜单「白名单 + 存在性过滤」同一取舍）。
;;     浏览器目标未预载某个模型时它自然不出现，功能入口（配置）仍在，补上文件即可用。
;;   · 上下文长度 = KV-Cache 容量与生成长度上限。Nano 取模型的 block_size（512）；
;;     Qwen 模型的 block_size 是 40960，但 KV-Cache 按上下文线性增长
;;     （Qwen3-0.6B：28 层 × 1024 维 × 2(K,V) × 4B ≈ 224KB/词元，32768 上下文要 7GB），
;;     故与 C 版命令行（main_cli.c）取同一实用值 2048。
;; 加模型 / 调采样参数只需改这张表（C 侧零改动）。
(define model_defs
  (quote (
    ("Nano-168M"      "llm/nano-168m-q80.bin"     ""                            512  1.05 1.0  0.5   0   0)
    ("Nano-56M"       "llm/nano-56m-q80.bin"      ""                            512  1.05 1.0  0.5   0   0)
    ("Nano-56M-Neko"  "llm/nano-56m-base-q80.bin" "llm/nano-56m-lora-neko.bin"  512  1.05 1.0  0.5   0   0)
    ("Nano-168M-Q4KS" "llm/nano-168m-q4ks.bin"    ""                            512  1.05 1.0  0.5   0   0)
    ("Nano-56M-Q4KS"  "llm/nano-56m-q4ks.bin"     ""                            512  1.05 1.0  0.5   0   0)
    ("Qwen3-0.6B"     "llm/qwen3-0b6-q80.bin"     ""                            2048 1.0  0.6  0.95  20  1)
    ("Qwen3.5-0.8B"   "llm/qwen35-0b8.q80.bin"    ""                            2048 1.0  0.6  0.95  20  1)
  )))

;; 可用模型：模型文件确实存在的行（与上表同格式）
(define scan_models
  (lambda ()
    (define out (cdr '(0)))
    (define d (cdr '(0)))
    (define i 0)
    (while (< i (length model_defs)) {
      (set! d (get_item model_defs i))
      (if (Fs.exists (get_item d 1)) (push out d) #f)
      (set! i (+ i 1))
    })
    out))

(define models (cdr '(0)))      ; 可用模型（scan_models 的结果，启动时填充）
(define rescan_ms 0)            ; 上次重扫模型表的时间戳（模型页空表时的兜底轮询）
(define sel 0)                  ; 选中的模型下标
(define model_name "-")         ; 已载入模型的显示名
(define model_str "")           ; 页眉上的模型摘要
(define n_layer 0)
(define vocab_size 0)
(define ctx_max 0)              ; 模型 max_seq_len（(Chat.config) 第 10 项）
(define loading 0)              ; 1=正在载入（阻塞调用前置位，用于先画出提示）
;; 思考模式（Qwen3/Qwen3.5 这类可开/关思考的模型）：
;;   think_cap = 当前模型是否有思考模式（model_defs 最后一列，载入时取）
;;   think_on  = 用户开关（1 开 / 0 关），默认开（与 C 版 is_thinking_enabled 初值一致）
;; 切换只改本地库的会话参数（(Chat.set_thinking)），**下一轮 (Chat.begin) 才生效**。
(define think_cap 0)
(define think_on 1)

;; 对话（两条平行表：角色 1=用户 2=助手；文本）
(define c_role (cdr '(0)))
(define c_text (cdr '(0)))

;; 折行缓存（避免每帧重排整段对话）
(define ln_text (cdr '(0)))
(define ln_kind (cdr '(0)))     ; 1=用户标签 2=助手标签 3=用户正文 4=助手正文
(define ln_dirty 1)
(define scroll 0)               ; 距最新一行的上滚行数（0=看最新）

;; 生成
(define gen 0)                  ; 1=正在生成
(define gen_text "")            ; 本轮流式文本（(Chat.output)）
(define gen_tokens 0)
(define gen_tps 0)
(define state_code 0)           ; 最近一次 (Chat.step) 的返回值
(define pfill_pos 0)
(define pfill_tot 0)
(define prefill_ms 0)
(define gen_pick -1)
(define gen_pick_p 0.0)         ; 该词元在本步分布下的概率（(Chat.pick_prob)）
(define gen_msg "")             ; 状态条文案（非生成时）

;; 可视化
(define viz 0)                  ; 1=显示推理原理可视化（默认关闭：先把对话跑快；
                                ; 需要看推理过程时点页眉「可视化」）
(define top_texts (cdr '(0)))
(define top_probs (cdr '(0)))
(define top_ids (cdr '(0)))
(define obs_layer -1)             ; 当前观测层（框图/层条高亮用）
(define obs_phase 0)              ; 当前观测相位
;; 相位回放（引擎一步前向内部会经过上百个子步骤，本地库把这些子步骤记成轨迹，
;; App 每拍推进若干项、逐帧把"算到哪个部件"点出来——与 llm.scm 的「一相位一帧」同观感）
(define obs_ob #f)                 ; (Chat.obs) 的临时取值
(define anim_on 0)                ; 1=正在回放上一拍的轨迹
(define anim_i 0)                 ; 回放游标
(define anim_len 0)               ; 轨迹长度
(define anim_announced 0)         ; 本轮是否已打印过轨迹信息（诊断用）

;; 输入 / 触屏
(define tap_new #f)
(define tap_x 0)
(define tap_y 0)
(define drag_on 0)              ; 1=本次触摸序列处于拖拽滚动
(define drag_y0 0)
(define drag_scroll0 0)

;; 日志
(define LOG_PATH "data/llm_nano.log")

;; ---------------------------------------------------------------- 版面工具

(define min2 (lambda (a b) (if (< a b) a b)))
(define clampi (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

;; 设计 px → 屏幕 px（版面坐标一律取整：Gfx 的坐标是无符号整数）
(define sx (lambda (v) (Math.round (* (* 1.0 v) K))))

;; 字模度量（px → 行高 / 全角步进 / 墨迹高）；宿主答不上来时退回 12px 字模的常量，
;; 宁可版面退化也不要让 App 崩在启动路径上。
(define font_lh
  (lambda (px)
    (define fi (Gfx.font_info_px (Math.round px)))
    (if (list? fi) (max2 1 (Math.round (get_item fi 2))) 15)))

(define font_adv
  (lambda (px)
    (define fi (Gfx.font_info_px (Math.round px)))
    (if (list? fi) (max2 1 (Math.round (get_item fi 1))) 12)))

(define font_ink
  (lambda (px)
    (define gm (Gfx.glyph_metrics (+ 512 (Math.round px)) 20013))   ; 20013 = 「中」
    (if (list? gm)
        (max2 1 (Math.round (+ (get_item gm 1) (get_item gm 2))))
        (Math.round px))))

(define TWp (lambda (px s) (Gfx.text_width_px (Math.round px) s)))

;; 一行文本在 [y, y+h) 里垂直居中 → (Gfx.draw_text_px) 的 y（= 墨迹顶）
(define vcenter (lambda (y h px) (+ y (Math.floor (/ (- h (font_ink px)) 2)))))

;; 一行文本在 [x, x+w) 里水平居中（放不下时贴左缘，不再往左溢出）
(define hcenter (lambda (x w px s) (max2 x (+ x (Math.floor (/ (- w (TWp px s)) 2))))))

;; 在矩形里居中画一行字（按钮/开关标签统一走这里 → 横竖都居中）
(define text_box
  (lambda (s x y w h px r g b)
    (Gfx.draw_text_px px s (hcenter x w px s) (vcenter y h px) r g b)))

;; 字号收缩到字符串放得下（下限 8px；还是放不下就由 draw_text 自行溢出）
(define fit_px
  (lambda (s maxw px)
    (define p px)
    (while (and (> p 8) (> (TWp p s) maxw)) (set! p (- p 1)))
    p))

;; 字符串截到 maxw 像素宽（超出以 … 收尾）；放得下就原样返回（不分配）
(define fit_text
  (lambda (s px maxw)
    (define n (String.length s))
    (define i 1)
    (define out "")
    (define ell (TWp px "…"))
    (if (<= (TWp px s) maxw)
        s
        {
          (while (and (< i n) (<= (+ (TWp px (String.slice s 0 i)) ell) maxw))
            {
              (set! out (String.slice s 0 i))
              (set! i (+ i 1))
            })
          (String.concat out "…")
        })))

;; 按当前分辨率 + 字号重算全部版面几何。启动时调一次（字号与画布尺寸在 App 生命周期内
;; 不变：用户改字号要回设置页，本 App 结束、下次冷启动时才重算）。
(define layout_init
  (lambda ()
    (define kex 1.0)            ; EX 模块自己的缩放因子（它对 k<1 保底 1.0）
    (define cap 0)
    (define tw 0)
    (set! SW (max2 1 (Math.floor (Gfx.width))))
    (set! SH (max2 1 (Math.floor (Gfx.height))))
    (set! K (min2 (/ (* 1.0 SW) 320.0) (/ (* 1.0 SH) 240.0)))
    (set! kex (max2 1.0 K))

    ;; ---- 字号与字模度量 ----
    (set! FPX (clampi (Math.round (Gfx.font_role_px 1)) 8 48))
    (set! IHM (font_ink FPX))
    (set! LHP (font_lh FPX))
    (set! ADVF (font_adv FPX))
    (set! UH (max2 1 (Math.floor (/ ADVF 2))))
    (set! PAD (max2 2 (sx 4)))
    (set! G1 (max2 1 (sx 1)))
    (set! PADX (max2 2 (sx 4)))
    (set! LINE_H (max2 (sx 13) (+ IHM G1)))

    ;; ---- 页眉 ----
    ;; 高 = max(设计 16k, 一行字+上下留白, 「退出」按钮高)。第三项是 EX 模块自己的按钮
    ;; 高度 max(16k, 中号行高+2k)：页眉至少要和它一样高，否则 640x480 以上按钮会比页眉
    ;; 高出一截、压到对话区（基准 320x240 上原布局就是 16 对 17，按钮本就探出 1px）。
    (set! HEAD_H (max2 (sx 16)
                       (max2 (+ IHM (* 2 (sx 2)))
                             (+ LHP (Math.round (* 2.0 kex))))))
    (set! CONV_Y HEAD_H)
    (set! TITLE_X PAD)
    (set! TITLE_FPX (fit_px "电子鹦鹉" (max2 (sx 60) (Math.floor (* 0.34 SW))) FPX))
    (set! TITLE_Y (vcenter 0 HEAD_H TITLE_FPX))
    ;; 右上角「退出」按钮左缘（宽度公式与 app/lib/exit.scm 的 scale_geom 一致）
    (set! EXB_X (- SW (+ (max2 (Math.round (* 46.0 kex))
                               (+ (TWp FPX "退出") (Math.round (* 8.0 kex))))
                         (Math.round (* 4.0 kex)))))
    ;; 「可视化」开关：右缘贴「退出」按钮左侧，纵向在栏内居中
    (set! TOG_FPX (fit_px "可视化" (sx 60) FPX))
    (set! TOG_W (max2 (sx 46) (+ (TWp TOG_FPX "可视化") (* 2 PADX))))
    (set! TOG_H (max2 (sx 14) (+ IHM (* 2 G1))))
    (set! TOG_Y (max2 0 (Math.floor (/ (- HEAD_H TOG_H) 2))))
    (set! TOG_X (min2 (sx 194) (- (- EXB_X (sx 2)) TOG_W)))
    (if (< TOG_X PAD) (set! TOG_X PAD) #f)
    ;; 模型摘要：标题右侧到开关左缘之间的那段（放不下就截断成「…」）
    (set! MODEL_FPX FPX)
    (set! MODEL_X (+ TITLE_X (+ (TWp TITLE_FPX "电子鹦鹉") (sx 14))))
    (set! tw (- (- TOG_X (sx 2)) MODEL_X))
    (if (< tw (sx 16))
        {
          (set! tw (sx 16))
          (set! MODEL_X (max2 PAD (- (- TOG_X (sx 2)) tw)))
        }
        #f)
    (set! MODEL_W tw)
    (set! MODEL_Y (vcenter 0 HEAD_H MODEL_FPX))
    (set! MODEL_TW (max2 (sx 60) (- (- EXB_X (sx 2)) PAD)))

    ;; ---- 底栏（自下而上：状态条 → 输入框 → 预填充进度条 → 对话区下沿）----
    (set! STATUS_H (max2 (sx 14) (+ IHM (* 2 G1))))
    (set! STATUS_Y (- SH STATUS_H))
    (set! STATUS_TY (vcenter STATUS_Y STATUS_H FPX))
    (set! INPUT_H (max2 (sx 20) (+ IHM (* 2 (sx 4)))))
    (set! INPUT_Y (- (- STATUS_Y G1) INPUT_H))
    (set! INPUT_TY (vcenter INPUT_Y INPUT_H FPX))
    (set! PBAR_H (max2 2 (sx 3)))
    (set! PBAR_Y (- INPUT_Y (max2 2 (sx 4))))
    (set! CONV_BOT (- PBAR_Y G1))

    ;; ---- 输入框右侧「停止」按钮 / 状态条右端「思考」开关 ----
    (set! STOP_H (max2 (sx 16) (+ IHM (* 2 (sx 2)))))
    (set! STOP_W (max2 (sx 40) (+ (TWp FPX "停止") (* 2 PADX))))
    (set! STOP_X (- (- SW PAD) STOP_W))
    (set! THK_W (max2 (sx 42) (+ (TWp FPX "思考") (* 2 PADX))))
    (set! THK_H (max2 (sx 13) (+ IHM (* 2 G1))))
    (set! THK_X (- (- SW PAD) THK_W))
    (set! THK_Y (+ STATUS_Y (max2 0 (Math.floor (/ (- STATUS_H THK_H) 2)))))

    ;; ---- 对话区滚动条 ----
    (set! SB_W (max2 2 (sx 4)))
    (set! SB_X (- (- SW PAD) SB_W))

    ;; ---- 可视化：左列框图 + 右列概率图/对话 ----
    (set! VIS_X 0)
    (set! VIS_Y (+ CONV_Y G1))
    (set! VIS_W (min2 (sx 148) (Math.floor (* 0.62 SW))))
    (set! VIS_H (- CONV_BOT VIS_Y))
    (set! DG_X (sx 2))
    (set! DG_Y (+ VIS_Y (sx 2)))
    (set! DGKX (/ (* 1.0 VIS_W) 146.0))
    (set! DGKY (/ (* 1.0 (max2 8 (- VIS_H (sx 4)))) 235.0))
    ;; 框图标签字号：方框高放不下墨迹就逐档缩小（每档 1px，最多缩到 8px）
    (set! DGFS FPX)
    (set! cap (max2 1 (Math.round (* 14.0 DGKY))))          ; 方框高 = (dgh 14)
    (while (and (> DGFS 8) (> (font_ink DGFS) cap)) (set! DGFS (- DGFS 1)))
    ;; 概率图（右列上半）：贴着框图上沿往下排，纵向富余高度按比例给「柱区」
    (set! CH_X (min2 (- SW (sx 80)) (+ VIS_W (sx 4))))
    (set! CH_PTR_Y (+ VIS_Y (sx 14)))
    (set! CH_LBL_STEP (max2 (+ IHM G1) (sx 12)))
    (set! cap (max2 (sx 68) (+ (* 2 IHM) (+ CH_LBL_STEP (* 3 (sx 2))))))   ; 图表区总高
    (set! TXT_Y_VIS (+ CH_PTR_Y cap))
    ;; 概率图之下至少给对话文本留两行（字号特别大时把图表压扁，宁可柱矮也不能没正文）
    (if (> TXT_Y_VIS (- CONV_BOT (* 2 LINE_H)))
        (set! TXT_Y_VIS (- CONV_BOT (* 2 LINE_H)))
        #f)
    (set! CH_PCT_Y (- (- TXT_Y_VIS IHM) (sx 3)))
    (set! CH_LBL_Y (- CH_PCT_Y CH_LBL_STEP))
    (set! CH_BASE (- CH_LBL_Y (max2 G1 (sx 2))))
    (set! CH_MAXH (max2 (sx 4) (- CH_BASE (+ CH_PTR_Y (sx 10)))))
    ;; 概率图标签字号：按 6 列时的列宽收缩（「100%」是标签里最宽的一种）；
    ;; 列更窄时（采样词元不在 top-K 里 → 7 列）允许轻微重叠，不为极端情形拖累常规观感
    (set! CH_FPX (fit_px "100%" (max2 8 (- (Math.floor (/ (- (- SW (sx 2)) CH_X) 6)) (sx 2))) FPX))

    ;; ---- 模型选择页 ----
    ;; 一行两行字（名称 + 相对路径）：行高取 max(设计 25k, 两行字 + 上下留白)，两行字在
    ;; 行内**垂直居中**（小字号 + 大屏时行更高，不给行顶挤着、行底空一大条）。
    (set! cap (+ (max2 G1 (sx 1)) (* 2 IHM)))           ; 行内两行字的块高
    (set! MROW_H (max2 (sx 25) (+ cap (sx 2))))
    (set! MROW_Y0 (max2 0 (Math.floor (/ (- MROW_H cap) 2))))
    (set! MROW_Y (max2 (sx 30) (+ HEAD_H (sx 14))))

    ;; 「退出」按钮在页眉内垂直居中（EX 模块按栏高自己算几何）
    (EX.set_bar_h HEAD_H)
    (layout_diag)
    #t))

;; 版面诊断行：端到端回归据此核对几何（不写死基准坐标，见 tools/e2e/browser/probe_llm_nano_res.js）
(define ld_s "")

(define dlog
  (lambda (s)
    {
      (set! ld_s (String.concat ld_s (String.concat " " s)))
      #t
    }))

(define dkv
  (lambda (k v)
    (dlog (String.concat k (String.concat "=" (String.atom_to_string v))))))

(define layout_diag
  (lambda ()
    (set! ld_s (String.concat "[llm_nano] layout screen="
      (String.concat (String.atom_to_string SW)
      (String.concat "x" (String.atom_to_string SH)))))
    (dlog (String.concat "k=" (String.atom_to_string (Math.to_fixed K 4))))
    (dkv "lock" (if (Gfx.font_locked) 1 0))
    (dkv "font" FPX)
    (dkv "ink" IHM)
    (dkv "lh" LINE_H)
    (dkv "adv" ADVF)
    (dkv "uh" UH)
    (dkv "pad" PAD)
    (dkv "head" HEAD_H)
    (dkv "titlef" TITLE_FPX)
    (dkv "modx" MODEL_X)
    (dkv "modw" MODEL_W)
    (dkv "togx" TOG_X)
    (dkv "togy" TOG_Y)
    (dkv "togw" TOG_W)
    (dkv "togh" TOG_H)
    (dkv "convbot" CONV_BOT)
    (dkv "pbar" PBAR_Y)
    (dkv "pbarh" PBAR_H)
    (dkv "inp" INPUT_Y)
    (dkv "inph" INPUT_H)
    (dkv "staty" STATUS_Y)
    (dkv "stath" STATUS_H)
    (dkv "stopx" STOP_X)
    (dkv "stopw" STOP_W)
    (dkv "stoph" STOP_H)
    (dkv "thkx" THK_X)
    (dkv "thky" THK_Y)
    (dkv "thkw" THK_W)
    (dkv "thkh" THK_H)
    (dkv "sbx" SB_X)
    (dkv "sbw" SB_W)
    (dkv "visx" VIS_X)
    (dkv "visy" VIS_Y)
    (dkv "visw" VIS_W)
    (dkv "vish" VIS_H)
    (dkv "dgfs" DGFS)
    (dkv "chx" CH_X)
    (dkv "chptr" CH_PTR_Y)
    (dkv "chbase" CH_BASE)
    (dkv "chmaxh" CH_MAXH)
    (dkv "chlbl" CH_LBL_Y)
    (dkv "chpct" CH_PCT_Y)
    (dkv "chf" CH_FPX)
    (dkv "txtyv" TXT_Y_VIS)
    (dkv "mrowy" MROW_Y)
    (dkv "mrowh" MROW_H)
    (dkv "exbx" EXB_X)
    (dkv "convn" (conv_lines))
    (dkv "convw" (conv_units))
    (dlog (String.concat "dgkx=" (String.atom_to_string (Math.to_fixed DGKX 3))))
    (dlog (String.concat "dgky=" (String.atom_to_string (Math.to_fixed DGKY 3))))
    (log ld_s)
    #t))

;; ---------------------------------------------------------------- 小工具

(define log
  (lambda (s)
    {
      (display s)
      (newline)
    }))

(define logln                    ; 日志前缀统一（便于端到端测试断言）
  (lambda (s)
    (log (String.concat "[llm_nano] " s))))

(define max2
  (lambda (a b) (if (> a b) a b)))

;; 整数 → 字符串
(define i2s
  (lambda (v) (String.atom_to_string (Math.floor v))))

;; 一位小数（TPS 显示）
(define f1
  (lambda (v) (String.atom_to_string (Math.to_fixed v 1))))

(define in_rect
  (lambda (px py x y w h)
    (if (and (>= px x) (< px (+ x w)))
        (if (and (>= py y) (< py (+ y h))) 1 0)
        0)))

;; 对话区几何：可视化开时让出左列（框图）与右列上半（概率图），只占右列下半
(define conv_x
  (lambda () (if (== viz 1) CH_X PAD)))

(define conv_y0
  (lambda () (if (== viz 1) TXT_Y_VIS CONV_Y)))

;; 对话区可用宽度（**半角单位数**：按实测全角步进折算，右侧让给滚动条；
;; 折行器 TXT.wrap_lines 是按半角单位切的，故这里必须用单位数而不是像素）
(define conv_units
  (lambda () (max2 4 (Math.floor (/ (- (- SB_X (conv_x)) (sx 2)) UH)))))

(define conv_lines
  (lambda () (max2 1 (Math.floor (/ (- CONV_BOT (conv_y0)) LINE_H)))))

;; 折行：把 s 切成若干行追加进 ln_text/ln_kind。
;; 硬换行（'\n'）与软折行都在 app/lib/chat_text.scm 里做——模型输出里的换行符必须
;; 真的换行（12px 字模没有 '\n' 字形，整段直接 draw_text 会"什么也不画"）。
(define wrap_push
  (lambda (s kind maxu)
    (define ls (TXT.wrap_lines s maxu))
    (define n (length ls))
    (define i 0)
    (while (< i n) {
      (push ln_text (get_item ls i))
      (push ln_kind kind)
      (set! i (+ i 1))
    })
    #t))

;; 重建折行缓存（内容/宽度变化时才调用）
(define build_lines
  (lambda ()
    (define i 0)
    (define n (length c_text))
    (define mu (conv_units))
    (set! ln_text (cdr '(0)))
    (set! ln_kind (cdr '(0)))
    (while (< i n) {
      ;; 每条记录之前留一个空行（第一条除外），把相邻的问答隔开
      (if (> i 0)
          {
            (push ln_text "")
            (push ln_kind 0)
          }
          #f)
      (if (== (get_item c_role i) 1)
          {
            (push ln_text "我")
            (push ln_kind 1)
            (wrap_push (get_item c_text i) 3 mu)
          }
          {
            ;; 身份标题用**具体模型名**（如 Nano-56M），不是笼统的 "Nano"
            (push ln_text model_name)
            (push ln_kind 2)
            (wrap_push (get_item c_text i) 4 mu)
          })
      (set! i (+ i 1))
    })
    ;; 生成中的流式文本也排进来（它此刻还没落到对话表里）
    (if (== gen 1)
        {
          ;; 正在生成的这一条同样与上一条隔一个空行
          (if (> (length c_text) 0)
              {
                (push ln_text "")
                (push ln_kind 0)
              }
              #f)
          (push ln_text model_name)
          (push ln_kind 2)
          (if (String.equals gen_text "")
              {
                (push ln_text "…")
                (push ln_kind 4)
              }
              (wrap_push gen_text 4 mu))
        }
        #f)
    (set! ln_dirty 0)
    #t))

;; 对话行数
(define line_num
  (lambda ()
    (if (== ln_dirty 1) (build_lines) #f)
    (length ln_text)))

;; 折行缓存里"空行（记录分隔）"的条数——诊断用（端到端测试据此断言记录之间有间隔）
(define blank_num
  (lambda ()
    (define i 0)
    (define k 0)
    (while (< i (length ln_kind)) {
      (if (== (get_item ln_kind i) 0) (set! k (+ k 1)) #f)
      (set! i (+ i 1))
    })
    k))

;; ---------------------------------------------------------------- 绘制：公共件

(define draw_bar
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW HEAD_H 28 32 44)
      (Gfx.draw_text_px TITLE_FPX "电子鹦鹉" TITLE_X TITLE_Y 226 234 246)
      ;; 模型摘要：夹在标题与「可视化」开关之间，放不下就截断（不再越过开关）
      (Gfx.draw_text_px MODEL_FPX (fit_text model_str MODEL_FPX MODEL_W)
                        MODEL_X MODEL_Y 128 168 200)
    }))

;; 页眉右侧「可视化」开关
(define draw_toggle
  (lambda ()
    (if (== viz 1)
        {
          (Gfx.fill_rect TOG_X TOG_Y TOG_W TOG_H 36 92 150)
          (Gfx.draw_rect TOG_X TOG_Y TOG_W TOG_H 110 170 240)
          (text_box "可视化" TOG_X TOG_Y TOG_W TOG_H TOG_FPX 235 242 250)
        }
        {
          (Gfx.fill_rect TOG_X TOG_Y TOG_W TOG_H 44 46 58)
          (Gfx.draw_rect TOG_X TOG_Y TOG_W TOG_H 96 100 116)
          (text_box "可视化" TOG_X TOG_Y TOG_W TOG_H TOG_FPX 150 156 172)
        })))

;; 底栏输入框（生成中变成「状态 + 停止」）
(define draw_input
  (lambda ()
    (define bw (- SW (* PAD 2)))
    (define tx (+ PAD (max2 3 (sx 6))))          ; 框内文字左缘
    (define sy (+ INPUT_Y (max2 G1 (sx 2))))     ; 「停止」按钮上缘
    (define mw (- (- STOP_X (sx 4)) tx))         ; 左侧可用宽度（让出按钮）
    (if (== gen 1)
        {
          (Gfx.fill_rect PAD INPUT_Y bw INPUT_H 40 30 34)
          (Gfx.draw_rect PAD INPUT_Y bw INPUT_H 150 90 90)
          (Gfx.draw_text_px FPX
                           (fit_text (String.concat "生成中… "
                                     (String.concat (i2s gen_tokens) " 词元")) FPX mw)
                           tx INPUT_TY 230 170 150)
          (Gfx.fill_rect STOP_X sy STOP_W STOP_H 180 60 60)
          (Gfx.draw_rect STOP_X sy STOP_W STOP_H 250 130 120)
          (text_box "停止" STOP_X sy STOP_W STOP_H FPX 250 235 230)
        }
        {
          (Gfx.fill_rect PAD INPUT_Y bw INPUT_H 34 38 50)
          (Gfx.draw_rect PAD INPUT_Y bw INPUT_H 86 96 122)
          (Gfx.draw_text_px FPX (fit_text "点这里输入消息…" FPX (- mw (sx 40)))
                           tx INPUT_TY 132 140 158)
          (Gfx.draw_text_px FPX "Enter" (- (- SB_X (sx 4)) (TWp FPX "Enter"))
                           INPUT_TY 96 104 124)
        })))

;; 底栏状态条：预填充进度 / TPS / 提示
(define draw_status
  (lambda ()
    (define txt "")
    ;; 右侧让出「思考」开关（只有思考模型才画那枚开关，但一律预留宽度：
    ;; 状态条文案随字号变长，留白比“有时压到按钮上”划算）
    (define smw (- (- THK_X (sx 2)) PAD))
    (if (< smw (* 8 UH)) (set! smw (- (- SW PAD) PAD)) #f)
    (Gfx.fill_rect 0 STATUS_Y SW STATUS_H 16 18 24)
    (cond ((== gen 1)
           (if (< pfill_pos pfill_tot)
               {
                 (set! txt (String.concat "预填充 " (i2s pfill_pos)))
                 (set! txt (String.concat txt "/"))
                 (set! txt (String.concat txt (i2s pfill_tot)))
                 (set! txt (String.concat txt " 词元 · "))
                 (set! txt (String.concat txt (f1 (/ prefill_ms 1000.0))))
                 (set! txt (String.concat txt "s"))
                 ;; 可视化开启时预填充也逐相位回放（慢），这里明示一下，免得以为卡住
                 (if (== viz 1)
                     (set! txt (String.concat txt " · 逐相位回放"))
                     #f)
                 (Gfx.draw_text_px FPX (fit_text txt FPX smw) PAD STATUS_TY 130 200 240)
               }
               {
                 (set! txt (String.concat "生成 " (i2s gen_tokens)))
                 (set! txt (String.concat txt " 词元 · "))
                 (set! txt (String.concat txt (f1 gen_tps)))
                 (set! txt (String.concat txt " 词/秒"))
                 ;; 相位名（与 llm.scm 的状态行同义：正在算哪一步）
                 (if (== viz 1)
                     {
                       (set! txt (String.concat txt " · "))
                       (set! txt (String.concat txt (ph_name obs_phase)))
                       (set! txt (String.concat txt " "))
                       (set! txt (String.concat txt (i2s (+ obs_layer 1))))
                     }
                     {
                       (set! txt (String.concat txt " · 上下文 "))
                       (set! txt (String.concat txt (i2s pfill_pos)))
                       (set! txt (String.concat txt "/"))
                       (set! txt (String.concat txt (i2s ctx_limit)))
                     })
                 (Gfx.draw_text_px FPX (fit_text txt FPX smw) PAD STATUS_TY 140 220 170)
               }))
          (else
           (Gfx.draw_text_px FPX (fit_text gen_msg FPX smw) PAD STATUS_TY 132 140 156)))))

;; 状态条右端的「思考」开关（仅对有思考模式的模型绘制）
;;   开关只改本地库的会话参数，**下一轮才生效**；生成中点击不响应（见 chat_tap）。
;;   样式与页眉「可视化」开关同一套视觉语言（开=蓝底蓝框、关=深灰底灰框），
;;   用不透明底色画，保证状态条正文再长也不会与按钮叠字。
(define draw_think_toggle
  (lambda ()
    (if (== think_cap 1)
        (if (== think_on 1)
            {
              (Gfx.fill_rect THK_X THK_Y THK_W THK_H 36 92 150)
              (Gfx.draw_rect THK_X THK_Y THK_W THK_H 110 170 240)
              (text_box "思考" THK_X THK_Y THK_W THK_H FPX 235 242 250)
            }
            {
              (Gfx.fill_rect THK_X THK_Y THK_W THK_H 44 46 58)
              (Gfx.draw_rect THK_X THK_Y THK_W THK_H 96 100 116)
              (text_box "思考" THK_X THK_Y THK_W THK_H FPX 150 156 172)
            })
        #f)))

;; 预填充进度条（输入框上方 3px）
(define draw_pbar
  (lambda ()
    (define w 0)
    (define frac 0.0)
    (if (== gen 1)
        (if (> pfill_tot 0)
            (if (< pfill_pos pfill_tot)
                {
                  (Gfx.fill_rect PAD PBAR_Y (- SW (* PAD 2)) PBAR_H 40 46 60)
                  (set! frac (/ pfill_pos (* 1.0 pfill_tot)))
                  (set! w (Math.floor (* frac (- SW (* PAD 2)))))
                  (if (> w 1) (Gfx.fill_rect PAD PBAR_Y w PBAR_H 90 180 250) #f)
                }
                #f)
            #f)
        #f)))

;; ---------------------------------------------------------------- 绘制：对话区

(define draw_conv_line
  (lambda (s kind x y)
    (cond ((== kind 1) (Gfx.draw_text_px FPX s x y 110 170 250))
          ((== kind 2) (Gfx.draw_text_px FPX s x y 110 226 160))
          ((== kind 3) (Gfx.draw_text_px FPX s x y 230 236 244))   ; 用户正文
          ((== kind 0) #f)                                  ; 空行（记录分隔）
          ;; 助手正文：与用户正文同色（略偏蓝的亮灰，避免纯白对比度过高）；
          ;; 「谁在说」由上方绿色/蓝色的身份标题区分，不靠正文颜色
          (else        (Gfx.draw_text_px FPX s x y 230 236 244)))))

;; 对话区滚动条：滑块长度 ∝ 可视行/总行，位置 ∝ 当前滚动；内容或滚动一变就重画
;; （draw_conv 每帧都按最新的 (line_num) 与 scroll 计算，因此随生成/滚动即时刷新）
(define draw_conv_scrollbar
  (lambda ()
    (define n (line_num))
    (define vis (conv_lines))
    (define y0 (conv_y0))
    (define track (- CONV_BOT y0))
    (define maxs (- n vis))
    (define th 0)
    (define ty 0)
    (define frac 0.0)
    (if (> n vis)
        {
          ;; 轨道
          (Gfx.fill_rect SB_X y0 SB_W track 38 42 54)
          ;; 滑块（太短时保底 8 设计 px，保证可点可见）
          (set! th (Math.floor (/ (* track vis) (+ n 0.0))))
          (if (< th (max2 8 (sx 8))) (set! th (max2 8 (sx 8))) #f)
          (if (> th track) (set! th track) #f)
          ;; scroll=0 看最新 → 滑块贴底；scroll=maxs 看最早 → 滑块贴顶
          (set! frac (/ (- maxs scroll) (* 1.0 maxs)))
          (if (< frac 0.0) (set! frac 0.0) #f)
          (if (> frac 1.0) (set! frac 1.0) #f)
          (set! ty (+ y0 (Math.floor (* (- track th) frac))))
          (Gfx.fill_rect SB_X ty SB_W th 122 134 154)
          (Gfx.draw_rect SB_X ty SB_W th 150 164 186)
        }
        #f)))

(define draw_conv
  (lambda ()
    (define n (line_num))
    (define vis (conv_lines))
    (define from 0)
    (define i 0)
    (define y (conv_y0))
    (define x (conv_x))
    (define cw (- (- SB_X x) (sx 2)))       ; 对话文本可用宽（右缘让给滚动条）
    (define eh (max2 LINE_H (max2 (sx 16) (+ (sx 8) G1))))   ; 空屏提示行距
    ;; 滚动的合法范围：0（最新）…n-vis（最旧）
    (if (> scroll (- n vis)) (set! scroll (max2 0 (- n vis))) #f)
    (if (< scroll 0) (set! scroll 0) #f)
    (if (> n vis) (set! from (- (- n vis) scroll)) (set! from 0))
    (if (== n 0)
        {
          (Gfx.draw_text_px FPX (fit_text "点下面的输入框" FPX cw) x (+ (conv_y0) (sx 8)) 140 150 168)
          (Gfx.draw_text_px FPX (fit_text "用软键盘拼音输入" FPX cw) x (+ (conv_y0) (+ (sx 8) eh)) 140 150 168)
          (Gfx.draw_text_px FPX (fit_text "提交后逐词元流式作答" FPX cw) x (+ (conv_y0) (+ (sx 8) (* 2 eh))) 140 150 168)
          (Gfx.draw_text_px FPX (fit_text "右上「可视化」开关" FPX cw) x (+ (conv_y0) (+ (sx 8) (* 3 eh))) 120 140 160)
        }
        {
          (set! i from)
          (while (and (< i n) (< y (+ CONV_BOT (- LINE_H (max2 2 (sx 2)))))) {
            (draw_conv_line (get_item ln_text i) (get_item ln_kind i) x y)
            (set! y (+ y LINE_H))
            (set! i (+ i 1))
          })
          ;; 还有更多旧消息时给一个提示（列首小三角）
          (if (> from 0)
              (Gfx.draw_text_px FPX "^" (- SB_X (TWp FPX "^")) (+ (conv_y0) G1) 120 150 190)
              #f)
        })
    (draw_conv_scrollbar)))

;; ---------------------------------------------------------------- 绘制：可视化
;;
;; 本段**逐行移植 app/llm.scm 场景 2**（模型框图 dg_* / vis_draw + 候选概率图
;; draw_prob_chart / draw_pointer + 层条 dg_layers + 相位名 ph_name），只把坐标原点
;; 换成本 App 的 VIS_X/VIS_Y/CH_*，以及数据来源从"纯 Scheme 前向"换成本地库
;; (Chat.obs)/(Chat.top_*)/(Chat.info) 给出的状态。样式（配色、方框/圆/连线拓扑、
;; 4/5 纵向压缩、层条位置、柱状图配色与指针三角形）与 llm.scm 完全一致。
;;
;; 上游 ui_llm.c 的 ui_app_llm_model_diagram_draw 在推理过程中反复重画：
;;   ①左侧是 Nano 变换块的结构框图（残差 ×2、Attn Norm、Q/K/V、RoPE、Q*K、
;;     Mask→softmax→A*V、O、FFN Norm、W1/W3/SiLU、⊗、W2），②中间一列层条（当前层青色），
;;   ③右侧 top-6 候选词元。相位（NANO_LLM_PHASE_*）命中哪个部件就把哪个部件点亮成绿色。

;; 相位编号（infer.h 的 NANO_LLM_PHASE_*）
(define PH_EMBED 1)
(define PH_ATTN_NORM 2)
(define PH_QKV 3)
(define PH_QK_ROPE 4)
(define PH_MHA 5)
(define PH_O 6)
(define PH_FFN_NORM 7)
(define PH_W1W3 8)
(define PH_W2 9)
(define PH_FINAL_NORM 10)
(define PH_CLASSIFY 11)
(define PH_SAMPLE 12)

;; 框图内部坐标 → 屏幕坐标（x / y 分别缩放：宽度跟左列走，高度跟左列高走）
(define dgx (lambda (dx) (+ DG_X (Math.round (* (* 1.0 dx) DGKX)))))
(define dgy (lambda (dy) (+ DG_Y (Math.round (* (* 1.0 dy) DGKY)))))
(define dgw (lambda (w) (max2 1 (Math.round (* (* 1.0 w) DGKX)))))
(define dgh (lambda (h) (max2 1 (Math.round (* (* 1.0 h) DGKY)))))

(define dg_line
  (lambda (ax ay bx by r g b)
    (Gfx.draw_line (dgx ax) (dgy ay) (dgx bx) (dgy by) r g b)))

;; 30x14 的方框（内含 12px 文字居中）；active=当前相位命中 → 绿色填充 + 白字
(define dg_box
  (lambda (dx dy label phase)
    (define x (dgx dx))
    (define y (dgy dy))
    (define bw (dgw 30))
    (define hh (dgh 14))
    (define active (== obs_phase phase))
    (if active
        {
          (Gfx.fill_rect x y bw hh 0 150 60)
          (Gfx.draw_rect x y bw hh 130 255 150)
        }
        {
          (Gfx.fill_rect x y bw hh 48 50 62)
          (Gfx.draw_rect x y bw hh 86 90 104)
        })
    (Gfx.draw_text_px DGFS label (hcenter x bw DGFS label) (vcenter y hh DGFS)
                      (if active 255 255 255) (if active 255 255 255) 255)))

;; 圆 + 叉（⊗：Hadamard / Q*K / A*V）
(define dg_circle
  (lambda (cx cy phase)
    (define active (== obs_phase phase))
    (define x (dgx cx))
    (define y (dgy cy))
    (define r (max2 2 (dgw 6)))
    (define off (max2 1 (- r 2)))
    (if active
        (Gfx.fill_circle x y r 0 150 60)
        (Gfx.fill_circle x y r 48 50 62))
    (Gfx.draw_line (- x off) (- y off) (+ x off) (+ y off) 20 22 30)
    (Gfx.draw_line (+ x off) (- y off) (- x off) (+ y off) 20 22 30)))

;; 层条（n_layer + 2：顶层=分类器，底层=embedding；当前层青色）
(define dg_layers
  (lambda ()
    (define n (+ n_layer 2))
    (define span (- (dgy 178) (dgy 0)))
    (define lh (Math.floor (/ span (* 2 n))))
    (define dy (Math.floor (/ (- span lh) (- n 1))))
    (define y (dgy 0))
    (define ll (- n 1))
    (define cxx (dgx 125))            ; 小方块的水平中心
    (define bx (dgx 120))             ; 小方块左缘
    (define bw (dgw 10))
    ;; 脊线：一条竖线把各层小方块串起来（方块随后画在线上，缝隙处就露出这段直线）
    (Gfx.draw_line cxx (dgy 0) cxx (+ (dgy 0) (+ (* dy (- n 1)) lh)) 104 108 126)
    (while (> ll -1) {
      (if (or (and (== obs_layer -1) (== ll 0))
              (and (== obs_layer n_layer) (== ll (- n 1)))
              (== ll (+ obs_layer 1)))
          {
            (Gfx.fill_rect bx y bw lh 0 220 220)
          }
          (Gfx.fill_rect bx y bw lh 48 50 62))
      (set! y (+ y dy))
      (set! ll (- ll 1))
    })))

;; 相位名（状态行用）
(define ph_name
  (lambda (p)
    (cond ((== p PH_EMBED) "embed")
          ((== p PH_ATTN_NORM) "attn norm")
          ((== p PH_QKV) "q/k/v")
          ((== p PH_QK_ROPE) "rope")
          ((== p PH_MHA) "attn")
          ((== p PH_O) "wo")
          ((== p PH_FFN_NORM) "ffn norm")
          ((== p PH_W1W3) "w1/w3")
          ((== p PH_W2) "w2")
          ((== p PH_FINAL_NORM) "final norm")
          ((== p PH_CLASSIFY) "classify")
          ((== p PH_SAMPLE) "sample")
          (else ""))))

;; 画整张框图（先清左列）
(define vis_draw
  (lambda ()
    (Gfx.fill_rect VIS_X VIS_Y VIS_W VIS_H 14 16 22)
    ;; ---- 连线（自下而上：Attn Norm → QKV → RoPE → Q*K → A*V → O → Norm → W1/W3 → ⊗ → W2）----
    (dg_line 55 14 55 50 150 150 150)
    (dg_line 15 50 95 50 150 150 150)
    (dg_line 15 79 95 79 150 150 150)
    (dg_line 15 50 15 79 150 150 150)
    (dg_line 95 50 95 79 150 150 150)
    (dg_line 55 79 55 133 150 150 150)
    (dg_line 35 133 95 133 150 150 150)
    (dg_line 35 133 35 160 150 150 150)
    (dg_line 95 133 95 203 150 150 150)
    (dg_line 15 160 55 160 150 150 150)
    (dg_line 15 203 15 160 150 150 150)
    (dg_line 55 160 55 227 150 150 150)
    (dg_line 15 203 95 203 150 150 150)
    ;; 残差支路（X1 / X2）
    (dg_line 36 103 55 103 150 150 150)
    (Gfx.draw_text_px DGFS "X1" (dgx 22)
                      (vcenter (- (dgy 103) (max2 1 (sx 6))) (dgh 14) DGFS) 150 150 150)
    (dg_line 36 20 55 20 150 150 150)
    (Gfx.draw_text_px DGFS "X2" (dgx 22)
                      (vcenter (- (dgy 20) (max2 1 (sx 6))) (dgh 14) DGFS) 150 150 150)
    ;; ---- 部件 ----
    (dg_box 40 25 "W2" PH_W2)
    (dg_circle 55 50 PH_W2)              ; FFN 的 ⊗（与 W2 同相位，同上游）
    (dg_box 0 61 "W1" PH_W1W3)
    (dg_box 80 43 "SiLU" PH_W1W3)
    (dg_box 80 61 "W3" PH_W1W3)
    (dg_box 40 83 "Norm" PH_FFN_NORM)
    (dg_box 40 109 "O" PH_O)
    ;; Mask（12x12 小方块 + 斜线）与 A*V / Q*K
    (if (== obs_phase PH_MHA)
        {
          (Gfx.fill_rect (dgx 29) (dgy 138) (dgw 12) (dgh 12) 0 150 60)
        }
        {
          (Gfx.fill_rect (dgx 29) (dgy 138) (dgw 12) (dgh 12) 48 50 62)
        })
    (Gfx.draw_line (dgx 29) (dgy 138) (+ (dgx 29) (dgw 11)) (+ (dgy 138) (dgh 12)) 20 22 30)
    (dg_circle 55 133 PH_MHA)            ; A*V
    (dg_circle 35 160 PH_MHA)            ; Q*K
    (dg_box 0 168 "RoPE" PH_QK_ROPE)
    (dg_box 40 168 "RoPE" PH_QK_ROPE)
    (dg_box 0 185 "Q" PH_QKV)
    (dg_box 40 185 "K" PH_QKV)
    (dg_box 80 185 "V" PH_QKV)
    (dg_box 40 207 "Norm" PH_ATTN_NORM)  ; Attn Norm（数据入口）
    ;; ---- 层条 ----
    (dg_layers)
    #t))

;; 指针（选中柱上方的小三角，逐行加宽的橙色横条）；尺寸随 K 缩放
(define draw_pointer
  (lambda (cx ytop)
    (define w (max2 3 (sx 9)))
    (define h (max2 1 (sx 2)))
    (Gfx.fill_rect (- cx (sx 4)) ytop w h 255 170 60)
    (Gfx.fill_rect (- cx (sx 3)) (+ ytop h) (- w (* 2 (sx 1))) h 255 170 60)
    (Gfx.fill_rect (- cx (sx 2)) (+ ytop (* 2 h)) (- w (* 4 (sx 1))) h 255 170 60)
    (Gfx.fill_rect (- cx (sx 1)) (+ ytop (* 3 h)) (- w (* 6 (sx 1))) h 255 170 60)
    (Gfx.fill_rect cx (+ ytop (* 4 h)) (max2 1 (sx 1)) h 255 170 60)
    #t))

;; 本次采样的词元是否已在 top-K 里
(define in_obs_ids
  (lambda (id)
    (define i 0)
    (define hit #f)
    (while (< i (length top_ids)) {
      (if (== (get_item top_ids i) id) (set! hit #t) #f)
      (set! i (+ i 1))
    })
    hit))

;; 候选词元采样概率柱状图（样式与 app/llm.scm 的 draw_prob_chart 一致）
(define draw_prob_chart
  (lambda ()
    (define n (length top_probs))
    (define m 0)
    (define colw 0)
    (define bw 0)
    (define pmax 0.000001)
    (define i 0)
    (define p 0.0)
    (define h 0)
    (define x 0)
    (define cx 0)
    (define id 0)
    (define s "")
    (define sel #f)
    (define pct 0)
    (define extra #f)
    (define xo 0)
    ;; 采样选中的词元有可能不在 top-K 里（核采样从截断后的全词表抽），那时追加一列把它
    ;; 画出来，这样"指针"永远指着本次真正选中的那个词元，图与事实一致。
    (set! extra (if (> gen_pick -1) (not (in_obs_ids gen_pick)) #f))
    (Gfx.fill_rect CH_X CH_PTR_Y (- SW CH_X) (- (+ CH_PCT_Y (+ IHM (sx 4))) CH_PTR_Y) 14 16 22)
    (cond ((== n 0)
           (Gfx.draw_text_px FPX
                             (fit_text "候选概率：等待分类…" FPX (- (- SW CH_X) (sx 6)))
                             CH_X (vcenter CH_PTR_Y (sx 14) FPX) 120 130 140))
          (else
           {
             (set! m (if extra (+ n 1) n))
             (set! colw (max2 1 (Math.floor (/ (- (- SW (sx 2)) CH_X) m))))
             (set! bw (if (> colw (sx 14)) (- colw (sx 8)) (max2 2 (sx 6))))
             ;; 柱在列内水平居中
             (set! xo (max2 0 (Math.floor (/ (- colw bw) 2))))
             ;; 归一化用的最大概率
             (set! i 0)
             (while (< i n) {
               (set! p (get_item top_probs i))
               (if (> p pmax) (set! pmax p) #f)
               (set! i (+ i 1))
             })
             (if extra (if (> gen_pick_p pmax) (set! pmax gen_pick_p) #f) #f)
             (set! i 0)
             (while (< i m) {
               (if (if extra (== i n) #f)
                   {
                     (set! id gen_pick)
                     (set! p gen_pick_p)
                     (set! s (Chat.token_text gen_pick))
                     (set! sel #t)
                   }
                   {
                     (set! id (get_item top_ids i))
                     (set! p (get_item top_probs i))
                     (set! s (get_item top_texts i))
                     (set! sel (== id gen_pick))
                   })
               (if (> (TXT.units s) 2) (set! s (String.slice s 0 1)) #f)
               (set! x (+ CH_X (* i colw)))
               (set! cx (+ x (Math.floor (/ colw 2))))
               (set! h (Math.floor (* (/ p pmax) CH_MAXH)))
               (if (< h (max2 2 (sx 2))) (set! h (max2 2 (sx 2))) #f)
               (if sel
                   {
                     (Gfx.fill_rect (+ x xo) (- CH_BASE h) bw h 255 170 60)
                     (draw_pointer cx (+ CH_PTR_Y G1))
                   }
                   (Gfx.fill_rect (+ x xo) (- CH_BASE h) bw h 72 128 208))
               (Gfx.draw_text_px CH_FPX s (- cx (Math.floor (/ (TWp CH_FPX s) 2))) CH_LBL_Y
                                (if sel 255 240 170) (if sel 220 240 190) (if sel 120 160 230))
               (set! pct (Math.floor (* 100 p)))
               (set! s (String.concat (i2s pct) "%"))
               (Gfx.draw_text_px CH_FPX s (- cx (Math.floor (/ (TWp CH_FPX s) 2))) CH_PCT_Y
                                (if sel 255 170 60) (if sel 170 170 60) (if sel 60 60 60))
               (set! i (+ i 1))
             })
           }))))

;; 可视化整体：左列框图（含层条）+ 右列候选概率图
(define draw_viz
  (lambda ()
    (vis_draw)
    (draw_prob_chart)
    #t))

;; ---------------------------------------------------------------- 绘制：整屏

(define draw_chat
  (lambda ()
    (Gfx.fill_rect 0 0 SW SH 14 16 22)
    (draw_bar)
    (if (== viz 1)
        (draw_viz)
        #f)
    (draw_conv)
    (draw_pbar)
    (draw_input)
    (draw_status)
    (draw_think_toggle)
    ;; 页眉控件最后画：右栏底板会盖住页眉右侧，顺序反了开关就"消失"
    (draw_toggle)
    (EX.draw_button)
    (Gfx.refresh)
    (set! dirty #f)))

;; 模型选择页
;;   列出 model_defs 中**模型文件确实存在**的行（名称 + 相对路径）；行高优先用设计行高
;;   MROW_H。预设表有 7 行，而字号一大行就高 —— 为了让**每一行都能看到、都能点到**：
;;   ① 装不下时退成单行（只画名称）；② 还装不下就按可用高度均分（不低于墨迹高 + 1）；
;;   ③ 极端情形才裁行，窗口跟着选中行走（MROW_TOP）。
;;   采样参数不占版面（太密），改在载入日志里打印，排查时看 [chat] 行即可。
(define draw_models
  (lambda ()
    (define n (length models))
    (define i 0)
    (define y MROW_Y)
    (define m (cdr '(0)))
    (define tw (- SW (* PAD 2)))            ; 行宽
    (define tx (+ PAD (max2 3 (sx 8))))      ; 行内文字左缘
    (define fw (- (- SW PAD) PAD))           ; 底部提示可用宽
    (define fy 0)
    (define avail 0)
    (Gfx.fill_rect 0 0 SW SH 14 16 22)
    (Gfx.fill_rect 0 0 SW HEAD_H 28 32 44)
    (Gfx.draw_text_px (fit_px "电子鹦鹉 · 选择模型" MODEL_TW FPX) "电子鹦鹉 · 选择模型"
                      PAD (vcenter 0 HEAD_H FPX) 226 234 246)
    (if (== loading 1)
        {
          (Gfx.draw_text_px FPX (fit_text "正在载入模型…（解析权重 + 分配 KV-Cache）" FPX fw)
                           PAD (sx 60) 240 210 130)
          (Gfx.draw_text_px FPX (fit_text "Nano 模型约 1~3 秒；Qwen 模型需数十秒" FPX fw)
                           PAD (sx 80) 160 170 190)
          (Gfx.draw_text_px FPX (fit_text "请稍候，界面会短时冻结" FPX fw)
                           PAD (sx 96) 160 170 190)
        }
        (if (== n 0)
            {
              (Gfx.draw_text_px FPX (fit_text "未找到本地模型" FPX fw) PAD (sx 40) 250 170 130)
              (Gfx.draw_text_px FPX (fit_text "浏览器目标：请在页面「资源」面板" FPX fw)
                               PAD (sx 64) 150 200 235)
              (Gfx.draw_text_px FPX (fit_text "预载 llm/ 目录下的模型文件" FPX fw)
                               PAD (sx 80) 150 200 235)
              (Gfx.draw_text_px FPX (fit_text "（nano-56m-q80.bin 等）" FPX fw)
                               PAD (sx 96) 130 150 172)
              (Gfx.draw_text_px FPX (fit_text "掌机：把模型放进 llm/ 目录" FPX fw)
                               PAD (sx 120) 150 200 235)
            }
            {
              ;; ---- 行几何：先估可用高度（留出两行底部提示），再按①→②→③→④退化 ----
              ;;   ① 设计行高（两行字：名称 + 路径）装得下 → 就用它；
              ;;   ② 装不下 → 退成单行（只画名称）；
              ;;   ③ 还装不下 → 缩**列表字号**（比正文字号小一档，下限 8px）；
              ;;   ④ 极端情形才按可用高度均分、必要时裁行（窗口跟随选中行）。
              ;;   七行预设表在「小屏 + 大字号」下靠 ③ 就能全装下，用户不必滚动（本页本来没有滚动）。
              (set! avail (max2 8 (- (- (- SH MROW_Y) (* 2 LINE_H)) (sx 6))))
              (set! MROW_SH MROW_H)
              (set! MROW_TWO 1)
              (set! MROW_FPX FPX)
              (set! MROW_DY1 MROW_Y0)
              (if (> (* n MROW_SH) avail)
                  {
                    (set! MROW_TWO 0)
                    (set! MROW_SH (+ IHM (* 2 (sx 2))))
                    (set! MROW_DY1 (max2 0 (Math.floor (/ (- MROW_SH IHM) 2))))
                  }
                  #f)
              (if (> (* n MROW_SH) avail)
                  {
                    (while (and (> MROW_FPX 8)
                                (> (* n (+ (font_ink MROW_FPX) (* 2 (sx 2)))) avail))
                      (set! MROW_FPX (- MROW_FPX 1)))
                    (set! MROW_SH (+ (font_ink MROW_FPX) (* 2 (sx 2))))
                    (set! MROW_DY1 (max2 0 (Math.floor (/ (- MROW_SH (font_ink MROW_FPX)) 2))))
                  }
                  #f)
              (if (> (* n MROW_SH) avail)
                  {
                    (set! MROW_SH (max2 (+ (font_ink MROW_FPX) G1) (Math.floor (/ avail n))))
                    (set! MROW_DY1 (max2 0 (Math.floor (/ (- MROW_SH (font_ink MROW_FPX)) 2))))
                  }
                  #f)
              (set! MROW_FIT n)
              (if (> (* n MROW_SH) avail)
                  (set! MROW_FIT (max2 1 (Math.floor (/ avail MROW_SH))))
                  #f)
              ;; 窗口跟着选中行走（只在③真的裁了行时才有意义）
              (set! MROW_TOP 0)
              (if (>= sel MROW_FIT) (set! MROW_TOP (- (+ sel 1) MROW_FIT)) #f)
              (while (< i n) {
                (if (and (>= i MROW_TOP) (< i (+ MROW_TOP MROW_FIT)))
                    {
                      (set! m (get_item models i))
                      (if (== i sel)
                          {
                            (Gfx.fill_rect PAD y tw MROW_SH 34 84 140)
                            (Gfx.draw_rect PAD y tw MROW_SH 110 180 250)
                          }
                          {
                            (Gfx.fill_rect PAD y tw MROW_SH 34 38 50)
                            (Gfx.draw_rect PAD y tw MROW_SH 80 86 104)
                          })
                      (Gfx.draw_text_px MROW_FPX (fit_text (get_item m 0) MROW_FPX (- tw (- tx PAD)))
                                        tx (+ y MROW_DY1) 232 238 248)
                      (if (== MROW_TWO 1)
                          (Gfx.draw_text_px MROW_FPX (fit_text (get_item m 1) MROW_FPX (- tw (- tx PAD)))
                                            tx (+ y (+ MROW_DY1 (font_ink MROW_FPX))) 130 150 172)
                          #f)
                      (set! y (+ y MROW_SH))
                    }
                    #f)
                (set! i (+ i 1))
              })
              ;; 两行底部提示：行距按字号行高走（不再写死 3/17）
              (set! fy (+ y (sx 3)))
              (Gfx.draw_text_px FPX (fit_text "点一行载入模型（载入后进入对话）" FPX fw)
                                PAD fy 140 150 168)
              (set! fy (+ fy (+ LINE_H G1)))
              ;; 第二行：默认是来源说明；有提示（如「已卸载模型」）时让位给提示
              (if (String.equals gen_msg "")
                  (Gfx.draw_text_px FPX (fit_text "推理：C 语言端侧引擎 · 界面：灵机 Scheme" FPX fw)
                                    PAD fy 110 130 150)
                  (Gfx.draw_text_px FPX (fit_text gen_msg FPX fw) PAD fy 250 170 120))
            }))
    (EX.draw_button)
    (Gfx.refresh)
    (set! dirty #f)))

(define draw_frame
  (lambda ()
    (if (== stage ST_CHAT) (draw_chat) (draw_models))))

;; ---------------------------------------------------------------- 引擎与对话逻辑

;; 记录一条消息（角色 1=用户 2=助手）
(define push_msg
  (lambda (role txt)
    {
      (push c_role role)
      (push c_text txt)
      (set! ln_dirty 1)
      (set! scroll 0)
    }))

;; 载入模型（阻塞）：先画提示帧，再调 (Chat.load 配置)
;;   配置行的后 7 项就是要交给本地库的全部参数（(cdr 行)），见 model_defs 的说明；
;;   模型文件/LoRA 缺失时本地库返回 -1 并**不进加载器**（load_llm 失败会退出进程）。
(define load_model
  (lambda (idx)
    (define r 0)
    (define cfg #f)
    (set! loading 1)
    (draw_models)
    (set! r (Chat.load (cdr (get_item models idx))))
    (set! loading 0)
    (if (== r 0)
        {
          (set! model_name (get_item (get_item models idx) 0))
          (set! model_str model_name)
          (set! cfg (Chat.config))
          (set! n_layer (get_item cfg 3))
          (set! vocab_size (get_item cfg 2))
          (set! ctx_max (get_item cfg 9))
          ;; 生成长度 = 上下文长度 − 输入词元数（在 gen_step_once 里按 pos 判）
          (set! ctx_limit (if (> ctx_max 0) ctx_max 512))
          ;; 思考模式：能力来自模型表最后一列；本地库载入时已把开关复位为 1，
          ;; 这里再把用户当前的选择同步过去（例如上一轮关掉了思考）。
          (set! think_cap (get_item (get_item models idx) 8))
          (Chat.set_thinking think_on)
          (set! stage ST_CHAT)
          (set! gen_msg "已载入，点下面的输入框开始对话")
          (logln (String.concat "model=" (String.concat model_name
                  (String.concat " layers=" (String.concat (i2s n_layer)
                  (String.concat " vocab=" (String.concat (i2s vocab_size)
                  (String.concat " think=" (i2s think_cap)))))))))
          ;; 引擎侧的思考开关状态（-1=该模型没有思考模式，0/1=关/开）
          (logln (String.concat "thinking=" (String.concat (i2s (Chat.thinking))
                  (String.concat " on=" (i2s think_on)))))
          (set! dirty #t)
          #t
        }
        {
          (set! gen_msg (String.concat "载入失败（" (String.concat (i2s r) "）")))
          (logln (String.concat "load_fail=" (i2s r)))
          (set! dirty #t)
          #f
        })))

;; 采样统计刷新（每步一次）
(define refresh_info
  (lambda ()
    (define inf (Chat.info))
    (if (null? inf)
        #f
        {
          (set! pfill_pos (get_item inf 0))
          (set! pfill_tot (get_item inf 1))
          (set! gen_tokens (get_item inf 2))
          (set! gen_tps (get_item inf 3))
          (set! prefill_ms (get_item inf 4))
          (set! gen_pick (get_item inf 7))
          (set! ln_dirty 1)
          (set! dirty #t)
        })))

;; 可视化数据刷新：候选词元的 top-K 与本次采样概率（观测点由相位回放驱动）
(define refresh_topk
  (lambda ()
    (set! top_ids (Chat.top_ids))
    (set! top_texts (Chat.top_texts))
    (set! top_probs (Chat.top_probs))
    (set! gen_pick_p (Chat.pick_prob))
    #t))

;; 开始一轮对话
(define start_round
  (lambda (txt)
    (define np 0)
    (push_msg 1 txt)
    (set! gen_text "")
    (set! gen_tokens 0)
    (set! gen_tps 0)
    (set! gen_pick -1)
    (set! gen_pick_p 0.0)
    (set! pfill_pos 0)
    (set! pfill_tot 0)
    (set! prefill_ms 0)
    (set! ln_dirty 1)
    (set! np (Chat.begin txt))
    (set! pfill_pos 0)
    (logln (String.concat "user=" txt))
    (if (<= np 0)
        {
          (set! gen 0)
          (set! gen_msg "推理引擎未就绪")
          (logln "begin_fail")
        }
        {
          (set! gen 1)
          (set! pfill_tot np)
          (set! state_code 11)
          (set! gen_msg "")
          (logln (String.concat "begin prompt_tokens=" (i2s np)))
        })
    (set! dirty #t)))

;; 结束一轮。reason：0=模型自然结束（EOS），1=用户中断，2=上下文已满
(define finish_round
  (lambda (reason)
    (define txt "")
    (Chat.end)
    (set! gen 0)
    (set! anim_on 0)
    (set! ln_dirty 1)
    (cond ((not (String.equals gen_text "")) (set! txt gen_text))
          ((== reason 1) (set! txt "(已中断)"))
          ((== reason 2) (set! txt "(已达上下文上限)"))
          (else (set! txt "(无输出)")))
    (push_msg 2 txt)
    (set! gen_msg
          (cond ((== reason 1) "已中断 · 点输入框继续")
                ((== reason 2) "已达上下文上限 · 点输入框继续")
                (else "就绪 · 点输入框继续")))
    (line_num)   ; 强制重建折行缓存，下面的统计才是当前值
    (logln (String.concat "lines=" (String.concat (i2s (length ln_text))
            (String.concat " blanks=" (String.concat (i2s (blank_num)) " ")))))
    (logln (String.concat "done gen=" (String.concat (i2s gen_tokens)
            (String.concat " tps=" (String.concat (f1 gen_tps)
            (String.concat " stopped=" (String.concat (i2s reason)
            (String.concat " limit=" (String.concat (i2s ctx_limit)
            (String.concat " state=" (String.concat (i2s state_code)
            (String.concat " text=" txt))))))))))))
    (set! dirty #t)
    #t))

;; 跑一步前向，并把这一步的相位轨迹挂到回放游标上
(define gen_step_once
  (lambda ()
    (define st 0)
    (set! st (Chat.step))
    (set! state_code st)
    (set! gen_text (Chat.output))
    (refresh_info)
    (set! ln_dirty 1)
    (if (== viz 1)
        {
          (refresh_topk)
          ;; 轨迹回放：**每拍只推进一个相位**（不跳帧）。一步前向的轨迹可达上百项，
          ;; 因此可视化模式下生成明显变慢——这是刻意的取舍（llm.scm 同此）。
          (set! anim_len (Chat.trace_len))
          (set! anim_i 0)
          (set! anim_on (if (> anim_len 1) 1 0))
          (if (== anim_announced 0)
              {
                (set! anim_announced 1)
                (logln (String.concat "anim trace=" (String.concat (i2s anim_len) " per=1")))
              }
              #f)
        }
        #f)
    ;; 打印进度（每 8 个词元一行，便于端到端测试断言）
    (if (and (> gen_tokens 0) (== (mod gen_tokens 8) 0.0))
        (logln (String.concat "step gen=" (String.concat (i2s gen_tokens)
                (String.concat " tps=" (f1 gen_tps)))))
        #f)
    (cond ((< st 0)
           ;; -10 = 模型给出结束词元（自然结束）；其余（-11/-12/-20）算中断
           (if (== st -10)
               (finish_round 0)
               (finish_round 1)))
          ;; 0 = 引擎里已没有会话（例如用户中途点了页眉的模型名，引擎被卸载）
          ((== st 0) (finish_round 1))
          ;; 位置推进到模型上下文长度 → 生成了 (ctx_limit − 输入词元数) 个词元，收场
          ((>= pfill_pos ctx_limit) (finish_round 2))
          (else #f))
    (set! dirty #t)
    st))

;; 相位回放的一拍：只推进观测点（不跑前向）
(define gen_anim_once
  (lambda ()
    (define ob #f)
    (set! anim_i (+ anim_i 1))
    (if (>= anim_i anim_len)
        {
          (set! anim_i (- anim_len 1))
          (set! anim_on 0)
        }
        #f)
    (set! ob (Chat.trace_at anim_i))
    (if (null? ob)
        #f
        {
          (set! obs_layer (get_item ob 0))
          (set! obs_phase (get_item ob 1))
        })
    (set! dirty #t)
    #t))

;; 生成一拍：可视化开启时，「跑一步」与「回放这一步的相位轨迹」交替进行
(define gen_tick
  (lambda ()
    (if (== gen 1)
        (if (and (== viz 1) (== anim_on 1))
            (gen_anim_once)
            (gen_step_once))
        #f)))

;; ---------------------------------------------------------------- 交互

;; 打开宿主输入控件（借用鹦鹉笼同款：全键盘拼音 / 16 键九宫格 / 触屏软键盘）
(define open_input
  (lambda ()
    (define txt #f)
    ;; 借用宿主现成的文本输入控件（鹦鹉笼同款：软键盘 / 全键盘拼音 / 16 键九宫格）；
    ;; 提交即收起键盘、文本进对话记录（模态期间的界面由宿主控件接管）
    (set! txt (Ui.input "说点什么"))
    (if (null? txt)
        {
          (set! gen_msg "已取消输入")
          (set! dirty #t)
        }
        (if (String.equals txt "")
            {
              ;; 空输入 → 随机取一条预置问题（与 C 版 set_random_prompt 同语义：
              ;; 内容相同、时间戳驱动的伪随机选择），并当作本轮用户消息
              (set! txt (PICK.random))
              (logln (String.concat "preset=" txt))
              (start_round txt)
            }
            (start_round txt)))
    #t))

;; 模型选择页的点击（行几何用 draw_models 算出的实际值：MROW_SH / MROW_TOP / MROW_FIT）
(define models_tap
  (lambda ()
    (define n (length models))
    (define i 0)
    (define hit -1)
    (while (< i MROW_FIT) {
      (if (< (+ MROW_TOP i) n)
          (if (== (in_rect tap_x tap_y PAD (+ MROW_Y (* i MROW_SH)) (- SW (* PAD 2)) MROW_SH) 1)
              (set! hit (+ MROW_TOP i))
              #f)
          #f)
      (set! i (+ i 1))
    })
    (if (>= hit 0)
        {
          (set! sel hit)
          (load_model hit)
        }
        #f)
    (set! dirty #t)
    #t))

;; 对话页的点击（按下沿）
(define chat_tap
  (lambda ()
    (cond
      ;; 右上「可视化」开关
      ((== (in_rect tap_x tap_y TOG_X TOG_Y TOG_W TOG_H) 1)
       {
         (set! viz (if (== viz 1) 0 1))
         (set! anim_announced 0)
         (rearm_tick)
         ;; 刚打开：立刻把候选分布与最近的观测点取回来（不必等下一拍）
         (if (== viz 1)
             {
               (refresh_topk)
               (set! obs_ob (Chat.obs))
               (if (null? obs_ob)
                   #f
                   {
                     (set! obs_layer (get_item obs_ob 0))
                     (set! obs_phase (get_item obs_ob 1))
                   })
             }
             #f)
         (set! ln_dirty 1)
         (logln (String.concat "viz=" (i2s viz)))
       })
      ;; 状态条右端「思考」开关（仅思考模型；生成中不响应——开关只影响**下一轮**，
      ;; 且生成中状态条被进度/TPS 占用，提示语也无处显示）
      ((if (and (== think_cap 1) (== gen 0))
           (== (in_rect tap_x tap_y THK_X THK_Y THK_W THK_H) 1)
           #f)
       {
         (set! think_on (if (== think_on 1) 0 1))
         (Chat.set_thinking think_on)
         (logln (String.concat "think=" (i2s think_on)))
         (set! gen_msg (if (== think_on 1) "思考模式已开启 · 下一轮生效" "思考模式已关闭 · 下一轮生效"))
       })
      ;; 输入框右侧「停止」
      ((if (== gen 1)
           (== (in_rect tap_x tap_y STOP_X (+ INPUT_Y (max2 G1 (sx 2))) STOP_W STOP_H) 1)
           #f)
       {
         (logln "stop")
         (finish_round 1)
       })
      ;; 输入框本体（生成中不响应；先判「停止」再判输入框）
      ((if (== gen 0) (== (in_rect tap_x tap_y PAD INPUT_Y (- SW (* PAD 2)) INPUT_H) 1) #f)
       (open_input))
      ;; 页眉上的模型名：回模型选择页（顺便卸载引擎，释放模型权重与 KV-Cache）
      ((== (in_rect tap_x tap_y (- MODEL_X (sx 6)) 0 (+ MODEL_W (sx 12)) HEAD_H) 1)
       {
         ;; 正在生成就先按"中断"收尾（否则会话视图与引擎一起被释放，界面停在半截）
         (if (== gen 1) (finish_round 1) #f)
         (Chat.unload)
         (set! models (scan_models))
         (if (null? models) (set! models (cdr '(0))) #f)
         (set! think_cap 0)
         (set! stage ST_MODEL)
         (set! gen_msg "已卸载模型")
         (logln "unload")
       })
      (else #f))
    (set! dirty #t)
    #t))

;; 拖拽滚动（对话区内上下拖动；按下点在对话区内才启动）
(define scroll_drag
  (lambda ()
    (define dy 0)
    (define lines 0)
    (define n (line_num))
    (define vis (conv_lines))
    (if (== (Touch.is_pressed) #f)
        (set! drag_on 0)
        #f)
    (if (== drag_on 0)
        #f
        {
          ;; 手指向下拖（dy>0）→ 内容跟着往下走 → 看到更早的行 → scroll 增大
          (set! dy (- (Math.floor (Touch.y)) drag_y0))
          (set! lines (Math.floor (/ dy LINE_H)))
          (set! scroll (+ drag_scroll0 lines))
          (if (> scroll (max2 0 (- n vis))) (set! scroll (max2 0 (- n vis))) #f)
          (if (< scroll 0) (set! scroll 0) #f)
          (set! dirty #t)
        })))

;; ---------------------------------------------------------------- 退出落盘

;; 退出前把整段对话写入 data/llm_nano.log（一次整写，避免每轮 I/O）
(define save_log
  (lambda ()
    (define i 0)
    (define n (length c_text))
    (define s "")
    (while (< i n) {
      (set! s (String.concat s
                (if (== (get_item c_role i) 1)
                    "我: "
                    (String.concat model_name ": "))))
      (set! s (String.concat s (get_item c_text i)))
      (set! s (String.concat s "\n"))
      (set! i (+ i 1))
    })
    (if (> n 0)
        {
          (Fs.write LOG_PATH s)
          (logln (String.concat "saved bytes=" (String.atom_to_string (Fs.size LOG_PATH))))
        }
        #f)
    #t))

;; ---------------------------------------------------------------- 主循环

(define tick
  (lambda ()
    (define k 0)
    (EX.check)
    ;; 键盘：Enter 直接打开输入框（物理键盘/网页键盘均可）
    (set! k (Key.take_press))
    (if (== k 13)
        (if (== stage ST_CHAT)
            (if (== gen 0) (open_input) #f)
            #f)
        #f)
    ;; 触屏按下沿
    (if (Touch.take_press)
        {
          (set! tap_new #t)
          (set! tap_x (Math.floor (Touch.x)))
          (set! tap_y (Math.floor (Touch.y)))
          ;; 对话区内的按下启动拖拽跟踪
          (if (== (in_rect tap_x tap_y (conv_x) (conv_y0) (- SW (conv_x)) (- CONV_BOT (conv_y0))) 1)
              {
                (set! drag_on 1)
                (set! drag_y0 tap_y)
                (set! drag_scroll0 scroll)
              }
              (set! drag_on 0))
        }
        #f)
    ;; 事件分发
    (if tap_new
        {
          (if (== stage ST_CHAT) (chat_tap) (models_tap))
          (set! tap_new #f)
        }
        #f)
    (if (== stage ST_CHAT)
        {
          (scroll_drag)
          (gen_tick)
        }
        ;; 模型页且表为空：浏览器目标的模型是**后台挂载**的（llm/ 下 474MB），
        ;; 用户可能先进了 App、模型才下载完。每 1 秒重扫一次，挂载完成即列出。
        (if (== (length models) 0)
            (if (> (- (System.timestamp) rescan_ms) 1000)
                {
                  (set! rescan_ms (System.timestamp))
                  (set! models (scan_models))
                  (if (> (length models) 0)
                      {
                        (logln (String.concat "rescan models=" (i2s (length models))))
                        (set! dirty #t)
                      }
                      #f)
                }
                #f)
            #f))
    ;; 后台恢复：引擎是虚拟机全局单例，实例销毁时会释放模型，恢复后按需重载
    (if (App.resumed)
        (if (== stage ST_CHAT)
            (if (Chat.loaded)
                {
                  (set! gen_msg "已恢复")
                  (set! dirty #t)
                }
                (load_model sel))
            #f)
        #f)
    (if dirty (draw_frame) #f)))

;; 节拍重挂（可视化开关切换时调用）：可视化一相位一帧、关闭时尽快推进
(define rearm_tick
  (lambda ()
    (if (> timer 0) (System.clear_interval timer) #f)
    (set! timer (System.set_interval (if (== viz 1) TICK_VIS TICK_FAST) tick))
    #t))

;; ---------------------------------------------------------------- 启动

(define timer 0)

(define boot
  (lambda ()
    (define mi 0)
    ;; 先算版面（按当前画布尺寸与字号），再扫模型 / 画帧
    (layout_init)
    (set! models (scan_models))
    (logln (String.concat "boot models=" (i2s (length models))))
    (while (< mi (length models)) {
      (logln (String.concat "model list=" (String.concat (get_item (get_item models mi) 0)
              (String.concat " " (get_item (get_item models mi) 1)))))
      (set! mi (+ mi 1))
    })
    (rearm_tick)
    (draw_frame)
    #t))

(boot)

;; 退出：硬 A/ESC → 宿主全局退出确认框（见 app/lib/exit.scm）；确认后先落盘再销毁
(EX.install_with draw_frame)
(EX.on_exit save_log)
