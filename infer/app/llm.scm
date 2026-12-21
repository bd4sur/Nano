;@id=llm_scm
;@title=语言模型
;@version=2026-12-20
;; ============================================================================
;; llm_scm.scm —— 语言模型推理测试台（100% 纯 Scheme，不依赖 (native LLM)）
;;
;; 参照上游 /home/bd4sur/Animac/test/llm.scm 这个语言模型推理测试用例改写：
;; 模型解析、分词、矩阵乘法一律由 app/lib/llm_pure.scm（**纯 Scheme 实现**的等价库）
;; 完成，宿主不注册任何 LLM 本地库。
;;
;; 两个**互斥**的演示场景（顶部两个标签页切换，任一时刻只有一个场景在跑）：
;;
;;   场景 1「LLM 排序」：6 槽位数字输入（像银行密码/短信验证码）+ 数字软键盘
;;     （0-9 / 退格 / 输入）。按「输入」后把 6 个数字直接拼成 6 字符串（如 "351420"）
;;     编码成 6 个 token 送进 sort6 模型，用**全局自注意力**逐位输出排序结果；
;;     该小模型在含重复数字的序列上有误差，故**每轮带温度采样、共跑 5 轮，
;;     逐位投票取多数**作为最终排序结果，并与 Scheme 侧参考排序比对。
;;
;;   场景 2「LLM 可视化生成」：**无需任何输入**。提示词固定为「人类的本质」，随机
;;     种子每次取当前时间戳（并随「重来」轮次递增），逐 token 采样并**流式**输出
;;     文本，实时统计 TPS。点「重来」换种子重新生成（提示词不变）。
;;
;; 交互与渲染的取舍（灵机 App 的通用约束）：
;;   · 每拍（System.set_interval 40ms）只推进一步（读一块模型 / 一次 token 前向），
;;     长任务期间界面照常刷新、标签页与退出键可用；
;;   · 触屏用**按下沿**（Touch.take_press）驱动自绘按钮的命中判定，几何全部由
;;     (layout_init) 按**当前分辨率 + 当前字号**现算（见下方「布局」一节；
;;     tools/e2e/browser/probe_llm_res.js 直接读版面诊断行点按，不写死坐标）；
;;   · 输出同时写宿主 stdout（浏览器里是 devtools 控制台），带 [model]/[chk]/[sort]/
;;     [gen] 前缀的稳定标记，端到端测试据此断言；
;;   · 启动时打一行 `[llm] layout screen=… k=… font=… head=… …` 版面诊断
;;     （与 app/airport.scm 同一做法），回归台据此核对几何而不依赖基准坐标。
;;
;; **任意分辨率 / 任意字号**（2026-12-11 改造）：版面以 320x240 + 中号 12px（行高 16）
;; 为设计基准，运行时按 K = min(W/320, H/240) 等比换算几何、按宿主语义档位取字号；
;; 盒子高度取 max(设计高度×K, 墨迹高+内留白)，竖直富余空间给可伸缩区块（软键盘行高、
;; 结果行距、右侧文本行数）。顶栏高 = 中号行高 × 1.6，栏内一切文本按钮垂直居中。
;; 详见「布局」一节的注释与 layout_init。
;;
;; 模型数据：app/lib/llm/{sort6,psycho}/mNN.b64（base64 分块，tools/gen_llm_model_b64.py
;; 生成）+ meta.scm。运行时经 (native Fs) 逐块读入并流式解码，内存峰值只有一个分块
;; 字符串；浏览器目标里这份数据是 p2 后台挂载优先级，缺文件则等待重试。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数、无一元取负；无 let/map/apply；
;; define 只写在模块顶层或 lambda 体顶层（循环体不是词法区域）；'() 是模块级静态槽
;; （空表一律 (cdr '(0)) 现造）；Gfx 坐标是无符号整数（先钳位）；除零会终止进程；
;; 哨兵大数一律写成**浮点**字面量（wasm32 整数只有 27 位有效宽度）。
;; ============================================================================

(native Gfx)
(native Math)
(native System)
(native String)
(native Fs)
(native Touch)
(native Time)

(import LLM "app/lib/llm_pure.scm")     ; 纯 Scheme 的 LLM 库（接口与 (native LLM) 同名）
(import EX "app/lib/exit.scm")          ; 硬 A/ESC → 退出确认框 + 右上角「退出」按钮
(import TV "app/lib/text_view.scm")      ; 通用文本显示控件（折行/滚动条/拖动/惯性）
(import M6 "app/lib/llm/sort6/meta.scm")
(import MP "app/lib/llm/psycho/meta.scm")

;; ============================================================================
;; 布局：任意逻辑分辨率 / 任意字号（2026-12-11 改造）
;; ----------------------------------------------------------------------------
;; 设计基准 = **320x240 + 中号 12px（行高 15=烧录字模 / 16=矢量字模）**，下表里的「设计 px」就是改造前那套
;; 写死的常量（SLOT_W 40、RES_STEP 12…）。换算口径：
;;
;;   · 几何：K = min(W/320, H/240)，设计 px × K = 屏幕 px（字号档位也是按同一个 K
;;     预置的：320x240→12、480x360/480x480→18、640x480→24、960x720→36，故版面比例
;;     在每一档上都与基准一致）；
;;   · 文字：字号一律取宿主语义档位（(Gfx.font_role_px 1) 中号 / 2 大号），行高、
;;     墨迹高、步进全部问宿主（(Gfx.font_info_px)/(Gfx.glyph_metrics)），不写死 12px；
;;     盒子高度取 max(设计高度×K, 墨迹高 + 2×内留白) —— 用户把中号调到 24px 时
;;     按钮/槽位跟着长高，字不会被裁；
;;   · 竖直方向：顶栏/标签页/模型行/槽位自上而下排，**键盘与结果区贴底**；中间富余的
;;     空间给可伸缩的区块（键盘行高、结果行距、右侧文本行数），因此 480x480 这种
;;     高屏不会把内容挤在顶上、也不会留一条空底边。
;;
;; 需求约定：**顶栏高 = 中号行高 × 1.6**，顶栏里的一切文本（标题、自检摘要、「框图」
;; 开关、「退出」按钮）都按行高在栏内垂直居中；所有按钮的标签一律垂直居中。
;; ============================================================================

(define SW 320)                          ; 逻辑画布宽（屏幕 px；layout_init 里刷新）
(define SH 240)
(define K 1.0)                           ; 设计 px → 屏幕 px 的等比因子
(define FPX 12)                          ; 中号字号（px）
(define LPX 16)                          ; 大号字号（px；槽位/结果数字）
(define LHM 16)                          ; 中号行高
(define LHL 21)                          ; 大号行高
(define IHM 12)                          ; 中号墨迹高（用于垂直居中）
(define IHL 16)                          ; 大号墨迹高
(define FULLW 12)                        ; 全角步进
(define UH 6)                            ; 半角单位宽（= 全角/2，折行用）
(define PADT 2)                          ; 按钮内上下留白
(define PADX 4)                          ; 按钮内左右留白

;; ---- 顶栏与标签页 ----
(define HH 26)                           ; 顶栏高 = round(1.6 × LHM)
(define TITLE_FPX 12)
(define TITLE_X 6)
(define TITLE_Y 7)
(define CHK_FPX 12)                      ; 自检摘要字号
(define CHK_R 266)                       ; 顶栏右侧可用右边界（自检/开关右对齐处）
(define TOGGLE_X 0)                      ; 顶栏「框图 开/关」开关
(define TOGGLE_Y 0)
(define TOGGLE_W 0)
(define TOGGLE_H 0)
(define TOGGLE_FPX 12)
(define TAB_Y 28)                        ; 两个场景标签页
(define TAB_H 18)
(define TAB_W 152)
(define TAB1_X 4)
(define TAB2_X 164)
(define TAB_FPX 12)
(define BODY_Y 51)                       ; 正文起点
(define BODY_B 236)                      ; 正文下边界（底边距之上）

;; ---- 场景 1 ----
(define MODEL_Y 51)                      ; 「模型 …」信息行
(define SLOT_X0 20)                      ; 6 个数字槽位（与结果六框同几何）
(define SLOT_STEP 48)
(define SLOT_W 40)
(define SLOT_H 30)
(define SLOT_Y 70)
(define SLOT_GAP 8)
(define BIG_X0 20)
(define BIG_STEP 48)
(define BIG_W 40)
(define BIG_H 30)
(define BIG_Y 206)
(define KP_X0 10)                        ; 数字软键盘（3 列 × 4 行，底对齐）
(define KP_Y0 106)
(define KP_W 96)
(define KP_H 28)
(define KP_GX 6)
(define KP_GY 6)
(define KP_FPX 12)                        ; 键盘标签字号（极端字号下按行高回退）
(define RES_FPX 12)                       ; 结果区文本字号（极端字号下回退）
(define RES_NROWS 5)                      ; 结果区显示几轮明细（极端版面下退化为 0..5）
(define RES_Y 105)                       ; 结果区首行（输入/参考）
(define RES_Y0 105)                      ; 结果区 7 行文本的排版起点（含居中余量）
(define RES_STEP 14)                     ; 行距
(define S1_SUM_Y 189)                    ; 摘要行
(define SUM_X 10)                        ; 摘要行正文左缘
(define SUM_MAXW 200)                    ; 摘要行可用的像素宽（右边让给按钮）
(define AGAIN_X 208)                     ; 「重新输入」按钮（摘要行右端，与摘要同排）
(define AGAIN_Y 186)
(define AGAIN_W 92)
(define AGAIN_H 17)

;; ---- 场景 2 ----
(define VIS_X 2)                         ; 左列：模型框图
(define VIS_Y 51)
(define VIS_W 146)
(define VIS_H 185)
(define DG_X 2)                          ; 框图内部坐标原点 + 缩放
(define DG_Y 53)
(define DGKX 1.0)
(define DGKY 0.8)
(define DGFS 12)                         ; 框图标签字号（按方框高收缩）
(define TXT_X 152)                       ; 右列起点（可视化开时）
(define TXT_X_FULL 10)                   ; 可视化关时占满整行
(define COL_R 318)                       ; 右列右边界
(define TXT_TOP 59)                      ; 可视化关时的首行 y
(define TXT_STEP 13)                     ; 可视化关时的行距
(define TXT_LINES 9)                     ; 可视化关时的行数
(define TXT_TOP_VIS 124)                 ; 可视化开时：概率图之下的首行 y
(define TXT_STEP_VIS 12)
(define TXT_LINES_VIS 4)
(define TXT_BOT 148)                     ; 文本区下边界（状态行之上）
;; 右侧「候选词元概率图」：6 根竖柱（柱高∝采样概率），**本次采样选中的那根画成橙色**
;; （其余蓝色）—— 颜色就是"谁被选中"的唯一标记，不再画指针
(define CH_X 152)
(define CH_W 166)
(define CH_TOP 56)                            ; 图表区上沿（柱顶上限）
(define CH_BASE 96)
(define CH_MAXH 30)
(define CH_LBL_Y 98)
(define CH_PCT_Y 110)
(define CH_LBL_STEP 12)                  ; 词元文本行 → 百分比行的间距
(define STATUS_Y 172)                    ; 状态行（推理中/TPS）
(define STATUS_H 20)
(define STATUS_FPX 12)
(define STOP_X 152)                      ; 「停止生成」（只生成中显示）
(define STOP_Y 196)
(define STOP_W 80)
(define STOP_H 22)
(define STOP_FPX 12)
(define REDO_X 238)                      ; 「重来」
(define REDO_Y 196)
(define REDO_W 80)
(define REDO_H 22)
(define REDO_FPX 12)
(define WRAPU 51)                        ; 每行最多多少个「半角单位」（可视化关时）
(define WRAPU_VIS 27)                    ; 可视化开时（右列更窄）

;; ---- 载入覆盖面板 ----
(define LOAD_X 36)
(define LOAD_Y 96)
(define LOAD_W 248)
(define LOAD_H 70)
(define LOAD_FPX 12)

(define TICK_MS 40)                      ; 常规节拍（关可视化：一拍一个 token）
(define TICK_MS_VIS 20)                  ; 开可视化：一相位一帧（≤50 帧/秒，低于 60Hz 合成率，
                                         ; 保证每一相位都真的被 paint 出来，不跳步）

;; ---------------------------------------------------------------- 布局工具

(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define clampi (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

;; 设计 px → 屏幕 px
(define sx (lambda (v) (Math.round (* (* 1.0 v) K))))

;; 字模度量（px → 行高 / 墨迹高 / 全角步进）；px 非法时退回 12px 的常量，宁可版面退化
(define font_lh
  (lambda (px)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (get_item fi 2)) 16)))

(define font_ink
  (lambda (px)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; 512 = GFX_FONT_PX(0) 的 PX 位标记
    (if (list? gm) (max2 1 (+ (get_item gm 1) (get_item gm 2))) px)))

(define font_adv
  (lambda (px)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (get_item fi 1)) px)))

(define TWp (lambda (px s) (Gfx.text_width_px px s)))

;; 一行文本在 [y, y+h) 里垂直居中：返回 (Gfx.draw_text_px) 的 y（= 墨迹顶）
(define vcenter (lambda (y h px) (+ y (Math.floor (/ (- h (font_ink px)) 2)))))

;; 一行文本在 [x, x+w) 里水平居中（超宽时贴左缘，不再往左溢出）
(define hcenter (lambda (x w px s) (max2 x (+ x (Math.floor (/ (- w (TWp px s)) 2))))))

;; 在矩形里居中画一行字（按钮标签统一走这里 → 垂直/水平都居中）
(define text_box
  (lambda (s x y w h px r g b)
    (Gfx.draw_text_px px s (hcenter x w px s) (vcenter y h px) r g b)))

;; 字号收缩到字符串放得下（下限 8px；放不下就由 draw_text 自行溢出）
(define fit_px
  (lambda (s maxw px)
    (define p px)
    (while (and (> p 8) (> (TWp p s) maxw)) (set! p (- p 1)))
    p))

;; 字符串截到 maxw 像素宽（超出以 … 收尾）；用于状态行/摘要这类可能变长的文本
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
            { (set! out (String.slice s 0 i)) (set! i (+ i 1)) })
          (String.concat out "…")
        })))

;; 按当前分辨率/字号重算全部版面几何。启动时调用一次（字号与画布尺寸在 App 生命周期内
;; 不变：用户改字号要回设置页，那个 App 结束、本 App 冷启动时才重算）。
(define layout_init
  (lambda ()
    (define cap 0)
    (define top 0)
    (set! SW (max2 1 (Gfx.width)))
    (set! SH (max2 1 (Gfx.height)))
    (set! K (min2 (/ (* 1.0 SW) 320.0) (/ (* 1.0 SH) 240.0)))
    (set! FPX (clampi (Math.round (Gfx.font_role_px 1)) 8 48))
    (set! LPX (clampi (Math.round (Gfx.font_role_px 2)) 8 48))
    (if (< LPX FPX) (set! LPX FPX) #f)
    (set! LHM (font_lh FPX))
    (set! LHL (font_lh LPX))
    (set! IHM (font_ink FPX))
    (set! IHL (font_ink LPX))
    (set! FULLW (font_adv FPX))
    (set! UH (max2 1 (Math.floor (/ FULLW 2))))
    (set! PADT (max2 1 (sx 2)))
    (set! PADX (max2 2 (sx 4)))

    ;; ---- 顶栏（高 = 中号行高 × 1.6）----
    (set! HH (Math.round (* 1.6 LHM)))
    (set! TITLE_X (max2 2 (sx 6)))
    (set! TITLE_FPX (fit_px "灵机 LLM 测试台" (- SW (sx 150)) FPX))
    (set! TITLE_Y (vcenter 0 HH TITLE_FPX))
    ;; 右上角「退出」按钮由 EX 负责：先告知栏高（它在栏内垂直居中，并据此撑开宽度）
    (EX.set_bar_h HH)
    ;; 自检摘要 / 「框图」开关都右对齐到「退出」按钮左侧
    (set! CHK_FPX (fit_px "自检 OK=5 NG=0" (sx 110) FPX))
    (set! CHK_R (- (- SW (+ EX.btn_w EX.btn_margin)) (sx 4)))
    (set! TOGGLE_FPX (fit_px "框图 开" (sx 60) FPX))
    (set! TOGGLE_W (max2 (+ (sx 26) (* 2 PADX)) (+ (TWp TOGGLE_FPX "框图 开") (* 2 PADX))))
    (set! TOGGLE_H (min2 (- HH (* 2 (max2 1 (sx 1))))
                         (max2 (sx 14) (+ IHM (* 2 PADT)))))
    (set! TOGGLE_X (- CHK_R TOGGLE_W))
    (set! TOGGLE_Y (Math.floor (/ (- HH TOGGLE_H) 2)))

    ;; ---- 标签页 ----
    (set! TAB_Y (+ HH (max2 1 (sx 2))))
    (set! TAB_H (max2 (sx 18) (+ IHM (* 2 PADT))))
    (set! TAB1_X (max2 2 (sx 4)))
    (set! TAB_W (Math.floor (/ (- (- SW (* 2 TAB1_X)) (max2 2 (sx 8))) 2)))
    (set! TAB2_X (+ (+ TAB1_X TAB_W) (max2 2 (sx 8))))
    (set! TAB_FPX (min2 (fit_px "场景1 · LLM 排序" (- TAB_W (* 2 PADX)) FPX)
                        (fit_px "场景2 · 可视化生成" (- TAB_W (* 2 PADX)) FPX)))
    (set! BODY_Y (+ (+ TAB_Y TAB_H) (max2 2 (sx 5))))
    (set! BODY_B (- SH (max2 2 (sx 4))))

    ;; ---- 场景 1：模型行 + 6 个槽位 ----
    (set! MODEL_Y BODY_Y)
    (set! SLOT_Y (+ (+ MODEL_Y LHM) (max2 1 (sx 3))))
    (set! SLOT_H (max2 (Math.round (* 30 K)) (+ IHL (* 2 PADT))))
    (set! SLOT_GAP (max2 2 (sx 8)))
    (set! SLOT_X0 (max2 2 (sx 20)))
    (set! SLOT_W (Math.floor (/ (- (- SW (* 2 SLOT_X0)) (* 5 SLOT_GAP)) 6)))
    ;; 槽位至少要放得下一个大号数字（内外留白也算）→ 不够就压缩左右边距
    (set! top (+ (TWp LPX "8") (* 2 PADX)))
    (while (and (> SLOT_X0 2) (< SLOT_W top))
      {
        (set! SLOT_X0 (- SLOT_X0 1))
        (set! SLOT_W (Math.floor (/ (- (- SW (* 2 SLOT_X0)) (* 5 SLOT_GAP)) 6)))
      })
    (set! SLOT_W (max2 SLOT_W (min2 top (Math.floor (/ (- SW (* 5 SLOT_GAP)) 6)))))
    (set! SLOT_STEP (+ SLOT_W SLOT_GAP))
    (set! BIG_X0 SLOT_X0) (set! BIG_STEP SLOT_STEP) (set! BIG_W SLOT_W) (set! BIG_H SLOT_H)

    ;; ---- 场景 1：数字软键盘（底对齐；行高可伸缩，但不超过设计高度 × K）----
    (set! KP_GX (max2 2 (sx 6)))
    (set! KP_GY (max2 2 (sx 6)))
    (set! KP_X0 (max2 2 (sx 10)))
    (set! KP_W (Math.floor (/ (- (- SW (* 2 KP_X0)) (* 2 KP_GX)) 3)))
    (set! top (+ (+ SLOT_Y SLOT_H) (max2 2 (sx 6))))
    ;; 极端情形（小屏 + 超大字号）：4 行键盘放不下时先退字号，保证不跑出屏幕底边
    (set! KP_FPX FPX)
    (while (and (> KP_FPX 8)
                (> (+ (font_ink KP_FPX) (* 2 PADT))
                   (max2 1 (Math.floor (/ (- (- BODY_B top) (* 3 KP_GY)) 4)))))
      (set! KP_FPX (- KP_FPX 1)))
    (set! cap (min2 (Math.floor (/ (- (- BODY_B top) (* 3 KP_GY)) 4))
                    (min2 (Math.round (* 36.0 K))
                          (Math.round (* 3.2 (+ IHM 2))))))
    (set! KP_H (max2 (+ (font_ink KP_FPX) (* 2 PADT)) cap))
    ;; 键盘贴底；把行高压到设计比例以下之后剩下的空间，上/下各分一半（不堆在底边）
    (set! KP_Y0 (max2 top (+ top (Math.floor (/ (- (- BODY_B top)
                                                  (+ (* 4 KP_H) (* 3 KP_GY))) 2)))))

    ;; ---- 场景 1：结果区（7 行文本 + 六个大方框；方框贴底，行距吃下多余空间）----
    (set! RES_Y (+ (+ SLOT_Y SLOT_H) (max2 1 (sx 5))))
    (set! BIG_Y (- BODY_B BIG_H))
    (set! cap (- (- BIG_Y RES_Y) (max2 1 (sx 3))))          ; 可用竖直空间
    ;; 极端情形（小屏 + 超大字号）：先退结果区字号，再退「显示几轮明细」（宁少画几轮，
    ;; 也不让文字互相压字）。正常分辨率/字号下 RES_FPX=FPX、RES_NROWS=5，与设计一致。
    (set! RES_FPX FPX)
    (while (and (> RES_FPX 8)
                (> (* 7 (+ (font_ink RES_FPX) 2)) cap))
      (set! RES_FPX (- RES_FPX 1)))
    (set! RES_NROWS (clampi (- (Math.floor (/ cap (+ (font_ink RES_FPX) 2))) 2) 0 5))
    (set! RES_STEP (clampi (Math.floor (/ cap (+ 2 RES_NROWS)))
                           (+ (font_ink RES_FPX) 2)
                           (max2 (+ (font_ink RES_FPX) 2)
                                 (min2 (Math.round (* 20.0 K))
                                       (Math.round (* 2.2 (+ (font_ink RES_FPX) 2)))))))
    (set! RES_Y0 (+ RES_Y (max2 0 (Math.floor (/ (- cap (* (+ 2 RES_NROWS) RES_STEP)) 2)))))
    (set! S1_SUM_Y (+ RES_Y0 (* (+ 1 RES_NROWS) RES_STEP)))
    (set! SUM_X (max2 2 (sx 10)))
    (set! AGAIN_H (max2 (sx 17) (+ IHM (* 2 PADT))))
    (set! AGAIN_W (max2 (sx 92) (+ (TWp FPX "重新输入") (* 2 PADX))))
    (set! AGAIN_X (- (- SW SLOT_X0) AGAIN_W))
    (set! AGAIN_Y (+ S1_SUM_Y (Math.floor (/ (- RES_STEP AGAIN_H) 2))))
    (set! SUM_MAXW (- (- AGAIN_X (sx 4)) SUM_X))

    ;; ---- 场景 2：左列框图 + 右列图表/文本 + 底部按钮 ----
    (set! VIS_X (max2 1 (sx 2)))
    (set! VIS_Y BODY_Y)
    (set! VIS_W (Math.round (* 146 K)))
    (set! VIS_H (- BODY_B VIS_Y))
    (set! TXT_X (+ (+ VIS_X VIS_W) (max2 2 (sx 4))))
    (set! TXT_X_FULL (max2 2 (sx 10)))
    (set! COL_R (- SW (max2 2 (sx 2))))
    ;; 底部两个按钮：宽 = 标签实测宽 + 内留白，右对齐；右列太窄时各占一半并缩字号
    (set! STOP_H (max2 (Math.round (* 22 K)) (+ IHM (* 2 PADT))))
    (set! STOP_Y (- BODY_B STOP_H))
    (set! REDO_H STOP_H)
    (set! REDO_Y STOP_Y)
    ;; 右列两枚按钮**各占一半**（基准 320x240 上就是 80+80，见设计常量 STOP_W/REDO_W），
    ;; 但不得窄于标签实测宽 + 左右内留白 —— 大字号时先把另半边的余量吃掉，再缩字号。
    (set! cap (Math.floor (/ (- (- COL_R TXT_X) (max2 2 (sx 6))) 2)))
    (set! STOP_W (max2 cap (+ (TWp FPX "停止生成") (* 2 PADX))))
    (set! REDO_W (max2 cap (+ (TWp FPX "重来") (* 2 PADX))))
    (set! STOP_X TXT_X)
    (set! REDO_X (- COL_R REDO_W))
    (if (> (+ (+ STOP_W REDO_W) (max2 2 (sx 6))) (- COL_R TXT_X))
        { (set! STOP_W (- (- REDO_X (max2 2 (sx 6))) TXT_X)) }
        #f)
    (set! STOP_FPX (fit_px "停止生成" (- STOP_W (* 2 PADX)) FPX))
    (set! REDO_FPX (fit_px "重来" (- REDO_W (* 2 PADX)) FPX))
    ;; 状态行（在按钮行之上）
    (set! STATUS_H (max2 (Math.round (* 20 K)) (+ IHM (* 2 PADT))))
    (set! STATUS_Y (- (- STOP_Y (max2 1 (sx 4))) STATUS_H))
    (set! STATUS_FPX FPX)
    (set! TXT_BOT (- STATUS_Y (max2 1 (sx 2))))
    (set! TXT_TOP (+ (+ VIS_Y LHM) (max2 1 (sx 1))))
    (set! TXT_STEP (max2 (Math.round (* 13 K)) (+ IHM 1)))
    (set! TXT_STEP_VIS (max2 (Math.round (* 12 K)) (+ IHM 1)))
    ;; 概率图：贴着文本区上沿，高度取设计比例（66 设计 px），并至少给下文留 3 行
    (set! CH_X TXT_X)
    (set! CH_W (- COL_R CH_X))
    (set! CH_LBL_STEP (max2 2 (+ IHM 1)))
    (set! cap (Math.floor (* 66.0 K)))
    (set! cap (min2 cap (- (- TXT_BOT TXT_TOP) (* 3 TXT_STEP_VIS))))
    (set! cap (max2 cap (+ (* 2 IHM) CH_LBL_STEP)))          ; 极端字号兜底：至少两行字 + 柱区
    (set! CH_PCT_Y (- (+ TXT_TOP cap) IHM))                  ; 百分比行（墨迹顶）
    (set! CH_LBL_Y (- CH_PCT_Y CH_LBL_STEP))
    (set! CH_BASE (- CH_LBL_Y (max2 1 (sx 2))))
    (set! CH_TOP (+ TXT_TOP (max2 1 (sx 1))))
    (set! CH_MAXH (max2 (sx 4) (- (- CH_BASE CH_TOP) (max2 1 (sx 2)))))
    (set! TXT_TOP_VIS (+ (+ TXT_TOP cap) (max2 1 (sx 2))))
    (set! TXT_LINES_VIS (max2 1 (Math.floor (/ (- TXT_BOT TXT_TOP_VIS) TXT_STEP_VIS))))
    (set! TXT_LINES (max2 1 (Math.floor (/ (- TXT_BOT TXT_TOP) TXT_STEP))))
    (set! WRAPU (max2 8 (Math.floor (/ (- SW (* 2 TXT_X_FULL)) UH))))
    (set! WRAPU_VIS (max2 8 (Math.floor (/ (- COL_R TXT_X) UH))))
    ;; 框图内部坐标映射（设计坐标：x 0..146，y 0..235）
    (set! DG_X VIS_X)
    (set! DG_Y (+ VIS_Y (max2 1 (sx 2))))
    (set! DGKX (/ (* 1.0 VIS_W) 146.0))
    (set! DGKY (/ (* 1.0 (- VIS_H (max2 2 (sx 4)))) 235.0))
    ;; 框图标签字号：方框高放不下墨迹就逐档缩小（每档 1px，最多缩到 8px）
    (set! DGFS FPX)
    (set! cap (+ (Math.floor (* 14.0 DGKY)) (max2 2 (sx 2))))
    (while (and (> DGFS 8) (> (font_ink DGFS) cap)) (set! DGFS (- DGFS 1)))

    ;; ---- 载入面板（居中）----
    (set! LOAD_W (min2 (sx 248) (- SW (* 2 (sx 10)))))
    (set! LOAD_H (max2 (sx 70) (+ (+ (* 3 LHM) (* 2 IHM)) (* 6 PADT))))
    (set! LOAD_X (Math.floor (/ (- SW LOAD_W) 2)))
    (set! LOAD_Y (Math.floor (/ (- SH LOAD_H) 2)))
    (set! LOAD_FPX FPX)

    ;; 版面诊断行（端到端回归据此断言几何，不写死基准坐标）
    (layout_diag)
    #t))

;; 版面诊断字符串（分段拼接：长 concat 链容易数错括号）
(define diag_s "")

(define dkv
  (lambda (k v)
    (set! diag_s (String.concat diag_s (String.concat " " (String.concat k
      (String.concat "=" (String.atom_to_string v))))))
    #t))

(define layout_diag
  (lambda ()
    (set! diag_s (String.concat "[llm] layout screen="
      (String.concat (String.atom_to_string SW)
      (String.concat "x" (String.atom_to_string SH)))))
    (set! diag_s (String.concat diag_s " k="))
    (set! diag_s (String.concat diag_s (f4 K)))
    (dkv "font" FPX)
    (dkv "large" LPX)
    (dkv "lh" LHM)
    (dkv "lhl" LHL)
    (dkv "mat" IHM)
    (dkv "matl" IHL)
    (dkv "adv" FULLW)
    (dkv "head" HH)
    (dkv "taby" TAB_Y)
    (dkv "tabh" TAB_H)
    (dkv "tabf" TAB_FPX)
    (dkv "tabx" TAB1_X)
    (dkv "tabw" TAB_W)
    (dkv "tab2x" TAB2_X)
    (dkv "body" BODY_Y)
    (dkv "bodyb" BODY_B)
    (dkv "sloty" SLOT_Y)
    (dkv "slotw" SLOT_W)
    (dkv "sloth" SLOT_H)
    (dkv "slotx" SLOT_X0)
    (dkv "kpy" KP_Y0)
    (dkv "kph" KP_H)
    (dkv "kpw" KP_W)
    (dkv "kpx" KP_X0)
    (dkv "kpgx" KP_GX)
    (dkv "kpgy" KP_GY)
    (dkv "resy" RES_Y0)
    (dkv "resstep" RES_STEP)
    (dkv "bigy" BIG_Y)
    (dkv "agx" AGAIN_X)
    (dkv "agy" AGAIN_Y)
    (dkv "agw" AGAIN_W)
    (dkv "agh" AGAIN_H)
    (dkv "visx" VIS_X)
    (dkv "visw" VIS_W)
    (dkv "vish" VIS_H)
    (dkv "dgfs" DGFS)
    (dkv "txtx" TXT_X)
    (dkv "txty" TXT_TOP)
    (dkv "txtn" TXT_LINES)
    (dkv "txtnv" TXT_LINES_VIS)
    (dkv "staty" STATUS_Y)
    (dkv "stath" STATUS_H)
    (dkv "stopx" STOP_X)
    (dkv "stopy" STOP_Y)
    (dkv "stopw" STOP_W)
    (dkv "stopfx" STOP_FPX)
    (dkv "redox" REDO_X)
    (dkv "redow" REDO_W)
    (dkv "btnh" STOP_H)
    (dkv "togx" TOGGLE_X)
    (dkv "togy" TOGGLE_Y)
    (dkv "togw" TOGGLE_W)
    (dkv "togh" TOGGLE_H)
    (dkv "wrap" WRAPU)
    (dkv "wrapv" WRAPU_VIS)
    (dkv "exw" EX.btn_w)
    (dkv "exh" EX.btn_h)
    (dkv "exy" EX.btn_y)
    (dkv "exm" EX.btn_margin)
    (dkv "chkr" CHK_R)
    (dkv "chb" CH_BASE)
    (dkv "chl" CH_LBL_Y)
    (log diag_s)
    #t))

;; ---------------------------------------------------------------- 日志

;; 打到宿主 stdout（浏览器里是 devtools 控制台）——端到端测试据此断言
(define log
  (lambda (s)
    {
      (display s)
      (newline)
    }))

;; 字符串 → 半角单位数（半角 1、全角 2）
(define is_wide
  (lambda (code)
    (if (>= code 12288) #t
        (if (>= code 8192) #t
            (if (>= code 8592) (<= code 8703) #f)))))

(define str_units
  (lambda (s)
    (define n (String.length s))
    (define i 0)
    (define u 0)
    (while (< i n) {
      (set! u (+ u (if (is_wide (String.charCodeAt i s)) 2 1)))
      (set! i (+ i 1))
    })
    u))

;; ---------------------------------------------------------------- 小工具

(define f4 (lambda (v) (String.atom_to_string (Math.to_fixed v 4))))

;; 列表 → "(1 2 3)"（display 的输出不能直接拼进字符串）
(define narr_to_str
  (lambda (lst)
    (define n (length lst))
    (define i 0)
    (define s "(")
    (while (< i n) {
      (if (> i 0) (set! s (String.concat s " ")) #f)
      (set! s (String.concat s (String.atom_to_string (get_item lst i))))
      (set! i (+ i 1))
    })
    (String.concat s ")")))

;; 数字列表 → "0 0 1 2 4 5"（屏幕/日志用的紧凑写法）
(define seq_str
  (lambda (lst)
    (define n (length lst))
    (define i 0)
    (define s "")
    (while (< i n) {
      (if (> i 0) (set! s (String.concat s " ")) #f)
      (set! s (String.concat s (String.atom_to_string (get_item lst i))))
      (set! i (+ i 1))
    })
    s))

;; 数字列表 → "351420"（喂给分词器的 6 字符串）
(define concat_of
  (lambda (lst)
    (define n (length lst))
    (define i 0)
    (define s "")
    (while (< i n) {
      (set! s (String.concat s (String.atom_to_string (get_item lst i))))
      (set! i (+ i 1))
    })
    s))

;; 两位十进制（分块文件名 m00.b64 …）
(define i2s2
  (lambda (i)
    (if (< i 10)
        (String.concat "0" (String.atom_to_string i))
        (String.atom_to_string i))))

;; 新建 n 个 0 的缓冲
(define mkbuf
  (lambda (n)
    (define b (cdr '(0)))
    (define i 0)
    (while (< i n) { (push b 0) (set! i (+ i 1)) })
    b))

;; ------------------------------------------------------- 伪随机（LCG，可播种）

;; 为什么不用 Math.random：它的种子在 C 侧一次性来自 time()，App 内无法按需求
;; 「以当前时间戳为随机种子」重播种；这里用状态 < 4093、乘法 < 2^19 的线性同余，
;; 在 wasm32 的单精度下逐位精确（与 app/mlp.scm 同一取舍）。
(define rng 12345)
(define rng_seed
  (lambda (s)
    (set! rng (+ 1 (Math.floor (mod s 4093))))
    rng))
(define rng_next
  (lambda ()
    (set! rng (mod (+ (* 109 rng) 1021) 4093))
    (/ rng 4093.0)))

;; ---------------------------------------------------------------- 模型配置

(define block_size 0)
(define vocab_size 0)
(define n_layer 0)
(define n_embd 0)
(define n_head 0)
(define n_kv_head 0)
(define n_hidden 0)
(define is_shared 0)
(define head_dim 0)
(define kv_dim 0)
(define kv_mul 1)

(define p_rms_attn #f)
(define p_rms_ffn #f)
(define p_rms_final #f)
(define p_emb #f)
(define p_wq #f)
(define p_wk #f)
(define p_wv #f)
(define p_wo #f)
(define p_w1 #f)
(define p_w2 #f)
(define p_w3 #f)
(define p_fcr #f)
(define p_fci #f)
(define p_cls #f)

(define bx #f)       ; 残差主缓冲 (n_embd)
(define bxb #f)      ; 临时 (n_embd)
(define bxba #f)     ; 注意力输出 (n_embd)
(define bxb2 #f)     ; 注意力投影 (n_embd)
(define bhb #f)      ; FFN 中间 (n_hidden)
(define bhb2 #f)     ; FFN 门控 (n_hidden)
(define bq #f)       ; query (n_embd)
(define k_cache #f)  ; n_layer 个 (block_size, kv_dim)
(define v_cache #f)
(define batt #f)     ; (n_head, block_size)
(define blogits #f)  ; vocab_size

;; 依当前模型配置重建缓冲区，并把 14 个权重张量绑定到模块变量
(define bind_model
  (lambda ()
    (define cfg (LLM.get_config))
    (define prm (LLM.get_param))
    (define i 0)
    (set! block_size (get_item cfg 0))
    (set! vocab_size (get_item cfg 1))
    (set! n_layer    (get_item cfg 2))
    (set! n_embd     (get_item cfg 3))
    (set! n_head     (get_item cfg 4))
    (set! n_kv_head  (get_item cfg 5))
    (set! n_hidden   (get_item cfg 6))
    (set! is_shared  (get_item cfg 7))
    (set! head_dim   (get_item cfg 8))
    (set! kv_dim (* n_kv_head head_dim))
    (set! kv_mul (Math.floor (/ n_head n_kv_head)))
    (set! p_rms_attn  (get_item prm 0))
    (set! p_rms_ffn   (get_item prm 1))
    (set! p_rms_final (get_item prm 2))
    (set! p_emb       (get_item prm 3))
    (set! p_wq        (get_item prm 4))
    (set! p_wk        (get_item prm 5))
    (set! p_wv        (get_item prm 6))
    (set! p_wo        (get_item prm 7))
    (set! p_w1        (get_item prm 8))
    (set! p_w2        (get_item prm 9))
    (set! p_w3        (get_item prm 10))
    (set! p_fcr       (get_item prm 11))
    (set! p_fci       (get_item prm 12))
    (set! p_cls       (get_item prm 13))
    (set! bx     (mkbuf n_embd))
    (set! bxb    (mkbuf n_embd))
    (set! bxba   (mkbuf n_embd))
    (set! bxb2   (mkbuf n_embd))
    (set! bhb    (mkbuf n_hidden))
    (set! bhb2   (mkbuf n_hidden))
    (set! bq     (mkbuf n_embd))
    (set! batt   (mkbuf (* n_head block_size)))
    (set! blogits (mkbuf vocab_size))
    (set! k_cache (mkbuf n_layer))
    (set! v_cache (mkbuf n_layer))
    (set! i 0)
    (while (< i n_layer) {
      (set_item! k_cache i (mkbuf (* block_size kv_dim)))
      (set_item! v_cache i (mkbuf (* block_size kv_dim)))
      (set! i (+ i 1))
    })
    #t))

;; ------------------------------------------------------------------ 基础算子

(define b_accum
  (lambda (a b size)
    (define i 0)
    (while (< i size) {
      (set_item! a i (+ (get_item a i) (get_item b i)))
      (set! i (+ i 1))
    })))

(define b_rms_norm
  (lambda (out x weight weight_offset size)
    (define ss 0)
    (define i 0)
    (define xi 0)
    (while (< i size) {
      (set! xi (get_item x i))
      (set! ss (+ ss (* xi xi)))
      (set! i (+ i 1))
    })
    (set! ss (/ ss size))
    (set! ss (+ ss 0.00001))
    (set! ss (/ 1.0 (Math.sqrt ss)))
    (set! i 0)
    (while (< i size) {
      (set_item! out i (* (get_item weight (+ weight_offset i)) (* ss (get_item x i))))
      (set! i (+ i 1))
    })))

(define b_softmax
  (lambda (x x_offset size)
    (define max_val -1e30)
    (define xi 0)
    (define i 0)
    (define sum 0)
    (while (< i size) {
      (set! xi (get_item x (+ x_offset i)))
      (if (> xi max_val) (set! max_val xi) #f)
      (set! i (+ i 1))
    })
    (set! i 0)
    (while (< i size) {
      (set! xi (Math.exp (- (get_item x (+ x_offset i)) max_val)))
      (set_item! x (+ x_offset i) xi)
      (set! sum (+ sum xi))
      (set! i (+ i 1))
    })
    (set! i 0)
    (while (< i size) {
      (set_item! x (+ x_offset i) (/ (get_item x (+ x_offset i)) sum))
      (set! i (+ i 1))
    })))

;; RoPE：q 的全部 head，以及 k 在 pos 处的当前位（k_offset）
(define b_rope
  (lambda (q k pos k_offset)
    (define h 0)
    (define i 0)
    (define offset 0)
    (define freq_offset (* pos (Math.floor (/ head_dim 2))))
    (define val0 0)
    (define val1 0)
    (define fcr 0)
    (define fci 0)
    (set! h 0)
    (while (< h n_head) {
      (set! offset (* h head_dim))
      (set! i 0)
      (while (< i head_dim) {
        (set! val0 (get_item q (+ offset i)))
        (set! val1 (get_item q (+ offset (+ i 1))))
        (set! fcr (get_item p_fcr (+ freq_offset (Math.floor (/ i 2)))))
        (set! fci (get_item p_fci (+ freq_offset (Math.floor (/ i 2)))))
        (set_item! q (+ offset i)       (- (* val0 fcr) (* val1 fci)))
        (set_item! q (+ offset (+ i 1)) (+ (* val0 fci) (* val1 fcr)))
        (set! i (+ i 2))
      })
      (set! h (+ h 1))
    })
    (set! h 0)
    (while (< h n_kv_head) {
      (set! offset (+ k_offset (* h head_dim)))
      (set! i 0)
      (while (< i head_dim) {
        (set! val0 (get_item k (+ offset i)))
        (set! val1 (get_item k (+ offset (+ i 1))))
        (set! fcr (get_item p_fcr (+ freq_offset (Math.floor (/ i 2)))))
        (set! fci (get_item p_fci (+ freq_offset (Math.floor (/ i 2)))))
        (set_item! k (+ offset i)       (- (* val0 fcr) (* val1 fci)))
        (set_item! k (+ offset (+ i 1)) (+ (* val0 fci) (* val1 fcr)))
        (set! i (+ i 2))
      })
      (set! h (+ h 1))
    })))

;; 前向传播：**可以按「相位」跨拍推进**（一次调用只跑一个相位）。
;;
;; 为什么按相位拆：可视化要"每一步都真的画出来"——浏览器只在 JS 任务之间合成上屏，
;; 同一拍里画 68 次也只会看到最后一张。因此开可视化时**一拍只跑一个相位**（每拍
;; 一帧、一帧一个相位，绝不跳帧）；关可视化时同一拍内循环跑完全部相位（全速）。
;; 拆分只影响调度，不影响运算顺序，数值与"一口气跑完"完全一致。
;;
;;   is_causal=#t：因果注意力（自回归生成）；#f：全局注意力（序列生成/排序）
(define fw_pos 0)
(define fw_maxlen 0)
(define fw_causal 0)
(define fw_layer 0)          ; 当前层（>= n_layer 表示进入收尾阶段）
(define fw_phase 0)          ; 层内相位 0..7
(define fw_fin 0)            ; 收尾相位：0=final norm 1=classifier 2=sample（完成）
(define fw_attn_range 1)
(define fw_k #f)             ; 本层 k/v 缓存切片（QKV 相位写入，MHA 相位使用）
(define fw_v #f)

;; 开始一次前向：写入 token embedding，复位层号/相位（可视化从 EMBED 起）
(define fw_begin
  (lambda (token pos max_seq_len is_causal)
    (define i 0)
    (define emb_base (* token n_embd))
    (set! fw_pos pos)
    (set! fw_maxlen max_seq_len)
    (set! fw_causal is_causal)
    (set! fw_layer 0)
    (set! fw_phase 0)
    (set! fw_fin 0)
    (set! fw_attn_range (if is_causal (+ pos 1) max_seq_len))
    (vis_set -1 PH_EMBED)
    (set! i 0)
    (while (< i n_embd) {
      (set_item! bx i (get_item p_emb (+ emb_base i)))
      (set! i (+ i 1))
    })
    #t))

;; 推进一个相位；整个前向跑完（logits 已就绪）返回 #t
(define fw_phase_step
  (lambda ()
    (define i 0)
    (define h 0)
    (define m 0)
    (define t 0)
    (define kv_pos_offset 0)
    (define wq_offset 0)
    (define wkv_offset 0)
    (define wo_offset 0)
    (define q_head_offset 0)
    (define k_head_offset 0)
    (define v_head_offset 0)
    (define att_head_offset 0)
    (define xba_head_offset 0)
    (define score 0)
    (define layer fw_layer)
    (define pos fw_pos)
    (define attn_range fw_attn_range)
    (define done #f)
    (if (>= layer n_layer)
        (cond ((== fw_fin 0)
               {
                 (vis_set n_layer PH_FINAL_NORM)
                 (b_rms_norm bx bx p_rms_final 0 n_embd)
                 (set! fw_fin 1)
               })
              ((== fw_fin 1)
               {
                 (vis_set n_layer PH_CLASSIFY)
                 (LLM.matmul blogits bx p_cls 0 0 n_embd vocab_size)
                 (if (== vis_on 1) (top6_scan) #f)
                 (set! fw_fin 2)
               })
              (else
               {
                 (vis_set n_layer PH_SAMPLE)
                 (set! done #t)
               }))
        (cond ((== fw_phase 0)                     ; ---- attention rmsnorm ----
               {
                 (vis_set layer PH_ATTN_NORM)
                 (b_rms_norm bxb bx p_rms_attn (* layer n_embd) n_embd)
                 (set! fw_k (get_item k_cache layer))
                 (set! fw_v (get_item v_cache layer))
                 (set! fw_phase 1)
               })
              ((== fw_phase 1)                     ; ---- Q / K / V ----
               {
                 (vis_set layer PH_QKV)
                 (set! wq_offset  (* layer (* n_embd n_embd)))
                 (set! wkv_offset (* layer (* n_embd kv_dim)))
                 (set! kv_pos_offset (* pos kv_dim))
                 (LLM.matmul bq    bxb p_wq 0             wq_offset  n_embd n_embd)
                 (LLM.matmul fw_k  bxb p_wk kv_pos_offset wkv_offset n_embd kv_dim)
                 (LLM.matmul fw_v  bxb p_wv kv_pos_offset wkv_offset n_embd kv_dim)
                 (set! fw_phase 2)
               })
              ((== fw_phase 2)                     ; ---- RoPE ----
               {
                 (vis_set layer PH_QK_ROPE)
                 (b_rope bq fw_k pos (* pos kv_dim))
                 (set! fw_phase 3)
               })
              ((== fw_phase 3)                     ; ---- GQA 多头注意力 ----
               {
                 (vis_set layer PH_MHA)
                 (set! h 0)
                 (while (< h n_head) {
                   (set! m (Math.floor (/ h kv_mul)))
                   (set! q_head_offset (* h head_dim))
                   (set! att_head_offset (* h block_size))
                   (set! t 0)
                   (while (< t attn_range) {
                     (set! k_head_offset (+ (* t kv_dim) (* m head_dim)))
                     (set! score 0)
                     (set! i 0)
                     (while (< i head_dim) {
                       (set! score (+ score (* (get_item bq (+ q_head_offset i))
                                               (get_item fw_k (+ k_head_offset i)))))
                       (set! i (+ i 1))
                     })
                     (set_item! batt (+ att_head_offset t) (/ score (Math.sqrt head_dim)))
                     (set! t (+ t 1))
                   })
                   (b_softmax batt att_head_offset attn_range)
                   (set! xba_head_offset (* h head_dim))
                   (set! i 0)
                   (while (< i head_dim) {
                     (set! score 0)
                     (set! t 0)
                     (while (< t attn_range) {
                       (set! v_head_offset (+ (* t kv_dim) (* m head_dim)))
                       (set! score (+ score (* (get_item batt (+ att_head_offset t))
                                               (get_item fw_v (+ v_head_offset i)))))
                       (set! t (+ t 1))
                     })
                     (set_item! bxba (+ xba_head_offset i) score)
                     (set! i (+ i 1))
                   })
                   (set! h (+ h 1))
                 })
                 (set! fw_phase 4)
               })
              ((== fw_phase 4)                     ; ---- 注意力输出投影 O + 残差 ----
               {
                 (vis_set layer PH_O)
                 (set! wo_offset (* layer (* n_embd n_embd)))
                 (LLM.matmul bxb2 bxba p_wo 0 wo_offset n_embd n_embd)
                 (b_accum bx bxb2 n_embd)
                 (set! fw_phase 5)
               })
              ((== fw_phase 5)                     ; ---- FFN rmsnorm ----
               {
                 (vis_set layer PH_FFN_NORM)
                 (b_rms_norm bxb bx p_rms_ffn (* layer n_embd) n_embd)
                 (set! fw_phase 6)
               })
              ((== fw_phase 6)                     ; ---- W1 / W3 + SiLU（SwiGLU）----
               {
                 (vis_set layer PH_W1W3)
                 (LLM.matmul bhb  bxb p_w1 0 (* layer (* n_hidden n_embd)) n_embd n_hidden)
                 (LLM.matmul bhb2 bxb p_w3 0 (* layer (* n_hidden n_embd)) n_embd n_hidden)
                 (set! i 0)
                 (while (< i n_hidden) {
                   (set! score (get_item bhb i))
                   (set! score (* score (/ 1.0 (+ 1.0 (Math.exp (- 0 score))))))
                   (set! score (* score (get_item bhb2 i)))
                   (set_item! bhb i score)
                   (set! i (+ i 1))
                 })
                 (set! fw_phase 7)
               })
              (else                                ; ---- W2 + 残差，本层结束 ----
               {
                 (vis_set layer PH_W2)
                 (LLM.matmul bxb bhb p_w2 0 (* layer (* n_embd n_hidden)) n_hidden n_embd)
                 (b_accum bx bxb n_embd)
                 (set! fw_layer (+ layer 1))
                 (set! fw_phase 0)
               })))
    done))

;; 一口气跑完一次前向（场景 1 的排序任务、等价性工具用；与逐相位推进数值一致）
(define fw_step
  (lambda ()
    (define done #f)
    (set! done #f)
    (while (== done #f) { (set! done (fw_phase_step)) })
    #t))

(define llm_forward
  (lambda (token pos max_seq_len is_causal)
    (fw_begin token pos max_seq_len is_causal)
    (fw_step)
    blogits))

;; ------------------------------------------------------------------ 采样

(define sample_argmax
  (lambda (probs size)
    (define maxv -1e30)
    (define maxi 0)
    (define v 0)
    (define i 0)
    (while (< i size) {
      (set! v (get_item probs i))
      (if (> v maxv) { (set! maxv v) (set! maxi i) } #f)
      (set! i (+ i 1))
    })
    maxi))

;; 多项分布采样（输入须为 softmax 后的概率；随机源是本文件的可播种 LCG）
(define sample_multinomial
  (lambda (probs size)
    (define i 0)
    (define r (rng_next))
    (define cdf 0.0)
    (define ret (- size 1))
    (while (< i size) {
      (set! cdf (+ cdf (get_item probs i)))
      (if (> cdf r) { (set! ret i) (set! i size) } (set! i (+ i 1)))
    })
    ret))

;; 温度采样：0 → 贪心（确定性）；否则 logits/温度 → softmax → 多项分布
(define sample_token
  (lambda (logits size temperature)
    (define i 0)
    (if (== temperature 0)
        (sample_argmax logits size)
        {
          (set! i 0)
          (while (< i size) {
            (set_item! logits i (/ (get_item logits i) temperature))
            (set! i (+ i 1))
          })
          (b_softmax logits 0 size)
          (sample_multinomial logits size)
        })))

;; ---------------------------------------------------------------- 模型载入

(define read_chunk
  (lambda (name i)
    (Fs.read (String.concat "app/lib/llm/"
              (String.concat name
                (String.concat "/m" (String.concat (i2s2 i) ".b64")))))))

;; ---------------------------------------------------------- 自检（与本地库比对）

;; 自检基准值（取自上游 (native LLM) 实跑的记录）。张量指纹取「长度 + 第 0/中/末
;; 个元素」而不是求和：wasm32 宿主的浮点是单精度，连加十万项的和会漂到百分级，
;; 单元素则逐位稳定。
(define SELF_CFG6 '(6 80 2 32 4 2 16 1 8))
(define SELF_FP6 '((64 1.10618 1.24337 1.2627)
                   (64 1.17654 1.32071 1.2545)
                   (32 1.89132 1.91044 1.89825)
                   (2560 0.542935 0.548011 -0.146184)
                   (2048 -0.066644 -0.03884 -0.050343)
                   (1024 -0.008842 -0.066899 0.053985)
                   (1024 -0.003333 -0.038036 -0.061802)
                   (2048 0.067551 -0.024275 0.001885)
                   (1024 -0.011936 -0.035305 0.140034)
                   (1024 0.011196 0.057933 -0.056837)
                   (1024 -0.01959 -0.173755 0.082236)
                   (24 1 -0.989992 0.999987)
                   (24 0 0.14112 0.005)
                   (2560 0.542935 0.548011 -0.146184)))
(define SELF_ENC6 '((17 18 19 20 21 22 23 24 25 26) (27 8 28 8 29)))
(define SELF_TEXTS6 '("0123456789" "a b c"))

(define SELF_CFGP '(512 4096 8 32 4 2 96 1 8))
(define SELF_FPP '((256 1.11249 1.61557 1.53318)
                  (256 1.17097 1.40176 1.6984)
                  (32 4.31098 6.32467 5.59257)
                  (131072 -0.022607 -0.022612 -0.169279)
                  (8192 -0.046066 -0.160942 0.217933)
                  (4096 0.258655 0.130429 0.278354)
                  (4096 0.017453 -0.056759 0.013569)
                  (8192 -0.000957 0.047947 -0.056221)
                  (24576 0.007169 0.017456 -0.173058)
                  (24576 -0.035932 0.051669 -0.025238)
                  (24576 -0.000189 0.003772 -0.009248)
                  (2048 1 -0.039791 0.872256)
                  (2048 0 -0.999208 0.48905)
                  (131072 -0.022607 -0.022612 -0.169279)))
(define SELF_ENCP '((192 561 187 293 673 190)))
(define SELF_TEXTP '("人类的本质是"))

(define chk_ok 0)
(define chk_bad 0)

;; 浮点近似相等（相对 1e-3 + 绝对 1e-6）：容纳 32 位宿主的单精度表示差异
(define near
  (lambda (a b)
    (define d (Math.abs (- a b)))
    (define rel (* 0.001 (Math.abs b)))
    (define tol (if (> rel 0.000001) rel 0.000001))
    (if (<= d tol) #t #f)))

(define check_eq
  (lambda (tag got want)
    (if (equal? got want)
        (set! chk_ok (+ chk_ok 1))
        {
          (set! chk_bad (+ chk_bad 1))
          (log (String.concat "[chk] NG "
                 (String.concat tag (String.concat " got=" (narr_to_str got)))))
        })))

(define check_cfg
  (lambda (want)
    (define cfg (LLM.get_config))
    (define i 0)
    (define bad 0)
    (while (< i 9) {
      (if (== (get_item cfg i) (get_item want i)) #f (set! bad (+ bad 1)))
      (set! i (+ i 1))
    })
    (check_eq "模型配置 9 元组" bad 0)))

(define check_fp
  (lambda (want)
    (define prm (LLM.get_param))
    (define i 0)
    (define t #f)
    (define n 0)
    (define w #f)
    (define bad 0)
    (while (< i 14) {
      (set! t (get_item prm i))
      (set! w (get_item want i))
      (set! n (length t))
      (if (== n (get_item w 0))
          {
            (if (near (get_item t 0) (get_item w 1)) #f (set! bad (+ bad 1)))
            (if (near (get_item t (Math.floor (/ n 2))) (get_item w 2)) #f (set! bad (+ bad 1)))
            (if (near (get_item t (- n 1)) (get_item w 3)) #f (set! bad (+ bad 1)))
          }
          (set! bad (+ bad 1)))
      (set! i (+ i 1))
    })
    (check_eq "14 个权重张量（长度/首中末元素）" bad 0)
    (check_eq "classifier/embedding 独立把柄" (eq? (get_item prm 13) (get_item prm 3)) #f)
    (check_eq "classifier/embedding 内容相同" (equal? (get_item prm 13) (get_item prm 3)) #t)))

(define check_tokens
  (lambda (texts wants)
    (define i 0)
    (define bad 0)
    (define ids #f)
    (define j 0)
    (define back "")
    (while (< i (length texts)) {
      (set! ids (LLM.encode (get_item texts i)))
      (if (equal? ids (get_item wants i)) #f (set! bad (+ bad 1)))
      (set! back "")
      (set! j 0)
      (while (< j (length ids)) {
        (set! back (String.concat back (LLM.decode (get_item ids j))))
        (set! j (+ j 1))
      })
      (if (String.equals back (get_item texts i)) #f (set! bad (+ bad 1)))
      (log (String.concat "[chk] 分词 "
             (String.concat (get_item texts i) (String.concat " -> " (narr_to_str ids)))))
      (set! i (+ i 1))
    })
    (check_eq "分词 encode/decode（对照本地库）" bad 0)))

;; 载入完成后的自检：返回是否全部通过
(define run_checks
  (lambda (model_id)
    (set! chk_ok 0)
    (set! chk_bad 0)
    (if (== model_id 1)
        {
          (check_cfg SELF_CFG6)
          (check_fp SELF_FP6)
          (check_tokens SELF_TEXTS6 SELF_ENC6)
        }
        {
          (check_cfg SELF_CFGP)
          (check_fp SELF_FPP)
          (check_tokens SELF_TEXTP SELF_ENCP)
        })
    (log (String.concat "[chk] OK=" (String.concat (String.atom_to_string chk_ok)
         (String.concat " NG=" (String.atom_to_string chk_bad)))))
    #t))

;; --------------------------------------------------- 任务：6 元素序列排序（模型）

(define sort_ids (cdr '(0)))
(define sort_out (cdr '(0)))
(define sort_pos 0)
(define sort_prefilled #f)
(define T_SORT 0.8)          ; 每轮的温度（0=贪心；除自检/等价性工具外都>0）

;; 开一轮：把 6 个数字拼成的字符串编码成 token 序列
(define sort_begin
  (lambda (digits)
    (define s (concat_of digits))
    (set! sort_ids (LLM.encode s))
    (set! sort_out (cdr '(0)))
    (set! sort_pos 0)
    s))

;; 预填充：逐位前向，把整段序列的 k/v 填满缓存（全局注意力要用到"未来"的词元）。
;; 注意：k/v 只由 (token, pos) 决定、与被生成的词元无关，故**每轮只需预填充一次**。
(define sort_prefill_step
  (lambda ()
    (llm_forward (get_item sort_ids sort_pos) sort_pos block_size #f)
    (set! sort_pos (+ sort_pos 1))
    (if (>= sort_pos block_size)
        {
          (set! sort_prefilled #t)
          (set! sort_pos 0)
          #t
        }
        #f)))

;; 生成：逐位前向 + 温度采样
(define sort_gen_step
  (lambda ()
    (define logits #f)
    (define new_token 0)
    (define tk "")
    (define v 0)
    (set! logits (llm_forward (get_item sort_ids sort_pos) sort_pos block_size #f))
    (set! new_token (sample_token logits vocab_size T_SORT))
    (set! tk (LLM.decode new_token))
    (set! v (String.parseNumber tk))
    (if (undefined? v) (set! v -1) #f)
    (push sort_out v)
    (set! sort_pos (+ sort_pos 1))
    (if (>= sort_pos block_size) #t #f)))

;; ------------------------------------------- 任务：自回归文本生成（场景 2）

(define N_GEN 64)            ; 生成步数（含预填充的提示词那几步）
(define T_GEN 0.75)          ; 生成温度

(define gen_ids (cdr '(0)))
(define gen_pos 0)
(define gen_next 0)
(define gen_line "")
(define gen_t0 0)
(define gen_n 0)

(define gen_begin
  (lambda (prompt)
    (set! gen_ids (LLM.encode prompt))
    (set! gen_pos 0)
    (set! gen_next (get_item gen_ids 0))
    (set! gen_line "")
    (set! gen_n 0)
    (set! gen_fw_active 0)
    (set! gen_new_token #f)
    (set! gen_t0 (System.timestamp))
    #t))

;; 一个 token 的收尾：或取下一个提示词 token，或采样（上游 generate 同构）
(define gen_take
  (lambda ()
    (define tk "")
    (if (< gen_pos (length gen_ids))
        {
          ;; 预填充步：喂提示词词元，没有"采样"这回事
          (set! gen_next (get_item gen_ids gen_pos))
          (set! obs_pick -1)
          (set! obs_pick_p 0.0)
        }
        {
          (set! gen_next (sample_token blogits vocab_size T_GEN))
          (set! gen_n (+ gen_n 1))
          ;; 记下"本次采样选中了谁 + 它的概率"（概率图上的橙色柱用它）
          (set! obs_pick gen_next)
          (if (== vis_on 1) (set! obs_pick_p (prob_of gen_next)) (set! obs_pick_p 0.0))
        })
    (set! tk (LLM.decode gen_next))
    (set! gen_line (String.concat gen_line tk))
    (set! gen_pos (+ gen_pos 1))
    (if (String.equals tk "<|eos|>") #t (if (>= gen_pos N_GEN) #t #f))))

;; 整 token 跑完（等价性工具/回归用；与逐拍推进数值一致）
(define gen_step
  (lambda ()
    (define done 0)
    (fw_begin gen_next gen_pos N_GEN 1)
    (set! done 0)
    (while (== done 0) { (set! done (fw_step)) })
    (gen_take)))

;; 生成一拍：
;;   · 开可视化（vis_on=1）——**一拍只推进一个相位**：浏览器只在 JS 任务之间合成上屏，
;;     一拍里画多少次都只会看到最后一张；一相位一帧才能"每一步都确实画出来"（宁可慢）。
;;   · 关可视化——同一拍内跑完整个 token（全速，≈2.8 token/s）。
;; 返回 #t 表示生成结束。
(define gen_fw_active 0)
(define gen_new_token #f)    ; 本拍是否刚跑完一个 token（step_s2 据此决定整屏/局部重画）
(define gen_tick
  (lambda ()
    (define fin #f)
    (if (== gen_fw_active 0)
        {
          (fw_begin gen_next gen_pos N_GEN 1)
          (set! gen_fw_active 1)
        }
        #f)
    (if (== vis_on 1)
        ;; 一相位一帧（不跳帧）
        (if (fw_phase_step)
            {
              (set! gen_fw_active 0)
              (set! gen_new_token #t)
              (set! fin (gen_take))
            }
            (set! fin #f))
        ;; 全速：本拍内跑完全部相位
        {
          (fw_step)
          (set! gen_fw_active 0)
          (set! gen_new_token #t)
          (set! fin (gen_take))
        })
    fin))

;; ---------------------------------------------------------------- 应用状态

(define SC_SORT 1)
(define SC_GEN 2)

(define scenario SC_SORT)
(define model_loaded 0)      ; 0=无 1=sort6 2=psycho
(define loading 0)           ; 1=正在分块载入
(define load_target 0)       ; 正在载入哪个模型
(define chunk_i 0)
(define load_nchunk 0)
(define load_label "")
;; 载入子状态：0=读下一块 1=喂当前块的一小段 2=分块缺失，等资源挂载后重试
;; 为什么不是"一拍喂一整块"：一块 96KB base64 要跑 ~0.4 秒（十几个时间片），
;; 期间只能画一次 → 进度条看起来"不动、然后突然完成"。改成每拍只喂 LOAD_SUB 个字符
;; （12288 是 4 的倍数，解码组不跨段），进度条就能一格一格走，退出键也始终可点。
(define LOAD_SUB 12288)
(define load_stage 0)
(define load_buf "")
(define load_off 0)
(define load_tick 0)
(define wait_said #f)
(define model_str "")        ; 屏幕上显示的模型摘要
(define chk_str "")

;; 触屏（按下沿 → 命中判定）
(define tap_new #f)
(define tap_x 0)
(define tap_y 0)
(define dirty #t)

;; 场景 1 状态
(define s1_stage 0)          ; 0=输入 1=推理 2=结果
(define s1_digits (cdr '(0)))
(define s1_input (cdr '(0)))    ; 6 个数字（提交时的副本）
(define s1_ref (cdr '(0)))      ; 参考排序
(define s1_runs (cdr '(0)))     ; 每轮的 6 个输出
(define s1_round 1)             ; 当前轮号 1..5
(define s1_voted (cdr '(0)))
(define s1_agree 0)
(define s1_diff 0)
(define S1_ROUNDS 5)
(define s1_msg "")

;; 场景 2 状态
(define s2_stage 0)          ; 0=待启动 1=推理中 2=完成
(define s2_prompt "")
(define s2_seed 0)
(define s2_tps 0.0)
(define s2_stopped 0)        ; 1=用户中途点了「停止生成」
(define llm_view (TV.new))   ; 场景 2 流式文本的通用显示控件
(TV.set_auto_bottom llm_view #t)
(TV.set_color llm_view 232 236 226)
(TV.set_scrollbar llm_view #t)
(TV.set_scrollbar_colors llm_view 38 42 54 122 134 154)
(TV.set_scrollbar_border llm_view #t 150 164 186)
(TV.set_scrollbar_style llm_view #f 0 8)
(TV.set_wrap_mode llm_view 0)

;; ---------------- 可视化状态（模型框图 + 相位高亮 + 候选词元）----------------
;; 相位编号与 infer.h 的 NANO_LLM_PHASE_* 对齐（上游 ui_llm.c 的框图按同一套相位高亮）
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

(define vis_on 1)            ; 1=显示框图（标题栏开关切换）
(define obs_layer 0)         ; 当前层（-1=embedding，n_layer=分类器）
(define obs_phase PH_EMBED)  ; 当前相位
(define obs_pokes 0)         ; 相位推进计数（用于节流重绘）
(define VIS_EVERY 6)         ; 每推进 N 个相位重绘一次框图（wasm 上逐相位推屏太贵）
(define obs_ids (cdr '(0)))  ; top-6 候选词元 id
(define obs_vals (cdr '(0))) ; top-6 候选词元 logits
(define obs_top (cdr '(0)))  ; top-6 候选词元文本
(define obs_probs (cdr '(0))); top-6 候选的**采样概率**（温度 softmax，全词表归一）
(define obs_max 0.0)         ; 全词表最大 logit
(define obs_sum 1.0)         ; 温度 softmax 的分母（全词表）
(define obs_temp 1.0)        ; 采样温度（0=贪心时图上按 1.0 归一化显示）
(define obs_pick -1)         ; 本次采样选中的词元 id（-1=预填充步，尚未采样）
(define obs_pick_p 0.0)      ; 选中词元的采样概率

;; ---------------------------------- 场景 2 可视化：模型框图 + 推理过程（参照 ui_llm.c）
;;
;; 上游 ui_llm.c 的 ui_app_llm_model_diagram_draw 在推理过程中由 llm_observation 钩子
;; 反复重画：①左侧是 Nano 变换块的结构框图（残差 ×2、Attn Norm、Q/K/V、RoPE、Q*K、
;; Mask→softmax→A*V、O、FFN Norm、W1/W3/SiLU、⊗、W2），②中间一列层条（当前层青色），
;; ③右侧 top-6 候选词元。相位（NANO_LLM_PHASE_*）命中哪个部件就把哪个部件点亮成绿色。
;;
;; 本 App 的框图是同一套拓扑的**紧凑版**（纵向按 4/5 压缩以塞进 146x190 的左列），
;; 数据自下而上流动（输入端在最下方，与上游一致）；相位高亮由 llm_forward 在各阶段
;; 入口调用 (vis_set …) 驱动，逐相位推屏太贵，故每 VIS_EVERY 个相位重绘一次。

;; 框图内部坐标 → 屏幕坐标。设计坐标：x 0..146、y 0..235（基准分辨率下 146x190 的左列），
;; 由 layout_init 算出 DGKX/DGKY 两个缩放（宽高分别映射到左列的实际像素尺寸）。
(define dgx (lambda (dx) (+ DG_X (Math.round (* (* 1.0 dx) DGKX)))))
(define dgy (lambda (dy) (+ DG_Y (Math.round (* (* 1.0 dy) DGKY)))))
(define dgw (lambda (w) (max2 1 (Math.round (* (* 1.0 w) DGKX)))))
(define dgh (lambda (h) (max2 1 (Math.round (* (* 1.0 h) DGKY)))))

(define dg_line
  (lambda (ax ay bx by r g b)
    (Gfx.draw_line (dgx ax) (dgy ay) (dgx bx) (dgy by) r g b)))

;; 30x14 的方框（内含文字居中；字号 DGFS 已按方框高收缩过）；active=当前相位命中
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
    (define r (dgw 6))
    (if active
        (Gfx.fill_circle x y r 0 150 60)
        (Gfx.fill_circle x y r 48 50 62))
    (Gfx.draw_line (- (- x r) 1) (- (- y r) 1) (+ (+ x r) 1) (+ (+ y r) 1) 20 22 30)
    (Gfx.draw_line (+ (+ x r) 1) (- (- y r) 1) (- (- x r) 1) (+ (+ y r) 1) 20 22 30)))


(define dg_layers
  (lambda ()
    (define n (+ n_layer 2))
    (define y0 (dgy 0))
    (define span (- (dgy 178) (dgy 0)))
    (define lh (Math.floor (/ span (* 2 n))))
    (define dy (Math.floor (/ (- span lh) (- n 1))))
    (define y y0)
    (define ll (- n 1))
    (define scx (dgx 125))            ; 小方块的水平中心
    ;; 脊线：一条竖线把各层小方块串起来（方块随后画在线上，缝隙处就露出这段直线）
    (Gfx.draw_line scx y0 scx (+ (+ y0 (* dy (- n 1))) lh) 104 108 126)
    (while (> ll -1) {
      (if (or (and (== obs_layer -1) (== ll 0))
              (and (== obs_layer n_layer) (== ll (- n 1)))
              (== ll (+ obs_layer 1)))
          {
            (Gfx.fill_rect (dgx 120) y (dgw 10) lh 0 220 220)
          }
          (Gfx.fill_rect (dgx 120) y (dgw 10) lh 48 50 62))
      (set! y (+ y dy))
      (set! ll (- ll 1))
    })))


;; 相位名（右侧状态行用）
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
    (Gfx.draw_text_px DGFS "X1" (dgx 22) (vcenter (- (dgy 103) (max2 1 (sx 6))) (dgh 14) DGFS) 150 150 150)
    (dg_line 36 20 55 20 150 150 150)
    (Gfx.draw_text_px DGFS "X2" (dgx 22) (vcenter (- (dgy 20) (max2 1 (sx 6))) (dgh 14) DGFS) 150 150 150)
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
    ;; ---- 层条 / 候选 / 相位名 ----
    (dg_layers)
    #t))

;; 设置当前相位（fw_phase_step 各相位入口调用）：只记录"跑到哪儿了"。
;; 绘制有两条路径：①开可视化时 step_s2 每相位调一次 draw_s2_phase（一帧一相位，不跳帧）；
;; ②其余情况（关可视化 / token 完成 / 场景切换）由 draw_frame 整屏重画。
(define vis_set
  (lambda (layer phase)
    (if (== vis_on 1)
        (if (== scenario SC_GEN)
            {
              (set! obs_layer layer)
              (set! obs_phase phase)
            }
            #f)
        #f)))

;; 单遍扫描 logits，维护 top-6 候选（插入排序；每 token 一次，代价 O(vocab)）
(define top6_add
  (lambda (id val)
    (define nv (cdr '(0)))
    (define ni (cdr '(0)))
    (define i 0)
    (define placed #f)
    (while (< i (length obs_vals)) {
      (if placed
          {
            (push nv (get_item obs_vals i))
            (push ni (get_item obs_ids i))
          }
          (if (> val (get_item obs_vals i))
              {
                (push nv val)
                (push ni id)
                (set! placed #t)
              }
              {
                (push nv (get_item obs_vals i))
                (push ni (get_item obs_ids i))
              }))
      (set! i (+ i 1))
    })
    (if placed
        #f
        {
          (push nv val)
          (push ni id)
        })
    (while (> (length nv) 6) (pop nv))
    (while (> (length ni) 6) (pop ni))
    (set! obs_vals nv)
    (set! obs_ids ni)))

(define top6_scan
  (lambda ()
    (define i 0)
    (define v 0)
    (define n 0)
    (set! obs_vals (cdr '(0)))
    (set! obs_ids (cdr '(0)))
    (set! i 0)
    (while (< i vocab_size) {
      (set! v (get_item blogits i))
      (set! n (length obs_vals))
      (if (or (< n 6) (> v (get_item obs_vals (- n 1))))
          (top6_add i v)
          #f)
      (set! i (+ i 1))
    })
    (set! obs_top (cdr '(0)))
    (set! i 0)
    (while (< i (length obs_ids)) {
      (push obs_top (LLM.decode (get_item obs_ids i)))
      (set! i (+ i 1))
    })
    ;; 采样概率：p_i = exp((v_i - max)/T) / Σ_j exp((v_j - max)/T)（全词表归一，
    ;; 与 sample_token 的分布一致，因此"橙色那根柱"就是本次采样的真实概率）
    (set! obs_temp (if (> T_GEN 0) T_GEN 1.0))
    (if (> (length obs_vals) 0)
        {
          (set! obs_max (get_item obs_vals 0))
          (set! obs_sum 0.0)
          (set! i 0)
          (while (< i vocab_size) {
            (set! obs_sum (+ obs_sum (Math.exp (/ (- (get_item blogits i) obs_max) obs_temp))))
            (set! i (+ i 1))
          })
          (if (< obs_sum 0.000001) (set! obs_sum 1.0) #f)
          (set! obs_probs (cdr '(0)))
          (set! i 0)
          (while (< i (length obs_vals)) {
            (push obs_probs (/ (Math.exp (/ (- (get_item obs_vals i) obs_max) obs_temp)) obs_sum))
            (set! i (+ i 1))
          })
        }
        #f)))

;; 数值是否在列表里（用于判断"本次采样选中的词元是否落在 top-6 候选内"）
(define in_obs_ids
  (lambda (id)
    (define i 0)
    (define hit #f)
    (while (< i (length obs_ids)) {
      (if (== (get_item obs_ids i) id) (set! hit #t) #f)
      (set! i (+ i 1))
    })
    hit))

;; 单个 id 的采样概率（与 top6_scan 同一口径；供"选中词元"标注用）
(define prob_of
  (lambda (id)
    (if (> obs_sum 0.000001)
        (/ (Math.exp (/ (- (get_item blogits id) obs_max) obs_temp)) obs_sum)
        0.0)))

;; ---------------------------------------------------------------- 触屏辅助

(define in_rect
  (lambda (px py x y w h)
    (if (>= px x)
        (if (< px (+ x w))
            (if (>= py y) (if (< py (+ y h)) #t #f) #f)
            #f)
        #f)))

;; 键盘第 i 个键的左上角（0..8 = 1..9，9=退格，10=0，11=输入）
(define kp_x
  (lambda (i) (+ KP_X0 (* (- i (* 3 (Math.floor (/ i 3)))) (+ KP_W KP_GX)))))
(define kp_y
  (lambda (i) (+ KP_Y0 (* (Math.floor (/ i 3)) (+ KP_H KP_GY)))))

(define kp_label
  (lambda (i)
    (if (== i 9) "退格"
        (if (== i 10) "0"
            (if (== i 11) "输入" (String.atom_to_string (+ i 1)))))))

;; ---------------------------------------------------------------- 参考排序

(define make_ref
  (lambda (lst)
    (define r (cdr '(0)))
    (define i 0)
    (define j 0)
    (define n 0)
    (define t 0)
    (while (< i (length lst)) { (push r (get_item lst i)) (set! i (+ i 1)) })
    (set! n (length r))
    (set! i 0)
    (while (< i n) {
      (set! j 0)
      (while (< j (- (- n 1) i)) {
        (if (> (get_item r j) (get_item r (+ j 1)))
            {
              (set! t (get_item r j))
              (set_item! r j (get_item r (+ j 1)))
              (set_item! r (+ j 1) t)
            }
            #f)
        (set! j (+ j 1))
      })
      (set! i (+ i 1))
    })
    r))

;; ---------------------------------------------------- 5 轮结果：逐位投票取多数

;; 第 pos 位的多数值（平票取较小值，保证确定性）
(define vote_at
  (lambda (pos)
    (define vals (cdr '(0)))
    (define i 0)
    (define j 0)
    (define cand 0)
    (define cnt 0)
    (define best 0)
    (define best_n -1)
    (while (< i (length s1_runs)) {
      (push vals (get_item (get_item s1_runs i) pos))
      (set! i (+ i 1))
    })
    (set! i 0)
    (while (< i (length vals)) {
      (set! cand (get_item vals i))
      (set! cnt 0)
      (set! j 0)
      (while (< j (length vals)) {
        (if (== (get_item vals j) cand) (set! cnt (+ cnt 1)) #f)
        (set! j (+ j 1))
      })
      (if (> cnt best_n)
          { (set! best_n cnt) (set! best cand) }
          (if (== cnt best_n) (if (< cand best) (set! best cand) #f) #f))
      (set! i (+ i 1))
    })
    best))

;; 按"目前已完成的轮次"逐位投票（运行中也会调用 → 大方框里能看到实时多数）
(define vote_collect
  (lambda ()
    (define i 0)
    (set! s1_voted (cdr '(0)))
    (while (< i block_size) {
      (push s1_voted (vote_at i))
      (set! i (+ i 1))
    })
    #t))

(define vote_all
  (lambda ()
    (define i 0)
    (vote_collect)
    ;; 与投票结果完全一致（逐位）的轮数
    (set! s1_agree 0)
    (set! i 0)
    (while (< i (length s1_runs)) {
      (if (equal? (get_item s1_runs i) s1_voted) (set! s1_agree (+ s1_agree 1)) #f)
      (set! i (+ i 1))
    })
    ;; 与参考排序之间的位置差异数
    (set! s1_diff 0)
    (set! i 0)
    (while (< i block_size) {
      (if (not (== (get_item s1_voted i) (get_item s1_ref i))) (set! s1_diff (+ s1_diff 1)) #f)
      (set! i (+ i 1))
    })
    ;; 统计行：分段拼接（长 concat 链容易数错括号，这里拆成两条语句）
    (set! s1_msg (String.concat "[sort] voted=" (String.concat (seq_str s1_voted)
                  (String.concat " ref=" (seq_str s1_ref)))))
    (set! s1_msg (String.concat s1_msg (String.concat " agree="
                  (String.concat (String.atom_to_string s1_agree)
                  (String.concat "/" (String.concat (String.atom_to_string S1_ROUNDS)
                  (String.concat " diff=" (String.atom_to_string s1_diff))))))))
    (log s1_msg)
    #t))

;; ---------------------------------------------------------- 载入 / 场景切换

(define begin_load
  (lambda (which)
    {
      (set! load_target which)
      (set! load_nchunk (if (== which 1) M6.nchunk MP.nchunk))
      (set! load_label (if (== which 1) M6.label MP.label))
      (set! chunk_i 0)
      (set! load_stage 0)
      (set! load_buf "")
      (set! load_off 0)
      (set! load_tick 0)
      (set! wait_said #f)
      (set! loading 1)
      ;; 清掉上一个模型的自检摘要，免得载入期间底部还挂着旧结论
      (set! chk_str "")
      (set! dirty #t)
      (LLM.init_begin)
      (log (String.concat "[model] 载入 " load_label))
    }))

;; 载入收尾：init_end → 绑定缓冲区 → 自检
(define finish_load
  (lambda ()
    (if (LLM.init_end)
        {
          (bind_model)
          (set! model_loaded load_target)
          (set! loading 0)
          (set! load_stage 0)
          (set! load_buf "")
          (set! model_str (String.concat (if (== load_target 1) M6.name MP.name)
            (String.concat " · vocab=" (String.concat (String.atom_to_string vocab_size)
            (String.concat " · embd=" (String.atom_to_string n_embd))))))
          (log (String.concat "[model] " (String.concat load_label
               (String.concat " cfg=" (narr_to_str (LLM.get_config))))))
          (run_checks load_target)
          (set! chk_str (String.concat "自检 OK=" (String.concat (String.atom_to_string chk_ok)
                                  (String.concat " NG=" (String.atom_to_string chk_bad)))))
        }
        {
          (set! loading 0)
          (set! load_stage 0)
          (set! load_buf "")
          (set! model_str "模型解析失败")
          (log "[model] 解析失败（分块不全或格式不符）")
        })
    (set! dirty #t)
    #t))

;; 载入进度（0..1）：当前块已喂入的比例按块数折算，进度条因此是连续的
(define load_frac
  (lambda ()
    (define done 0)
    (define blen 0)
    (if (> load_nchunk 0)
        {
          (set! done chunk_i)
          (if (== load_stage 1)
              {
                (set! blen (String.length load_buf))
                (if (> blen 0) (set! done (- chunk_i 1)) #f)
                (if (> blen 0) (set! done (+ done (/ (* 1.0 load_off) blen))) #f)
              }
              #f)
          (/ (* 1.0 done) load_nchunk)
        }
        0.0)))

;; 载入推进（每拍一步）：读块 → 分小段喂流式解码器 → 全部喂完则收尾
(define step_load
  (lambda ()
    (define s #f)
    (define left 0)
    (define take 0)
    (set! dirty #t)
    (cond ((== load_stage 0)
           (if (>= chunk_i load_nchunk)
               (finish_load)
               {
                 (set! s (read_chunk (if (== load_target 1) M6.name MP.name) chunk_i))
                 (if (null? s)
                     {
                       (set! load_stage 2)
                       (set! load_tick 0)
                       (if wait_said #f
                           { (set! wait_said #t)
                             (log "[model] 分块未就绪，稍后自动重试") })
                     }
                     {
                       (set! load_buf s)
                       (set! load_off 0)
                       (set! chunk_i (+ chunk_i 1))
                       (set! load_stage 1)
                     })
               }))
          ((== load_stage 1)
           {
             (set! left (- (String.length load_buf) load_off))
             (set! take (if (> left LOAD_SUB) LOAD_SUB left))
             (LLM.init_feed (String.slice load_buf load_off (+ load_off take)))
             (set! load_off (+ load_off take))
             (if (>= load_off (String.length load_buf))
                 {
                   (set! load_stage 0)
                   (set! load_buf "")
                   (set! load_off 0)
                 }
                 #f)
           })
          ((== load_stage 2)
           {
             (set! load_tick (+ load_tick 1))
             (if (>= load_tick 25)
                 { (set! load_tick 0) (set! load_stage 0) }
                 #f)
           })
          (else #f))))

;; 切换场景（互斥：任一时刻只有一个场景在跑）
(define switch_scenario
  (lambda (n)
    (if (== scenario n)
        #f
        {
          (set! scenario n)
          (set! s1_stage 0)
          (set! s1_digits (cdr '(0)))
          (set! s2_stage 0)
          (set! s2_prompt "")
          (set! s2_tps 0.0)
          (set! dirty #t)
          (log (String.concat "[ui] 切换场景 " (String.atom_to_string n)))
        })))

;; 当前场景需要哪个模型
(define need_model
  (lambda () (if (== scenario SC_SORT) 1 2)))

;; ------------------------------------------------------------ 场景 1 逻辑

;; 提交：6 个数字 → 5 轮推理 → 投票
(define s1_submit
  (lambda ()
    (define i 0)
    (set! s1_input (cdr '(0)))
    (set! i 0)
    (while (< i (length s1_digits)) {
      (push s1_input (get_item s1_digits i))
      (set! i (+ i 1))
    })
    (set! s1_ref (make_ref s1_input))
    (set! s1_runs (cdr '(0)))
    (set! s1_voted (cdr '(0)))
    (set! s1_agree 0)
    (set! s1_diff 0)
    (set! s1_round 1)
    (set! sort_prefilled #f)
    (set! s1_msg "")
    (log (String.concat "[sort] input=" (String.concat (concat_of s1_input)
         (String.concat " ref=" (String.concat (seq_str s1_ref)
         (String.concat " rounds=" (String.atom_to_string S1_ROUNDS)))))))
    (sort_begin s1_input)
    (set! s1_stage 1)
    #t))

;; 键盘点按（tap_x/tap_y 已就绪）
(define s1_keypad_tap
  (lambda ()
    (define i 0)
    (define hitn -1)
    (while (< i 12) {
      (if (in_rect tap_x tap_y (kp_x i) (kp_y i) KP_W KP_H) (set! hitn i) #f)
      (set! i (+ i 1))
    })
    (cond ((== hitn 9)  ; 退格
           (if (> (length s1_digits) 0) (pop s1_digits) #f))
          ((== hitn 11) ; 输入（满 6 位才生效）
           (if (>= (length s1_digits) block_size) (s1_submit) #f))
          ((>= hitn 0)
           (if (== hitn 10)
               (if (< (length s1_digits) block_size) (push s1_digits 0) #f)
               (if (< (length s1_digits) block_size) (push s1_digits (+ hitn 1)) #f)))
          (else #f))
    (set! dirty #t)
    #t))

(define step_s1
  (lambda ()
    (cond ((== s1_stage 0)
           (if tap_new (s1_keypad_tap) #f))
          ((== s1_stage 1)
           (if (not sort_prefilled)
               (sort_prefill_step)
               (if (sort_gen_step)
                   {
                     (push s1_runs sort_out)
                     (vote_collect)
                     (log (String.concat "[sort] round "
                           (String.concat (String.atom_to_string s1_round)
                           (String.concat " out=" (seq_str sort_out)))))
                     (set! dirty #t)
                     (if (>= s1_round S1_ROUNDS)
                         {
                           (vote_all)
                           (set! s1_stage 2)
                         }
                         {
                           (set! s1_round (+ s1_round 1))
                           (sort_begin s1_input)
                         })
                   }
                   #f)))
          ((== s1_stage 2)
           (if tap_new
               (if (in_rect tap_x tap_y AGAIN_X AGAIN_Y AGAIN_W AGAIN_H)
                   {
                     (set! s1_stage 0)
                     (set! s1_digits (cdr '(0)))
                     (set! dirty #t)
                   }
                   #f)
               #f))
          (else #f))))

;; ------------------------------------------------------------ 场景 2 逻辑

;; 固定提示词（需求：提示语固定，只有随机种子每次变）
(define GEN_PROMPT "人类的本质")

;; 每次启动/重来都把种子加一个偏移，保证同一秒内连点「重来」也能拿到不同的随机流
(define gen_round 0)

;; (重)开始一次生成：种子取当前时间戳（+ 轮次偏移），提示词固定
(define s2_start
  (lambda ()
    (set! gen_round (+ gen_round 1))
    (set! s2_seed (+ (Time.utc_sod) (* 7919 gen_round)))
    (rng_seed s2_seed)
    (set! s2_prompt GEN_PROMPT)
    (set! s2_tps 0.0)
    (set! s2_stopped 0)
    (gen_begin s2_prompt)
    (set! s2_stage 1)
    (log (String.concat "[gen] seed=" (String.concat (String.atom_to_string s2_seed)
         (String.concat " prompt=" s2_prompt))))
    (set! dirty #t)
    #t))

(define s2_finish
  (lambda (stopped)
    (define el (- (System.timestamp) gen_t0))
    (if (> el 0) (set! s2_tps (/ (* 1.0 (* gen_n 1000.0)) el)) (set! s2_tps 0.0))
    (set! s2_stopped stopped)
    (set! s2_stage 2)
    (log (String.concat "[gen] text=" gen_line))
    (log (String.concat "[gen] tokens=" (String.concat (String.atom_to_string gen_n)
         (String.concat " ms=" (String.concat (String.atom_to_string el)
         (String.concat " tps=" (String.concat (f4 s2_tps)
         (String.concat " stopped=" (String.atom_to_string stopped)))))))))
    (set! dirty #t)
    #t))

(define step_s2
  (lambda ()
    (cond ((== s2_stage 0)
           (if (== model_loaded 2) (s2_start) #f))
          ((== s2_stage 1)
           {
             ;; 生成中可点「停止生成」（保留已生成的部分）或「重来」（换种子重跑）
             (if tap_new
                 {
                   (if (in_rect tap_x tap_y STOP_X STOP_Y STOP_W STOP_H)
                       (s2_finish 1)
                       #f)
                   (if (in_rect tap_x tap_y REDO_X REDO_Y REDO_W REDO_H)
                       (s2_start)
                       #f)
                 }
                 #f)
             (if (== s2_stage 1)
                 {
                   (set! gen_new_token #f)
                   (if (gen_tick)
                       (s2_finish 0)
                       (if (== vis_on 1)
                           ;; 一个相位 → 一帧（框图 + 状态行局部重绘并立刻推屏）
                           (if gen_new_token
                               (set! dirty #t)
                               (draw_s2_phase))
                           (set! dirty #t)))
                 }
                 #f)
           })
          ((== s2_stage 2)
           (if tap_new
               (if (in_rect tap_x tap_y REDO_X REDO_Y REDO_W REDO_H)
                   (s2_start)
                   #f)
               #f))
          (else #f))))

;; ---------------------------------------------------------------- 折行与绘制

;; 把通用文本控件的几何/字号同步为当前版面（可视化开关改变右列文本区）
(define sync_llm_view
  (lambda ()
    (define tx (if (== vis_on 1) TXT_X TXT_X_FULL))
    (define ty (if (== vis_on 1) TXT_TOP_VIS TXT_TOP))
    (define tw (if (== vis_on 1) (- COL_R TXT_X) (- SW (* 2 TXT_X_FULL))))
    (define ts (if (== vis_on 1) TXT_STEP_VIS TXT_STEP))
    (TV.set_geom llm_view tx ty tw (max2 1 (- TXT_BOT ty)))
    (TV.set_font llm_view FPX ts)
    (TV.set_text_dy llm_view 0)
    (TV.set_scrollbar_geom llm_view -1 (max2 2 (sx 3)))
    (TV.set_scrollbar_style llm_view #f 0 (max2 8 (sx 6)))
    (TV.set_wrap_mode llm_view 0)
    #t))

;; 按钮（active=高亮）：标签在按钮内**水平与垂直都居中**（draw_btn_px 的 px 参数
;; 允许个别按钮用小一号的字，例如标签页在窄屏上自动收缩）
(define draw_btn_px
  (lambda (x y w h label active px)
    (if active
        {
          (Gfx.fill_rect x y w h 52 104 196)
          (Gfx.draw_rect x y w h 120 180 255)
        }
        {
          (Gfx.fill_rect x y w h 38 42 56)
          (Gfx.draw_rect x y w h 76 82 98)
        })
    (text_box (fit_text label px (- w (* 2 PADX))) x y w h px 240 242 250)))

(define draw_btn
  (lambda (x y w h label active)
    (draw_btn_px x y w h label active FPX)))

;; 顶部：标题、自检摘要、退出按钮、（场景 2 的）框图开关、两个场景标签
(define draw_header
  (lambda ()
    (define chkr 0)
    (define tx0 0)
    (define txt "")
    (Gfx.fill_rect 0 0 SW HH 30 34 48)
    (Gfx.draw_text_px TITLE_FPX "灵机 LLM 测试台" TITLE_X TITLE_Y 226 232 242)
    ;; 自检摘要：右对齐到「框图」开关（场景 2）或「退出」按钮（场景 1）左侧（留 6 设计 px）
    (set! chkr (- (if (== scenario SC_GEN) TOGGLE_X CHK_R) (sx 6)))
    (set! tx0 (+ TITLE_X (TWp TITLE_FPX "灵机 LLM 测试台")))
    (set! txt (fit_text chk_str CHK_FPX (- chkr tx0)))
    (if (String.equals chk_str "")
        #f
        (Gfx.draw_text_px CHK_FPX txt (- chkr (TWp CHK_FPX txt))
                          (vcenter 0 HH CHK_FPX) 110 150 130))
    (EX.draw_button)
    (if (== scenario SC_GEN) (draw_vis_toggle) #f)
    (draw_btn_px TAB1_X TAB_Y TAB_W TAB_H "场景1 · LLM 排序" (== scenario SC_SORT) TAB_FPX)
    (draw_btn_px TAB2_X TAB_Y TAB_W TAB_H "场景2 · 可视化生成" (== scenario SC_GEN) TAB_FPX)))

;; 场景 1：6 个数字槽位（大号字，槽内居中）
(define draw_slots
  (lambda ()
    (define i 0)
    (define x 0)
    (define d #f)
    (define s "")
    (while (< i block_size) {
      (set! x (+ SLOT_X0 (* i SLOT_STEP)))
      (Gfx.fill_rect x SLOT_Y SLOT_W SLOT_H 24 28 40)
      (if (== s1_stage 0)
          (Gfx.draw_rect x SLOT_Y SLOT_W SLOT_H 110 150 210)
          (Gfx.draw_rect x SLOT_Y SLOT_W SLOT_H 70 72 88))
      (if (< i (length s1_digits))
          {
            (set! d (get_item s1_digits i))
            (set! s (String.atom_to_string d))
            (text_box s x SLOT_Y SLOT_W SLOT_H LPX 255 232 120)
          }
          #f)
      (set! i (+ i 1))
    })))

;; 场景 1：数字软键盘
(define draw_keypad
  (lambda ()
    (define i 0)
    (while (< i 12) {
      (if (== i 11)
          (draw_btn_px (kp_x i) (kp_y i) KP_W KP_H (kp_label i)
                       (>= (length s1_digits) block_size) KP_FPX)
          (draw_btn_px (kp_x i) (kp_y i) KP_W KP_H (kp_label i) #f KP_FPX))
      (set! i (+ i 1))
    })))

;; 场景 1：推理进度 / 结果面板
(define draw_result
  (lambda ()
    (define i 0)
    (define line "")
    (define d #f)
    (define nv 0)
    (define x 0)
    (define t2 0)
    ;; ① 输入（左）/ 参考（右对齐）
    (set! line (String.concat "输入 " (seq_str s1_input)))
    (Gfx.draw_text_px RES_FPX line SUM_X RES_Y0 140 200 150)
    (set! line (String.concat "参考 " (seq_str s1_ref)))
    (Gfx.draw_text_px RES_FPX line (- (- SW SLOT_X0) (TWp RES_FPX line)) RES_Y0 140 200 150)
    ;; ② 各轮明细（最多 RES_NROWS 行；版面紧张时只显示最后几轮）
    (set! nv (length s1_runs))
    (set! i (max2 0 (- nv RES_NROWS)))
    (set! d i)
    (while (< i nv) {
      (set! line (String.concat "第 " (String.concat (String.atom_to_string (+ i 1))
                       (String.concat " 轮    " (seq_str (get_item s1_runs i))))))
      (Gfx.draw_text_px RES_FPX line SUM_X (+ RES_Y0 (* (+ (- i d) 1) RES_STEP)) 200 206 196)
      (set! i (+ i 1))
    })
    ;; ③ 摘要行：左标题 + 右侧统计（单行；右侧文字按剩余宽度裁剪，不压住按钮）
    (cond ((== s1_stage 1)
           {
             (Gfx.draw_text_px RES_FPX "实时投票" SUM_X S1_SUM_Y 255 210 120)
             (set! line (String.concat "第 " (String.concat (String.atom_to_string s1_round)
                              (String.concat "/" (String.concat (String.atom_to_string S1_ROUNDS)
                              " 轮（温度采样）")))))
             (set! t2 (+ SUM_X (TWp RES_FPX "实时投票")))
             (set! t2 (+ t2 (sx 6)))
             (Gfx.draw_text_px RES_FPX (fit_text line RES_FPX (- (- AGAIN_X (sx 4)) t2))
                               t2 S1_SUM_Y 200 206 196)
           })
          ((== s1_stage 2)
           {
             (Gfx.draw_text_px RES_FPX "排序结果" SUM_X S1_SUM_Y 255 232 120)
             (set! line (String.concat "一致 " (String.concat (String.atom_to_string s1_agree)
                              (String.concat "/" (String.concat (String.atom_to_string S1_ROUNDS)
                              " 次")))))
             (set! line (String.concat line (String.concat " 差 " (String.atom_to_string s1_diff))))
             (set! t2 (+ SUM_X (TWp RES_FPX "排序结果")))
             (set! t2 (+ t2 (sx 6)))
             (Gfx.draw_text_px RES_FPX (fit_text line RES_FPX (- (- AGAIN_X (sx 4)) t2))
                               t2 S1_SUM_Y 170 200 210)
             (draw_btn_px AGAIN_X AGAIN_Y AGAIN_W AGAIN_H "重新输入" #t RES_FPX)
           })
          (else #f))
    ;; ④ 排序结果：六个大方框（一目了然；大号字居中）
    (set! nv (length s1_voted))
    (set! i 0)
    (while (< i block_size) {
      (set! d #f)
      (if (< i nv) (set! d (get_item s1_voted i)) #f)
      (set! x (+ BIG_X0 (* i BIG_STEP)))
      (Gfx.fill_rect x BIG_Y BIG_W BIG_H 26 30 42)
      (Gfx.draw_rect x BIG_Y BIG_W BIG_H 110 150 210)
      (if d
          (text_box (String.atom_to_string d) x BIG_Y BIG_W BIG_H LPX 255 236 130)
          (text_box "-" x BIG_Y BIG_W BIG_H FPX 90 96 110))
      (set! i (+ i 1))
    })))

(define draw_scenario1
  (lambda ()
    (Gfx.draw_text_px FPX (fit_text (String.concat "模型 " model_str) FPX
                                    (- SW (* 2 SUM_X)))
                      SUM_X MODEL_Y 150 190 160)
    (draw_slots)
    (if (== s1_stage 0) (draw_keypad) (draw_result))))

;; 场景 2：左「模型框图」+ 右「流式文本」+ 顶栏「框图」开关（开关在 draw_header 里画）
(define draw_vis_toggle
  (lambda ()
    (if (== vis_on 1)
        {
          (Gfx.fill_rect TOGGLE_X TOGGLE_Y TOGGLE_W TOGGLE_H 40 90 70)
          (Gfx.draw_rect TOGGLE_X TOGGLE_Y TOGGLE_W TOGGLE_H 120 210 160)
          (text_box "框图 开" TOGGLE_X TOGGLE_Y TOGGLE_W TOGGLE_H TOGGLE_FPX 200 255 210)
        }
        {
          (Gfx.fill_rect TOGGLE_X TOGGLE_Y TOGGLE_W TOGGLE_H 40 44 56)
          (Gfx.draw_rect TOGGLE_X TOGGLE_Y TOGGLE_W TOGGLE_H 84 88 102)
          (text_box "框图 关" TOGGLE_X TOGGLE_Y TOGGLE_W TOGGLE_H TOGGLE_FPX 170 176 190)
        })))

;; ---------------- 右侧「候选词元概率图」（可视化开时）----------------
;;
;; 6 根竖柱：柱高 ∝ 候选词元的**采样概率**（温度 softmax，全词表归一，见 top6_scan）；
;; 柱下是词元文本与整数百分比。**选中的那根用橙色画**（其余蓝色），词元文本与百分比
;; 也一并变橙 —— 只有颜色一个信号，图上方不再画指示三角（当初的三角在高分屏上会被
;; 图表区上沿裁掉半截，而且与"橙色柱"重复）。若采到的词元不在 top-6 内，会补画一列
;; 橙色柱把它表示出来（否则图上看不出选的是谁）。
(define draw_prob_chart
  (lambda ()
    (define n (length obs_probs))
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
    (define cbot 0)
    ;; 采样选中的词元有可能不在 top-6 里（温度采样从全词表抽），那时追加一列把它画出来
    ;; （橙色），图与事实一致：图上的橙色柱永远是本次真正选中的那个词元。
    (set! extra (if (> obs_pick -1) (not (in_obs_ids obs_pick)) #f))
    (set! cbot (+ CH_PCT_Y (+ IHM (max2 1 (sx 2)))))
    (Gfx.fill_rect CH_X CH_TOP CH_W (- cbot CH_TOP) 14 16 22)
    (cond ((== n 0)
           (Gfx.draw_text_px FPX (fit_text "候选概率：等待首次分类…" FPX (- CH_W (* 2 PADX)))
                             CH_X (+ CH_TOP (max2 1 (sx 2))) 120 130 140))
          (else
           {
             (set! m (if extra (+ n 1) n))
             (set! colw (Math.floor (/ CH_W m)))
             (set! bw (max2 2 (- colw (* 2 PADX))))
             ;; 归一化用的最大概率
             (set! i 0)
             (while (< i n) {
               (set! p (get_item obs_probs i))
               (if (> p pmax) (set! pmax p) #f)
               (set! i (+ i 1))
             })
             (if extra (if (> obs_pick_p pmax) (set! pmax obs_pick_p) #f) #f)
             (set! i 0)
             (while (< i m) {
               (if (if extra (== i n) #f)
                   {
                     (set! id obs_pick)
                     (set! p obs_pick_p)
                     (set! s (LLM.decode obs_pick))
                     (set! sel #t)
                   }
                   {
                     (set! id (get_item obs_ids i))
                     (set! p (get_item obs_probs i))
                     (set! s (get_item obs_top i))
                     (set! sel (== id obs_pick))
                   })
               (if (> (str_units s) 2) (set! s (String.slice s 0 1)) #f)
               (set! x (+ CH_X (* i colw)))
               (set! cx (+ x (Math.floor (/ colw 2))))
               (set! h (Math.floor (* (/ p pmax) CH_MAXH)))
               (if (< h (max2 2 (sx 2))) (set! h (max2 2 (sx 2))) #f)
               ;; 选中的那根 = 橙色（唯一标记）；其余蓝色
               (if sel
                   (Gfx.fill_rect (+ x PADX) (- CH_BASE h) bw h 255 170 60)
                   (Gfx.fill_rect (+ x PADX) (- CH_BASE h) bw h 72 128 208))
               (Gfx.draw_text_px FPX s (- cx (Math.floor (/ (TWp FPX s) 2))) CH_LBL_Y
                              (if sel 255 240 170) (if sel 220 240 190) (if sel 120 160 230))
               (set! pct (Math.floor (* 100 p)))
               (set! s (String.concat (String.atom_to_string pct) "%"))
               (Gfx.draw_text_px FPX s (- cx (Math.floor (/ (TWp FPX s) 2))) CH_PCT_Y
                              (if sel 255 170 60) (if sel 170 170 60) (if sel 60 60 60))
               (set! i (+ i 1))
             })
           }))))

;; 状态行（生成中/完成）——单独抽出来，逐相位重绘时只重画这一行
(define draw_s2_status
  (lambda ()
    (define line "")
    (define ph "")
    (Gfx.fill_rect TXT_X STATUS_Y (- COL_R TXT_X) STATUS_H 14 16 22)
    (cond ((== s2_stage 1)
           {
             (set! line (String.concat "推理中 " (String.atom_to_string gen_pos)))
             (set! line (String.concat line "/"))
             (set! line (String.concat line (String.atom_to_string N_GEN)))
             (if (== vis_on 1)
                 {
                   (set! ph (ph_name obs_phase))
                   (set! line (String.concat line " · "))
                   (set! line (String.concat line ph))
                   (set! line (String.concat line " "))
                   (set! line (String.concat line (String.atom_to_string obs_layer)))
                   (set! line (String.concat line "/"))
                   (set! line (String.concat line (String.atom_to_string n_layer)))
                   ;; 选中的词元若不在 top-6 里（图上没有它的柱子），用文字补一句
                   (if (> obs_pick -1)
                       (if (in_obs_ids obs_pick)
                           #f
                           {
                             (set! line (String.concat line " · 采样 "))
                             (set! line (String.concat line (LLM.decode obs_pick)))
                             (set! line (String.concat line " "))
                             (set! line (String.concat line (f4 obs_pick_p)))
                           })
                       #f)
                 }
                 #f)
             (Gfx.draw_text_px STATUS_FPX
                               (fit_text line STATUS_FPX (- (- COL_R TXT_X) (* 2 PADX)))
                               TXT_X (vcenter STATUS_Y STATUS_H STATUS_FPX) 255 210 120)
           })
          ((== s2_stage 2)
           {
             (set! line (String.concat (if (== s2_stopped 1) "已停止 · TPS " "TPS ")
                                       (f4 s2_tps)))
             (set! line (String.concat line " · "))
             (set! line (String.concat line (String.atom_to_string gen_n)))
             (set! line (String.concat line " 词元 · "))
             (set! line (String.concat line (String.atom_to_string
                                              (- (System.timestamp) gen_t0))))
             (set! line (String.concat line " ms"))
             (Gfx.draw_text_px STATUS_FPX
                               (fit_text line STATUS_FPX (- (- COL_R TXT_X) (* 2 PADX)))
                               TXT_X (vcenter STATUS_Y STATUS_H STATUS_FPX) 255 232 120)
           })
          (else #f))))

;; 场景 2 的整屏绘制（不含框图本体：框图由 vis_draw 画）
(define draw_scenario2
  (lambda ()
    (define tx 0)
    (define tu 0)
    (define ty 0)
    (define ts 0)
    (define tw 0)
    (define line "")
    (if (== vis_on 1)
        {
          (set! tx TXT_X)
          (set! ty TXT_TOP_VIS)                             ; 概率图之下
          (set! ts TXT_STEP_VIS)
          (set! tw (- COL_R TXT_X))
          (vis_draw)
          (draw_prob_chart)
        }
        {
          (set! tx TXT_X_FULL)
          (set! ty TXT_TOP)
          (set! ts TXT_STEP)
          (set! tw (- (- SW TXT_X_FULL) TXT_X_FULL))
        })
    ;; 折行宽度（像素）：右侧预留滚动条宽度，保证文字不压到滚动条上
    (set! tu (max2 8 (- tw (+ (max2 2 (sx 3)) (max2 1 (sx 2))))))
    ;; 「种子 …」信息行（超出可用宽度就裁剪）
    (set! line (String.concat "种子 " (String.concat (String.atom_to_string s2_seed)
                    (String.concat " · " s2_prompt))))
    (Gfx.draw_text_px FPX (fit_text line FPX (- tw (* 2 PADX))) tx BODY_Y 150 190 160)
    (if (== s2_stage 0)
        (Gfx.draw_text_px FPX "准备中…" tx (+ BODY_Y LHM) 200 200 200)
        #f)
    ;; 流式文本：通用文本控件（折行/滚动条/拖动/惯性；默认自动贴底）
    (sync_llm_view)
    (TV.set_text llm_view gen_line tu)
    (TV.draw llm_view)
    (draw_s2_status)
    (if (== s2_stage 1)
        (draw_btn_px STOP_X STOP_Y STOP_W STOP_H "停止生成" #f STOP_FPX)
        #f)
    (draw_btn_px REDO_X REDO_Y REDO_W REDO_H "重来" #t REDO_FPX)))

;; **逐相位**刷新：只重画左列框图 + 右列状态行，然后立刻推屏。
;; 一帧一个相位（step_s2 每个相位调一次），因此浏览器一定把每一步都合成上屏。
(define draw_s2_phase
  (lambda ()
    (vis_draw)
    (draw_s2_status)
    (Gfx.refresh)))

;; 载入中的覆盖面板（进度条按「块 + 当前块已喂比例」连续推进）
(define draw_loading
  (lambda ()
    (define frac (load_frac))
    (define bar 0)
    (define txt "")
    (define pad (max2 2 (sx 6)))
    (define bh (max2 3 (sx 8)))
    (define tx 0)
    (define ty 0)
    (define tw 0)
    (set! tx (+ LOAD_X pad))
    (set! tw (- LOAD_W (* 2 pad)))
    (Gfx.fill_rect LOAD_X LOAD_Y LOAD_W LOAD_H 26 30 44)
    (Gfx.draw_rect LOAD_X LOAD_Y LOAD_W LOAD_H 90 96 116)
    (set! ty (+ LOAD_Y pad))
    (Gfx.draw_text_px LOAD_FPX (fit_text "载入模型数据（base64 流式解码）" LOAD_FPX tw)
                      tx ty 232 236 246)
    ;; "名字  n/总数 块  46%"
    (set! txt (String.concat load_label (String.concat "   "
                 (String.concat (String.atom_to_string chunk_i)
                 (String.concat "/" (String.concat (String.atom_to_string load_nchunk)
                 (String.concat " 块  " (String.concat
                   (String.atom_to_string (Math.floor (* 100 frac))) "%"))))))))
    (set! ty (+ ty LHM))
    (Gfx.draw_text_px LOAD_FPX (fit_text txt LOAD_FPX tw) tx ty 170 200 210)
    (set! ty (+ ty LHM))
    (set! ty (+ ty pad))
    (Gfx.fill_rect tx ty tw bh 50 54 70)
    (set! bar (Math.floor (* frac tw)))
    (if (> bar 0) (Gfx.fill_rect tx ty bar bh 90 170 255) #f)
    (if (== load_stage 2)
        (Gfx.draw_text_px LOAD_FPX
                          (fit_text "分块尚未就绪，等待资源挂载…" LOAD_FPX tw)
                          tx (+ (+ ty bh) pad) 255 190 120)
        #f)))


(define draw_frame
  (lambda ()
    (Gfx.fill_rect 0 0 SW SH 14 16 22)
    (draw_header)
    (if (== loading 1)
        (draw_loading)
        (if (== scenario SC_SORT) (draw_scenario1) (draw_scenario2)))
    (Gfx.refresh)
    (set! dirty #f)))


;; ---------------------------------------------------------------- 主循环

(define tick
  (lambda ()
    (define m 0)
    (EX.check)
    ;; 触屏按下沿（EX.check 只在自己的按钮内消费按下沿，其余留给我们）
    (if (Touch.take_press)
        {
          (set! tap_new #t)
          (set! tap_x (Math.floor (Touch.x)))
          (set! tap_y (Math.floor (Touch.y)))
        }
        #f)
    ;; 标签页优先（任何时候都能切）；场景 2 的标题栏还有「框图」开关
    (if tap_new
        {
          (if (in_rect tap_x tap_y TAB1_X TAB_Y TAB_W TAB_H) (switch_scenario SC_SORT) #f)
          (if (in_rect tap_x tap_y TAB2_X TAB_Y TAB_W TAB_H) (switch_scenario SC_GEN) #f)
          (if (== scenario SC_GEN)
              (if (in_rect tap_x tap_y TOGGLE_X TOGGLE_Y TOGGLE_W TOGGLE_H)
                  {
                    (set! vis_on (if (== vis_on 1) 0 1))
                    (rearm_tick)
                    (set! dirty #t)
                    (log (String.concat "[ui] 框图 " (if (== vis_on 1) "开" "关")))
                  }
                  #f)
              #f)
        }
        #f)
    ;; 场景 2 文本区：拖动/惯性/滚轮（轻点=2 无动作，文本区不与按钮重叠）
    (if (if (== scenario SC_GEN) (== loading 0) #f)
        {
          (Touch.wheel_enable)
          (if (== (TV.track llm_view) 1) (set! dirty #t) #f)
          (if (TV.wheel llm_view (Touch.wheel)) (set! dirty #t) #f)
        }
        #f)
    ;; 需要的模型没载入 → 先载入（互斥：模型是全局单例，切场景按需换）
    (set! m (need_model))
    (cond ((== loading 1) (step_load))
          ((not (== model_loaded m)) (begin_load m))
          ((== scenario SC_SORT) (step_s1))
          ((== scenario SC_GEN) (step_s2))
          (else #f))
    (set! tap_new #f)
    (if dirty (draw_frame) #f)))

;; 节拍重挂：开可视化用 16ms（一相位一帧才跟得上），关可视化用 40ms
;; （一拍一 token 的长计算之间给浏览器/输入留出空档，否则 JS 事件会被饿着）
(define tick_timer 0)
(define rearm_tick
  (lambda ()
    (if (> tick_timer 0) (System.clear_interval tick_timer) #f)
    (set! tick_timer (System.set_interval (if (== vis_on 1) TICK_MS_VIS TICK_MS) tick))
    #t))

;; 启动
(rng_seed (+ (Time.utc_sod) 1))
(log "[ui] 灵机 LLM 测试台启动（纯 Scheme 库）")
;; 版面先按「当前分辨率 + 当前字号」算一遍（也会把顶栏高告知 EX，让「退出」按钮在栏内居中），
;; 再安装退出钩子与首帧绘制。
(layout_init)
(EX.install_with draw_frame)
(draw_frame)
(set! tick_timer (System.set_interval TICK_MS tick))