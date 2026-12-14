;@id=denoise
;@title=去噪生成
;@version=2026-12-14
;; ============================================================================
;; denoise.scm —— 手写数字「去噪生成」演示（灵机 App）
;;
;; 手写数字识别是「图像 → 标签」；本 App 做它的**逆问题**：给一个类别 0~9，
;; 从一张纯高斯噪声出发，用一个小的条件扩散模型逐步去噪，把对应的 16×16 灰度
;; 数字"显影"出来。**不做分类验证、不画网络内部**，只把去噪的每一步都显示出来。
;;
;; 模型：pi_ctx/202612X1/digit-diffusion-16 训练的那个 tiny conditional DDPM
;;   （UNet 16→8→4 三级，通道 16/32/72、块数 1/2/1、mid 1，379K 参数；余弦调度 T=1000；
;;    DDIM 采样，η=0，时间步按 log-SNR 等分；单步前向 **10.1M MAC**）。
;; 推理：**全部在 Scheme 层**（app/lib/dd.scm），权重是文件
;;   app/lib/dd/weights.txt（纯文本，tools/export_dd_weights.py 从训练工程的
;;   manifest 导出，逐通道 int8 量化后 1.24MB）。没有任何新增 C 层实现。
;;
;; ---------------------------------------------------------------------------
;; 交互（320×240 + 中号 12px 是设计基准；版面见下面的「版面口径」，任意分辨率/字号）：
;;   顶栏：标题 + 「n/N 状态词」+ [暂停/继续/重放] + 右上「退出」
;;   第二行：数字键盘 0~9 —— 点一下换类别并用**新噪声**重新生成
;;   第三行：当前这一步的计算进度条（一步约 5~8 秒，进度条因此是必需的）
;;   中部：左 = 含噪输入 x_t，右 = 当前干净图估计 x̂₀（暗底亮墨，每逻辑像素 BLK×BLK
;;         画布像素）；右侧一列文字说明，下面两行提示（竖向空间不足时依次收掉）
;;   底部：胶片条 = **每一步的 x̂₀ 缩略图**（每个逻辑像素 FSC×FSC 画布像素；步数先占位，
;;         跑到的逐步显影；点任一已完成的缩略图即可回看该步，回看会自动暂停）
;;   底栏（状态行）：种子 / t / ᾱ / 本步耗时
;;
;; 节拍与分片：宿主每帧只驱动解释器一个时间片，而单步要跑 10.1M 次乘加。内核用
;;   call/cc 协程把计算切成 ~50ms 的片（见 app/lib/dd.scm 文件头），本 App 每拍
;;   调一次 (DD.tick) 推进一片，然后立刻重绘进度条 —— 于是"每一步都在动"，
;;   触屏延迟 ≤50ms。
;;
;; 解释器约束（Animac manual.md + doc/AGENTS.md，逐条遵守）：
;;   · 算术/比较恒二参数；无一元取负（写 (- 0.0 x)）；没有 let/list/append/map；
;;   · **循环体内不 define**（循环变量一律放 lambda 体开头）；
;;   · 0 也是真值 → 布尔一律 #t/#f；`begin` 是关键字（不能当变量名）；
;;   · / 与 mod 恒返回浮点 → 下标经 Math.round/floor 收口；
;;   · get_item 越界返回 #undefined（喂给算术会打死进程）；
;;   · (EX.check) 放在本拍输入处理**之后**；**在本拍 (DD.tick) 之后不要写任何语句**
;;     （协程让出会跳到旧帧，尾部语句可能被重放）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native App)

(import EX "app/lib/exit.scm")     ; 硬 A/ESC / 右上角「退出」→ 全局确认框
(import BTN "app/lib/button.scm")  ; 通用按钮控件（圆角底 + 居中标签 + 命中判定）
(import DD "app/lib/dd.scm")       ; 纯 Scheme 的扩散模型推理内核

(define MODEL_PATH "app/lib/dd/weights.txt")
(define STEPS 8)                   ; DDIM 步数默认值（训练工程实测 6/8/12/16 步都是 100% top-1）
;; 可调采样参数（GUI 上三枚按钮，改完用同一份噪声重跑，便于对比）
;;   p_steps：4 / 6 / 8 / 12 / 16 步
;;   p_eta  ：0 = 确定性 DDIM；0.5 / 1 = 逐步加噪（越大约随机，接近 DDPM）
;;   p_space：0 = 时间步按 log-SNR 等分（质量最好）；1 = 按 t 均分（教学对照，质量明显差）
(define STEPS_CHOICES '(4 6 8 12 16))
(define p_steps STEPS)
(define p_eta 0.0)
(define p_space 0)
;; p_seed：噪声种子（1..99999）。内核用它做 Lehmer 随机数，于是"种子+类别+参数"
;; 完全决定一张图：状态行显示它，重放/改参数重跑都用同一份噪声。
(define p_seed 1)
(define b_p1 0) (define b_p2 0) (define b_p3 0)
(define TICK_MS 16)                ; 节拍上限（实际节奏由每拍的算量决定）
(define AUTO_DIGIT 3)              ; 启动时自动生成的类别

;; ---- 暗色主题 -------------------------------------------------------------

(define BG_R 14)   (define BG_G 17)   (define BG_B 22)     ; 页面底
(define HDR_R 30)  (define HDR_G 38)  (define HDR_B 52)    ; 顶栏
(define TXT_R 232) (define TXT_G 238) (define TXT_B 248)   ; 主文字
(define DIM_R 126) (define DIM_G 143) (define DIM_B 168)   ; 次要文字
(define PAN_R 22)  (define PAN_G 27)  (define PAN_B 35)    ; 面板底
(define FRM_R 52)  (define FRM_G 64)  (define FRM_B 86)    ; 边框
(define IMG_R 8)   (define IMG_G 10)  (define IMG_B 14)    ; 图像底（v=+1）
(define INK_R 226) (define INK_G 236) (define INK_B 255)   ; 墨色（v=−1）
(define ACC_R 112) (define ACC_G 182) (define ACC_B 255)   ; 强调（选中/当前步）
(define WARN_R 255) (define WARN_G 150) (define WARN_B 150) ; 错误提示

;; ---- 版面（(relayout) 启动时现算；任意逻辑分辨率 / 任意字号）---------------
;;
;; 口径（与 app/bird.scm、app/airport.scm 同一套）：
;;   · **厚度量**（边距 / 间隙 / 圆角 / 缩略图格）按 K = min(W/320, H/240) 等比缩放：
;;     320×240 上 K = 1，设计 px 与画布 px 同值，版面即改造前的那一份。
;;   · **竖向行量**跟**中号字体**走：行距 RP、键高 DH 都由宿主度量现算
;;     （行高问 (Gfx.font_info_px)，墨迹高问 (Gfx.glyph_metrics) 的「中」字），
;;     不再写死 13/16/18 这些像素值 —— 用户在设置里改字号，版面跟着重排。
;;   · **顶栏 / 底栏（状态行）高 = round(1.6 × 中号行高)**（需求硬约束）；栏内文字按
;;     **墨迹包围盒**垂直居中（CJK 行框带降部留白，按行框居中会整体偏上），
;;     按钮自身在栏内居中（BTN 的标签居中 + 这里按栏算 y）。
;;   · 字一律走 (Gfx.draw_text_px)/(Gfx.text_width_px) 显式给字号，不碰
;;     (Gfx.set_font) 的进程级单例状态（跨 App 不串扰）。
;;
;; 320×240 + 中号 12px（行高 15 / 墨迹高 11 / K = 1）那一档的**旧值 → 新公式**：
;;
;;   元素                        旧值      新公式（320×240 现值）
;;   顶栏 / 底栏高               18 / 14   round(1.6 × 中号行高)            → 24
;;   数字键行 y / 高             21 / 16   顶栏底 + GAP / max(墨高+2PADT, 1.05 行高) → 26 / 16
;;   进度条 y / 高               39 / 6    键行底 + PADT / 0.4 行高          → 44 / 6
;;   中间结果图边长              64        BLK × DD.size（BLK = round(4K)，竖向放不下时先降 BLK）→ 48
;;   图右侧说明列起点            152       图二右缘 + 8K                      → 依 IS
;;   参数标签行 / 按钮行 y       170 / 184 胶片面板顶 − GAP − 按钮高，再减 RP → 163 / 176
;;   胶片缩略图边长              16        FSC × DD.size（FSC = round(K)，再按屏宽收）→ 16
;;   提示行数                    2         2 → 1 → 0（竖向空间不足时依次去掉）
;;   底栏（状态行）贴屏底        —          SY = H − round(1.6 × 中号行高)
;;
;; 竖向分配：顶栏 / 键行 / 进度条贴顶，状态行 + 胶片条 + 参数行贴底，**中间结果区吃
;; 剩余高度**；余量上下均分给结果区。字号大到连结果区都留不出一个逻辑像素时，
;; (relayout) 按 1px 步进回收中号字号再重算（下限 8px）——宁可字小，也不压字/出屏。

(define SW 320)      ; 画布宽
(define SH 240)      ; 画布高
(define K 1.0)       ; 设计 px → 画布 px 的等比因子
(define FPX 12)      ; 中号字号（宿主语义「中号」的 px）
(define FLH 15)      ; 中号行高
(define FIH 11)      ; 中号墨迹高（「中」的基线上高 + 下深）
(define RP 13)       ; 行距（次级文字 / 图片标签 / 参数标签）
(define PADT 2)      ; 竖向小内边距
(define PADTK 3)     ; 胶片条面板的上下内边距
(define GAP 2)       ; 大块之间的间隙
(define MX 4)        ; 左右边距
(define IMGAP 8)     ; 两图之间 / 图与说明列之间的间隙
(define HDR_H 24)    ; 顶栏高 = round(1.6 × 中号行高)
(define ST_H 24)     ; 底栏（状态行）高，同上
(define SY 216)      ; 状态行顶 = SH − ST_H
(define DY 26)       ; 数字键盘行 y
(define DH 16)       ; 数字键 / 参数按钮 / 顶栏按钮高
(define DGAP 2)      ; 数字键间距
(define DGX 6)       ; 数字键盘起始 x
(define DIGW 29)     ; 单个数字键宽
(define PW 46)       ; 「暂停/继续/重放」宽
(define PX 218)      ; 暂停按钮 x
(define PBY 44)      ; 当前步进度条 y
(define PBH 6)       ; 进度条高
(define MY 54)       ; 中间结果区标题行 y
(define IMGX 8)      ; 第 1 张结果图左边界 x
(define IMGX2 64)    ; 第 2 张结果图左边界 x
(define TXTX 120)    ; 结果图右侧说明文字的左边界 x
(define IMGY 69)     ; 结果图顶边 y
(define LABY 119)    ; 图片下方的 x_t / x0 小标签行 y
(define HNT1 132)    ; 文字提示行 1
(define HNT2 145)    ; 文字提示行 2
(define IS 48)       ; 结果图边长 = BLK × (DD.size)
(define BLK 3)       ; 每个逻辑像素画 BLK×BLK 画布像素（= 旧版的 4 @320×240）
(define SHOW_COL 1)  ; 1 = 画结果图右侧的说明列（宽不够时置 0，两图居中）
(define SHOW_TITLE 1); 1 = 画中间结果区标题行
(define NHINT 2)     ; 提示行数（0..2；竖向空间不足时先减这里）
(define NCOL 5)      ; 说明列行数（0..5；图很小时按图高截断）
(define PBRH 16)     ; 采样参数按钮行高
(define PBRY 176)    ; 采样参数按钮行 y
(define PBLY 163)    ; 每枚按钮上方的标签行 y
(define PBW 73)      ; 每枚参数按钮宽
(define PBGAP 6)     ; 参数按钮间距
(define PB1X 5) (define PB2X 84) (define PB3X 163) (define PB4X 242)  ; 四枚按钮 x
(define FSC 1)       ; 胶片条：每逻辑像素画 FSC×FSC 画布像素
(define TH 16)       ; 缩略图边长 = FSC × (DD.size)
(define FGAP 2)      ; 缩略图间距
(define FX 12)       ; 缩略图条起始 x
(define FY 197)      ; 缩略图条 y
(define AV_OK 0)     ; 版面放得下？（0 = 放不下 → (relayout) 回收字号重试）
(define MPX 12)      ; 宿主「中号」的原始 px（本 App 降档时 FPX < MPX）
(define BK 1.0)      ; exit.scm 用的缩放因子 k = max(1, min(W/320, H/240))
(define EXM 4)       ; 「退出」按钮距右缘（与 exit.scm 的 btn_margin 同一公式）
(define EXW 46)      ; 「退出」按钮宽（同上）
(define EXH 17)      ; 「退出」按钮高（同上）
;; 说明列 / 提示行的文案（版面与绘制共用；改文案只改这里）
(define COL0 "含噪输入 = 左图")
(define COL1 "网络每步看的就是它")
(define COL2 "干净估计 = 右图")
(define COL3 "反解出的成品，末步即答案")
(define COL4 "点「种子」按钮换一张")
(define HINT1 "· 每步只预测噪声 eps；x0 由 x_t 反解得到。")
(define HINT2 "· 亮 = 墨(+1)，暗 = 纸面；点胶片条可回看每步。")
(define TITLE0 "去噪生成")
;; 版面组合优先级：(画标题行, 提示行数) —— 从「文字最全」到「只剩图」
(define COMBOS '((1 2) (1 1) (0 2) (1 0) (0 1) (0 0)))

;; ---- 运行状态 -------------------------------------------------------------

(define digit AUTO_DIGIT)   ; 当前类别
(define retry 0)            ; 自动重试次数（成品空白时换噪声重来）
(define msg "")             ; 状态行上的一句提示（空白重试/重放等）
(define paused #f)          ; 用户暂停
(define view_step -1)       ; 大图看哪一步：-1 = 当前（最新），>=0 = 历史快照
(define dirty #t)           ; 需要重绘
(define loaded #f)          ; 权重已就绪
(define load_failed #f)
(define timer 0)            ; 定时器编号（保持引用，防止被回收）

;; 触屏
(define tp #f) (define tr #f) (define tx 0) (define ty 0) (define armed 0) (define hit_d 0)

;; 按钮描述表
(define b_pause 0) (define b_new 0) (define b_dig 0) (define b_on 0)

;; 通用临时量（本解释器没有 let；循环变量按"谁写谁读"分区命名）
(define ui_i 0) (define ui_j 0) (define db 0)
(define st_l "") (define st_r "")
(define dm_v 0.0) (define dm_r 0)

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
(define i2s (lambda (v) (String.atom_to_string (Math.round v))))
;; 一位小数的定点格式（eta 用；to_fixed 返回数字，%g 打印会抖出 0.5000001）
(define f1s
  (lambda (v)
    (define n 0) (define t "") (define l 0)
    {
      (set! n (Math.round (* v 10)))
      (set! t (String.atom_to_string n))
      (while (< (String.length t) 2) (set! t (String.concat "0" t)))
      (set! l (String.length t))
      (String.concat (String.concat (String.slice t 0 (- l 1)) ".")
                     (String.slice t (- l 1) l))
    }))

(define f3s
  (lambda (v)
    (define n 0) (define s "") (define l 0)
    {
      (set! n (Math.round (* v 1000)))
      (set! s (String.atom_to_string n))
      (while (< (String.length s) 4) (set! s (String.concat "0" s)))
      (set! l (String.length s))
      (String.concat (String.concat (String.slice s 0 (- l 3)) ".")
                     (String.slice s (- l 3) l))
    }))

;; ---- 版面小工具（字号度量问宿主；文字一律显式给 px）----------------------

;; 字模行高（px → 行高；宿主给不出时按 px + 3 兜底）
(define font_lh
  (lambda (px)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (get_item fi 2)) (+ px 3))))

;; 墨迹高（「中」= U+4E2D 的基线上高 + 下深）：CJK 行框带降部留白，
;; 垂直居中一律按墨迹而不是行框（按行框居中的字整体偏上）。
;; 宿主给不出字形度量时（只有"预置字库"模式下少数 px 档才可能发生，见 gfx_font_ttf.c）
;; 按 0.8 × 行高估：实测 TTF 在 18/24/36px 上正是 18/24/36 = 0.8 × 行高（23/30/45）。
(define font_ink
  (lambda (px)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
    (define v 0)
    {
      (set! v (if (list? gm) (+ (get_item gm 1) (get_item gm 2)) 0))
      (if (< v 1) (set! v (min2 px (max2 1 (Math.round (* 0.8 (font_lh px)))))) #f)
      (max2 1 v)
    }))

;; 指定字号的文字宽（给 exit.scm 的按钮算宽用：它固定用宿主中号档位）。
;; 宿主量不出宽度时按「CJK 全角 = px、其余 0.55 px」估（同 tw）。
(define twpx
  (lambda (px s)
    (define w 0) (define n 0) (define i 0) (define cp 0)
    {
      (set! w (Gfx.text_width_px px s))
      (if (> w 0)
          w
          {
            (set! n (String.length s))
            (set! i 0)
            (set! w 0)
            (while (< i n)
              {
                (set! cp (String.charCodeAt i s))
                (if (>= cp 11904)
                    (set! w (+ w px))
                    (set! w (+ w (Math.round (* 0.55 px)))))
                (set! i (+ i 1))
              })
            w
          })
    }))

;; 一行文字的像素宽（当前字号）。宿主量不出宽度时按「CJK 全角 = px、其余 0.55 px」估。
(define tw
  (lambda (s)
    (define w 0) (define n 0) (define i 0) (define cp 0)
    {
      (set! w (Gfx.text_width_px FPX s))
      (if (> w 0)
          w
          {
            (set! n (String.length s))
            (set! i 0)
            (set! w 0)
            (while (< i n)
              {
                (set! cp (String.charCodeAt i s))
                (if (>= cp 11904)
                    (set! w (+ w FPX))
                    (set! w (+ w (Math.round (* 0.55 FPX)))))
                (set! i (+ i 1))
              })
            w
          })
    }))
;; 在 [y, y+h) 这个行里垂直居中时，墨迹顶的 y
(define vcen (lambda (y h) (+ y (Math.round (/ (- h FIH) 2)))))

;; 画一行字：(x, y) 是**行框**左上角、h 是行高，内部按墨迹居中
(define txt
  (lambda (s x y h r g b)
    (Gfx.draw_text_px FPX s x (vcen y h) r g b)))
;; 同上，横向以 cx 居中（按实测字宽，不用半角/全角估）
(define txtc
  (lambda (s cx y h r g b)
    (define w 0)
    {
      (set! w (tw s))
      (Gfx.draw_text_px FPX s (- cx (Math.floor (/ w 2))) (vcen y h) r g b)
    }))

(define in_rect
  (lambda (px py x y w h)
    (and (and (>= px x) (< px (+ x w)))
         (and (>= py y) (< py (+ y h))))))

;; ---- 布局计算 -------------------------------------------------------------

;; 字号 / 行距 / 栏高 / 键高（只依赖 FPX、K、SW、SH）
(define layout_metrics
  (lambda ()
    {
      (set! FLH (font_lh FPX))
      (set! FIH (font_ink FPX))
      ;; 行距：次级文字的最小排版单位。320 基准上 12px 字（行高 15 / 墨高 11）→ 13
      (set! RP (max2 (+ FIH 1) (Math.round (* 0.87 FLH))))
      (set! PADT (max2 1 (Math.round (* 2.0 K))))
      (set! PADTK (max2 2 (Math.round (* 3.0 K))))
      (set! GAP (max2 1 (Math.round (* 2.0 K))))
      (set! MX (max2 2 (Math.round (* 4.0 K))))
      (set! IMGAP (max2 2 (Math.round (* 8.0 K))))

      ;; 需求硬约束：顶栏与底栏同高 = round(1.6 × 中号行高)。
      ;; 唯一例外：右上角「退出」按钮的几何由 app/lib/exit.scm 自己按
      ;;   k = max(1, min(W/320, H/240)) 与**宿主中号**字号算（高 = max(16k, 中号行高+2k)），
      ;; 用户把中号字号调得远小于分辨率时它会比 1.6 行高还高 —— 此时把顶栏抬到装得下它，
      ;; 否则按钮会探出栏外压住数字键盘（与 dict/cnn/bird/vcodec 的顶栏同一处理）。
      (set! BK (max2 1.0 (min2 (/ (* 1.0 SW) 320.0) (/ (* 1.0 SH) 240.0))))
      (set! EXM (Math.round (* 4.0 BK)))
      (set! EXH (max2 (Math.round (* 16.0 BK))
                      (+ (font_lh MPX) (Math.round (* 2.0 BK)))))
      (set! EXW (max2 (Math.round (* 46.0 BK))
                      (+ (twpx MPX "退出") (Math.round (* 8.0 BK)))))
      (set! HDR_H (max2 (Math.round (* 1.6 FLH)) (+ EXH (Math.round (* 2.0 BK)))))
      (set! ST_H (Math.round (* 1.6 FLH)))
      (set! SY (- SH ST_H))

      ;; 键高：装得下一行字的墨迹，且不低于 1.05 倍行高（320 基准 → 16）
      (set! DH (max2 (+ FIH (* 2 PADT)) (Math.round (* 1.05 FLH))))
      (set! DY (+ HDR_H GAP))
      (set! PBY (+ (+ DY DH) PADT))
      (set! PBH (max2 2 (Math.round (* 0.4 FLH))))
    }))

;; 上下分区 + 中间结果区落位（自下而上排：状态行 → 胶片条 → 参数行 → 中间结果区）
(define layout_place
  (lambda ()
    (define n (DD.size))
    (define cnt 0)
    (define s_nat 0)
    (define s_w 0)
    (define s_max 0)
    (define s_h 0)
    (define colw 0)
    (define i 0)
    (define c 0)
    (define hst 0)
    (define nh 0)
    (define fixed 0)
    (define req 0)
    (define avail 0)
    (define main_top 0)
    (define lim 0)
    (define fsc 0)
    (define tot 0)
    {
      ;; ---- 胶片条（贴着状态行上方）----
      ;; 每枚缩略图 = FSC × (DD.size) 画布像素（整数倍，保持 1 像素 = 1 逻辑像素的清晰度），
      ;; FSC 首选 round(K)（320→1、480x360→2、960x720→3），整条放不下屏宽时收到 1。
      (set! cnt (DD.n))
      (set! FGAP (max2 1 (Math.round (* 2.0 K))))
      (set! fsc (max2 1 (Math.round (* 1.0 K))))
      (set! lim (Math.floor (/ (- (- SW (* 2 MX)) (* FGAP (- cnt 1)))
                              (* cnt (DD.size)))))
      (if (< lim 1) (set! lim 1) #f)
      (if (> fsc lim) (set! fsc lim) #f)
      (set! FSC fsc)
      (set! TH (* (DD.size) FSC))
      (set! FY (- (- SY PADTK) TH))
      (set! tot (- (* cnt (+ TH FGAP)) FGAP))          ; n×TH + (n−1)×FGAP
      (set! FX (+ MX (Math.floor (/ (- (- SW (* 2 MX)) tot) 2))))
      (if (< FX MX) (set! FX MX) #f)

      ;; ---- 采样参数行（按钮 + 其上方的标签行）----
      (set! PBRH DH)
      (set! PBRY (- (- (- FY PADTK) GAP) PBRH))
      (set! PBLY (- PBRY RP))
      (set! PBGAP (max2 2 (Math.round (* 6.0 K))))
      (set! PBW (Math.floor (/ (- (- SW (* 2 MX)) (* 3 PBGAP)) 4)))
      (set! PB1X (+ MX (Math.floor (/ (- (- SW (* 2 MX)) (+ (* 4 PBW) (* 3 PBGAP))) 2))))
      (set! PB2X (+ PB1X (+ PBW PBGAP)))
      (set! PB3X (+ PB2X (+ PBW PBGAP)))
      (set! PB4X (+ PB3X (+ PBW PBGAP)))

      ;; ---- 数字键盘（10 枚等分居中；单个键至少装得下一个数字）----
      (set! DGAP (max2 1 (Math.round (* 2.0 K))))
      (set! DIGW (Math.floor (/ (- (- SW (* 2 MX)) (* 9 DGAP)) 10)))
      (if (< DIGW (+ (tw "0") (* 2 PADT)))
          {
            (set! DGAP 1)
            (set! DIGW (Math.floor (/ (- (- SW (* 2 MX)) 9) 10)))
          }
          #f)
      (set! DGX (+ MX (Math.floor (/ (- (- SW (* 2 MX)) (+ (* 10 DIGW) (* 9 DGAP))) 2))))

      ;; ---- 顶栏按钮：右侧「退出」（exit.scm 自己按屏/字号算几何）向左让出位置 ----
      (set! PW (max2 (Math.round (* 46.0 K))
                     (+ (max2 (tw "暂停") (max2 (tw "继续") (tw "重放")))
                        (* 2 (Math.round (* 4.0 K))))))
      (set! PX (- (- (- (- SW EXW) EXM) (Math.round (* 6.0 K))) PW))

      ;; ---- 中间结果区：剩余高度里选块尺寸 BLK 与文字行数 ----
      (set! main_top (+ (+ PBY PBH) PADT))
      (set! avail (- PBLY main_top))
      (set! s_nat (max2 1 (Math.round (* 4.0 K))))        ; 320 基准：每个逻辑像素 4×4
      (set! IMGX (+ MX (max2 1 (Math.round (* 4.0 K)))))
      ;; 横向：两图 + 右侧说明列（说明列放不下就整列去掉，两图居中）
      (set! colw (tw COL3))
      (set! s_w (Math.floor (/ (- (- (- (- SW MX) IMGX) (* 2 IMGAP)) colw) (* 2 n))))
      (set! SHOW_COL (if (>= s_w 1) 1 0))
      (if (== SHOW_COL 0)
          (set! s_w (Math.floor (/ (- (- SW (* 2 IMGX)) IMGAP) (* 2 n))))
          #f)
      (set! s_max (min2 s_nat s_w))
      (if (< s_max 1) (set! s_max 1) #f)

      ;; 组合优先级：先「标题行 + 两行提示」全画，竖向放不下才依次去掉
      ;; （先减提示行，再去标题行，最后才压图；图是本 App 的主画面）
      (set! i 0)
      (set! AV_OK 0)
      (while (and (== AV_OK 0) (< i 6))
        {
          (set! c (get_item COMBOS i))
          (set! hst (get_item c 0))
          (set! nh (get_item c 1))
          (set! fixed (+ (+ (if (> hst 0) RP 0) PADT) (+ PADT RP)))     ; 标题行 + 图 + 标签行
          (if (> nh 0) (set! fixed (+ fixed (+ PADT (* nh RP)))) #f)    ; 提示行
          (set! s_h (Math.floor (/ (- avail fixed) n)))
          (if (> s_h s_max) (set! s_h s_max) #f)
          (if (>= s_h 1)
              { (set! BLK s_h) (set! SHOW_TITLE hst) (set! NHINT nh) (set! AV_OK 1) }
              #f)
          (set! i (+ i 1))
        })
      (if (== AV_OK 0)
          { (set! BLK 1) (set! SHOW_TITLE 0) (set! NHINT 0) }
          #f)

      ;; ---- 中间结果区落位（竖向余量上下均分）----
      (set! req (+ (+ (if (> SHOW_TITLE 0) RP 0) PADT) (+ PADT RP)))
      (if (> NHINT 0) (set! req (+ req (+ PADT (* NHINT RP)))) #f)
      (set! IS (* (DD.size) BLK))
      (set! req (+ req IS))
      (set! MY (+ main_top (Math.floor (/ (- avail req) 2))))
      (if (< MY main_top) (set! MY main_top) #f)
      (set! IMGY (+ (+ MY (if (> SHOW_TITLE 0) RP 0)) PADT))
      (set! LABY (+ (+ IMGY IS) PADT))
      (set! HNT1 (+ LABY RP))
      (set! HNT2 (+ HNT1 RP))

      ;; 两图横向落位：有说明列就靠左排，没有就整体居中
      (if (== SHOW_COL 1)
          {
            (set! IMGX2 (+ IMGX (+ IS IMGAP)))
            (set! TXTX (+ IMGX2 (+ IS IMGAP)))
            ;; 说明列的行数按图高截断（图很小时少画几行，免得压到下面的提示行）
            (set! NCOL (Math.floor (/ (+ IS (+ PADT RP)) RP)))
            (if (> NCOL 5) (set! NCOL 5) #f)
            (if (< NCOL 1) (set! NCOL 1) #f)
            ;; 图小到连两行说明都放不下 → 整列不画（把宽度让给图）
            (if (< IS (+ (* 2 RP) PADT)) (set! SHOW_COL 0) #f)
          }
          {
            (set! IMGX (Math.floor (/ (- SW (+ (* 2 IS) IMGAP)) 2)))
            (set! IMGX2 (+ IMGX (+ IS IMGAP)))
            (set! TXTX IMGX2)
            (set! NCOL 0)
          })
      (if (< IMGX MX) (set! IMGX MX) #f)
    }))

;; 版面诊断行（e2e / 探针据此把逻辑坐标换算成点击位置、核对栏高与几何；
;; 全部是 key=value，任意分辨率/字号下都成立，脚本不写死基准坐标）
(define diag_layout
  (lambda ()
    {
    (display "[denoise] layout")
    (display " screen=") (display SW) (display "x") (display SH)
    (display " k=") (display (Math.to_fixed K 3))
    (display " fpx=") (display FPX)
    (display " flh=") (display FLH)
    (display " fih=") (display FIH)
    (display " rp=") (display RP)
    (display " mx=") (display MX)
    (display " padtk=") (display PADTK)
    (display " hdr_h=") (display HDR_H)
    (display " st_h=") (display ST_H)
    (display " sy=") (display SY)
    (display " dh=") (display DH)
    (display " dy=") (display DY)
    (display " digx=") (display DGX)
    (display " digw=") (display DIGW)
    (display " dgap=") (display DGAP)
    (display " pby=") (display PBY)
    (display " pbh=") (display PBH)
    (display " px=") (display PX)
    (display " pw=") (display PW)
    (display " exw=") (display EXW)
    (display " exh=") (display EXH)
    (display " mpx=") (display MPX)
    (display " exm=") (display EXM)
    (display " blk=") (display BLK)
    (display " is=") (display IS)
    (display " my=") (display MY)
    (display " imgy=") (display IMGY)
    (display " imgh=") (display IS)
    (display " imgx=") (display IMGX)
    (display " imgx2=") (display IMGX2)
    (display " txtx=") (display TXTX)
    (display " col=") (display SHOW_COL)
    (display " ncol=") (display NCOL)
    (display " title=") (display SHOW_TITLE)
    (display " nhint=") (display NHINT)
    (display " laby=") (display LABY)
    (display " hnt1=") (display HNT1)
    (display " hnt2=") (display HNT2)
    (display " pbl_y=") (display PBLY)
    (display " pbr_y=") (display PBRY)
    (display " pbr_h=") (display PBRH)
    (display " pbw=") (display PBW)
    (display " pbgap=") (display PBGAP)
    (display " pb1x=") (display PB1X)
    (display " fsc=") (display FSC)
    (display " th=") (display TH)
    (display " fgap=") (display FGAP)
    (display " fx=") (display FX)
    (display " fy=") (display FY)
    (display " n=") (display (DD.n))
    (newline)
    ;; 旧字段名（IS / IMGX / IMGX2 / IMGY / PB1X / PBW / PBRY / TH / FX / FY）在上一行
    ;; 以小写给全，这里再给一份等值的旧名，老脚本不必改解析：
    (display "[denoise] layout_legacy IS=") (display IS)
    (display " IMGX=") (display IMGX) (display " IMGX2=") (display IMGX2)
    (display " IMGY=") (display IMGY) (display " PB1X=") (display PB1X)
    (display " PBW=") (display PBW) (display " PBRY=") (display PBRY)
    (display " TH=") (display TH) (display " FX=") (display FX)
    (display " FY=") (display FY) (display " n=") (display (DD.n)) (newline)

    }))

(define relayout
  (lambda ()
    (define guard 0)
    (define pm 12)
    {
      (set! SW (max2 1 (Gfx.width)))
      (set! SH (max2 1 (Gfx.height)))
      (set! K (min2 (/ (* 1.0 SW) 320.0) (/ (* 1.0 SH) 240.0)))
      (if (< K 0.1) (set! K 0.1) #f)

      ;; 正文取宿主「中号」档位；大到版面放不下时按 1px 步进回收（下限 8）
      (set! pm (clampv (Math.round (Gfx.font_role_px 1)) 8 48))
      (set! MPX pm)          ; 宿主中号档位（exit.scm 的按钮几何按它算）
      (set! FPX pm)
      (set! AV_OK 0)
      (set! guard 0)
      (while (and (== AV_OK 0) (< guard 48))
        {
          (layout_metrics)
          (layout_place)
          (if (== AV_OK 0)
              (if (> FPX 8)
                  (set! FPX (- FPX 1))
                  (set! AV_OK 1))
              #f)
          (set! guard (+ guard 1))
        })

      (if (not (== b_p1 0)) (place_buttons) #f)
      ;; 让 exit.scm 的「退出」按钮在**本 App 的顶栏**里垂直居中（它自己按屏/字号算宽高）
      (EX.set_bar_h HDR_H)
      (diag_layout)
    }))

;; ---- 按钮初始化 / 落位 -----------------------------------------------------

;; 按钮标签字号：显式给 px（0x200|px = 512+px），与正文同一档 → 改字号时一起变；
;; 不碰 (Gfx.set_font) 的进程级单例状态（跨 App 不串扰）。
(define BFID
  (lambda ()
    (+ 512 FPX)))

(define style_btn
  (lambda (b label sz)
    {
      (BTN.set_label b label)
      (BTN.set_font b (BFID))
      (BTN.set_radius b (max2 2 (Math.round (* 3.0 K))))
      (BTN.set_text_color b TXT_R TXT_G TXT_B)
      (BTN.set_bg b PAN_R PAN_G PAN_B)
      (BTN.set_active_bg b ACC_R ACC_G ACC_B)
      (BTN.set_size b sz DH)
    }))

;; 只改几何（按钮已存在时；分辨率/字号/步数变化后由 (relayout) 调用）
(define place_buttons
  (lambda ()
    {
      (BTN.set_font b_p1 (BFID))
      (BTN.set_font b_p2 (BFID))
      (BTN.set_font b_p3 (BFID))
      (BTN.set_font b_new (BFID))
      (BTN.set_font b_pause (BFID))
      (BTN.set_size b_p1 PBW PBRH)
      (BTN.set_pos b_p1 PB1X PBRY)
      (BTN.set_size b_p2 PBW PBRH)
      (BTN.set_pos b_p2 PB2X PBRY)
      (BTN.set_size b_p3 PBW PBRH)
      (BTN.set_pos b_p3 PB3X PBRY)
      (BTN.set_size b_new PBW PBRH)
      (BTN.set_pos b_new PB4X PBRY)
      ;; 顶栏「暂停/继续/重放」：栏内垂直居中
      (BTN.set_size b_pause PW DH)
      (BTN.set_pos b_pause PX (Math.round (/ (- HDR_H DH) 2)))

      (set! ui_i 0)
      (while (< ui_i 10)
        {
          (set! db (get_item b_dig ui_i))
          (BTN.set_font db (BFID))
          (BTN.set_radius db (max2 2 (Math.round (* 3.0 K))))
          (BTN.set_size db DIGW DH)
          (BTN.set_pos db (+ DGX (* ui_i (+ DIGW DGAP))) DY)

          (set! db (get_item b_on ui_i))
          (BTN.set_font db (BFID))
          (BTN.set_radius db (max2 2 (Math.round (* 3.0 K))))
          (BTN.set_size db DIGW DH)
          (BTN.set_pos db (+ DGX (* ui_i (+ DIGW DGAP))) DY)
          (set! ui_i (+ ui_i 1))
        })
    }))

(define setup_buttons
  (lambda ()
    {
      (set! b_p1 (BTN.new))
      (style_btn b_p1 "步数" PBW)
      (BTN.set_border b_p1 FRM_R FRM_G FRM_B)

      (set! b_p2 (BTN.new))
      (style_btn b_p2 "0.0" PBW)
      (BTN.set_border b_p2 FRM_R FRM_G FRM_B)

      (set! b_p3 (BTN.new))
      (style_btn b_p3 "对数" PBW)
      (BTN.set_border b_p3 FRM_R FRM_G FRM_B)

      (set! b_pause (BTN.new))
      (style_btn b_pause "暂停" PW)
      (BTN.set_border b_pause FRM_R FRM_G FRM_B)

      ;; 「新噪声」从顶栏挪到采样参数行（右端），旁边就是它换出来的种子
      (set! b_new (BTN.new))
      (style_btn b_new "种子" PBW)
      (BTN.set_border b_new FRM_R FRM_G FRM_B)

      (set! b_dig (cdr '(0)))
      (set! b_on (cdr '(0)))
      (set! ui_i 0)
      (while (< ui_i 10) {
        (set! db (BTN.new))
        (BTN.set_label db (String.fromCharCode (+ 48 ui_i)))
        (BTN.set_font db (BFID))
        (BTN.set_radius db (max2 2 (Math.round (* 3.0 K))))
        (BTN.set_text_color db 176 188 206)
        (BTN.set_bg db PAN_R PAN_G PAN_B)
        (BTN.set_active_bg db 70 92 122)
        (BTN.set_size db DIGW DH)
        (BTN.set_pos db (+ DGX (* ui_i (+ DIGW DGAP))) DY)
        (push b_dig db)

        (set! db (BTN.new))
        (BTN.set_label db (String.fromCharCode (+ 48 ui_i)))
        (BTN.set_font db (BFID))
        (BTN.set_radius db (max2 2 (Math.round (* 3.0 K))))
        (BTN.set_text_color db 8 12 20)
        (BTN.set_bg db ACC_R ACC_G ACC_B)
        (BTN.set_active_bg db ACC_R ACC_G ACC_B)
        (BTN.set_size db DIGW DH)
        (BTN.set_pos db (+ DGX (* ui_i (+ DIGW DGAP))) DY)
        (push b_on db)

        (set! ui_i (+ ui_i 1))
      })
      (place_buttons)
    }))

;; ---- 生成控制 -------------------------------------------------------------

;; 成品质量闸门：这个小模型对个别噪声会给出**近乎空白**的结果（实测 8 步约 1/4），
;; 而本 App 不做分类验证、空白图也没有观赏价值 → 自动换噪声重试（最多 3 次）。
;; 阈值用"墨像素数"（x̂₀ > 0 的个数，16×16 = 256 像素）：本模型实测正常数字
;; 9~61（"1" 最瘦也有 9），空白才 ≤ 3，故闸门取 5。
(define ink_count
  (lambda (lst)
    (define i 0) (define n 0) (define v 0.0)
    {
      (set! i 0)
      (set! n 0)
      (while (< i (* (DD.size) (DD.size))) {
        (set! v (get_item lst i))
        (if (> v 0.0) (set! n (+ n 1)) #f)
        (set! i (+ i 1))
      })
      n
    }))

;; 把 GUI 上的采样参数交给内核（每次 (DD.start)/(DD.replay) 之前调用）
(define apply_params
  (lambda ()
    {
      (DD.set_spacing p_space)
      (DD.set_eta p_eta)
      (DD.set_seed p_seed)
    }))

;; 换一个新种子（1..99999）；噪声由它决定，所以"种子"就是把这张图钉住的凭据
(define new_seed
  (lambda ()
    {
      (set! p_seed (+ 1 (Math.floor (* 99999 (Math.random)))))
    }))

;; 真正启动一次采样（不碰重试计数）
(define begin_sample
  (lambda (cls)
    {
      (display "[denoise] start cls=") (display cls)
      (display " seed=") (display p_seed)
      (display " steps=") (display p_steps)
      (display " eta=") (display (f1s p_eta))
      (display " spacing=") (display p_space) (newline)
      (set! digit cls)
      (set! paused #f)
      (set! view_step -1)
      (set! dirty #t)
      (apply_params)
      (DD.start cls p_steps)
    }))

;; 用户主动发起（换类别 / 新噪声）：换新种子、重试计数清零
(define start_sample
  (lambda (cls)
    {
      (set! retry 0)
      (set! msg "")
      (new_seed)
      (begin_sample cls)
    }))

(define replay
  (lambda ()
    {
      (apply_params)
      (set! paused #f)
      (set! view_step -1)
      (set! dirty #t)
      (DD.replay p_steps)
      (display "[denoise] replay steps=") (display p_steps)
      (display " eta=") (display (f1s p_eta))
      (display " spacing=") (display p_space) (newline)
    }))

;; ---- 采样参数（点一下换下一档，然后**用同一份噪声重跑**，便于同条件对比）----

;; 步数：4 → 6 → 8 → 12 → 16 → 4 …
(define next_steps
  (lambda ()
    (define i 0) (define k 0) (define n 0)
    {
      (set! n (length STEPS_CHOICES))
      (set! k 0)
      (set! i 0)
      (while (< i n) {
        (if (== (get_item STEPS_CHOICES i) p_steps) (set! k (+ i 1)) #f)
        (set! i (+ i 1))
      })
      (if (>= k n) (set! k 0) #f)
      (set! p_steps (get_item STEPS_CHOICES k))
      (set! retry 0)
      (set! msg "")
      ;; **先**重跑（内核在 launch 里同步写入新的总步数），**再**重排——否则 (relayout)
      ;; 读到的还是旧的 (DD.n)，胶片条会按旧格数居中；换完步数后条子就歪了。
      (replay)
      (relayout)          ; 步数变了 → 胶片条格数/宽度/居中要重算
    }))

;; η：0 → 0.5 → 1.0 → 0 …
(define next_eta
  (lambda ()
    {
      (set! p_eta (if (> p_eta 0.75) 0.0 (if (> p_eta 0.25) 1.0 0.5)))
      (set! retry 0)
      (set! msg "")
      (replay)
    }))

;; 时间步取法：log-SNR 等分 ↔ 按 t 均分
(define next_space
  (lambda ()
    {
      (set! p_space (if (== p_space 0) 1 0))
      (set! retry 0)
      (set! msg "")
      (replay)
    }))

;; ---- 绘制 ---------------------------------------------------------------

;; 把 n×n 的灰度图（n = (DD.size)，当前 16）放大画到 (x,y)：每块 s×s 像素，
;;   源图每 step 像素取一个。s=BLK, step=1：中间结果大图；s=FSC：胶片条缩略图。
;;   值域 [-1,1]：**墨 = +1（亮）**、底色 = −1（暗）—— 与训练数据一致
;;   （MNIST 是黑底白字，归一化后墨为正；参考实现 toUint8(x)=(x*0.5+0.5)*255）。
(define draw_img
  (lambda (lst x y s step)
    (define n (Math.floor (/ (DD.size) step)))
    (define gx 0) (define gy 0) (define v 0.0) (define ink 0.0)
    (define r 0) (define g 0) (define b 0)
    {
      (set! gy 0)
      (while (< gy n) {
        (set! gx 0)
        (while (< gx n) {
          (set! v (get_item lst (+ (* (* gy (DD.size)) step) (* gx step))))
          (set! ink (+ 0.5 (* 0.5 v)))          ; 0 = 底色，1 = 满墨
          (if (< ink 0.0) (set! ink 0.0) #f)
          (if (> ink 1.0) (set! ink 1.0) #f)
          (set! r (Math.round (+ IMG_R (* ink (- INK_R IMG_R)))))
          (set! g (Math.round (+ IMG_G (* ink (- INK_G IMG_G)))))
          (set! b (Math.round (+ IMG_B (* ink (- INK_B IMG_B)))))
          (Gfx.fill_rect (+ x (* gx s)) (+ y (* gy s)) s s r g b)
          (set! gx (+ gx 1))
        })
        (set! gy (+ gy 1))
      })
    }))

(define draw_header
  (lambda ()
    (define sx 0) (define avail 0)
    {
      (Gfx.fill_rect 0 0 SW HDR_H HDR_R HDR_G HDR_B)
      ;; 标题：顶栏内墨迹垂直居中（不是贴顶 3px：栏高跟着字号变）
      (txt TITLE0 MX 0 HDR_H TXT_R TXT_G TXT_B)

      ;; 「n/N 状态词」：紧挨标题右边排；顶栏放不下就先只显示「n/N」
      (set! st_l (String.concat (i2s (DD.i)) "/"))
      (set! st_l (String.concat st_l (i2s (DD.n))))
      (if paused
          (set! st_r "已暂停")
          (if (DD.running)
              (set! st_r "生成中")
              (if (DD.ready)
                  (if (> (DD.i) 0)
                      (set! st_r "完成")
                      (set! st_r "就绪"))
                  (set! st_r "载入"))))
      (set! sx (+ (+ MX (tw TITLE0)) (max2 2 (Math.round (* 0.5 FLH)))))
      (set! avail (- (- PX sx) PADT))
      (if (<= (+ (tw st_l) (+ (tw " ") (tw st_r))) avail)
          (set! st_l (String.concat st_l (String.concat " " st_r)))
          #f)
      (if (<= (tw st_l) avail)
          (txt st_l sx 0 HDR_H DIM_R DIM_G DIM_B)
          #f)

      (if paused
          { (BTN.set_label b_pause "继续") (BTN.draw_state b_pause #f) }
          (if (DD.running)
              { (BTN.set_label b_pause "暂停") (BTN.draw_state b_pause #f) }
              { (BTN.set_label b_pause "重放") (BTN.draw_state b_pause #f) }))
    }))

(define draw_digits
  (lambda ()
    {
      (set! ui_i 0)
      (while (< ui_i 10) {
        (if (== ui_i digit)
            (BTN.draw_state (get_item b_on ui_i) #f)
            (BTN.draw_state (get_item b_dig ui_i) #f))
        (set! ui_i (+ ui_i 1))
      })
    }))

;; 当前这一步的计算进度条（一步要跑几秒，没有它界面就像卡死）
(define draw_progress
  (lambda ()
    {
      (Gfx.fill_rect MX PBY (- SW (* 2 MX)) PBH PAN_R PAN_G PAN_B)
      (if (DD.running)
          {
            (set! dm_v (DD.step_frac))
            (set! dm_r (Math.round (* (- SW (* 2 MX)) dm_v)))
            (if (> dm_r 0)
                (Gfx.fill_rect MX PBY dm_r PBH ACC_R ACC_G ACC_B)
                #f)
          }
          #f)
    }))

;; 大图区：左 x_t（含噪输入）、右 x̂₀（干净图估计）
(define draw_main
  (lambda ()
    (define i 0) (define cy 0)
    {
      (set! ui_j (- 0 1))
      (if (>= view_step 0) (set! ui_j view_step) #f)

      ;; 标题行：把「每个逻辑像素画几×几」写成**实际值**（BLK 随分辨率/版面变）
      (if (> SHOW_TITLE 0)
          {
            (set! st_l (String.concat "中间结果 · " (i2s (DD.size))))
            (set! st_l (String.concat st_l "×"))
            (set! st_l (String.concat st_l (i2s (DD.size))))
            (set! st_l (String.concat st_l "（每个逻辑像素画 "))
            (set! st_l (String.concat st_l (i2s BLK)))
            (set! st_l (String.concat st_l "×"))
            (set! st_l (String.concat st_l (i2s BLK)))
            (set! st_l (String.concat st_l " 画布像素）"))
            (txt st_l MX MY RP 150 168 192)
          }
          #f)

      ;; ---- 左：含噪输入 x_t（IS×IS = DD.size 个 BLK×BLK 画布像素）----
      (Gfx.draw_rect (- IMGX 2) (- IMGY 2) (+ IS 4) (+ IS 4) FRM_R FRM_G FRM_B)
      (if (>= ui_j 0)
          (if (< ui_j (DD.hcount))
              (draw_img (DD.hxt ui_j) IMGX IMGY BLK 1)
              (Gfx.fill_rect IMGX IMGY IS IS IMG_R IMG_G IMG_B))
          (draw_img (DD.xt) IMGX IMGY BLK 1))

      ;; ---- 右：干净估计 x0 ----
      (Gfx.draw_rect (- IMGX2 2) (- IMGY 2) (+ IS 4) (+ IS 4) FRM_R FRM_G FRM_B)
      (if (> (DD.hcount) 0)
          (if (>= ui_j 0)
              (if (< ui_j (DD.hcount))
                  (draw_img (DD.hx0 ui_j) IMGX2 IMGY BLK 1)
                  (Gfx.fill_rect IMGX2 IMGY IS IS IMG_R IMG_G IMG_B))
              (draw_img (DD.x0) IMGX2 IMGY BLK 1))
          {
            (Gfx.fill_rect IMGX2 IMGY IS IS IMG_R IMG_G IMG_B)
            (txtc "…" (+ IMGX2 (Math.floor (/ IS 2))) IMGY IS DIM_R DIM_G DIM_B)
          })

      ;; ---- 图下小标签 ----
      (txtc "x_t" (+ IMGX (Math.floor (/ IS 2))) LABY RP DIM_R DIM_G DIM_B)
      (txtc "x0" (+ IMGX2 (Math.floor (/ IS 2))) LABY RP DIM_R DIM_G DIM_B)

      ;; ---- 右侧说明列（图片很小时靠文字讲清楚；行数 NCOL 按图高截断）----
      (if (> SHOW_COL 0)
          {
            (set! i 0)
            (while (< i NCOL)
              {
                (set! cy (+ IMGY (* i RP)))
                (if (== i 0)
                    (txt COL0 TXTX cy RP TXT_R TXT_G TXT_B)
                    (if (== i 1)
                        (txt COL1 TXTX cy RP DIM_R DIM_G DIM_B)
                        (if (== i 2)
                            (txt COL2 TXTX cy RP TXT_R TXT_G TXT_B)
                            (if (== i 3)
                                (txt COL3 TXTX cy RP DIM_R DIM_G DIM_B)
                                (txt COL4 TXTX cy RP 96 108 128)))))
                (set! i (+ i 1))
              })
          }
          #f)

      ;; ---- 文字提示（竖向空间不足时依次减少行数）----
      (if (> NHINT 0) (txt HINT1 MX HNT1 RP DIM_R DIM_G DIM_B) #f)
      (if (> NHINT 1) (txt HINT2 MX HNT2 RP DIM_R DIM_G DIM_B) #f)
    }))

;; ---- 采样参数区（每枚按钮带标签）---------------------------------------

(define draw_params
  (lambda ()
    {
      ;; 每枚按钮上方一个标签（说明这枚按钮调什么），按钮本身只显示当前取值
      (txtc "步数" (+ PB1X (Math.floor (/ PBW 2))) PBLY RP DIM_R DIM_G DIM_B)
      (txtc "随机性" (+ PB2X (Math.floor (/ PBW 2))) PBLY RP DIM_R DIM_G DIM_B)
      (txtc "时间步取法" (+ PB3X (Math.floor (/ PBW 2))) PBLY RP DIM_R DIM_G DIM_B)
      (txtc "种子" (+ PB4X (Math.floor (/ PBW 2))) PBLY RP DIM_R DIM_G DIM_B)

      ;; 按钮：只显示取值（标题已经在上面）
      (BTN.set_label b_p1 (i2s p_steps))
      (BTN.draw_state b_p1 #f)
      (BTN.set_label b_p2 (f1s p_eta))
      (BTN.draw_state b_p2 #f)
      (if (== p_space 0)
          (BTN.set_label b_p3 "对数")
          (BTN.set_label b_p3 "均分"))
      (BTN.draw_state b_p3 (if (== p_space 0) #f ACC_R))
      (BTN.set_label b_new (i2s p_seed))
      (BTN.draw_state b_new #f)
    }))

;; 胶片条：每一步一枚 x̂₀ 缩略图（每逻辑像素 FSC×FSC；未跑到的画空框，跑到即显影）
(define draw_film
  (lambda ()
    {
      (Gfx.fill_rect MX (- FY PADTK) (- SW (* 2 MX)) (+ TH (* 2 PADTK)) PAN_R PAN_G PAN_B)
      (set! ui_i 0)
      (while (< ui_i (DD.n)) {
        (set! ui_j (+ FX (* ui_i (+ TH FGAP))))
        (if (< ui_i (DD.hcount))
            (draw_img (DD.hx0 ui_i) ui_j FY FSC 1)
            (Gfx.fill_rect ui_j FY TH TH IMG_R IMG_G IMG_B))
        (if (== ui_i view_step)
            (Gfx.draw_rect (- ui_j 1) (- FY 1) (+ TH 2) (+ TH 2) ACC_R ACC_G ACC_B)
            (Gfx.draw_rect (- ui_j 1) (- FY 1) (+ TH 2) (+ TH 2) FRM_R FRM_G FRM_B))
        (set! ui_i (+ ui_i 1))
      })
    }))

(define draw_status
  (lambda ()
    (define bty 0) (define rw 0)
    {
      ;; 底栏（状态行）：高 = 顶栏高 = round(1.6 × 中号行高)，文字墨迹垂直居中
      (Gfx.fill_rect 0 SY SW ST_H BG_R BG_G BG_B)
      (set! bty (+ SY 0))
      ;; 左边：**噪声种子**（这张图的凭据）+ 当前/回看的步信息；有提示语时优先显示
      (if (not (String.equals msg ""))
          (set! st_l msg)
          {
            (set! st_l (String.concat "种子 " (i2s p_seed)))
            (if (> (DD.i) 0)
                (if (>= view_step 0)
                    {
                      (set! st_l (String.concat st_l "  回看 "))
                      (set! st_l (String.concat st_l (i2s view_step)))
                      (set! st_l (String.concat st_l "/"))
                      (set! st_l (String.concat st_l (i2s (- (DD.n) 1))))
                      (set! st_l (String.concat st_l "  t="))
                      (set! st_l (String.concat st_l (i2s (DD.h_t view_step))))
                    }
                    {
                      (set! st_l (String.concat st_l "  t="))
                      (set! st_l (String.concat st_l (i2s (DD.t_of))))
                      (set! st_l (String.concat st_l "  abar="))
                      (set! st_l (String.concat st_l (f3s (DD.ab_of))))
                    })
                {
                  (set! st_l (String.concat st_l "  "))
                  (set! st_l (String.concat st_l (i2s p_steps)))
                  (set! st_l (String.concat st_l " 步待跑"))
                })
          })
      (txt st_l MX bty ST_H DIM_R DIM_G DIM_B)

      ;; 右边：本步耗时（按实测字宽右对齐；与左串挤在一起时就不画）
      (if (> (DD.i) 0)
          {
            (set! st_r (String.concat (i2s (DD.ms_of)) " ms/步"))
            (set! rw (tw st_r))
            (set! ui_i (- (- SW MX) rw))
            (if (> ui_i (+ (+ MX (tw st_l)) (max2 2 (Math.round (* 0.5 FLH)))))
                (txt st_r ui_i bty ST_H DIM_R DIM_G DIM_B)
                #f)
          }
          #f)
    }))

(define render
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW SH BG_R BG_G BG_B)
      (draw_header)
      (draw_digits)
      (draw_progress)
      (draw_main)
      (draw_params)
      (draw_film)
      (draw_status)
      (EX.draw_button)
      (Gfx.refresh)
    }))

;; 计算中只重画进度条与状态行（大图/胶片条在整步完成时才变）
(define render_progress
  (lambda ()
    {
      (draw_progress)
      (draw_status)
      (EX.draw_button)
      (Gfx.refresh)
    }))

(define draw_loading
  (lambda (msg sub)
    {
      (Gfx.fill_rect 0 0 SW SH BG_R BG_G BG_B)
      (txt TITLE0 MX 0 HDR_H TXT_R TXT_G TXT_B)
      (txtc msg (Math.floor (/ SW 2)) (Math.floor (/ SH 3)) RP TXT_R TXT_G TXT_B)
      (txtc sub (Math.floor (/ SW 2)) (+ (Math.floor (/ SH 3)) RP) RP DIM_R DIM_G DIM_B)
      (Gfx.refresh)
    }))

(define draw_error
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW SH BG_R BG_G BG_B)
      (txt TITLE0 MX 0 HDR_H TXT_R TXT_G TXT_B)
      (txtc "无法载入模型权重" (Math.floor (/ SW 2)) (Math.floor (/ SH 3))
            RP WARN_R WARN_G WARN_B)
      (set! st_l (String.concat "路径 " MODEL_PATH))
      (txtc st_l (Math.floor (/ SW 2)) (+ (Math.floor (/ SH 3)) RP) RP DIM_R DIM_G DIM_B)
      (set! st_l (String.concat "原因 " (DD.error)))
      (txtc st_l (Math.floor (/ SW 2)) (+ (Math.floor (/ SH 3)) (* 2 RP)) RP DIM_R DIM_G DIM_B)
      (txtc "用 tools/export_dd_weights.py 从训练工程重新导出"
            (Math.floor (/ SW 2)) (+ (Math.floor (/ SH 3)) (* 3 RP)) RP 96 108 128)
      (EX.draw_button)
      (Gfx.refresh)
    }))

;; ---- 触屏命中 -------------------------------------------------------------

;; 控件码：0=无，1..10=数字键（类别=码-1），20=暂停/继续/重放，
;;         30/31/32=采样参数（步数 / η / 时间步取法），33=新噪声，100+i=胶片条第 i 步
(define hit_test
  (lambda (px py)
    {
      (set! hit_d 0)
      (set! ui_i 0)
      (while (< ui_i 10) {
        (if (BTN.hit (get_item b_dig ui_i) px py) (set! hit_d (+ ui_i 1)) #f)
        (set! ui_i (+ ui_i 1))
      })
      (if (> hit_d 0)
          hit_d
          (if (BTN.hit b_pause px py)
              20
              (if (BTN.hit b_p1 px py)
                      30
                      (if (BTN.hit b_p2 px py)
                          31
                          (if (BTN.hit b_p3 px py)
                              32
                              (if (BTN.hit b_new px py)
                              33
                              (if (in_rect px py (- FX 1) (- FY 2) (+ (* (DD.n) (+ TH FGAP)) 2) (+ TH 4))
                      {
                        (set! ui_i 0)
                        (set! ui_j 0)
                        (while (< ui_i (DD.n)) {
                          (set! db (+ FX (* ui_i (+ TH FGAP))))
                          (if (in_rect px py (- db 1) (- FY 1) (+ TH 2) (+ TH 2))
                              (set! ui_j (+ 100 ui_i))
                              #f)
                          (set! ui_i (+ ui_i 1))
                        })
                                ui_j
                              }
                              0)))))))
    }))

(define act
  (lambda (code)
    {
    (display "[denoise] tap=") (display code) (newline)
    (cond ((and (>= code 1) (<= code 10)) (start_sample (- code 1)))
          ((== code 20)
           (if paused
               {
                 (set! paused #f)
                 (set! view_step -1)
                 (set! dirty #t)
                 (display "[denoise] resume") (newline)
               }
               (if (DD.running)
                   {
                     (set! paused #t)
                     (set! dirty #t)
                     (display "[denoise] pause") (newline)
                   }
                   (if (== (DD.i) (DD.n))
                       (replay)
                       { (set! paused #f) (set! view_step -1) (set! dirty #t) }))))
          ((== code 33) (start_sample digit))
          ((== code 30) (next_steps))
          ((== code 31) (next_eta))
          ((== code 32) (next_space))
          ((>= code 100)
           (if (< (- code 100) (DD.hcount))
               {
                 (set! view_step (- code 100))
                 (set! paused #t)
                 (set! dirty #t)
                 (display "[denoise] view=") (display view_step)
                 (display "/") (display (- (DD.n) 1)) (newline)
               }
               #f))
          (else #f))
    }))

;; ---- 每拍 --------------------------------------------------------------

;; 说明：本函数最后一句必须是 (DD.tick)。协程让出时会把控制权交回**更早的某一拍**
;; 的帧，那之后的语句可能被重放，所以它们只能是纯读取/幂等的绘制。
(define tick
  (lambda ()
    {
      (set! tp (Touch.take_press))
      (set! tr (Touch.take_release))
      (set! tx (Touch.x))
      (set! ty (Touch.y))

      (if tp (set! armed (hit_test tx ty)) #f)
      (if tr
          {
            (if (and (> armed 0) (== (hit_test tx ty) armed))
                (act armed)
                #f)
            (set! armed 0)
          }
          #f)

      (EX.check)

      (if (and loaded (not load_failed) dirty)
          {
            (render)
            (set! dirty #f)
          }
          #f)

      ;; 每完成一步打一行诊断（e2e 断言用：步号/t/ᾱ/耗时都在里面）
      (if (and loaded (not load_failed) (DD.take_step))
          {
            (display "[denoise] step=") (display (DD.i))
            (display "/") (display (DD.n))
            (display " t=") (display (DD.t_of))
            (display " ab=") (display (Math.to_fixed (DD.ab_of) 4))
            (display " ms=") (display (DD.ms_of))
            (display " frac=") (display (Math.to_fixed (DD.step_frac) 2))
            (newline)
            (set! dirty #t)
            ;; 跑完整张图 → 检查成品墨量；空白就自动换噪声重来（最多 3 次）
            (if (and (== (DD.i) (DD.n)) (< (ink_count (DD.x0)) 5) (< retry 3))
                {
                  (set! retry (+ retry 1))
                  (set! msg (String.concat "空白结果，换噪声重试 " (i2s retry)))
                  (display "[denoise] blank retry=") (display retry) (newline)
                  (new_seed)
                  (begin_sample digit)
                }
                #f)
          }
          #f)

      ;; 计算中就每拍刷一次进度条（画的是上一拍推进到的位置，够用且幂等）
      (if (and loaded (not load_failed) (DD.busy) (not paused))
          (render_progress)
          #f)

      ;; 本拍最后一句：推进一片计算（协程让出后尾部语句可能被重放，故不放别的语句）
      (if (and loaded (not load_failed) (DD.busy) (not paused))
          (DD.tick)
          #f)
    }))

;; ---- 启动 --------------------------------------------------------------

(relayout)
(setup_buttons)
;; 单帧预算：默认一个时间片 312500 条 IL（≈10ms），而一次推理要几百 M 条 IL。
;; 调到 900000 条 —— 计算期间单帧 ~25ms（≈35fps，进度条照样在动），总时长约 1/3。
(App.set_timeslice 900000)
(EX.install_with render)

;; 载入权重（4MB 文本，桌面/浏览器上约 10~15 秒；每读一个张量刷新一次进度）
(DD.open MODEL_PATH)
(draw_loading "正在载入模型…" "权重 app/lib/dd/weights.txt（1.24MB）")

(define boot_loop
  (lambda ()
    {
      (while (DD.busy)
        {
          (DD.tick)
          (if (and (DD.busy) (not loaded))
              {
                (set! st_l (i2s (Math.round (* 100 (DD.load_frac)))))
                (set! st_l (String.concat "载入权重 " st_l))
                (set! st_l (String.concat st_l "%"))
                (draw_loading st_l "纯 Scheme 推理：权重读入后常驻")
              }
              #f)
        })
      (set! loaded (DD.ready))
      (if (not loaded) (set! load_failed #t) #f)
    }))
(boot_loop)
(display "[denoise] loaded=") (display (DD.ready)) (newline)

(if loaded
    {
      (start_sample AUTO_DIGIT)
      (render)
      (set! dirty #f)
    }
    (draw_error))

(set! dirty #f)
(set! timer (System.set_interval TICK_MS tick))

