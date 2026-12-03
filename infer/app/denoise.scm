;@id=denoise
;@title=去噪生成
;@version=2026-12-03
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
;; 交互（320×240 基准，按屏宽/屏高自适应）：
;;   顶栏：标题 + 「n/N 状态词」+ [新噪声] [暂停/继续/重放] + 右上「退出」
;;   第二行：数字键盘 0~9 —— 点一下换类别并用**新噪声**重新生成
;;   第三行：当前这一步的计算进度条（一步约 5 秒，进度条因此是必需的）
;;   中部：左 = 含噪输入 x_t，右 = 当前干净图估计 x̂₀（暗底亮墨，8px/像素块）
;;   底部：胶片条 = **每一步的 x̂₀ 缩略图**（16×16 1:1；步数先占位，跑到的逐步显影；
;;         点任一已完成的缩略图即可回看该步，回看会自动暂停）
;;   状态行：t / ᾱ / 本步耗时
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

;; ---- 布局（启动时按实际分辨率算一次；320×240 是基准）---------------------

(define SW 320)
(define SH 240)
(define MX 4)        ; 左右边距
(define HDR_H 18)    ; 顶栏高
(define DY 21)       ; 数字键盘行 y
(define DH 16)       ; 数字键高
(define DGAP 2)      ; 数字键间距
(define DGX 6)       ; 数字键盘起始 x
(define DIGW 29)     ; 单个数字键宽
(define PW 46)       ; 「暂停/继续/重放」宽
(define PX 218)      ; 暂停按钮 x
(define PBY 39)      ; 当前步进度条 y
(define PBH 6)       ; 进度条高
(define MY 46)       ; 中间结果区标题行 y
(define IMGX 8)      ; 第 1 张结果图左边界 x
(define IMGX2 80)    ; 第 2 张结果图左边界 x
(define TXTX 152)    ; 结果图右侧说明文字的左边界 x
(define IMGY 60)     ; 结果图顶边 y
(define LABY 126)    ; 图片下方的 x_t / x0 小标签行 y
(define HNT1 142)    ; 文字提示行 1
(define HNT2 155)    ; 文字提示行 2
(define IS 64)       ; 结果图边长 = 4 × (DD.size)：**每个逻辑像素画 4×4 画布像素**
(define PBRH 16)     ; 采样参数按钮行高
(define PBRY 184)    ; 采样参数按钮行 y
(define PBLY 170)    ; 每枚按钮上方的标签行 y
(define PBW 60)      ; 每枚参数按钮宽
(define PB1X 58) (define PB2X 124) (define PB3X 190) (define PB4X 256)  ; 四枚按钮 x
(define TH 16)       ; 缩略图边长（16×16 源图 → 1:1）
(define FGAP 2)      ; 缩略图间距
(define FX 12)       ; 缩略图条起始 x
(define FY 206)      ; 缩略图条 y
(define SY 226)      ; 状态行 y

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

(define in_rect
  (lambda (px py x y w h)
    (and (and (>= px x) (< px (+ x w)))
         (and (>= py y) (< py (+ y h))))))

;; ---- 布局计算 -------------------------------------------------------------

(define relayout
  (lambda ()
    {
      (set! SW (Gfx.width))
      (set! SH (Gfx.height))
      (if (< SW 200) (set! SW 200) #f)
      (if (< SH 160) (set! SH 160) #f)

      (set! MX (max2 2 (Math.round (* SW 0.0125))))         ; 4 @320
      (set! HDR_H (max2 16 (Math.round (* SH 0.075))))      ; 18 @240
      (set! DY (+ HDR_H 3))
      (set! DH (max2 14 (Math.round (* SH 0.0667))))        ; 16
      (set! PBY (+ (+ DY DH) 2))                                ; 39
      (set! PBH (max2 4 (Math.round (* SH 0.025))))         ; 6

      ;; 顶栏右侧：退出固定占 [SW-50, SW-4]（exit.scm 的几何），向左排两个按钮
      (set! PW (max2 44 (Math.round (* SW 0.1438))))        ; 46
      (set! PX (- (- SW 50) (+ 6 PW)))

      ;; 数字键盘：10 枚等分居中
      (set! DIGW (Math.floor (/ (- (- SW (* 2 MX)) (* 9 DGAP)) 10)))
      (set! DGX (+ MX (Math.floor (/ (- (- SW (* 2 MX)) (+ (* 10 DIGW) (* 9 DGAP))) 2))))

      ;; 胶片条贴着状态行上方
      (set! SY (- SH (max2 12 (Math.round (* SH 0.0583)))))  ; 226 @240
      (set! FY (- SY (+ 4 TH)))

      ;; 中间结果区：两张图并排（每个逻辑像素画 **4×4** 画布像素：16×16 → 64×64），
      ;; 右侧一列文字说明，下面两行提示
      (set! MY (+ (+ PBY PBH) 2))
      (set! IS (* 4 (DD.size)))
      (set! IMGX (+ MX 4))
      (set! IMGX2 (+ IMGX (+ IS 8)))
      (set! TXTX (+ IMGX2 (+ IS 8)))
      (set! IMGY (+ MY 14))
      (set! LABY (+ IMGY (+ IS 2)))
      (set! HNT1 (+ LABY 16))
      (set! HNT2 (+ HNT1 13))
      (set! PBRY (- FY (+ 6 PBRH)))
      (set! PBLY (- PBRY 14))

      ;; 采样参数行：四枚按钮等分整行（每枚上方有自己的标签）
      (set! PBW (Math.floor (/ (- (- SW (* 2 MX)) 18) 4)))
      (set! PBW (max2 44 PBW))
      (set! PB1X (+ MX (Math.floor (/ (- (- SW (* 2 MX)) (+ (* 4 PBW) 18)) 2))))
      (set! PB2X (+ PB1X (+ PBW 6)))
      (set! PB3X (+ PB2X (+ PBW 6)))
      (set! PB4X (+ PB3X (+ PBW 6)))

      ;; 胶片条居中
      (set! FX (+ MX (Math.floor (/ (- (- SW (* 2 MX))
                                     (+ (* (DD.n) TH) (* FGAP (- (DD.n) 1))))
                                  2))))
    }))

;; ---- 按钮初始化 -----------------------------------------------------------

(define style_btn
  (lambda (b label font sz)
    {
      (BTN.set_label b label)
      (BTN.set_font b font)
      (BTN.set_radius b 3)
      (BTN.set_text_color b TXT_R TXT_G TXT_B)
      (BTN.set_bg b PAN_R PAN_G PAN_B)
      (BTN.set_active_bg b ACC_R ACC_G ACC_B)
      (BTN.set_size b sz DH)
    }))

(define setup_buttons
  (lambda ()
    {
      (set! b_p1 (BTN.new))
      (style_btn b_p1 "步数 8" 1 PBW)
      (BTN.set_pos b_p1 PB1X PBRY)
      (BTN.set_border b_p1 FRM_R FRM_G FRM_B)

      (set! b_p2 (BTN.new))
      (style_btn b_p2 "eta 0.0" 1 PBW)
      (BTN.set_pos b_p2 PB2X PBRY)
      (BTN.set_border b_p2 FRM_R FRM_G FRM_B)

      (set! b_p3 (BTN.new))
      (style_btn b_p3 "对数取点" 1 PBW)
      (BTN.set_pos b_p3 PB3X PBRY)
      (BTN.set_border b_p3 FRM_R FRM_G FRM_B)

      (set! b_pause (BTN.new))
      (style_btn b_pause "暂停" 1 PW)
      (BTN.set_pos b_pause PX 2)
      (BTN.set_border b_pause FRM_R FRM_G FRM_B)

      ;; 「新噪声」从顶栏挪到采样参数行（右端），旁边就是它换出来的种子
      (set! b_new (BTN.new))
      (style_btn b_new "新噪声" 1 PBW)
      (BTN.set_pos b_new PB4X PBRY)
      (BTN.set_border b_new FRM_R FRM_G FRM_B)

      (set! b_dig (cdr '(0)))
      (set! b_on (cdr '(0)))
      (set! ui_i 0)
      (while (< ui_i 10) {
        (set! db (BTN.new))
        (BTN.set_label db (String.fromCharCode (+ 48 ui_i)))
        (BTN.set_font db 1)
        (BTN.set_radius db 3)
        (BTN.set_text_color db 176 188 206)
        (BTN.set_bg db PAN_R PAN_G PAN_B)
        (BTN.set_active_bg db 70 92 122)
        (BTN.set_size db DIGW DH)
        (BTN.set_pos db (+ DGX (* ui_i (+ DIGW DGAP))) DY)
        (push b_dig db)

        (set! db (BTN.new))
        (BTN.set_label db (String.fromCharCode (+ 48 ui_i)))
        (BTN.set_font db 1)
        (BTN.set_radius db 3)
        (BTN.set_text_color db 8 12 20)
        (BTN.set_bg db ACC_R ACC_G ACC_B)
        (BTN.set_active_bg db ACC_R ACC_G ACC_B)
        (BTN.set_size db DIGW DH)
        (BTN.set_pos db (+ DGX (* ui_i (+ DIGW DGAP))) DY)
        (push b_on db)

        (set! ui_i (+ ui_i 1))
      })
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
      (relayout)          ; 步数变了 → 胶片条宽度/居中位置要重算
      (replay)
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
;;   源图每 step 像素取一个。s=8, step=1：128px 大图（8px/像素）；s=1：16px 缩略图。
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
    {
      (Gfx.fill_rect 0 0 SW HDR_H HDR_R HDR_G HDR_B)
      (Gfx.draw_text "去噪生成" MX 3 TXT_R TXT_G TXT_B)

      ;; 「n/N 状态词」
      (set! st_l (String.concat (i2s (DD.i)) "/"))
      (set! st_l (String.concat st_l (i2s (DD.n))))
      (set! st_l (String.concat st_l " "))
      (if paused
          (set! st_l (String.concat st_l "已暂停"))
          (if (DD.running)
              (set! st_l (String.concat st_l "生成中"))
              (if (DD.ready)
              (if (> (DD.i) 0)
                  (set! st_l (String.concat st_l "完成"))
                  (set! st_l (String.concat st_l "就绪")))
              (set! st_l (String.concat st_l "载入")))))
      (Gfx.draw_text st_l 60 3 DIM_R DIM_G DIM_B)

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

;; 当前这一步的计算进度条（一步要跑 59M 乘加，没有它界面就像卡死）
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
    {
      (set! ui_j (- 0 1))
      (if (>= view_step 0) (set! ui_j view_step) #f)

      (Gfx.draw_text "中间结果 · 16×16（每个逻辑像素画 4×4 画布像素）"
                     MX MY 150 168 192)

      ;; ---- 左：含噪输入 x_t（64×64 = 16×16 的每点 4×4）----
      (Gfx.draw_rect (- IMGX 2) (- IMGY 2) (+ IS 4) (+ IS 4) FRM_R FRM_G FRM_B)
      (if (>= ui_j 0)
          (if (< ui_j (DD.hcount))
              (draw_img (DD.hxt ui_j) IMGX IMGY 4 1)
              (Gfx.fill_rect IMGX IMGY IS IS IMG_R IMG_G IMG_B))
          (draw_img (DD.xt) IMGX IMGY 4 1))

      ;; ---- 右：干净估计 x0 ----
      (Gfx.draw_rect (- IMGX2 2) (- IMGY 2) (+ IS 4) (+ IS 4) FRM_R FRM_G FRM_B)
      (if (> (DD.hcount) 0)
          (if (>= ui_j 0)
              (if (< ui_j (DD.hcount))
                  (draw_img (DD.hx0 ui_j) IMGX2 IMGY 4 1)
                  (Gfx.fill_rect IMGX2 IMGY IS IS IMG_R IMG_G IMG_B))
              (draw_img (DD.x0) IMGX2 IMGY 4 1))
          {
            (Gfx.fill_rect IMGX2 IMGY IS IS IMG_R IMG_G IMG_B)
            (Gfx.draw_text_centered 1 "…" (+ IMGX2 (Math.floor (/ IS 2)))
                                    (+ IMGY (Math.floor (/ IS 2))) DIM_R DIM_G DIM_B 1)
          })

      ;; ---- 图下小标签 ----
      (Gfx.draw_text_centered 1 "x_t" (+ IMGX (Math.floor (/ IS 2))) (+ LABY 6)
                              DIM_R DIM_G DIM_B 1)
      (Gfx.draw_text_centered 1 "x0" (+ IMGX2 (Math.floor (/ IS 2))) (+ LABY 6)
                              DIM_R DIM_G DIM_B 1)

      ;; ---- 右侧说明（图片很小时靠文字讲清楚）----
      (Gfx.draw_text "含噪输入 = 左图" TXTX (+ IMGY 2) TXT_R TXT_G TXT_B)
      (Gfx.draw_text "网络每步看的就是它" TXTX (+ IMGY 16) DIM_R DIM_G DIM_B)
      (Gfx.draw_text "干净估计 = 右图" TXTX (+ IMGY 34) TXT_R TXT_G TXT_B)
      (Gfx.draw_text "反解出的成品，末步即答案" TXTX (+ IMGY 48) DIM_R DIM_G DIM_B)
      (Gfx.draw_text "点「种子」按钮换一张" TXTX (+ IMGY 62) 96 108 128)

      ;; ---- 文字提示 ----
      (Gfx.draw_text "· 每步只预测噪声 eps；x0 由 x_t 反解得到。" MX HNT1 DIM_R DIM_G DIM_B)
      (Gfx.draw_text "· 亮 = 墨(+1)，暗 = 纸面；点胶片条可回看每步。" MX HNT2 DIM_R DIM_G DIM_B)
    }))

;; ---- 采样参数区（每枚按钮带标签）---------------------------------------

(define draw_params
  (lambda ()
    {
      ;; 每枚按钮上方一个标签（说明这枚按钮调什么），按钮本身只显示当前取值
      (Gfx.draw_text_centered 1 "步数" (+ PB1X (Math.floor (/ PBW 2))) (+ PBLY 6)
                              DIM_R DIM_G DIM_B 1)
      (Gfx.draw_text_centered 1 "随机性" (+ PB2X (Math.floor (/ PBW 2))) (+ PBLY 6)
                              DIM_R DIM_G DIM_B 1)
      (Gfx.draw_text_centered 1 "时间步取法" (+ PB3X (Math.floor (/ PBW 2))) (+ PBLY 6)
                              DIM_R DIM_G DIM_B 1)
      (Gfx.draw_text_centered 1 "种子" (+ PB4X (Math.floor (/ PBW 2))) (+ PBLY 6)
                              DIM_R DIM_G DIM_B 1)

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

;; 胶片条：每一步一枚 x̂₀ 缩略图（未跑到的画空框，跑到即显影）
(define draw_film
  (lambda ()
    {
      (Gfx.fill_rect MX (- FY 3) (- SW (* 2 MX)) (+ TH 6) PAN_R PAN_G PAN_B)
      (set! ui_i 0)
      (while (< ui_i (DD.n)) {
        (set! ui_j (+ FX (* ui_i (+ TH FGAP))))
        (if (< ui_i (DD.hcount))
            (draw_img (DD.hx0 ui_i) ui_j FY 1 1)
            (Gfx.fill_rect ui_j FY TH TH IMG_R IMG_G IMG_B))
        (if (== ui_i view_step)
            (Gfx.draw_rect (- ui_j 1) (- FY 1) (+ TH 2) (+ TH 2) ACC_R ACC_G ACC_B)
            (Gfx.draw_rect (- ui_j 1) (- FY 1) (+ TH 2) (+ TH 2) FRM_R FRM_G FRM_B))
        (set! ui_i (+ ui_i 1))
      })
    }))

(define draw_status
  (lambda ()
    {
      (Gfx.fill_rect 0 SY SW (- SH SY) BG_R BG_G BG_B)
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
      (Gfx.draw_text st_l MX (+ SY 1) DIM_R DIM_G DIM_B)

      (if (> (DD.i) 0)
          {
            (set! st_r (String.concat (i2s (DD.ms_of)) " ms/步"))
            (set! ui_j (String.length st_r))
            (set! ui_i (- (- SW MX) (* 7 ui_j)))
            (Gfx.draw_text st_r ui_i (+ SY 1) DIM_R DIM_G DIM_B)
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
      (Gfx.draw_text "去噪生成" MX 3 TXT_R TXT_G TXT_B)
      (Gfx.draw_text_centered 1 msg (Math.floor (/ SW 2)) (Math.floor (/ SH 3))
                              TXT_R TXT_G TXT_B 1)
      (Gfx.draw_text_centered 1 sub (Math.floor (/ SW 2))
                              (+ (Math.floor (/ SH 3)) 22) DIM_R DIM_G DIM_B 1)
      (Gfx.refresh)
    }))

(define draw_error
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW SH BG_R BG_G BG_B)
      (Gfx.draw_text "去噪生成" MX 3 TXT_R TXT_G TXT_B)
      (Gfx.draw_text_centered 1 "无法载入模型权重" (Math.floor (/ SW 2))
                              (Math.floor (/ SH 3)) WARN_R WARN_G WARN_B 1)
      (set! st_l (String.concat "路径 " MODEL_PATH))
      (Gfx.draw_text_centered 1 st_l (Math.floor (/ SW 2))
                              (+ (Math.floor (/ SH 3)) 20) DIM_R DIM_G DIM_B 1)
      (set! st_l (String.concat "原因 " (DD.error)))
      (Gfx.draw_text_centered 1 st_l (Math.floor (/ SW 2))
                              (+ (Math.floor (/ SH 3)) 38) DIM_R DIM_G DIM_B 1)
      (Gfx.draw_text_centered 1 "用 tools/export_dd_weights.py 从训练工程重新导出"
                              (Math.floor (/ SW 2))
                              (+ (Math.floor (/ SH 3)) 62) 96 108 128 1)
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
      ;; 布局诊断（e2e 用它把逻辑坐标换算成点击位置，屏幕尺寸变化时自动跟随）
      (display "[denoise] layout IS=") (display IS)
      (display " IMGX=") (display IMGX) (display " IMGX2=") (display IMGX2)
      (display " IMGY=") (display IMGY) (display " PB1X=") (display PB1X)
      (display " PBW=") (display PBW) (display " PBRY=") (display PBRY)
      (display " TH=") (display TH) (display " FX=") (display FX)
      (display " FY=") (display FY) (display " n=") (display (DD.n)) (newline)
      (start_sample AUTO_DIGIT)
      (render)
      (set! dirty #f)
    }
    (draw_error))

(set! dirty #f)
(set! timer (System.set_interval TICK_MS tick))

