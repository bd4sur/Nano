;@id=recorder
;@title=录音机
;@version=2026-12-11
;; ============================================================================
;; 录音机（Recorder）—— 灵机应用程序（Scheme App）
;;
;; 功能：把麦克风信号**边录边压**成 MP3（MPEG-1 Layer III · 44100Hz · 单声道 ·
;; 320kbps CBR），以流式方式写入 music/ 目录，随时可在音乐盒里播放。
;;
;; 分工（关键）：
;;   · 采集 / 编码 / 落盘全部在 C 侧（(native Rec)，设计见 infer/am_native_Rec.h；
;;     MP3 内核是 infer/vendor/aqua_mp3/ 的 Aqua 编码器，从 Aqua 仓库原样拷贝，
;;     算法零改动）；
;;   · 本文件只做**节拍驱动 + 界面 + 文件列表**：每拍 (Rec.pump 4) 推进一小块
;;     （读一帧 1152 采样 → 编码 → 立即追加写文件）。一帧 = 26.12ms 音频，
;;     wasm32 上编码一帧约 1~3ms（>10× 实时），所以"边录边压"既不丢样也不卡界面。
;;     为什么要 pump 而不是一次到底：wasm 是单线程，编码必须切成小块夹在渲染帧之间，
;;     否则录音期间界面会僵住（这正是"尽力实时"的具体做法）。
;;
;; 界面（自上而下）：顶栏（红点 + 「录音机」 + 状态 + 右上「退出」）→ 波形区（最近一帧
;;   1152 采样的包络，按 sqrt 幅度映射）→ 电平表 + 统计行（已录时长 · 字节 · 帧数 +
;;   右侧「×实时」/「已保存」）→ 录音记录列表（复用 app/lib/menu_list.scm：点行播放、
;;   拖动滚动、滚动条；条目 = music/ 下 rec-*.mp3，倒序）→ 底部**加高的录音按钮**
;;   （计时数字画在按钮里：空闲「● 录制」⇄ 录音中「■ 00:12.3」）。
;;
;; **任意分辨率 / 任意字号**（2026-12-11 改造）：版面以 **320x240 + 中号 12px / 大号 16px**
;;   为设计基准，运行时按「现测的屏尺寸 + 宿主字号档位」换算成屏幕 px（见 layout_init）：
;;     · 设计比例 K = min(max(min(W/320,H/240), 中号px/12, 大号px/16), H/240)，几何一律 ×K；
;;     · 字号取宿主语义档位（(Gfx.font_role_px 1)/(2)），版面装不下时收小到
;;       round(12K)/round(16K)；文字一律走 (Gfx.draw_text_px)/(Gfx.text_width_px)，
;;       不依赖 (Gfx.set_font) 的宿主单例状态；
;;     · 顶栏高 = **1.6 × 中号字行高**（下限：容得下右上角「退出」按钮），栏内一切
;;       （标题、状态文字、红点、右上角按钮）按栏中线垂直居中；
;;     · 统计行 / 标题行 / 列表行高跟字模行高走，多出来的高度给录音记录列表；
;;       波形区是唯一的弹性垫片（列表放不下整行时从它身上扣，保证至少 3 行可见，
;;       4:3 各档与改造前的版面逐像素一致）；
;;     · 录音按钮高跟大号字行高走，标签由控件按**墨迹**在按钮内垂直居中。
;;   量出来的相对比例与验证记录见 doc/AGENTS.md 的 2026-12-11（四十二）条目。
;;
;; 落盘与持久化：录音写在 <业务资源根>/music/rec-YYYYMMDD-HHMMSS.mp3。WASM 目标在收尾
;;   时经 am_native_fs_on_write 写进浏览器 IndexedDB（nano-store），刷新页面后由
;;   loader.js 挂载回来 —— 与 (Fs.write) 的持久化通路同一条。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数；没有一元取负 → (- 0 x)；
;;   没有 let/list/map/append；define 只写在模块顶层或 lambda 体顶层（循环体内不 define）；
;;   cond 每子句只接受单个表达式；/ 与 mod 恒浮点（索引用 Math.floor 收敛）；
;;   while 循环体不是独立词法区域；0 是真值（布尔一律 #t/#f）；'() 是模块级静态槽，
;;   故空表一律 (cdr '(0)) 现造，绝不对 '() 直接 push。
;; ============================================================================

(native Gfx)
(native Touch)
(native Key)
(native Rec)
(native Fs)
(native App)
(native System)
(native String)
(native Math)

(import BTN "app/lib/button.scm")     ; 通用按钮控件（圆角底/描边/居中标签/按住高亮/点按）
(import EX "app/lib/exit.scm")        ; 硬 A/ESC 与右上角「退出」按钮 → 全局退出确认框
(import FSX "app/lib/fsx.scm")        ; 文本宽度 / 尺寸格式化 / 后缀判断
(import ML "app/lib/menu_list.scm")   ; 通用滚动菜单列表（高亮 / 拖动滚动 / 滚动条 / 点选）

;; ============================================================================
;; 常量：版面（**320x240 + 中号 12px / 大号 16px 设计基准** → 任意分辨率 / 任意字号）
;;
;; 下面不带前缀的量是 320x240 基准下的像素值（= 改造前写死的版面）；真正的屏幕 px 几何
;; 由 (layout_init) 在启动时与从后台/设置页返回时按「现测的屏尺寸 + 宿主字号」重算，
;; 存在同名模块级变量里（单位一律是**屏幕 px**；设计值 × K = 屏幕 px）。
;; ============================================================================

;; ---- 音频与节拍（与版面无关）----
(define TICK_MS 33)          ; 一拍 33ms（30fps）：足够跟上 38.6 帧/秒的音频速率
(define PUMP_MAX 4)          ; 每拍最多推进的音频帧数（4 帧 ≈ 104ms 音频）
(define SAMPLE_RATE 44100)   ; 与 (native Rec) 的固定格式一致（(Rec.info) 也会回报）
(define FRAME_SAMPLES 1152)  ; 一帧采样数（两个 granule）
(define FRAME_MS 26.122449)  ; 1152/44100·1000
(define KBPS 320)            ; CBR 码率
(define BYTES_PER_SEC 40000) ; 320kbps / 8

;; ---- 设计基准与字号（layout_init 现算）------------------------------------
(define DW 320)              ; 设计基准宽
(define DH 240)              ; 设计基准高
(define SW 320)              ; 屏宽（px）
(define SH 240)              ; 屏高（px）
(define SC 1.0)              ; min(SW/320, SH/240)：共用控件（EX/ML）的装饰缩放口径
(define K 1.0)               ; 设计 → 屏幕比例（跟字号走，见 layout_init）
(define PM 12)               ; 中号有效字号（px）
(define PL 16)               ; 大号有效字号（px）
(define FIDM 524)            ; 中号字模 id = 512 + PM（GFX_FONT_PX，见 graphics.h）
(define FIDL 528)            ; 大号字模 id = 512 + PL
(define LHM 15)              ; 中号行高（px，宿主字模度量）
(define LHL 18)              ; 大号行高（px）
(define INKM 12)             ; 中号墨高（基线上高 + 基线下深）
(define INKL 16)             ; 大号墨高
(define GAPM 2)              ; 中号「行框顶 → 墨迹顶」空隙

;; ---- 版面几何（屏幕 px；下列初值 = 320x240 基准，layout_init 会覆盖）-------
(define TOP_H 24)            ; 顶栏高 = round(1.6 × 中号行高)（下限：容得下「退出」按钮）
(define TCY 6)               ; 顶栏文字的**墨迹顶**（栏内垂直居中）
(define TOPCY 12)            ; 顶栏中线（红点/状态点圆心）
(define EXR 56)              ; 右上角「退出」按钮的占位宽（= EX.btn_w + 10）

;; 波形区（= "频谱图"）：最近一帧的时域包络
(define VIZ_X 12)
(define VIZ_Y 28)
(define VIZ_W 296)
(define VIZ_H 62)            ; 弹性垫片：列表放不下整行时从它身上扣（见 layout_init）
(define WAVE_COLS 74)        ; 包络列数（每列 WAVE_STEP px：柱 + 缝）
(define WAVE_STEP 4)
(define WAVE_BAR 3)          ; 实际分桶在 C 侧 (Rec.peaks 列数) 里做，避免逐点原生调用

(define METER_X 12)
(define METER_Y 94)
(define METER_W 296)
(define METER_H 6)

(define STAT_Y 104)          ; 统计行（已录时长 · 字节 · 帧数）
(define STAT_H 12)

(define LIST_HDR_Y 120)      ; 「录音记录」标题行
(define HDR_H 12)
(define LIST_Y 134)          ; 菜单控件视口
(define LIST_H 60)
(define ROW_H 20)            ; 行高（菜单控件的行高参数；比默认 15px 高）

(define BAR_Y 198)           ; 底部按钮条（BAR_Y..SH）
(define BAR_H 42)
(define REC_BTN_X 50)
(define REC_BTN_Y 202)
(define REC_BTN_W 220)
(define REC_BTN_H 34)        ; 加高：计时数字直接画在按钮里

;; 配色（深色主题，与仓库内其它灵机 App 同一套观感）
(define BG_R 12)  (define BG_G 16)  (define BG_B 22)
(define EDGE_R 48) (define EDGE_G 58) (define EDGE_B 74)
(define SUR_R 38)  (define SUR_G 47)  (define SUR_B 61)
(define ACC_R 56)  (define ACC_G 189) (define ACC_B 248)
(define TXT_R 237) (define TXT_G 242) (define TXT_B 249)
(define DIM_R 140) (define DIM_G 152) (define DIM_B 168)
(define TRK_R 52)  (define TRK_G 63)  (define TRK_B 79)
(define WAV_R 90)  (define WAV_G 220) (define WAV_B 200)
(define GRID_R 26) (define GRID_G 34) (define GRID_B 43)   ; 波形区网格线
(define REC_R 248) (define REC_G 96)  (define REC_B 96)    ; 录音红
(define WRN_R 255) (define WRN_G 178) (define WRN_B 92)    ; 警示（无麦克风）

;; ============================================================================
;; 状态
;; ============================================================================

(define rec_on #f)            ; 是否正在录音
(define mic_err #f)           ; 是否发生过麦克风硬错误（(Rec.pump) 报 -1）
(define cur_path "")          ; 本次录音的资源根相对路径
(define last_path "")         ; 最近一次**成功保存**的路径（状态提示用）
(define last_ms 0)            ; 最近一次保存的时长（毫秒）
(define ms 0)                 ; 本次已录音频时长（毫秒，来自 (Rec.stats)）
(define frames 0)             ; 本次已编成的帧数
(define bytes 0)              ; 本次已写出的字节数
(define level 0)              ; 最近一帧电平 0~255
(define rec_start_ms 0)       ; 本次开始录音的**墙钟**时刻（算编码速度用）
(define speed_x 0.0)          ; 编码速度（×实时；= 音频毫秒 / 墙钟毫秒）

(define time_text "00:00.0")  ; 计时文本（只在显示分辨率变化时重建；画在按钮里）
(define shown_key -1)         ; 上次重建时的 key = floor(ms/100)
(define stat_text "")
(define btn_text "● 录制")    ; 按钮标签缓存（避免同一内容反复 set_label）

(define files (cdr '(0)))     ; 录音文件名（**倒序**：最新在前）
(define fsizes (cdr '(0)))    ; 与 files 一一对应的字节数
(define menu_ready #f)        ; 菜单控件的字模度量/几何是否已初始化
(define last_sel 0)
(define last_scroll 0)

(define status_text "就绪")

(define ntick 0)
(define now_ms 0)
(define last_diag 0)
(define timer_id 0)
(define dirty #t)             ; 需要重画静态部件
(define want_clear #t)        ; 需要整屏重画
(define blink_ms 0)           ; 无麦克风时状态点的呼吸心跳

;; 时间戳哨兵一律用 0（不能用负数）：wasm32 上 (System.timestamp) 返回纪元毫秒
;; mod 2^27，做 (- now -100000) 这类减法会装不进有符号立即数（见 app/spectrogram.scm
;; 的同名注释）。规矩：只对两个活时间戳做差，哨兵用 0 + 显式判 0。

;; ============================================================================
;; 通用小工具
;; ============================================================================

(define new_list (lambda () (cdr '(0))))
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))

;; 设计 px → 屏幕 px（尺寸/厚度用；下限 1，0 仍为 0）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (Math.round (* n K))))))

;; ---- 文本度量与绘制 --------------------------------------------------------
;; 文字一律用**显式字号**（_px 系列），与 (Gfx.set_font) 的宿主单例状态无关：
;; 菜单控件 / 「退出」按钮会改那个单例，靠它排版会串扰。
;; (Gfx.draw_text_px) 的 y 是**墨迹顶**（宿主已把行框顶空隙补偿掉，见 am_native_Gfx.c
;; 的 native_text_top_gap），因此“在高度 h 的带上垂直居中”就写成 (h − 墨高)/2。
(define tw (lambda (s) (Gfx.text_width_px PM s)))       ; 中号文本宽（px）
(define twl (lambda (s) (Gfx.text_width_px PL s)))      ; 大号文本宽（px）
(define cw1 (lambda (cp) (Gfx.text_width_px PM (String.fromCharCode cp))))  ; 中号单字步进

(define dt (lambda (s x y r g b) (Gfx.draw_text_px PM s x y r g b)))
(define dtr (lambda (s right y r g b) (dt s (- right (tw s)) y r g b)))

;; 字模度量：行高 / 墨高（基线上高+下深）/ 「行框顶 → 墨迹顶」空隙。
;; 一律向宿主要，不写死 15/12/2 —— 字号与字体（预置点阵/矢量）变了版面也能跟上。
(define line_h_of
  (lambda (fid fb)
    (define fi (Gfx.font_info fid))
    (if (list? fi) (max2 (Math.round (get_item fi 2)) 1) fb)))
(define ink_h_of
  (lambda (fid fb)
    (define gm (Gfx.glyph_metrics fid 20013))   ;; U+4E2D「中」
    (if (list? gm) (max2 (Math.round (+ (get_item gm 1) (get_item gm 2))) 1) fb)))
(define gap_of
  (lambda (fid fb)
    (define fi (Gfx.font_info fid))
    (define gm (Gfx.glyph_metrics fid 20013))
    (if (if (list? fi) (list? gm) #f)
        (max2 (- (Math.round (get_item fi 3)) (Math.round (get_item gm 1))) 0)
        fb)))

;; 按像素宽裁剪（放得下就原样返回，否则以「…」收尾）：矢量字体下逐字取实测步进
(define clip_px
  (lambda (s maxw)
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
        })))

;; 以 pre 为前缀（返回 1/0，与 FSX.ends_with 同口径）
(define starts_with
  (lambda (s pre)
    (define ls (String.length s))
    (define lp (String.length pre))
    (define i 0)
    (define ok 1)
    (if (< ls lp)
        0
        { (while (< i lp)
            { (if (== (String.charCodeAt i s) (String.charCodeAt i pre))
                  #f
                  (set! ok 0))
              (set! i (+ i 1)) })
          ok })))

(define pad2
  (lambda (n)
    (if (< n 10)
        (String.concat "0" (String.atom_to_string n))
        (String.atom_to_string n))))

;; 毫秒 → "mm:ss.d"（上限 99:59.9）
(define fmt_time
  (lambda (msec)
    (define t (Math.floor msec))
    (define mi 0)
    (define se 0)
    (define de 0)
    (if (< t 0) (set! t 0) #f)
    (if (> t 5999999) (set! t 5999999) #f)
    (set! mi (Math.floor (/ t 60000)))
    (set! se (Math.floor (/ (mod t 60000) 1000)))
    (set! de (Math.floor (/ (mod t 1000) 100)))
    (String.concat (pad2 mi)
      (String.concat ":" (String.concat (pad2 se)
        (String.concat "." (String.atom_to_string de)))))))

;; 毫秒 → "12.3s"（统计行 / 列表行用；恒保留一位小数）
(define fmt_secs
  (lambda (msec)
    (String.concat (FSX.fixed1 (/ msec 1000.0)) "s")))

;; 采样幅度 → 像素高度：v = sqrt(|s| / 32768) 而不是线性。
;; 为什么不用线性：麦克风正常说话/音乐只到满量程的 10%~40%，线性画出来的包络贴着
;; 中线几乎看不见（旧版 18px 高的条带里就是几条断断续续的短横）。sqrt 曲线把弱信号
;; 抬起来（0.4 幅值 → 0.63 满高），视觉上接近常见的电平表压缩。
(define amp_px
  (lambda (s half)
    (define a (Math.abs s))
    (set! a (if (> a 32768) 32768 a))
    (Math.floor (* (/ (Math.sqrt a) 181.019336) half))))

;; ============================================================================
;; 版面计算（屏尺寸 + 宿主字号 → 全部几何量；单位一律是**屏幕 px**）
;;
;; 量出来的相对比例（320x240 + 中号 12px/行高 15 基准）：
;;   顶栏 = 1.6 × 中号行高（基准 24），栏内文字/红点/「退出」按钮一律垂直居中；
;;   波形区 = 左右边距 12K、宽铺满、高 64K（上下各 4K 间隔）；电平表高 6K；
;;   统计行 / 「录音记录」标题行 = 行高跟字模墨高走（基准 12）、行间 4K；
;;   列表视口 = 标题行下 2K 起、到按钮条上方 4K 止（基准 134..194、行高 20K）；
;;   底部按钮条 = 按钮高 34K + 上下各 4K（贴屏底），按钮宽 220K、高 34K、圆角 8K。
;; 多出来的纵向空间全部给**录音记录列表**（480x480 → 6 行），横向由文字/控件铺满。
;; ============================================================================

;; 纵向版面的“栈”：给定波形区高，推出它下面每一段的位置。
;; 波形区是**唯一的弹性垫片**（它下面每条带的高度都跟字模走，不可挤），列表要放得下
;; 整行时从它身上扣，见 layout_init 的第 ④ 步。
(define layout_stack
  (lambda (vh)
    {
      (set! VIZ_H vh)
      (set! VIZ_Y (+ TOP_H (u 4)))
      (set! METER_Y (+ (+ VIZ_Y VIZ_H) (u 4)))
      (set! STAT_Y (+ (+ METER_Y METER_H) (u 4)))
      (set! LIST_HDR_Y (+ (+ STAT_Y STAT_H) (u 4)))
      (set! LIST_Y (+ (+ LIST_HDR_Y HDR_H) (u 2)))
      ;; 视口高 = 到按钮条上方 4K 为止；下限 0（极端字号下宁可只露半行，也不许压到按钮条）
      (set! LIST_H (max2 (- (- BAR_Y (u 4)) LIST_Y) 0))
      #t
    }))

(define layout_init
  (lambda ()
    (define kx 0.0)
    (define ky 0.0)
    (define kf 0.0)
    (define pxm 12)
    (define pxl 16)
    (define fi #null)
    (define nrows 0)
    (define deficit 0)
    {
      (set! SW (max2 (Math.round (Gfx.width)) 1))
      (set! SH (max2 (Math.round (Gfx.height)) 1))
      (set! kx (/ (* 1.0 SW) (* 1.0 DW)))
      (set! ky (/ (* 1.0 SH) (* 1.0 DH)))
      (set! SC (max2 (min2 kx ky) 0.01))

      ;; ---- ① 设计比例 K 与有效字号 ----
      ;; 宿主语义档位：中号 = 正文，大号 = 录音按钮
      (set! pxm (max2 (Math.round (Gfx.font_role_px 1)) 8))
      (set! pxl (max2 (Math.round (Gfx.font_role_px 2)) 8))
      ;; K：分辨率比例优先；字号比它大时版面跟着字长；但设计高 240 必须放得下（K ≤ SH/240）
      (set! kf (max2 (/ (* 1.0 pxm) 12.0) (/ (* 1.0 pxl) 16.0)))
      (set! K (min2 (max2 (min2 kx ky) kf) ky))
      (if (< K 0.35) (set! K 0.35) #f)
      ;; 有效字号：宿主字号 ≤ 设计字号 × K 就用宿主的；否则收小到版面装得下
      (set! PM (min2 pxm (max2 (Math.round (* 12.0 K)) 8)))
      (set! PL (min2 pxl (max2 (Math.round (* 16.0 K)) 8)))
      (set! FIDM (+ 512 PM))
      (set! FIDL (+ 512 PL))
      (set! LHM (line_h_of FIDM 15))
      (set! LHL (line_h_of FIDL 18))
      (set! INKM (ink_h_of FIDM 12))
      (set! INKL (ink_h_of FIDL 16))
      (set! GAPM (gap_of FIDM 2))

      ;; ---- ② 顶栏：高 = 1.6 × 中号行高（下限：至少容得下右上角「退出」按钮）----
      ;; 先 (EX.set_bar_h 0) 让 exit.scm 用**当前字号**重算按钮几何（拿到 btn_h），
      ;; 再定顶栏高，最后 (EX.set_bar_h TOP_H) 让按钮在栏内垂直居中。
      (EX.set_bar_h 0)
      (set! TOP_H (max2 (Math.round (* 1.6 LHM)) EX.btn_h))
      (EX.set_bar_h TOP_H)
      (set! EXR (+ EX.btn_w (u 10)))
      (set! TCY (Math.floor (/ (- TOP_H INKM) 2)))
      (if (< TCY 0) (set! TCY 0) #f)
      (set! TOPCY (Math.floor (/ TOP_H 2)))

      ;; ---- ③ 底部按钮条（贴屏底；按钮高跟大号字行高走，基准 34）----
      (set! REC_BTN_H (max2 (u 34) (+ LHL (u 8))))
      (set! BAR_H (+ REC_BTN_H (u 8)))
      (set! BAR_Y (- SH BAR_H))

      ;; ---- ④ 文字带高（统计行/标题行/列表行）与纵向栈 ----
      (set! ROW_H (max2 (u 20) (+ LHM (u 5))))
      (set! STAT_H (max2 (u 12) INKM))
      (set! HDR_H (max2 (u 12) INKM))
      (set! METER_H (max2 (u 6) 2))
      (set! VIZ_X (u 12))
      (set! VIZ_W (max2 (- SW (* 2 VIZ_X)) (u 40)))
      (set! METER_X VIZ_X)
      (set! METER_W VIZ_W)
      (layout_stack (u 64))
      ;; 列表至少留 3 行（与 320x240 基准一致）：不够就从波形区扣
      (set! nrows (Math.floor (/ LIST_H ROW_H)))
      (if (< nrows 3)
          {
            (set! deficit (- (* 3 ROW_H) LIST_H))
            (layout_stack (max2 (u 40) (- (u 64) deficit)))
          }
          #f)

      ;; ---- ⑤ 波形区的列（随宽度变化；C 侧按列数分桶，不是逐点原生调用）----
      (set! WAVE_STEP (max2 (u 4) 2))
      (set! WAVE_BAR (max2 (- WAVE_STEP (u 1)) 1))
      (set! WAVE_COLS (max2 (Math.floor (/ VIZ_W WAVE_STEP)) 8))

      ;; ---- ⑥ 录音按钮（宽：设计 220K 与大号标签实测宽取大；不超出屏幕）----
      (set! REC_BTN_W (max2 (u 220) (+ (twl "■ 00:00.0") (u 16))))
      (set! REC_BTN_W (min2 REC_BTN_W (- SW (* 2 (u 12)))))
      (if (< REC_BTN_W (u 40)) (set! REC_BTN_W (min2 (- SW (* 2 (u 12))) (u 40))) #f)
      (set! REC_BTN_X (Math.floor (/ (- SW REC_BTN_W) 2)))
      (set! REC_BTN_Y (+ BAR_Y (u 4)))
      (BTN.set_font b_rec FIDL)
      (BTN.set_radius b_rec (u 8))
      (BTN.set_rect b_rec REC_BTN_X REC_BTN_Y REC_BTN_W REC_BTN_H)

      ;; ---- ⑦ 共用控件：菜单列表（几何已是屏幕 px；装饰按 SC 放大；度量喂中号字模）----
      (ML.set_scale SC)
      (set! fi (Gfx.font_info FIDM))
      ;; 度量四件套：半角/全角步进、墨高、**框顶内缩**、行顶→墨迹空隙。
      ;; 组件算行内 y 时是「行内居中 − 内缩 + 空隙」，而本仓的 (Gfx.draw_text) 已把
      ;; 「行顶→墨迹」的空隙在原生层补偿掉了（y 即墨迹顶，见 am_native_Gfx.c 的
      ;; native_text_top_gap），于是内缩给成与空隙相等，两项相消，墨迹正好落在行中线上。
      (ML.metrics (if (list? fi) (max2 (Math.round (get_item fi 0)) 1) 7)
                  (if (list? fi) (max2 (Math.round (get_item fi 1)) 1) 12)
                  INKM GAPM GAPM)
      (ML.set_measure tw cw1)
      ;; 全局字模（菜单组件用 (Gfx.draw_text) 画行文本）：显式字号，不用语义档位
      (Gfx.set_font FIDM)
      (ML.geom 0 LIST_Y SW LIST_H)

      (layout_log)
      #t
    }))

;; 版面诊断行（e2e 探针据此断言，不必自己重算公式）
(define layout_log
  (lambda ()
    {
      (display "[recorder] layout=") (display SW) (display "x") (display SH)
      (display " k=") (display (Math.to_fixed K 3))
      (display " sc=") (display (Math.to_fixed SC 3))
      (display " pm=") (display PM) (display " pl=") (display PL)
      (display " lhm=") (display LHM) (display " lhl=") (display LHL)
      (display " inkm=") (display INKM) (display " inkl=") (display INKL)
      (display " gapm=") (display GAPM)
      (display " top=") (display TOP_H)
      (display " tcy=") (display TCY)
      (display " viz=") (display VIZ_X) (display ",") (display VIZ_Y)
      (display ",") (display VIZ_W) (display ",") (display VIZ_H)
      (display " cols=") (display WAVE_COLS)
      (display " meter=") (display METER_X) (display ",") (display METER_Y)
      (display ",") (display METER_W) (display ",") (display METER_H)
      (display " stat=") (display STAT_Y) (display ",") (display STAT_H)
      (display " hdr=") (display LIST_HDR_Y) (display ",") (display HDR_H)
      (display " list=") (display LIST_Y) (display ",") (display LIST_H)
      (display " row=") (display ROW_H)
      (display " bar=") (display BAR_Y) (display ",") (display BAR_H)
      (display " btn=") (display REC_BTN_X) (display ",") (display REC_BTN_Y)
      (display ",") (display REC_BTN_W) (display ",") (display REC_BTN_H)
      (display " exbtn=") (display EX.btn_w) (display "x") (display EX.btn_h)
      (newline)
    }))

;; ============================================================================
;; 录音：开始 / 推进 / 收尾
;; ============================================================================

(define refresh_status
  (lambda ()
    (if rec_on
        (set! status_text "录音中")
        (if mic_err
            (set! status_text "麦克风不可用")
            (set! status_text "就绪")))))

(define update_stats
  (lambda ()
    (define st (Rec.stats))
    (if (list? st)
        {
          (set! ms (get_item st 1))
          (set! frames (get_item st 2))
          (set! bytes (get_item st 3))
        }
        #f)
    (set! level (Rec.level))))

;; 按钮标签：空闲「● 录制」；录音中「■ 时间」（计时数字在按钮里，不放大字号）
(define set_btn_label
  (lambda (s)
    (if (not (String.equals s btn_text))
        {
          (set! btn_text s)
          (BTN.set_label b_rec s)
          (set! dirty #t)
        }
        #f)))

(define start_rec
  (lambda ()
    (define p (Rec.start))
    (if (null? p)
        {
          (set! rec_on #f)
          (set! mic_err #t)
          (refresh_status)
          (set! dirty #t)
          (set! want_clear #t)
          (display "[recorder] start failed") (newline)
        }
        {
          (set! rec_on #t)
          (set! mic_err #f)
          (set! cur_path p)
          (set! ms 0)
          (set! frames 0)
          (set! bytes 0)
          (set! level 0)
          (set! shown_key -1)
          (set! last_path "")
          (set! rec_start_ms now_ms)
          (set! speed_x 0.0)
          (BTN.set_bg b_rec REC_R REC_G REC_B)
          (BTN.set_active_bg b_rec 200 64 64)
          (set_btn_label "■ 00:00.0")
          (refresh_status)
          (set! dirty #t)
          (display "[recorder] start path=") (display p) (newline)
        })))

;; 收尾：返回是否保存成功（(Rec.stop) 的列表：(毫秒 帧数 字节数 路径)）
(define stop_rec
  (lambda ()
    (define r (Rec.stop))
    (define p #null)
    (define saved #f)
    (set! rec_on #f)
    (if (list? r)
        {
          (set! last_ms (get_item r 0))
          (set! p (get_item r 3))
          (if (null? p)
              (set! saved #f)
              {
                (set! saved #t)
                (set! last_path p)
              })
        }
        #f)
    (if saved
        (display "[recorder] saved path=")
        (display "[recorder] stopped (nothing saved)"))
    (if saved (display last_path) #f)
    (display " ms=") (display last_ms)
    (display " frames=") (display frames)
    (display " bytes=") (display bytes)
    (newline)
    (BTN.set_bg b_rec SUR_R SUR_G SUR_B)
    (BTN.set_active_bg b_rec 116 172 226)
    (set_btn_label "● 录制")
    ;; 保留本次的时长/帧数/字节作为"已保存"读数（下次 (Rec.start) 时清零）
    (set! level 0)
    (set! speed_x 0.0)
    (set! shown_key -1)
    (refresh_texts)
    (refresh_status)
    (refresh_files)
    (set! dirty #t)
    (set! want_clear #t)
    saved))

;; 每拍推进一小块；返回本拍编成的帧数
(define do_pump
  (lambda ()
    (define rc 0)
    (set! rc (Rec.pump PUMP_MAX))
    (if (== rc -1)
        {
          ;; 硬错误（权限被拒 / 采集中断）：库已自行收尾，这里只切回"未录音"画面
          (set! mic_err #t)
          (set! rec_on #f)
          (set! frames 0)
          (set! bytes 0)
          (set! ms 0)
          (set! speed_x 0.0)
          (BTN.set_bg b_rec SUR_R SUR_G SUR_B)
          (BTN.set_active_bg b_rec 116 172 226)
          (set_btn_label "● 录制")
          (refresh_status)
          (refresh_files)
          (set! dirty #t)
          (set! want_clear #t)
          (display "[recorder] mic error") (newline)
          0 }
        rc)))

;; ============================================================================
;; 录音记录（music/rec-*.mp3）：枚举 → 菜单控件条目 / 播放
;; ============================================================================

;; 行文本：名字 + 时长 + 大小（控件按视口宽自动裁剪，超长用 … 收尾）
(define row_label
  (lambda (nm sz)
    (String.concat nm
      (String.concat "  "
        (String.concat (fmt_secs (* 1000.0 (/ sz BYTES_PER_SEC)))
          (String.concat "  " (FSX.human_size sz)))))))

;; 枚举 music/ 下的 rec-*.mp3（倒序：最新在前），重建菜单控件条目
(define refresh_files
  (lambda ()
    (define raw (Fs.list "music"))
    (define rows (new_list))
    (define n 0)
    (define i 0)
    (define nm "")
    (define sz 0)
    (set! files (new_list))
    (set! fsizes (new_list))
    (if (list? raw)
        {
          (set! n (length raw))
          ;; Fs.list 已按名字升序 → 倒序遍历得到"最新在前"（文件名内嵌时间戳）
          (set! i (- n 1))
          (while (>= i 0)
            { (set! nm (get_item raw i))
              (if (and (== (FSX.ends_with nm ".mp3") 1) (== (starts_with nm "rec-") 1))
                  {
                    (set! sz (Fs.size (String.concat "music/" nm)))
                    (if (null? sz) (set! sz 0) #f)
                    (push files nm)
                    (push fsizes sz)
                    (push rows (ML.item (row_label nm sz) 208 216 230 0 0 255 255 255))
                  }
                  #f)
              (set! i (- i 1)) })
        }
        #f)
    (if menu_ready
        {
          (ML.reset rows ROW_H)
          (ML.set_sel 0)
          (set! last_sel 0)
          (set! last_scroll 0)
        }
        #f)
    (display "[recorder] files=") (display (length files)) (newline)))

(define play_at
  (lambda (k)
    (define name #null)
    (define abs "")
    (if (and (>= k 0) (< k (length files))) (set! name (get_item files k)) #f)
    (if (null? name)
        #f
        {
          (set! abs (Fs.abspath (String.concat "music/" name)))
          (if (null? abs)
              (display "[recorder] abspath failed")
              {
                (display "[recorder] play ") (display name)
                (display " path=") (display abs)
                (display " ok=") (display (App.launch_with "musicbox" abs))
                (newline)
              })
        })))

(define play_sel
  (lambda ()
    (play_at (ML.sel_of))))

;; ============================================================================
;; 绘制
;; ============================================================================

(define draw_top
  (lambda ()
    (define sr 255) (define sg 255) (define sb 255)
    (define stxt "")
    (define avail 0)
    (define sx 0)
    (Gfx.fill_rect 0 0 SW TOP_H BG_R BG_G BG_B)
    (Gfx.fill_rect 0 TOP_H SW (u 1) EDGE_R EDGE_G EDGE_B)
    ;; 标志：录音红点（录音中呼吸；空闲为暗红），圆心 = 栏中线
    (if rec_on
        (if (== (Math.floor (mod (/ now_ms 600.0) 2)) 0)
            (Gfx.fill_circle_aa (u 18) TOPCY (u 4) REC_R REC_G REC_B 1)
            (Gfx.fill_circle_aa (u 18) TOPCY (u 3) REC_R REC_G REC_B 120))
        (Gfx.fill_circle_aa (u 18) TOPCY (u 3) 150 88 88 1))
    (dt "录音机" (u 26) TCY TXT_R TXT_G TXT_B)
    ;; 状态文字右对齐到「退出」按钮左侧；放不下就先按…裁剪，绝不压到按钮上
    (if rec_on
        { (set! sr REC_R) (set! sg REC_G) (set! sb REC_B) }
        (if mic_err
            { (set! sr WRN_R) (set! sg WRN_G) (set! sb WRN_B) }
            { (set! sr DIM_R) (set! sg DIM_G) (set! sb DIM_B) }))
    (set! avail (- (- (- SW EXR) (+ (u 26) (tw "录音机"))) (u 14)))
    (if (< avail (tw "…")) (set! avail (tw "…")) #f)
    (set! stxt (clip_px status_text avail))
    (set! sx (- (- SW EXR) (tw stxt)))
    (dt stxt sx TCY sr sg sb)
    ;; 录音中：状态点常亮；无麦克风时呼吸（画面几乎静止，靠它证明"还活着"）
    (if mic_err
        (if (== (Math.floor (mod (/ now_ms 400.0) 2)) 0)
            (Gfx.fill_circle_aa (- sx (u 9)) TOPCY (u 3) WRN_R WRN_G WRN_B 1)
            (Gfx.fill_circle_aa (- sx (u 9)) TOPCY (u 2) WRN_R WRN_G WRN_B 64))
        (if rec_on
            (Gfx.fill_circle_aa (- sx (u 9)) TOPCY (u 3) REC_R REC_G REC_B 1)
            (Gfx.fill_circle_aa (- sx (u 9)) TOPCY (u 3) ACC_R ACC_G ACC_B 1)))
    (EX.draw_button)))

;; 波形区：最近一帧 1152 采样的**包络**（列数 = 视区宽 / 4K，320x240 上 74 列；
;; 每列 15 个采样取最大幅度，上下对称画）。
;;
;; 为什么用"最大幅度 + 上下对称"而不是"每列 min/max"：一列只覆盖 15 个采样
;; （0.34ms），对 1kHz 这种周期信号而言还不到半个周期，min/max 会随相位在;; "半波/全波"之间跳变，画出来是一排高低不齐的梳齿（实测截图确认）。取该列
;; 最大 |采样| 画成对称条，得到的才是**幅度包络**——对语音/音乐正是想要的那种
;; 录音机电平视图，而且柱高随幅度单调变化。
(define draw_viz
  (lambda ()
    (define i 0)
    (define pk 0)
    (define y_h 0)
    (define cy 0)
    (define half 0)
    (define bx 0)
    (define wl '())
    (set! cy (+ VIZ_Y (Math.floor (/ VIZ_H 2))))
    (set! half (- (Math.floor (/ VIZ_H 2)) (u 2)))
    ;; 底板 + 描边
    (Gfx.rounded_rect VIZ_X VIZ_Y VIZ_W VIZ_H (u 8) (u 8) (u 8) (u 8) EDGE_R EDGE_G EDGE_B 1)
    (Gfx.rounded_rect (+ VIZ_X 1) (+ VIZ_Y 1) (- VIZ_W 2) (- VIZ_H 2)
                      (u 7) (u 7) (u 7) (u 7) 8 11 16 1)
    ;; 参考线：上下 ±half/2 各一条（很暗）、中心一条
    (Gfx.fill_rect (+ VIZ_X (u 3)) (- cy (Math.floor (/ half 2))) (- VIZ_W (* 2 (u 3))) (u 1)
                   GRID_R GRID_G GRID_B)
    (Gfx.fill_rect (+ VIZ_X (u 3)) (+ cy (Math.floor (/ half 2))) (- VIZ_W (* 2 (u 3))) (u 1)
                   GRID_R GRID_G GRID_B)
    (Gfx.fill_rect (+ VIZ_X (u 3)) cy (- VIZ_W (* 2 (u 3))) (u 1) 20 46 46)
    ;; 包络柱：峰值由 C 侧一次算好（(Rec.peaks 列数)），不要逐点 (Rec.wave)：
    ;; 上千次原生调用在单核 RV1106 上要吃掉数毫秒，正好与采集环的余量抢时间。
    (set! wl (Rec.peaks WAVE_COLS))
    (while (< i WAVE_COLS)
      {
        (set! pk (if (null? wl) 0 (get_item wl i)))
        (set! y_h (amp_px pk half))
        (set! bx (+ (+ VIZ_X 1) (* i WAVE_STEP)))
        (Gfx.fill_rect bx (- cy y_h) WAVE_BAR (max2 1 (* 2 y_h))
                       WAV_R WAV_G WAV_B)
        (set! i (+ i 1))
      })))

;; 电平表（0 = −60dBFS 以下，255 = 满量程；接近削顶转红色）
(define draw_meter
  (lambda ()
    (define fw 0)
    (define rad (max2 (u 3) 1))
    (Gfx.rounded_rect METER_X METER_Y METER_W METER_H rad rad rad rad TRK_R TRK_G TRK_B 1)
    (set! fw (Math.floor (/ (* METER_W level) 255)))
    (if (> fw 0)
        (if (>= level 236)
            (Gfx.rounded_rect METER_X METER_Y fw METER_H rad rad rad rad REC_R REC_G REC_B 1)
            (Gfx.rounded_rect METER_X METER_Y fw METER_H rad rad rad rad ACC_R ACC_G ACC_B 1))
        #f)))

;; 统计行：已录时长 · 字节 · 帧数（左）+ ×实时 / 已保存（右）；
;; 麦克风打不开时整行换成原因提示（左边那串 0.0s · 0 B 毫无意义，还会与提示挤在一起）
(define draw_stats
  (lambda ()
    (define ty0 0)
    (define rt "")
    (define rw 0)
    (define avail 0)
    (set! ty0 (+ STAT_Y (Math.floor (/ (- STAT_H INKM) 2))))
    (Gfx.fill_rect 0 STAT_Y SW STAT_H BG_R BG_G BG_B)
    (if (and mic_err (not rec_on))
        (dt (clip_px "麦克风不可用：需 HTTPS 且允许权限" (- SW (* 2 (u 12))))
            (u 12) ty0 WRN_R WRN_G WRN_B)
        {
          (set! rt (if rec_on
                       (String.concat (FSX.fixed1 speed_x) "× 实时")
                       (if (== (String.length last_path) 0) "" "已保存")))
          (set! rw (if (== (String.length rt) 0) 0 (tw rt)))
          (set! avail (- (- SW (* 2 (u 12))) (if (== rw 0) 0 (+ rw (u 8)))))
          (if (< avail (* 8 (u 1))) (set! avail (* 8 (u 1))) #f)
          (dt (clip_px stat_text avail) (u 12) ty0 DIM_R DIM_G DIM_B)
          (if (== (String.length rt) 0)
              #f
              (dtr rt (- SW (u 12)) ty0
                   (if rec_on ACC_R WAV_R)
                   (if rec_on ACC_G WAV_G)
                   (if rec_on ACC_B WAV_B)))
        })))

;; 录音记录：标题行（左：标题 / 右：格式说明）+ 菜单控件视口
(define draw_list
  (lambda ()
    (define ty0 0)
    (define avail 0)
    (define hint "")
    (set! ty0 (+ LIST_HDR_Y (Math.floor (/ (- HDR_H INKM) 2))))
    (Gfx.fill_rect 0 LIST_HDR_Y SW HDR_H BG_R BG_G BG_B)
    (dt "录音记录" (u 12) ty0 DIM_R DIM_G DIM_B)
    (set! avail (- (- (- SW (* 2 (u 12))) (+ (u 12) (tw "录音记录"))) 0))
    (if (>= avail (u 24))
        (dtr (clip_px "320k CBR · 44.1k · 单声道" avail)
             (- SW (u 12)) ty0 DIM_R DIM_G DIM_B)
        #f)
    (Gfx.fill_rect 0 LIST_Y SW LIST_H BG_R BG_G BG_B)
    (ML.draw)
    ;; 空列表提示：必须画在控件绘制**之后**（控件不涂空行，但绘制顺序保持"内容在上"）
    (if (== (length files) 0)
        {
          (set! hint (clip_px "还没有录音：点下方「● 录制」开始" (- SW (* 2 (u 12)))))
          (dt hint (Math.floor (/ (- SW (tw hint)) 2))
              (+ LIST_Y (Math.floor (/ (- LIST_H INKM) 2)))
              DIM_R DIM_G DIM_B)
        }
        #f)))

(define draw_bar
  (lambda ()
    (Gfx.fill_rect 0 BAR_Y SW (- SH BAR_Y) BG_R BG_G BG_B)
    (Gfx.fill_rect 0 BAR_Y SW (u 1) EDGE_R EDGE_G EDGE_B)
    (BTN.draw_state b_rec (BTN.armed b_rec))))

;; 静态部件（顶栏 / 波形 / 电平 / 统计 / 记录列表 / 底部按钮）
(define draw_chrome
  (lambda ()
    {
      ;; 菜单控件用 (Gfx.draw_text) 画行文字，那个字模是宿主**单例状态**；
      ;; 本 App 的其余文字全走显式字号（_px 系列），只有这里需要同步一次单例。
      (Gfx.set_font FIDM)
      (draw_top)
      (draw_viz)
      (draw_meter)
      (draw_stats)
      (draw_list)
      (draw_bar)
    }))

(define draw_all
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW SH BG_R BG_G BG_B)
      (draw_chrome)
      (EX.draw_button)
      (Gfx.refresh)
      (set! dirty #f)
      (set! want_clear #f)
    }))

(define redraw
  (lambda ()
    {
      (draw_chrome)
      (EX.draw_button)
      (Gfx.refresh)
      (set! dirty #f)
    }))

;; 录音中每拍刷新的"活"区域（顶栏状态点 / 波形 / 电平 / 统计 / 按钮里的计时）
;; 顶栏也一起画：录音红点要做呼吸闪烁，且 (EX.draw_button) 每帧都要重新登记热区。
;; 按钮也一起画：计时数字在按钮标签里，标签变了要随拍重画。
(define draw_live
  (lambda ()
    {
      (draw_top)
      (draw_viz)
      (draw_meter)
      (draw_stats)
      (draw_bar)
    }))

;; ============================================================================
;; 输入
;; ============================================================================

(define toggle_rec
  (lambda ()
    (if rec_on (stop_rec) (start_rec))))

(define handle_buttons
  (lambda ()
    (if (BTN.track b_rec) (toggle_rec) #f)))

;; 列表：菜单控件负责"拖动滚动 + 轻点选中"；轻点在条目上 = 播放该录音。
;; 录音中仍然允许滚动，但不接受"点行播放"（正在写的文件不该被播放器抢音频设备）。
;;
;; list_arm：一次手势的"起手点"是否落在列表视口内。菜单控件是按**触屏电平**工作的
;; （它自己记 t_prev），若不设这道闸，按住录音按钮上下滑也会把列表拖着滚。
(define list_arm -1)

(define handle_list
  (lambda ()
    (define hit -1)          ; -1 = 本拍没有"点选"（0 是合法条目下标，不能当默认值）
    (define in_viz 0)
    (set! in_viz (if (and (>= (Touch.y) LIST_Y) (< (Touch.y) (+ LIST_Y LIST_H))) 1 0))
    (if (Touch.is_pressed)
        (if (< list_arm 0) (set! list_arm in_viz) #f)
        #f)
    (if (== list_arm 1) (set! hit (ML.step_touch)) #f)
    (if (>= hit 0)
        {
          (set! dirty #t)
          (if rec_on
              { (display "[recorder] list tap ignored (recording)") (newline) }
              (play_at hit))
        }
        #f)
    (if (not (Touch.is_pressed)) (set! list_arm -1) #f)
    (if (not (== (ML.sel_of) last_sel))
        { (set! last_sel (ML.sel_of)) (set! dirty #t) }
        #f)
    (if (not (== (ML.scroll_of) last_scroll))
        { (set! last_scroll (ML.scroll_of)) (set! dirty #t) }
        #f)))

(define handle_key
  (lambda (k)
    (if (or (== k 32) (== k 114) (== k 82)) (toggle_rec) #f)   ; 空格 / 'r' = 录制·停止
    (if (== k 13) (play_sel) #f)                              ; 回车 = 播放选中
    (if (== k 1) { (ML.move -1) (set! dirty #t) } #f)         ; ↑
    (if (== k 2) { (ML.move 1) (set! dirty #t) } #f)          ; ↓
    (if (or (== k 3) (== k 30)) { (ML.page -1) (set! dirty #t) } #f)  ; ← / PgUp
    (if (or (== k 4) (== k 31)) { (ML.page 1) (set! dirty #t) } #f)   ; → / PgDn
    (if (or (== k 102) (== k 70))                             ; 'f'/'F' = 重新枚举录音目录
        { (refresh_files) (set! dirty #t) }
        #f)))

(define handle_keys
  (lambda ()
    (define k 0)
    (set! k (Key.take_press))
    (while (> k 0)
      { (handle_key k) (set! k (Key.take_press)) })))

;; ============================================================================
;; 每拍
;; ============================================================================

;; 计时/统计文本：只在显示分辨率（100ms）变化时重建。
;; 为什么不每拍重建：stat_text 里有字节数/帧数，每拍都会变；30fps 下每秒要拼
;; 十来个短串（manual §3.4 的短串驻留开销），而人眼在 100ms 粒度上已经看不出来。
(define refresh_texts
  (lambda ()
    (define key 0)
    (set! key (Math.floor (/ ms 100.0)))
    (if (not (== key shown_key))
        {
          (set! shown_key key)
          (set! time_text (fmt_time ms))
          ;; 录音中时长已经画在按钮里（不重复），统计行只报体积与帧数；
          ;; 空闲时（含"已保存"读数）才带上时长
          (set! stat_text
                (if rec_on
                    (String.concat (FSX.human_size bytes)
                      (String.concat " · "
                        (String.concat (String.atom_to_string frames) " 帧")))
                    (String.concat (String.concat (fmt_secs ms) " · ")
                      (String.concat (FSX.human_size bytes)
                        (String.concat " · "
                          (String.concat (String.atom_to_string frames) " 帧"))))))
          ;; 计时数字就在按钮里（不放大），随 100ms 粒度刷新标签
          (if rec_on
              (set_btn_label (String.concat "■ " time_text))
              #f)
        }
        #f)))

(define diag
  (lambda ()
    (if (>= (- ntick last_diag) 30)
        {
          (set! last_diag ntick)
          (display "[recorder] on=") (display rec_on)
          (display " ms=") (display (Math.floor ms))
          (display " frames=") (display frames)
          (display " bytes=") (display bytes)
          (display " level=") (display level)
          (display " files=") (display (length files))
          (display " sel=") (display (ML.sel_of))
          (display " scroll=") (display (ML.scroll_of))
          (display " err=") (display mic_err)
          (display " rt=") (display (FSX.fixed1 speed_x))
          (newline)
        }
        #f)))

(define tick
  (lambda ()
    {
      ;; 顺序要紧：App.resumed 是"取走即清零"，须早于 (EX.check)（它也读一次）
      (if (App.resumed)
          {
            ;; 从后台/音乐盒/设置页返回：挂起期间没有执行机会，录音一律收尾（不写坏文件）；
            ;; 重算版面（用户可能刚从设置页改过字号）+ 重扫目录
            (if rec_on (stop_rec) #f)
            (layout_init)
            (refresh_files)
            (set! dirty #t)
            (set! want_clear #t)
            (display "[recorder] resume") (newline)
          }
          #f)
      (EX.check)                     ; 硬 A/ESC 与右上角「退出」（可能阻塞）
      (set! ntick (+ ntick 1))
      (set! now_ms (System.timestamp))
      (handle_buttons)
      (handle_keys)
      (handle_list)
      (if rec_on
          {
            (do_pump)
            (update_stats)
            (refresh_texts)
            ;; 编码速度：音频毫秒 / 墙钟毫秒（只对两个活时间戳做差）
            (if (> (- now_ms rec_start_ms) 0)
                (set! speed_x (/ ms (- now_ms rec_start_ms)))
                #f)
          }
          (if mic_err
              {
                ;; 无麦克风：状态点呼吸心跳（画面几乎静止，靠它证明"还活着"）
                (if (or (== blink_ms 0) (>= (- now_ms blink_ms) 400))
                    { (set! blink_ms now_ms) (set! dirty #t) }
                    #f)
              }
              #f))
      ;; 绘制分工：整屏重画 > 静态部件（dirty）> 只刷"活"区域（录音中）
      (if want_clear
          (draw_all)
          (if dirty
              (redraw)
              (if rec_on
                  { (draw_live) (Gfx.refresh) }
                  #f)))
      (diag)
    }))

;; ============================================================================
;; 启动 / 退出
;; ============================================================================

(define on_exit
  (lambda ()
    {
      (display "[recorder] bye") (newline)
      (if rec_on (stop_rec) #f)       ; 收尾：关麦 + 关文件 + 落盘（幂等）
      (System.clear_interval timer_id)
    }))

;; 底部录音按钮：几何/字号由 (layout_init) 按屏尺寸与字号重算（先给个占位矩形）
(define b_rec (BTN.make "● 录制" 0 0 10 10))
(BTN.set_text_color b_rec 236 241 248)
(BTN.set_bg b_rec SUR_R SUR_G SUR_B)
(BTN.set_active_bg b_rec 116 172 226)
(BTN.set_border b_rec EDGE_R EDGE_G EDGE_B)

;; 启动顺序：先装退出库（它的按钮几何是顶栏高度的下限），再算版面（字号 + 字模度量 +
;; 全部几何量 + 菜单控件几何），然后取时间、枚举录音记录，最后整屏重绘。
(EX.install_with redraw)
(EX.on_exit on_exit)
(set! now_ms (System.timestamp))
(set! blink_ms now_ms)
(set! last_diag 0)
(layout_init)
(set! menu_ready #t)
(refresh_status)
(refresh_files)
(set! last_sel (ML.sel_of))
(set! last_scroll (ML.scroll_of))
(refresh_texts)
(set! last_diag 0)
(draw_all)
(set! timer_id (System.set_interval TICK_MS tick))
(display "[recorder] start rec_info=") (display (Rec.info))
(display " files=") (display (length files))
(display " row_h=") (display ROW_H)
(newline)
