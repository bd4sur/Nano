;@id=bird
;@title=百鸟园
;@version=2026-12-20
;; ============================================================================
;; 百鸟园（Bird）—— 灵机应用程序：**鸣管物理模型合成 + 星图乐队**
;;
;; 两件事都是参考实现（https://github.com/emwstudio/esp32-perch）的忠实复现：
;;
;;   1) 合成 —— app/lib/syrinx.scm 逐函数复现 src/syrinx.cpp：
;;        Mindlin–Laje 鸣管振荡器（ODE，半隐式欧拉，逐侧 180Hz 高通）
;;        × 压力/f0 标定表反解 β × 压力/β 峰峰振幅表（响度与音高解耦）
;;        × 四条 RBJ 带通（声道 f0/2f0、失谐第二声门 f0·1.0040348/2f0·1.0040348）
;;        × 包络（起振/保持/指数衰减/收尾淡出）× 调幅（只调制气压）
;;        × 颤音（对数域）× 音高轮廓（拐点块内逐采样精确）× tanh 软限幅
;;      标定表由 tools/gen_syrinx_tables.py 用**与运行时同一个积分器**自测生成
;;      （不搬运参考项目的 CC BY-NC-SA 数据）。
;;
;;   2) 星图 —— app/lib/galaxy.scm 逐函数复现 src/galaxy.cpp：
;;        相机在语料库内部跟着正在唱的鸟（平移 + 进退 + 偏航拉向"侧看臂"）
;;        × 每条臂随音节生长（音高 → 沿半径外推/内收、麻花、逐点包络决定粗细）
;;        × 头部发光珠 + 三圈光晕 × 新歌在起点敲出沿世界轴的三条虚线十字
;;        画面里**只画正在发生的事**（不唱的鸟不画），停唱后归黑。
;;      语料库坐标按黄金角螺旋铺（本仓 100 种鸟，参考实现的 GALAXY[] 是 2423 种
;;      鸟的降维结果；同构、不同数据）。
;;
;; 播放：合成好的 PCM 交给 (native Music) 的 PCM 源模式（见 am_native_Music.h），
;;   复用宿主的背压/静音走带/音量/进度；本 App 每拍 (Music.pump) + 用
;;   (SYN.snapshot) 取当前发声的 (个体 基频 包络) 喂给星图。
;;
;; 动态范围（破音）：与参考实现同一增益链——
;;   声源按 ampPP 归一（响度跟包络、不跟音高）→ 各声部相加 → tanh(1.28·x)·0.95
;;   （天花板 0.95 FS）→ 用户音量 → int16。实测：单鸟峰值 ≈0.19 FS、4 鸟齐鸣 ≈0.23 FS，
;;   任何音量下都不削顶（int16 转换处还有一层钳位兜底）。
;;
;; 数值精度：本解释器在 wasm32 上只有约 6 位有效数字（manual §6.2.1 说双精度，
;;   但宿主 am_float_t 是 float32 且尾数让出 5 位类型标签：实测 (+ 0.1 0.2) = 0.299999）。
;;   所以 ODE 在**无量纲时间**里积分（u = y/γ、τ = γt），所有量 O(1)，
;;   γ 从积分里消失——方程与参考实现逐项相同，见 syrinx.scm 文件头。
;;
;; 界面（**任意逻辑分辨率 / 任意字号**，全部触屏；版面公式见下面「版面」一节）：
;;   顶栏：标题（大号）+ 鸟名 + 音量% ＋ 右上角「退出」（高 = 1.6 × 中号行高）
;;   中间：星图乐队（吃掉三条栏与信息条之外的全部高度）
;;   信息条第 1 行：拟声词（暖色）+ 拉丁学名（暗色）+ 右侧六段电平
;;   信息条第 2 行：序号/总数 · 模式 · 个体数 · 缓存 · n/m 声 · DSP 负载
;;   下排功能按钮：< 目录 播放/暂停 模式 > 音量− 音量+（高 = 1.6 × 中号行高）
;;   底栏：音高− 音高+ 速度− 速度+ ＋ 右侧提示文字（高 = 1.6 × 中号行高）
;;   载入/合成阶段在星图区域显示进度条与百分比。
;;
;; 解释器约束（manual.md）：算术/比较恒二参数；没有一元取负 → (- 0 x)；没有 let/list/map；
;;   define 只写在模块顶层或 lambda 体顶部；0 是真值（布尔用 #t/#f）；空表用 (cdr '(0)) 现造；
;;   **cons 是"往列表头加元素"，第二参数必须是列表**（打包两个值要 (cons a (cons b '()))）。
;; ============================================================================

(native Gfx)
(native Touch)
(native Key)
(native Music)
(native System)
(native String)
(native Math)
(native App)
(native Diag)
(native Fs)

(import BTN "app/lib/button.scm")
(import EX "app/lib/exit.scm")
(import BD "app/lib/bird_data.scm")
(import SYN "app/lib/syrinx.scm")
(import GX "app/lib/galaxy.scm")

;; ============================================================================
;; 版面
;; ============================================================================

(define SW (Gfx.width))
(define SH (Gfx.height))
(define TICK_MS 33)
(define DIAG_EVERY 30)
(define SYNTH_MS 20)          ; 每拍合成预算（毫秒）
;; ---- 合成缓存 ----
;;   合成一首歌要几秒（忠实复现的鸣管模型本就贵），同一只鸟 + 同一个模式/旋钮/曲目
;;   听过一次就把 WAV 存下来，下次直接播这个文件。算法/表一改就换 CACHE_VER，
;;   旧缓存自然失效（文件名不同）。
(define CACHE_DIR "data/birdcache")
(define CACHE_VER "v1")
(define CACHE_MAX 24)         ; 缓存目录里最多留几个文件（≈24×~150KB≈3.5MB）
(define cached 0)             ; 1 = 本次播放来自缓存（文件模式）
(define cache_file "")
(define CHUNK 256)            ; 每次合成 256 采样
(define LOAD_PER_TICK 8)      ; 每拍解析几个鸟种记录

;; ============================================================================
;; 版面（任意逻辑分辨率 / 任意字号）
;; ----------------------------------------------------------------------------
;; 旧版把全部几何写死在「320×240 + 12px/16px 字模」上。现在一律现算：
;;   · 画布问宿主：(Gfx.width) / (Gfx.height)；
;;   · 字号问宿主语义档位：(Gfx.font_role_px 1) 中号、(Gfx.font_role_px 2) 大号；
;;   · 行高 / 墨迹高 / 文字宽问宿主（font_info_px / glyph_metrics / text_width_px），
;;     不再按 6/12px 步进估宽；
;;   · 厚度量（边距/间隙/圆角/电平段）按设计 px × K 缩放，K = min(W/320, H/240)；
;;   · 竖向「行量」（三条栏高、信息条两行、目录行距）跟中号字体的行高。
;;
;; 需求硬约束：**顶栏、底栏（最下一排）与下排功能按钮的高度都 = round(1.6 × 中号行高)**，
;; 且三者内部的文字与按钮一律**垂直居中**（按墨迹盒居中，不按行框——CJK 行框带降部
;; 留白，按行框居中会整体偏上）。
;;
;; 320×240 + 中号 12px（行高 15 / 墨迹高 11）这一档的**旧值 → 新公式**，即"量出来的
;; 相对比例"（LHM = 中号行高，RP = 行内行距 = max(12K, 墨迹高)）：
;;
;;   元素                   旧值                        新公式（320×240 现值）
;;   顶栏高                 30                          round(1.6 × LHM)          → 24
;;   信息条 168..196        28                          2 × RP + 2 × PADT         → 28
;;   下排功能按钮排 198..218 高 20（按钮同高）           round(1.6 × LHM)（按钮同高）→ 24
;;   底栏 220..238          高 18（按钮同高）           round(1.6 × LHM)（按钮同高）→ 24
;;   星图区 30..168         138                         屏高扣掉三条栏 + 两条间隙  → 134
;;   功能按钮宽             24/40/56/24/44/44/44        设计宽 × K，且 ≥ 标签实测宽 + 2×PADX
;;   底栏按钮宽             42 × 4                      设计宽 × K，同上（整体放不下就压缩）
;;   电平段 11×9 步距 13    11/9/13                     设计值 × K，组右对齐
;;   目录格 144×22 步距 26  144/22/26                   按屏宽等分 / 行高+2×PADT / 格高+间隙
;;   顶栏字 6 / 3 / 66.x    6/3/66…                    竖：墨迹居中；横：按实测字宽顺排
;;
;; 竖向余量分配：三条栏与信息条按字号取固定高，**其余全给星图区**（本 App 的主画面）。
;; 字号大到连星图区都留不出下限（BAND_MIN）时，(layout_init) 按 1px 步进回收中号字号
;; 再重算（下限 8px）——宁可字小，也不压字 / 跑出屏外。
;; ============================================================================

;; ---- 设计基准与运行时量（下面的初值 = 320×240 + 中号 12px 那一档的结果）----
(define DW 320.0)             ; 设计基准宽
(define DH 240.0)             ; 设计基准高
(define K 1.0)                ; 设计 px → 屏幕 px 的等比因子（layout_init 算）
(define FPX 12)               ; 中号字号（px；宿主语义「中号」）
(define FLH 15)               ; 中号行高
(define FIH 11)               ; 中号墨迹高（「中」的基线上高 + 下深）
(define LPX 16)               ; 大号字号（px；顶栏标题）
(define LIH 15)               ; 大号墨迹高（顶栏标题按它垂直居中）
(define RP 12)                ; 行内行距 = max(12K, 中号墨迹高)
(define RVO 1)                ; 行内墨迹相对行顶的居中偏移
(define PADT 2)               ; 竖向小内边距（栏内留白 / 按钮上下）
(define PADX 4)               ; 按钮标签左右内边距（各一份）
(define GAP 2)                ; 栏间 / 行间小间隙
(define MG 6)                 ; 屏幕左边距
(define BAND_MIN 40)          ; 星图区最小高（再小就回收中号字号）

;; ---- 三条栏与星图区（layout_core 现算）----
(define TOP_H 24)             ; 顶栏高 = round(1.6 × 中号行高)
(define INFO_Y 158)           ; 信息条顶
(define INFO_H 28)            ; 信息条高 = 2 × RP + 2 × PADT
(define ROW_A_Y 188)          ; 下排功能按钮顶
(define ROW_A_H 24)           ; 下排功能按钮高 = round(1.6 × 中号行高)
(define ROW_B_Y 214)          ; 底栏顶
(define ROW_B_H 24)           ; 底栏高 = round(1.6 × 中号行高)
(define BAND_TOP 24)          ; 星图区顶
(define BAND_BOT 158)         ; 星图区底
(define BAND_H 134)           ; 星图区高

;; ---- 信息条电平段 / 目录格 ----
(define SEG_W 11)             ; 电平段宽
(define SEG_H 9)              ; 电平段高
(define SEG_PITCH 13)         ; 电平段步距
(define SEG_RM 8)             ; 电平段组距屏右缘
(define CELL_W 144)           ; 目录格宽
(define CELL_H 22)            ; 目录格高
(define CELL_GX 8)            ; 目录两列间隙
(define GRID_X 8)             ; 目录左缘
(define GRID_Y 56)            ; 目录首行顶
(define CELL_PITCH 26)        ; 目录行距
(define LIST_ROWS 5)          ; 目录每页行数
(define LIST_PER 10)          ; 目录每页鸟种数 = 2 × 行数
(define PAGE_X 0)             ; 目录页「第 n / m 页」文字左缘
(define HINT_X 0)             ; 底栏提示文字左缘（< 0 = 放不下，不画）
(define HINT_W 0)             ; 底栏提示文字宽

;; ============================================================================
;; 版面小工具（设计 px → 屏幕 px、宿主字模度量、文字绘制 / 裁剪）
;; ============================================================================

;; 设计 px → 屏幕 px
(define sx (lambda (v) (Math.round (* (* 1.0 v) K))))

;; 宿主字模度量：px → 行高 / 墨迹高（宿主给不出时按 px 兜底）
(define font_lh
  (lambda (px)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (get_item fi 2)) (+ px 3))))
(define font_ink
  (lambda (px)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; 20013 = U+4E2D「中」
    (if (list? gm) (max2 1 (+ (get_item gm 1) (get_item gm 2))) px)))

;; 字符串像素宽（中号 / 大号）——一律问宿主，不按半角 6 / 全角 12 估
(define tw (lambda (s) (Gfx.text_width_px FPX s)))
(define twl (lambda (s) (Gfx.text_width_px LPX s)))

;; 墨迹在 [y, y+h) 里垂直居中的「墨迹顶」（draw_text_px 的 y 就是墨迹顶）
(define vcen (lambda (y h) (+ y (Math.floor (/ (- h FIH) 2)))))
(define vcen_l (lambda (y h) (+ y (Math.floor (/ (- h LIH) 2)))))

;; 按像素宽裁字（放得下原样返回，放不下以 … 收尾）
(define clip_w
  (lambda (s maxw)
    (define n (String.length s))
    (define i 0)
    (define w 0)
    (define cw 0)
    (define cut -1)
    (if (<= (tw s) maxw)
        s
        {
          (while (and (< i n) (< cut 0))
            {
              (set! cw (Gfx.text_width_px FPX (String.fromCharCode (String.charCodeAt i s))))
              (if (> (+ w cw) (- maxw (tw "…")))
                  (set! cut i)
                  { (set! w (+ w cw)) (set! i (+ i 1)) })
            })
          (if (< cut 0)
              s
              (if (== cut 0) "" (String.concat (String.slice s 0 cut) "…")))
        })))

;; 字号收缩到字符串放得下（下限 8px；极端版面下按钮标签回退用）
(define fit_px
  (lambda (s maxw px)
    (define p px)
    (while (and (> p 8) (> (Gfx.text_width_px p s) maxw)) (set! p (- p 1)))
    p))

;; 顶栏右缘「退出」按钮的左缘（exit.scm 自己算的几何，这里只读）
(define tb_right (lambda () (- (- SW EX.btn_w) EX.btn_margin)))

;; 信息条第 2 行状态串的顺序绘制：模块级游标（避免多返回值）
(define line_x 0)
(define line_y 0)
;; 放得下就整段画；剩余宽度不足则以 … 裁（再挤就整段跳过）
(define push_seg
  (lambda (s r g b)
    (define room (- (- SW (sx 6)) line_x))
    (define w 0)
    (if (or (<= room (sx 6)) (== (String.length s) 0))
        #f
        {
          (set! w (tw s))
          (Gfx.draw_text_px FPX (clip_w s room) line_x line_y r g b)
          (set! line_x (+ (+ line_x (min2 w room)) (sx 4)))
        })))

;; ---- 按钮排布：宽度 = max(设计宽 × K, 标签实测宽 + 2×PADX)，整体放不下按比例压缩 ----
(define row_a_btns (cdr '(0)))
(define row_a_dw (cdr '(0)))
(define row_b_btns (cdr '(0)))
(define row_b_dw (cdr '(0)))
(define list_btns (cdr '(0)))
(define list_dw (cdr '(0)))

(define lbl_w (lambda (s) (+ (tw s) (* 2 PADX))))

(define btn_nat
  (lambda (bt dw)
    (max2 (sx dw) (lbl_w (BTN.label_of bt)))))

(define group_need
  (lambda (btns wds g)
    (define i 0)
    (define n (length wds))
    (define need 0)
    (while (< i n)
      {
        (set! need (+ need (btn_nat (get_item btns i) (get_item wds i))))
        (set! i (+ i 1))
      })
    (+ need (* g (max2 0 (- n 1))))))

;; 从左缘 x 顺排一组按钮（同一行、同一高度），返回最后一枚的右缘
(define group_place
  (lambda (btns wds x y h g avail)
    (define i 0)
    (define n (length wds))
    (define need (group_need btns wds g))
    (define sq 1.0)
    (define w 0)
    (define cx x)
    {
      (if (> need avail) (set! sq (/ (* 1.0 avail) (* 1.0 need))) #f)
      (if (< sq 0.1) (set! sq 0.1) #f)
      (set! g (max2 1 (Math.round (* g sq))))
      (while (< i n)
        {
          (set! w (max2 1 (Math.round (* sq (btn_nat (get_item btns i) (get_item wds i))))))
          (BTN.set_rect (get_item btns i) cx y w h)
          (set! cx (+ (+ cx w) g))
          (set! i (+ i 1))
        })
      (- cx g)
    }))

;; 按钮标签字号回退：宽度（可能被整体压缩过）放不下标签时，把**该按钮**的标签字号
;; 收小到放得下（下限 8px），而不是让 BTN 把标签裁成「目…」。
;; 320×240 / 各档预置字号下 fit_px 恒返回 FPX（逐像素与不收缩时一致）。
(define fit_label_fonts
  (lambda (btns)
    (define i 0)
    (define n (length btns))
    (define bt #f)
    (define w 0)
    (while (< i n)
      {
        (set! bt (get_item btns i))
        (set! w (- (BTN.w_of bt) (* 2 PADX)))
        (if (< w (tw "…")) (set! w (tw "…")) #f)
        (BTN.set_font bt (+ 512 (fit_px (BTN.label_of bt) w FPX)))
        (set! i (+ i 1))
      })))

;; ---- 版面核心：由 (SW SH K FPX LPX FLH FIH LIH) 算全部几何 ----
(define layout_core
  (lambda ()
    {
      ;; 厚度量（设计 px × K）
      (set! PADT (max2 1 (sx 2)))
      (set! PADX (max2 2 (sx 4)))
      (set! GAP (max2 1 (sx 2)))
      (set! MG (max2 2 (sx 6)))

      ;; 行量（跟字号走）：行内行距 ≥ 墨迹高，墨迹在行内居中
      (set! RP (max2 (Math.round (* 12.0 K)) FIH))
      (set! RVO (max2 1 (Math.floor (/ (- RP FIH) 2))))

      ;; 需求硬约束：三条栏同高 = round(1.6 × 中号行高)
      (set! TOP_H (Math.round (* 1.6 FLH)))
      (set! ROW_A_H TOP_H)
      (set! ROW_B_H TOP_H)
      (set! BAND_MIN (max2 (sx 40) (* 2 FIH)))

      ;; 信息条 = 两行文字 + 上下留白
      (set! INFO_H (+ (* 2 RP) (* 2 PADT)))

      ;; 自下而上：底栏贴屏底 → 下排功能按钮 → 信息条 → 星图区吃剩余
      (set! ROW_B_Y (- SH ROW_B_H))
      (set! ROW_A_Y (- (- ROW_B_Y GAP) ROW_A_H))
      (set! INFO_Y (- (- ROW_A_Y GAP) INFO_H))
      (set! BAND_TOP TOP_H)
      (set! BAND_BOT INFO_Y)
      (set! BAND_H (- BAND_BOT BAND_TOP))

      ;; 信息条电平段（组右对齐）
      (set! SEG_W (max2 2 (sx 11)))
      (set! SEG_H (max2 2 (sx 9)))
      (set! SEG_PITCH (max2 (+ SEG_W 1) (sx 13)))
      (set! SEG_RM (max2 2 (sx 8)))

      ;; 目录页：两列等分屏宽，行高跟字号
      (set! GRID_X (max2 2 (sx 8)))
      (set! CELL_GX (max2 2 (sx 8)))
      (set! CELL_W (Math.floor (/ (- (- SW (* 2 GRID_X)) CELL_GX) 2)))
      (set! CELL_H (max2 (+ FIH (* 2 PADT)) (Math.round (* 1.467 FLH))))
      (set! CELL_PITCH (+ CELL_H (max2 2 (sx 4))))
      (set! GRID_Y (+ TOP_H (max2 (+ RP (* 2 PADT)) (Math.round (* 1.733 FLH)))))
      (set! LIST_ROWS
        (max2 1 (Math.floor (/ (* 1.0 (- (- ROW_A_Y GRID_Y) PADT)) (* 1.0 CELL_PITCH)))))
      (set! LIST_PER (* 2 LIST_ROWS))

      ;; 让 exit.scm 的「退出」按钮在**本 App 的顶栏**里垂直居中（它自己按字号算宽高）
      (EX.set_bar_h TOP_H)
    }))

;; ---- 按钮矩形（吃 layout_core 的几何；标签文案变了随时可重排）----
(define place_buttons
  (lambda ()
    (define g 0)
    (define ax 0)
    (define avail 0)
    (define rr 0)
    {
      (set! g (max2 1 (sx 4)))
      (set! ax (max2 2 (sx 4)))

      ;; 下排功能按钮：七枚，右留 16 设计 px（= 旧版右缘 304/320）
      (set! avail (- (- SW ax) (max2 g (sx 16))))
      (group_place row_a_btns row_a_dw ax ROW_A_Y ROW_A_H g avail)

      ;; 底栏：四枚旋钮按钮，剩下的地方给提示文字
      (set! avail (- (- SW ax) (max2 g (sx 8))))
      (set! rr (group_place row_b_btns row_b_dw ax ROW_B_Y ROW_B_H g avail))
      (set! HINT_W (tw "点按星图换一首"))
      (set! HINT_X (+ rr (max2 g (sx 6))))
      (if (> (+ HINT_X HINT_W) (- SW (max2 g (sx 4)))) (set! HINT_X -1) #f)

      ;; 目录页的「上页 / 下页」：与功能按钮同一行、同一高度
      (set! rr (group_place list_btns list_dw ax ROW_A_Y ROW_A_H g avail))
      (set! PAGE_X (+ rr (max2 g (sx 8))))

      ;; 标签字号回退（只在极端版面下才会小于 FPX）
      (fit_label_fonts row_a_btns)
      (fit_label_fonts row_b_btns)
      (fit_label_fonts list_btns)
    }))

;; ---- 放得下判定：星图区至少留出 BAND_MIN ----
(define layout_fits
  (lambda ()
    (if (>= BAND_H BAND_MIN) #t #f)))

;; ---- 版面初始化：读画布 + 宿主字号，字号大到放不下时按 1px 步进回收 ----
(define layout_init
  (lambda ()
    (define guard 0)
    (define ok 0)
    (define pm 12)
    (define pl 16)
    {
      (set! SW (max2 1 (Gfx.width)))
      (set! SH (max2 1 (Gfx.height)))
      (set! K (min2 (/ (* 1.0 SW) DW) (/ (* 1.0 SH) DH)))
      (if (< K 0.1) (set! K 0.1) #f)
      (set! pm (clampv (Math.round (Gfx.font_role_px 1)) 8 48))
      (set! pl (clampv (Math.round (Gfx.font_role_px 2)) 8 48))
      (set! ok 0)
      (set! guard 0)
      (while (and (== ok 0) (< guard 48))
        {
          (set! FPX pm)
          (set! LPX (max2 pl pm))          ; 标题字不得小于正文
          (set! FLH (font_lh FPX))
          (set! FIH (font_ink FPX))
          (set! LIH (font_ink LPX))
          (layout_core)
          (if (layout_fits)
              (set! ok 1)
              (if (> pm 8)
                  { (set! pm (- pm 1)) (set! pl (max2 8 (- pl 1))) }
                  (set! ok 1)))
          (set! guard (+ guard 1))
        })
      (place_buttons)
    }))

;; 版面诊断行（浏览器 / 宿主回归台据此核对几何，不必写死基准坐标）
(define diag_layout
  (lambda ()
    {
      (display "[bird] layout screen=") (display SW) (display "x") (display SH)
      (display " k=") (display (Math.to_fixed K 3))
      (display " fpx=") (display (Math.round FPX))
      (display " flh=") (display (Math.round FLH))
      (display " fih=") (display (Math.round FIH))
      (display " lpx=") (display (Math.round LPX))
      (display " lih=") (display (Math.round LIH))
      (display " rp=") (display (Math.round RP))
      (display " top_h=") (display (Math.round TOP_H))
      (display " info_y=") (display (Math.round INFO_Y))
      (display " info_h=") (display (Math.round INFO_H))
      (display " rowa_y=") (display (Math.round ROW_A_Y))
      (display " rowa_h=") (display (Math.round ROW_A_H))
      (display " rowb_y=") (display (Math.round ROW_B_Y))
      (display " rowb_h=") (display (Math.round ROW_B_H))
      (display " band_top=") (display (Math.round BAND_TOP))
      (display " band_bot=") (display (Math.round BAND_BOT))
      (display " band_h=") (display (Math.round BAND_H))
      (display " seg_x0=") (display (Math.round (- (- SW SEG_RM) (+ (* SEG_PITCH 5) SEG_W))))
      (display " seg_w=") (display (Math.round SEG_W))
      (display " seg_h=") (display (Math.round SEG_H))
      (display " seg_pitch=") (display (Math.round SEG_PITCH))
      (display " cell_w=") (display (Math.round CELL_W))
      (display " cell_h=") (display (Math.round CELL_H))
      (display " cell_pitch=") (display (Math.round CELL_PITCH))
      (display " grid_x=") (display (Math.round GRID_X))
      (display " grid_y=") (display (Math.round GRID_Y))
      (display " list_rows=") (display (Math.round LIST_ROWS))
      (display " list_per=") (display (Math.round LIST_PER))
      (display " hint_x=") (display (Math.round HINT_X))
      (display " hint_w=") (display (Math.round HINT_W))
      (display " page_x=") (display (Math.round PAGE_X))
      (display " exw=") (display (Math.round EX.btn_w))
      (display " exh=") (display (Math.round EX.btn_h))
      (display " aw=") (display (BTN.w_of b_prev)) (display ",")
      (display (BTN.w_of b_list)) (display ",")
      (display (BTN.w_of b_play)) (display ",")
      (display (BTN.w_of b_next)) (display ",")
      (display (BTN.w_of b_mode)) (display ",")
      (display (BTN.w_of b_voldn)) (display ",")
      (display (BTN.w_of b_volup))
      (display " bw=") (display (BTN.w_of b_pdn)) (display ",")
      (display (BTN.w_of b_pup)) (display ",")
      (display (BTN.w_of b_tdn)) (display ",")
      (display (BTN.w_of b_tup))
      (display " play_x=") (display (BTN.x_of b_play))
      (display " pdn_x=") (display (BTN.x_of b_pdn))
      (display " up_w=") (display (BTN.w_of b_up))
      (newline)
    }))

(define C_HEAD '(30 38 52))
(define C_TEXT '(232 242 250))
(define C_DIM '(136 156 178))
(define C_DIM2 '(96 116 138))
(define C_ACCENT '(150 235 190))
(define C_BAND '(0 0 0))
(define MODE_NAMES (cons "独唱" (cons "应答" (cons "齐鸣" (cdr '(0))))))

;; 星图色相（参考实现单鸟种模式：hue = 0.06 + 0.21·(tag&3)，个体四色）
(define TAG_HUES (cons 0.06 (cons 0.27 (cons 0.48 (cons 0.69 (cdr '(0)))))))

;; ============================================================================
;; 状态
;; ============================================================================

(define phase 0)              ; 0 载入 / 1 合成 / 2 就绪（播放）/ 3 失败
(define n_species 0)
(define total_files 0)
(define species 0)
(define mode 0)
(define playing #f)
(define volume 112)           ; 0~128（Music 域）；参考实现把音量乘在 int16 前
(define pitch_pct 0)
(define tempo_pct 0)
(define name_str "")
(define latin_str "")
(define mnemonic_str "")
(define vol_str "音量 88%")

(define pl (cdr '(0)))
(define song_total 0)
(define synth_pos 0)
(define played 0)
(define play_count 0)
(define last_synth_ms 0)
(define synth_ms_ema 0.0)
(define snap (cdr '(0)))
(define levels (cdr '(0)))   ; 每 CHUNK 的峰值（电平表用；播到头就按播放头取）
(define level_now 0.0)
(define voices_now 0)

(define ntick 0)
(define last_diag 0)
(define dirty #t)
(define now_ms 0)

(define b_prev (BTN.new))
(define b_next (BTN.new))
(define b_list (BTN.new))
(define b_mode (BTN.new))
(define b_play (BTN.new))
(define b_voldn (BTN.new))
(define b_volup (BTN.new))
(define b_pdn (BTN.new))
(define b_pup (BTN.new))
(define b_tdn (BTN.new))
(define b_tup (BTN.new))
(define b_up (BTN.new))
(define b_dn (BTN.new))

;; 按钮组与它们的设计宽（320×240 基准 px）：下排功能按钮 / 底栏旋钮 / 目录翻页
;; 实际宽 = max(设计宽 × K, 标签实测宽 + 2×PADX)，由 (place_buttons) 现算。
(push row_a_btns b_prev) (push row_a_dw 24)
(push row_a_btns b_list) (push row_a_dw 40)
(push row_a_btns b_play) (push row_a_dw 56)
(push row_a_btns b_next) (push row_a_dw 24)
(push row_a_btns b_mode) (push row_a_dw 44)
(push row_a_btns b_voldn) (push row_a_dw 44)
(push row_a_btns b_volup) (push row_a_dw 44)
(push row_b_btns b_pdn) (push row_b_dw 42)
(push row_b_btns b_pup) (push row_b_dw 42)
(push row_b_btns b_tdn) (push row_b_dw 42)
(push row_b_btns b_tup) (push row_b_dw 42)
(push list_btns b_up) (push list_dw 40)
(push list_btns b_dn) (push list_dw 40)

(define timer_id 0)
(define hold_idx -1)
(define hold_next 0)
(define HOLD_DELAY 350)
(define HOLD_REPEAT 90)

;; ============================================================================
;; 小工具
;; ============================================================================

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define clampv (lambda (v lo hi) (max2 lo (min2 hi v))))
(define wrapn (lambda (i n) (mod (+ (mod i n) n) n)))
(define cache_count
  (lambda ()
    (define l (Fs.list CACHE_DIR))
    (if (null? l) 0 (length l))))
(define parts_of (lambda (m) (if (== m 0) 1 (if (== m 1) 2 4))))

(define rebuild_text
  (lambda ()
    (set! vol_str (String.concat "音量 "
                    (String.concat (String.atom_to_string (Math.floor (+ 0.5 (* (/ volume 128.0) 100.0))))
                      "%")))))

;; ============================================================================
;; 鸟种信息
;; ============================================================================

(define refresh_info
  (lambda ()
    (set! name_str (BD.name_of species))
    (set! latin_str (BD.latin_of species))
    (set! mnemonic_str (BD.mnemonic_of species))
    (if (null? name_str) (set! name_str "?") #f)
    (if (null? latin_str) (set! latin_str "") #f)
    (if (null? mnemonic_str) (set! mnemonic_str "") #f)))

;; ============================================================================
;; 合成（每拍一小块，界面显示进度）
;; ============================================================================

(define cache_path
  (lambda (sp md pi te sk)
    (define name "")
    (set! name (String.concat "b" (String.concat (String.atom_to_string sp)
                 (String.concat "-m" (String.concat (String.atom_to_string md)
                  (String.concat "-p" (String.concat (String.atom_to_string pi)
                   (String.concat "-t" (String.concat (String.atom_to_string te)
                    (String.concat "-s" (String.concat (String.atom_to_string sk)
                     (String.concat "-" (String.concat CACHE_VER ".wav")))))))))))))
    (String.concat CACHE_DIR (String.concat "/" name))))

;; 排时间轴（很快：只是逐音节算参数，不做合成），并算出这一遍的缓存路径
(define plan_for
  (lambda (sk)
    (set! pl (SYN.plan (BD.syl_of species) (BD.songs_of species) mode pitch_pct tempo_pct sk))
    (set! song_total (SYN.total pl))
    (set! cache_file (cache_path species mode pitch_pct tempo_pct sk))
    #t))

;; 缓存目录只留 CACHE_MAX 个文件（按名字序删，跳过刚写的那个）
(define prune_cache
  (lambda ()
    (define names (Fs.list CACHE_DIR))
    (define n 0)
    (define i 0)
    (define p "")
    (if (null? names)
        #f
        {
          (set! n (length names))
          (set! i 0)
          (while (and (> n CACHE_MAX) (< i (length names)))
            {
              (set! p (String.concat CACHE_DIR (String.concat "/" (get_item names i))))
              (if (String.equals p cache_file)
                  #f
                  (if (Fs.remove p) (set! n (- n 1)) #f))
              (set! i (+ i 1))
            })
        })))

(define songs_of_species
  (lambda () (max2 1 (length (BD.songs_of species)))))

(define cache_ok
  (lambda ()
    (define sz (Fs.size cache_file))
    (and (number? sz) (>= sz (+ (* song_total 2) 44)))))

;; 先查缓存：这一遍该唱的曲目优先；没命中就把**同一鸟种的其它曲目**也试一遍
;; （都听过就直接播缓存，旋转曲目与"秒开"两个目标都保住）。返回 1 = 已开播。
(define try_cache
  (lambda ()
    (define ns (songs_of_species))
    (define base (mod play_count ns))
    (define i 0)
    (define hit 0)
    (while (and (== hit 0) (< i ns))
      {
        (plan_for (mod (+ base i) ns))
        (if (and (cache_ok) (Music.open cache_file))
            (set! hit 1)
            #f)
        (set! i (+ i 1))
      })
    hit))

;; 开始播放：**先查缓存**，没有才合成（合成完成后顺手落盘成缓存）
(define start_play
  (lambda ()
    (set! synth_pos 0)
    (set! played 0)
    (set! playing #f)
    (set! levels (cdr '(0)))
    (set! level_now 0.0)
    (set! cached 0)
    (GX.reset)
    (if (> n_species 0)
        (if (== (try_cache) 1)
            {
              (set! cached 1)
              (set! phase 2)
              (set! playing #t)
              (set! play_count (+ play_count 1))
              (set! dirty #t)
            }
            {
              (plan_for (mod play_count (songs_of_species)))
              (start_synth_now)
            })
        #f)))

;; 没有缓存 → 开 PCM 缓冲，进入合成阶段（phase 1）
(define start_synth_now
  (lambda ()
    (if (Music.pcm_open song_total (SYN.rate pl))
        { (set! phase 1) (set! dirty #t) }
        { (set! phase 3) (set! dirty #t) })))

(define synth_step
  (lambda ()
    (define t0 0)
    (define r (cdr '(0)))
    (define ch (cdr '(0)))
    (set! t0 (Diag.ms))
    (while (and (< synth_pos song_total) (< (- (Diag.ms) t0) SYNTH_MS))
      {
        (set! r (SYN.render_chunk pl synth_pos CHUNK))
        (set! ch (get_item r 0))
        (if (null? ch) #f
            {
              (Music.pcm_write synth_pos ch)
              (push levels (get_item r 1))
            })
        (set! synth_pos (+ synth_pos CHUNK))
      })
    (set! last_synth_ms (- (Diag.ms) t0))
    (set! synth_ms_ema (+ (* synth_ms_ema 0.9) (* (* 1.0 last_synth_ms) 0.1)))
    (if (>= synth_pos song_total)
        {
          ;; 合成完 → 落盘缓存（失败不影响这次播放），再起播
          (Music.pcm_save cache_file)
          (prune_cache)
          (Music.pcm_play)
          (set! playing #t)
          (set! play_count (+ play_count 1))
          (set! phase 2)
          (set! synth_ms_ema 0.0)
          (set! dirty #t)
        }
        #f)))

;; 换鸟/换模式/拧旋钮 → 停掉当前播放，重新走"查缓存 → 需要才合成"
(define resynth
  (lambda ()
    {
      (Music.pcm_stop)
      (Music.close)
      (set! cached 0)
      (if (> n_species 0) (start_play) #f)
      (set! dirty #t)
    }))

;; 暂停/继续：PCM 模式用 pcm_play（从头）、缓存（文件）模式用 play/seek
(define toggle_playback
  (lambda ()
    (if playing
        (Music.pause)
        (if (> cached 0)
            (Music.play)
            (Music.pcm_play)))
    (set! playing (Music.is_playing))
    (set! dirty #t)))

(define select_species
  (lambda (idx)
    {
      (set! species (wrapn idx (max2 1 n_species)))
      (refresh_info)
      (set! list_open #f)
      (resynth)
    }))

(define step_species (lambda (d) (select_species (+ species d))))
(define cycle_mode
  (lambda ()
    {
      (set! mode (wrapn (+ mode 1) 3))
      (resynth)
    }))

(define set_volume_to
  (lambda (v)
    {
      (set! volume (clampv v 0 128))
      (Music.set_volume volume)
      (rebuild_text)
      (set! dirty #t)
    }))

(define set_pitch_to
  (lambda (v)
    {
      (set! pitch_pct (clampv v (- 0 50) 50))
      (resynth)
    }))

(define set_tempo_to
  (lambda (v)
    {
      (set! tempo_pct (clampv v (- 0 50) 50))
      (resynth)
    }))

;; 播放头（采样）与"唱完就接着唱"（参考实现 chorus 一直在排歌）
(define update_playhead
  (lambda ()
    (define ms 0)
    (define k 0)
    (if (== phase 2)
        {
          (set! ms (Music.elapsed_ms))
          (set! played (Math.floor (* (/ ms 1000.0) 22050.0)))
          (if (> played song_total) (set! played song_total) #f)
          (set! k (Math.floor (/ (* 1.0 played) CHUNK)))
          (if (and (>= k 0) (< k (length levels)))
              (set! level_now (get_item levels k))
              (set! level_now 0.0))
          (if (and (>= played (- song_total CHUNK)) (Music.is_playing))
              {
                (if (> cached 0) { (Music.seek 0.0) (Music.play) } (Music.pcm_play))
                (set! played 0)
                (set! playing #t)
                (set! play_count (+ play_count 1))
              }
              (set! playing (Music.is_playing)))
        }
        #f)))

;; ============================================================================
;; 绘制
;; ----------------------------------------------------------------------------
;; 所有坐标都是**现算的屏幕像素**（见「版面」一节）；文字一律走 (Gfx.draw_text_px):
;;   · y 是墨迹顶（宿主自己把行顶空隙扣掉了），故竖向居中用 (vcen y h)；
;;   · 字号显式传入，不碰 (Gfx.set_font) 的进程级单例状态（跨 App 不串扰）。
;; ============================================================================

;; 顶栏：标题（大号）+ 鸟名（中号强调色）+ 右侧音量 + exit.scm 的「退出」按钮。
;; 栏内文字一律按墨迹盒在栏内垂直居中（需求约定）。
(define draw_top
  (lambda ()
    (define nx 0)
    (define nw 0)
    (define vx 0)
    (define vw 0)
    {
      (Gfx.fill_rect 0 0 SW TOP_H (get_item C_HEAD 0) (get_item C_HEAD 1) (get_item C_HEAD 2))
      ;; 右上角是「退出」按钮：音量文字右对齐贴着它的左缘
      (set! vw (tw vol_str))
      (set! vx (- (- (tb_right) (sx 6)) vw))
      ;; 标题（大号）在栏内墨迹居中
      (Gfx.draw_text_px LPX "百鸟园" (sx 6) (vcen_l 0 TOP_H) 232 242 250)
      ;; 鸟名：紧接标题，右侧让给音量文字（放不下就以 … 收尾）
      (set! nx (+ (+ (sx 6) (twl "百鸟园")) (sx 12)))
      (set! nw (- (- vx (sx 6)) nx))
      (if (and (> nw (sx 12)) (> (String.length name_str) 0))
          (Gfx.draw_text_px FPX (clip_w name_str nw) nx (vcen 0 TOP_H) 150 235 190)
          #f)
      (if (> vx nx)
          (Gfx.draw_text_px FPX vol_str vx (vcen 0 TOP_H) 136 156 178)
          #f)
      ;; 栏底分隔线
      (Gfx.fill_rect 0 (- TOP_H (max2 1 (sx 1))) SW (max2 1 (sx 1)) 44 60 82)
    }))

;; 载入/合成进度（覆盖星图区；卡片与进度条按屏宽/星图高定）
(define draw_progress
  (lambda (title frac)
    (define w 0)
    (define x0 0)
    (define h 0)
    (define y0 0)
    (define bar_y 0)
    (define bar_h 0)
    (define bar_x 0)
    (define bar_w 0)
    (define fw 0)
    (define pct 0)
    (define ps "")
    (define pad 0)
    (set! frac (clampv frac 0.0 1.0))
    (set! pct (Math.floor (+ 0.5 (* 100.0 frac))))
    (set! ps (String.concat (String.atom_to_string pct) "%"))
    (set! pad (max2 2 (sx 8)))
    ;; 卡片宽 = 设计宽 200K，但要装得下一行标题 + 百分比（极端字号下会变宽）；不超过屏宽
    (set! w (max2 (sx 200) (+ (+ (+ (tw title) (tw ps)) (* 4 pad)) (* 2 (tw " ")))))
    (if (> w (- SW (* 2 MG))) (set! w (- SW (* 2 MG))) #f)
    (set! x0 (Math.floor (/ (- SW w) 2)))
    ;; 卡片高 = 设计高 28K 且不小于一行墨迹；星图区很矮时钳到星图区内
    (set! h (max2 (+ FIH (* 2 PADT)) (sx 28)))
    (if (> h (- BAND_H (* 2 PADT))) (set! h (- BAND_H (* 2 PADT))) #f)
    (if (< h FIH) (set! h FIH) #f)
    ;; 竖向：在星图区里居中（基准档位下与旧的 BAND_TOP+52 几乎一致）
    (set! y0 (+ BAND_TOP (max2 0 (Math.floor (/ (- BAND_H h) 2)))))
    (set! bar_h (max2 2 (sx 6)))
    (set! bar_y (- (+ y0 h) (+ bar_h (Math.floor (/ pad 2)))))
    (set! bar_x (+ x0 pad))
    (set! bar_w (- w (* 2 pad)))
    (Gfx.fill_rect x0 y0 w h 18 26 38)
    (Gfx.fill_rect bar_x bar_y bar_w bar_h 40 52 66)
    (set! fw (Math.floor (* frac bar_w)))
    (Gfx.fill_rect bar_x bar_y fw bar_h 150 235 190)
    (Gfx.draw_text_px FPX title bar_x (+ y0 PADT) 226 236 248)
    (Gfx.draw_text_px FPX ps (- (- (+ x0 w) pad) (tw ps)) (+ y0 PADT) 150 235 190)))

(define draw_band
  (lambda ()
    (Gfx.fill_rect 0 BAND_TOP SW BAND_H (get_item C_BAND 0) (get_item C_BAND 1) (get_item C_BAND 2))
    (if (== phase 2)
        {
          (set! snap (SYN.snapshot pl played))
          (set! voices_now (length snap))
          (if (> cached 0)
              { (define i 0)
                (define lv 0.0)
                (while (< i voices_now)
                  { (if (> (get_item (get_item snap i) 2) lv)
                        (set! lv (get_item (get_item snap i) 2))
                        #f)
                    (set! i (+ i 1)) })
                (set! level_now lv) }
              #f)
          (Gfx.set_clip 0 BAND_TOP SW BAND_H)
          ;; 星图自己按 band 尺寸缩放（galaxy.scm 的 bind 取像素比例），这里只给矩形
          (GX.frame snap n_species now_ms 0 0)
          (Gfx.reset_clip)
        }
        (if (== phase 0)
            (draw_progress "正在载入鸟种…" (/ (* 1.0 n_species) (max2 1 total_files)))
            (if (== phase 1)
                (draw_progress "正在合成鸟鸣…" (/ (* 1.0 synth_pos) (max2 1 song_total)))
                (draw_progress "合成缓冲分配失败" 1.0))))))

;; 信息条：第 1 行 = 拟声词 + 拉丁学名 + 六段电平；第 2 行 = 运行状态串。
;; 两行都按 (RP 行距, 墨迹居中) 排，行高跟字号走
(define draw_info
  (lambda ()
    (define lv (Math.floor (* 255.0 level_now)))
    (define seg 0)
    (define i 0)
    (define r 0)
    (define g 0)
    (define b 0)
    (define seg_x0 0)
    (define seg_y 0)
    (define lat_x 0)
    (define lat_w 0)
    (set! seg (if (== phase 2) (Math.floor (+ 0.4 (* (Math.sqrt (/ lv 255.0)) 6.0))) 0))
    (Gfx.fill_rect 0 INFO_Y SW INFO_H 20 28 42)

    ;; ---- 第 1 行 ----
    (set! line_y (+ (+ INFO_Y PADT) RVO))
    (Gfx.draw_text_px FPX mnemonic_str (sx 6) line_y 255 206 130)
    ;; 电平段组：右对齐，纵向在第 1 行内居中
    (set! seg_x0 (- (- SW SEG_RM) (+ (* SEG_PITCH 5) SEG_W)))
    (set! seg_y (+ (+ INFO_Y PADT) (Math.floor (/ (- RP SEG_H) 2))))
    (set! lat_x (+ (+ (sx 6) (tw mnemonic_str)) (sx 8)))
    (set! lat_w (- (- seg_x0 (sx 6)) lat_x))
    (if (and (> lat_w (sx 12)) (> (String.length latin_str) 0))
        (Gfx.draw_text_px FPX (clip_w latin_str lat_w) lat_x line_y 96 116 138)
        #f)
    (while (< i 6)
      {
        (if (< i seg)
            {
              (set! r 150) (set! g 235) (set! b 190)
              (if (>= i 4) { (set! r 255) (set! g 206) (set! b 130) } #f)
            }
            {
              (set! r 44) (set! g 56) (set! b 72)
            })
        (Gfx.fill_rect (+ seg_x0 (* i SEG_PITCH)) seg_y SEG_W SEG_H r g b)
        (set! i (+ i 1)) })

    ;; ---- 第 2 行：运行状态串（序号/总数 · 模式 · 个体数 · 缓存 · 声部 · DSP）----
    (set! line_y (+ (+ (+ INFO_Y PADT) RP) RVO))
    (set! line_x (sx 6))
    (push_seg (String.concat (String.atom_to_string (+ species 1))
                (String.concat "/" (String.atom_to_string n_species))) 150 235 190)
    (push_seg (get_item MODE_NAMES mode) 136 156 178)
    (push_seg (String.concat (String.atom_to_string (parts_of mode)) " 只") 96 116 138)
    (if (> cached 0) (push_seg "缓存" 150 235 190) #f)
    (push_seg (String.concat (String.atom_to_string voices_now)
                (String.concat "/" (String.concat (String.atom_to_string (SYN.voices pl))
                  (String.concat " 声  DSP "
                    (String.concat (String.atom_to_string (dsp_pct)) "%"))))) 96 116 138)))

(define paint_button
  (lambda (bt)
    {
      (BTN.set_bg bt 34 46 62)
      (BTN.set_active_bg bt 116 172 226)
      (BTN.set_text_color bt 226 236 248)
      (BTN.set_border bt 66 84 104)
      (BTN.set_radius bt (max2 2 (sx 5)))
      ;; 标签字号不在这里定：(place_buttons) 的 (fit_label_fonts) 按各按钮的实际宽度
      ;; 给显式 px（常态 = 本 App 的有效中号 FPX，极端版面下才收小），不跟 (Gfx.set_font)
      ;; 的进程级单例走。
    }))

(define style_buttons
  (lambda ()
    {
      (paint_button b_prev) (paint_button b_next) (paint_button b_list)
      (paint_button b_mode) (paint_button b_play)
      (paint_button b_voldn) (paint_button b_volup)
      (paint_button b_pdn) (paint_button b_pup) (paint_button b_tdn) (paint_button b_tup)
      (paint_button b_up) (paint_button b_dn)
    }))

(define sync_labels
  (lambda ()
    {
      (BTN.set_label b_prev "<")
      (BTN.set_label b_next ">")
      (BTN.set_label b_list "目录")
      (BTN.set_label b_mode (get_item MODE_NAMES mode))
      (BTN.set_label b_play (if playing "暂停" "播放"))
      (BTN.set_label b_voldn "音量-")
      (BTN.set_label b_volup "音量+")
      (BTN.set_label b_pdn "音高-")
      (BTN.set_label b_pup "音高+")
      (BTN.set_label b_tdn "速度-")
      (BTN.set_label b_tup "速度+")
      (BTN.set_label b_up "上页")
      (BTN.set_label b_dn "下页")
    }))

;; 下排功能按钮 + 底栏：两行都是「整行高 = 1.6 × 中号行高」的条，
;; 按钮矩形由 (place_buttons) 现算（纵向正好充满本行 ⇒ 栏内垂直居中）。
(define draw_buttons
  (lambda ()
    {
      (Gfx.fill_rect 0 ROW_A_Y SW (- SH ROW_A_Y) 22 30 44)
      (BTN.draw_state b_prev (BTN.armed b_prev))
      (BTN.draw_state b_list (BTN.armed b_list))
      (BTN.draw_state b_play (BTN.armed b_play))
      (BTN.draw_state b_next (BTN.armed b_next))
      (BTN.draw_state b_mode (BTN.armed b_mode))
      (BTN.draw_state b_voldn (BTN.armed b_voldn))
      (BTN.draw_state b_volup (BTN.armed b_volup))
      (BTN.draw_state b_pdn (BTN.armed b_pdn))
      (BTN.draw_state b_pup (BTN.armed b_pup))
      (BTN.draw_state b_tdn (BTN.armed b_tdn))
      (BTN.draw_state b_tup (BTN.armed b_tup))
      (if (>= HINT_X 0)
          (Gfx.draw_text_px FPX "点按星图换一首" HINT_X (vcen ROW_B_Y ROW_B_H) 96 116 138)
          #f)
    }))

;; 目录（每页 2 × LIST_ROWS 种，行数由屏高与字体现算）
(define list_open #f)
(define list_page 0)
(define list_pages
  (lambda ()
    (max2 1 (Math.floor (/ (+ (* 1.0 n_species) (- LIST_PER 1.0)) (* 1.0 LIST_PER))))))

(define draw_list
  (lambda ()
    (define i 0)
    (define idx 0)
    (define cx 0)
    (define cy 0)
    {
      (Gfx.fill_rect 0 TOP_H SW (- SH TOP_H) 18 24 36)
      (Gfx.draw_text_px FPX
        (clip_w (String.concat "鸟种目录  "
                    (String.concat (String.atom_to_string (+ (* list_page LIST_PER) 1))
                      (String.concat "-"
                        (String.concat (String.atom_to_string
                                          (min2 n_species (+ (* list_page LIST_PER) LIST_PER)))
                          (String.concat " / " (String.atom_to_string n_species))))))
                (- SW (* 2 (sx 6))))
        (sx 6) (+ (+ TOP_H PADT) RVO) 226 236 248)
      (while (< i LIST_PER)
        {
          (set! idx (+ (* list_page LIST_PER) i))
          (if (< idx n_species)
              {
                (set! cx (+ GRID_X (* (mod i 2) (+ CELL_W CELL_GX))))
                (set! cy (+ GRID_Y (* (Math.floor (/ (* 1.0 i) 2)) CELL_PITCH)))
                (Gfx.fill_rect cx cy CELL_W CELL_H 22 30 42)
                (if (== idx species)
                    (Gfx.fill_rect cx cy (max2 2 (sx 3)) CELL_H 150 235 190)
                    #f)
                (Gfx.draw_text_px FPX
                  (clip_w (BD.name_of idx) (- CELL_W (sx 12)))
                  (+ cx (sx 8)) (vcen cy CELL_H) 226 236 248)
              }
              #f)
          (set! i (+ i 1)) })
      (Gfx.fill_rect 0 ROW_A_Y SW (- SH ROW_A_Y) 22 30 44)
      (BTN.draw_state b_up (BTN.armed b_up))
      (BTN.draw_state b_dn (BTN.armed b_dn))
      (Gfx.draw_text_px FPX
        (String.concat "第 " (String.concat (String.atom_to_string (+ list_page 1))
                        (String.concat " / " (String.concat (String.atom_to_string (list_pages)) " 页"))))
        PAGE_X (vcen ROW_A_Y ROW_A_H) 136 156 178)
    }))

(define draw_all
  (lambda ()
    {
      (draw_top)
      (if list_open
          {
            (draw_list)
            (EX.draw_button)
            (Gfx.refresh)
          }
          {
            (draw_band)
            (draw_info)
            (draw_buttons)
            (EX.draw_button)
            (Gfx.refresh)
          })
      (set! dirty #f)
    }))

(define draw_frame
  (lambda ()
    {
      (draw_band)
      (draw_info)
      (draw_buttons)
      (Gfx.refresh)
    }))

;; ============================================================================
;; 交互
;; ============================================================================

(define handle_keys
  (lambda ()
    (define k 0)
    (set! k (Key.take_press))
    (while (> k 0)
      {
        (if (== k 3) (step_species -1) #f)
        (if (== k 4) (step_species 1) #f)
        (if (== k 32) (toggle_playback) #f)
        (if (or (== k 109) (== k 77)) (cycle_mode) #f)
        (if (== k 1) (set_volume_to (+ volume 8)) #f)
        (if (== k 2) (set_volume_to (- volume 8)) #f)
        (if (or (== k 112) (== k 80)) (set_pitch_to (+ pitch_pct 5)) #f)
        (if (or (== k 111) (== k 79)) (set_pitch_to (- pitch_pct 5)) #f)
        (if (or (== k 116) (== k 84)) (set_tempo_to (+ tempo_pct 5)) #f)
        (if (or (== k 114) (== k 82)) (set_tempo_to (- tempo_pct 5)) #f)
        (if (or (== k 108) (== k 76))
            { (set! list_open (if list_open #f #t)) (set! dirty #t) } #f)
        (set! k (Key.take_press)) })))

(define handle_buttons
  (lambda ()
    {
      (if list_open
          {
            (if (BTN.track b_up)
                { (set! list_page (wrapn (- list_page 1) (list_pages))) (set! dirty #t) } #f)
            (if (BTN.track b_dn)
                { (set! list_page (wrapn (+ list_page 1) (list_pages))) (set! dirty #t) } #f)
          }
          {
            (if (BTN.track b_prev) (step_species -1) #f)
            (if (BTN.track b_next) (step_species 1) #f)
            (if (BTN.track b_list)
                { (set! list_open #t)
                  (set! list_page (Math.floor (/ (* 1.0 species) (* 1.0 LIST_PER))))
                  (set! dirty #t) } #f)
            (if (BTN.track b_mode) (cycle_mode) #f)
            (if (BTN.track b_play) (toggle_playback) #f)
            (BTN.track b_voldn)
            (BTN.track b_volup)
            (BTN.track b_pdn)
            (BTN.track b_pup)
            (BTN.track b_tdn)
            (BTN.track b_tup)
          })
    }))

;; 目录格点选：坐标从**同一批版面几何**反推（格位与绘制完全一致）
(define handle_list_tap
  (lambda ()
    (define x 0)
    (define y 0)
    (define col 0)
    (define row 0)
    (define idx 0)
    (if (and (Touch.is_pressed) (>= (Touch.y) GRID_Y)
             (< (Touch.y) (+ GRID_Y (* LIST_ROWS CELL_PITCH))))
        {
          (set! x (Touch.x))
          (set! y (Touch.y))
          (if (Touch.take_press)
              {
                (set! col (if (< x (+ GRID_X (+ CELL_W CELL_GX))) 0 1))
                (set! row (Math.floor (/ (- y GRID_Y) (* 1.0 CELL_PITCH))))
                (set! idx (+ (* list_page LIST_PER) (+ (* row 2) col)))
                (if (and (>= row 0) (< idx n_species)) (select_species idx) #f)
              }
              #f)
        }
        #f)))

;; 点星图 = 换一首（重新合成下一首曲子）
(define handle_tap
  (lambda ()
    (if (Touch.take_press)
        (if (and (> (Touch.y) BAND_TOP) (< (Touch.y) BAND_BOT))
            { (set! play_count (+ play_count 1)) (resynth) }
            #f)
        #f)))

(define armed_idx
  (lambda ()
    (define idx -1)
    (if (BTN.armed b_voldn) (set! idx 4) #f)
    (if (BTN.armed b_volup) (set! idx 5) #f)
    (if (BTN.armed b_pdn) (set! idx 6) #f)
    (if (BTN.armed b_pup) (set! idx 7) #f)
    (if (BTN.armed b_tdn) (set! idx 8) #f)
    (if (BTN.armed b_tup) (set! idx 9) #f)
    idx))

(define step_of (lambda (small big first) (if first big small)))

(define act_knob
  (lambda (idx first)
    (if (== idx 4) (set_volume_to (- volume (step_of 4 8 first))) #f)
    (if (== idx 5) (set_volume_to (+ volume (step_of 4 8 first))) #f)
    (if (== idx 6) (set_pitch_to (- pitch_pct (step_of 1 5 first))) #f)
    (if (== idx 7) (set_pitch_to (+ pitch_pct (step_of 1 5 first))) #f)
    (if (== idx 8) (set_tempo_to (- tempo_pct (step_of 1 5 first))) #f)
    (if (== idx 9) (set_tempo_to (+ tempo_pct (step_of 1 5 first))) #f)))

(define any_armed
  (lambda ()
    (if (or (BTN.armed b_play) (BTN.armed b_mode) (BTN.armed b_prev) (BTN.armed b_next)
            (>= (armed_idx) 0)) #t #f)))

;; ============================================================================
;; 载入与诊断
;; ============================================================================

(define load_step
  (lambda ()
    (set! n_species (BD.step LOAD_PER_TICK))
    (if (>= n_species total_files)
        {
          (set! n_species (BD.count))
          (set! dirty #t)
          (if (> n_species 0)
              { (refresh_info) (start_play) }
              (set! phase 3))
        }
        (set! dirty #t))))

(define dsp_pct
  (lambda ()
    (Math.floor (+ 0.5 (* 100.0 (/ synth_ms_ema TICK_MS))))))

(define diag
  (lambda ()
    (if (>= (- ntick last_diag) DIAG_EVERY)
        {
          (set! last_diag ntick)
          (display "[bird] phase=") (display phase)
          (display " sp=") (display species)
          (display " name=") (display name_str)
          (display " mode=") (display mode)
          (display " playing=") (display playing)
          (display " samples=") (display song_total)
          (display " synth_pos=") (display synth_pos)
          (display " dsp=") (display (dsp_pct))
          (display " voices=") (display voices_now)
          (display " vol=") (display volume)
          (display " pitch=") (display pitch_pct)
          (display " tempo=") (display tempo_pct)
          (display " plays=") (display play_count)
          (display " played=") (display played)
          (display " cache=") (display cached)
          (display " caches=") (display (cache_count))
          (display " loaded=") (display n_species)
          (display " gx=") (display (GX.stats))

          (newline)
        }
        #f)))

;; ============================================================================
;; 主循环
;; ============================================================================

(define tick
  (lambda ()
    (define idx -1)
    {
      (if (App.resumed) (set! dirty #t) #f)
      (EX.check)
      (set! ntick (+ ntick 1))
      (set! now_ms (System.timestamp))
      (if (== phase 0)
          (load_step)
          (if (== phase 1)
              (synth_step)
              (if (== phase 2)
                  {
                    (Music.pump)
                    (update_playhead)
                  }
                  #f)))
      (handle_keys)
      (handle_buttons)
      (if list_open (handle_list_tap) (handle_tap))
      (set! idx (armed_idx))
      (if (< idx 0) (set! hold_idx -1)
          (if (not (== idx hold_idx))
              { (set! hold_idx idx) (act_knob idx #t) (set! hold_next (+ now_ms HOLD_DELAY)) }
              (if (>= now_ms hold_next)
                  { (act_knob idx #f) (set! hold_next (+ now_ms HOLD_REPEAT)) }
                  #f)))
      (if dirty
          {
            (sync_labels)
            (draw_all)
          }
          (if (or list_open (== phase 0) (== phase 1) playing (any_armed))
              (if list_open #f (draw_frame))
              #f))
      (diag)
    }))

(define on_exit
  (lambda ()
    {
      (Music.pcm_stop)
      (Music.close)
      (display "[bird] bye") (newline)
      (System.clear_interval timer_id)
    }))

;; 启动顺序要点：
;;   ① 先把按钮标签设成实际文案（place_buttons 按标签实测宽算按钮宽）；
;;   ② (EX.install_with) 让 exit.scm 先算自己的按钮几何（本 App 的顶栏要用 EX.btn_w/btn_margin）；
;;   ③ (layout_init) 读画布 + 宿主字号，算全部几何（内部再 (EX.set_bar_h TOP_H) 让
;;      「退出」按钮在顶栏里垂直居中并重算它自己的宽高）；
;;   ④ (style_buttons) 的圆角/字模跟着 ③ 的 K/FPX 走，故必须在它后面。
(sync_labels)
(EX.install_with draw_all)
(layout_init)
(style_buttons)
(diag_layout)
(GX.bind 0 BAND_TOP SW BAND_H)
(GX.reset)
(Music.set_volume volume)
(rebuild_text)
(set! total_files (BD.start))
(set! n_species 0)
(set! phase (if (> total_files 0) 0 3))
(EX.on_exit on_exit)
(draw_all)
(set! timer_id (System.set_interval TICK_MS tick))
(display "[bird] start files=") (display total_files)
(display " rate=") (display 22050)
(newline)
