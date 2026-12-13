;@id=danmaku
;@title=弹幕射击
;@version=2026-12-12
;; ============================================================================
;; 弹幕陨石（danmaku）—— 程序化 sprite 的竖版陨石射击 App
;;
;; **没有任何位图资源**：飞船、陨石、爆炸、子弹、星空全部用 Gfx 的
;; fill_rect / fill_circle / draw_line 现拼出来。这是本 App 的全部视觉技法：
;;
;;   飞船   —— 15 行逐行 fill_rect 拼出三角机身（每行的半宽查 HW 表），
;;             行色沿 i 做线性渐变（机头亮青 → 机尾深蓝），座舱是 fill_circle，
;;             尾焰是两枚 fill_rect（长度每帧随机抖动 = 火焰闪烁）。
;;   陨石   —— 8 边不规则多边形 + 旋转：顶点单位坐标 (UX,UY) 在**加载期**算好
;;             （3 种形状 × 8 顶点；方向角 45° 步进 + 抖动 JA，半径系数 0.76~1.12），
;;             运行时每颗只算一次 (ca,sa) 旋转矩阵，再把 8 个顶点变换到屏幕坐标，
;;             然后**扫描线**逐行求交 → 插入排序 → 按奇偶规则成对 fill_rect
;;             （凹缺口不会被填平）；每行按"距中心高度"取三档明暗（顶光），
;;             最后 draw_line 描 8 条亮边 + 2 个 fill_circle 陨坑。
;;             旋转 = 每颗陨石自己的角速度 aspd，形状/相位各不相同。
;;   爆炸   —— 粒子：火星（颜色按剩余寿命比走 白黄 → 橙 → 暗红，2px → 1px）+
;;             中心闪光（半径随寿命收缩的三层同心圆）。
;;   星空   —— 46 颗 fill_rect 星点，分 3 档亮度/速度（视差）。
;;
;; 玩法：触屏拖动飞船（飞船跟在指尖上方 26px，不被手指挡住），**自动开火**；
;;       弹幕强度可用顶部按钮切换（**默认「常规弹幕」**）：
;;         · 常规 —— 1 条弹道（第 4 波起 3 条），射速间隔下限 78ms；
;;         · 无限 —— 弹道数随波次**无上限增长**（1 → 每波 +1.5 条 → 上限 = 屏宽能放下的
;;                   条数 ≈ 21 条，15px 间隔），射速间隔 118ms → 20ms 且**允许低于一拍**
;;                   （一拍内可打多轮齐射），不再被 33ms 的刷新节拍卡住；真正的天花板是
;;                   同屏弹数（子弹表 384 项）。
;;       顶部还可用「手动 / 自动」按钮切**自动驾驶**（默认手动）：AI 每拍在 21 个 x 候选
;;       （必要时再加两个高度）里挑"最安全又最利于输出"的位置 —— 先躲开 1s 内会撞上的
;;       陨石（含横掠型，它只能靠上下错开躲），再尽量把弹幕柱对准还来得及打的陨石；
;;       在游玩区按下手指 = 立刻交还手动。详见 ai_think / ai_cost 的注释。
;;       陨石按波次落下，难度随波次递增（下落速度 / 刷怪频率）；
;;       大陨石被击碎分裂成两颗小的；第 2 波起掺入**横掠型**陨石——它在飞船的高度带
;;       横穿屏幕，垂直弹幕打不到，必须挪位躲开（否则"蹲着不动"几乎无敌）；
;;       撞到飞船：1.8s 无敌闪烁 + 红框闪烁；**生命模式可用顶部按钮切换** ——
;;       默认「无限命」（撞了只放烟花、不结束），切到「三条命」则命尽 → 游戏结束 →
;;       点按屏幕重开（切模式时命数复位成 3）。
;;
;; 算力：单拍 ≈ 2.5~3 万条 VM 指令（312500 的时间片余量约 10 倍），TICK_MS=33。
;;
;; 解释器约束（manual.md + doc/AGENTS.md，逐条遵守）：
;;   · 算术恒二参数 —— **多元会静默算错**（`(+ SW r 6.0)` 实测得 14，应为 334）；
;;     没有一元取负，写 (- 0 x)；
;;   · 没有 list/append/map/let，空表只能写 '()；
;;   · **'() 字面量是模块级静态槽**：在会被多次调用的 lambda 里 `(define l '())`
;;     再 push 会跨调用累积。故所有定长表都在**顶层**建一次（一张零模板 ZT +
;;     cons/cdr 整表复制得到独立副本），此后只 set_item!；
;;   · 运行期不造字符串（<=32 字符会被驻留且永不释放）：数字用 10 个编译期字模
;;     逐位贴（DGS + draw_int，与 mlp.scm / callcc.scm 同一手法）；
;;   · / 与 mod 恒返回浮点；列表下标与绘图坐标一律 Math.floor/round 收口；
;;   · 块内只有 set!，局部量一律写在 lambda 体顶部（每次调用独立）。
;;
;; **draw_line 的两个坑**（第一个是宿主真 bug，已修 graphics.c）：
;;   1) gfx_draw_line 的慢路径（非 RGB565 帧缓冲，WASM GUI 就是 RGB888）历史上用
;;      int32 与 uint32 混比控制循环：反向水平/垂直线（x1>x2 / y1>y2）递减到 -1 后
;;      被提升为 4294967295 → 循环永不结束（整页卡死）。本 App 的陨石描边必然会
;;      产生反向的竖直边，于是踩中。修法是两端先转 int32 再比较；本文件另加
;;      `line_xy` 把垂直/水平线段统一按升序下发，做双保险。
;;   2) 坐标是 uint32：负数会变成天文数字。故本 App 的描边坐标**先判界再画**；
;;      fill_rect / fill_circle 本身对负坐标安全（C 侧按 int32 裁剪）。
;;
;; 退出：右上角「退出」按钮 / 硬 A/ESC → 宿主全局确认框（app/lib/exit.scm）。
;;
;; ---- 分辨率 / 字号适配（2026-12-12）-------------------------------------
;; 早期版本按 **320×240 固定分辨率 + 固定 12px 字模** 写死了全部几何（顶栏 19、
;; 顶部三枚按钮 30/52/44 @x134/168/224、生命图标 9×9 @92/106/120、飞船 15 行 ×1px、
;; 子弹 3×7、屏幕夹边 12/28/112、AI 候选 21 个 ×14.6px、星点/陨石/粒子速度 ……）。
;; 现在改成 **以 320×240 的版面比例为基准、由「画布尺寸 + 宿主语义字号」现算**：
;;   · 厚度/间距/夹边/速度/半径 —— `u(n) = max(1, round(n × K))`，
;;     `K = min(max(min(W/320, H/240), 中号px/12), H/240)`（与其它已适配 App 同口径）；
;;   · 竖向「行量」（顶栏高、按钮高、行距）跟 **宿主中号字行高**；
;;   · 字号一律取宿主语义档位（中号），不再用 (Gfx.set_font) 的进程级单例；
;;   · **顶栏高 = round(1.6 × 中号行高)**（下限：容得下右上角「退出」按钮），栏内
;;     文字按墨迹盒、按钮按矩形垂直居中（同一批中线）。
;; 见 layout_init（启动一次 + 从后台恢复时再算一次）。
;; ============================================================================

(native Gfx)
(native Math)
(native System)
(native Touch)
(native App)

(import EX "app/lib/exit.scm")

;; ---- 帧节奏 --------------------------------------------------------------
;; 定时器周期只是"希望多久跑一拍"；物理步长用 System.timestamp 的实测间隔
;; （钳到 DT_MAX 防卡顿跳变，与 tetris.scm 同一手法）。
(define TICK_MS 33)
(define DT_MAX 50)

;; ---- 画面几何：320×240 设计基准 + 运行期现算的相对尺寸 ---------------------
;; 设计基准（改造前的固定值，只作为**比例来源**保留在注释里）：320×240、中号
;; 12px、行高 15、墨高 11。下面这些量全部由 layout_init 按「画布尺寸 + 宿主字号」
;; 现算，draw_* / 玩法逻辑只读它们（单一事实来源）。
(define DW_BASE 320.0)
(define DH_BASE 240.0)
(define SW 320)                         ; 画布宽（layout_init 现算）
(define SH 240)                         ; 画布高
(define K 1.0)                          ; 设计 px → 屏幕 px 的整体比例（尺寸/速度）
(define SC 1.0)                         ; 仅分辨率比例 min(W/320, H/240)
(define PM 12)                          ; 中号字 px（宿主语义档位 1）
(define LHM 15)                         ; 中号行高
(define INKM 11)                        ; 中号墨高（CJK「中」的基线上高 + 下深）
(define RP 15)                          ; 正文行距（= max(15K, 中号行高)）
(define HUD_H 24)                       ; 顶栏高 = max(round(1.6 × 行高), 退出按钮高)
(define PT 24)                          ; 游玩区顶边（= HUD_H）
(define PH 216)                         ; 游玩区高（= SH − HUD_H）
;; 顶栏内部件（都由 layout_init 现算；数字位数固定，避免分数变长时版面跳动）
(define HTX 12)                         ; 顶栏文本 px（放不下时逐 px 收小，下限 8）
(define INKH 11)                        ; HTX 的墨高
(define SDW 7)                          ; 数字步进（HTX 下实测）
(define SCORE_ND 5)                     ; 分数固定位数（左补零，与改造前一致）
(define WAVE_ND 2)                      ; 波次数字预留位数（版面不随波次位数跳动）
(define HUD_NOLIFE 0)                   ; 1 = 顶栏太挤，收起生命图标（极端字号兜底）
(define SC_X 4)                         ; 顶栏左区起点
(define X_WAVE 17)                      ; 波次数字 x
(define X_FEN 34)                       ; 「分」x
(define X_SCORE 47)                     ; 分数数字 x
(define SCORE_R 82)                     ; 分数区右缘（fit 判据用）
(define BTH 20)                         ; 顶栏按钮高
(define PADB 3)                         ; 顶栏按钮左右内边距
(define AI_X 174) (define AI_Y 2) (define AI_W 30) (define AI_H 20)
(define BAR_X 208) (define BAR_Y 2) (define BAR_W 54) (define BAR_H 20)
(define TOG_X 224) (define TOG_Y 2) (define TOG_W 42) (define TOG_H 20)
(define LIFE_X 100) (define LIFE_Y 7) (define LS 1)   ; 生命图标：左缘 / 顶 / 单位
(define EX_X 270)                       ; 右上角「退出」按钮左缘（留白/诊断用）
(define HUD_FIT 1)                      ; 顶栏左区与按钮区放得下 = 1
(define SHRINK 1) (define PREV_R 0)     ; 收小循环的收敛判据临时量
;; 飞船 / 游玩区夹边（设计：x ∈ [12, W−12]、y ∈ [128, 212]）
(define SH_SCL 1)                       ; 机身每行的像素高（= u(1)）
(define SHIP_XM 12.0)
(define SHIP_YMIN 128.0)
(define SHIP_YMAX 212.0)
;; 弹幕：并发弹道按 15K 间隔展开，条数上限 = 屏宽能放下的条数（基准 ≈21）
(define BSPACE 15.0)
(define BSTREAM_MAX 21)
(define BULW 3) (define BULH 7) (define BULCW 1) (define BULCH 5)
;; 自动驾驶（AI）候选点与代价系数（系数已除以 K，代价统一按「设计 px」计）
(define AI_SY 206.0)
(define AI_Y1 172.0)
(define AI_Y2 138.0)
(define AI_X0 14.0)
(define AI_STEP 14.6)
(define AI_STEPK 0.30)
(define AI_CS1 0.08)
(define AI_CS2 0.05)

;; ---- 容量（定长表的上限） ------------------------------------------------
(define NBUL 384)                       ; 子弹（高波次同屏弹数实测 ~294，留余量）
(define NAST 20)                        ; 陨石
(define NPART 96)                       ; 爆炸粒子
(define NSTAR 46)                       ; 星点
(define CAP 96)                         ; 通用定长表长度（>= 上面最大者，子弹表另算）
(define CAPB 384)                       ; 子弹表长度（= NBUL）

;; ---- 定长表：顶层建一次，此后只 set_item! --------------------------------
;; 一张零模板 ZT，其余表用 (cp ZT) 整表复制（cons/cdr 都是整表复制）得到
;; **独立**的列表对象。cp 体内没有 '() 字面量，因此反复调用不会累积。
(define ZT (cons 0 '()))
(define zti 1)
(while (< zti CAP) {
  (push ZT 0)
  (set! zti (+ zti 1))
})
;; 子弹表单独一张更长（384）的零模板：弹幕宽度/密度随波次无上限增长（上限是屏宽），
;; 同屏弹数会远超其它表的 96 项上限
(define ZB (cons 0 '()))
(define zbi 1)
(while (< zbi CAPB) {
  (push ZB 0)
  (set! zbi (+ zbi 1))
})
(define cp (lambda (t) (cdr (cons 0 t))))

;; 子弹：x / y / 竖直速度（负 = 向上）
(define bxx (cp ZB))
(define byy (cp ZB))
(define bvv (cp ZB))
;; 陨石：x / y / vx / vy / 半径 / 旋转角 / 角速度 / 形状号
(define axx (cp ZT))
(define ayy (cp ZT))
(define avx (cp ZT))
(define avy (cp ZT))
(define arr (cp ZT))
(define aang (cp ZT))
(define aspd (cp ZT))
(define ashp (cp ZT))
(define aknd (cp ZT))                   ; 0=下落型（撞墙反弹） 1=横掠型（穿屏而过）
;; 粒子：x / y / vx / vy / 剩余寿命 / 初始寿命
(define pxx (cp ZT))
(define pyy (cp ZT))
(define pvx (cp ZT))
(define pvy (cp ZT))
(define plf (cp ZT))
(define pmx (cp ZT))
(define pkd (cp ZT))                    ; 0=火星  1=中心闪光
;; 星点：x / y / 下落速度 / 亮度档
(define stx (cp ZT))
(define sty (cp ZT))
(define stv (cp ZT))
(define stc (cp ZT))
;; 当前陨石的 8 个顶点（屏幕坐标，逐个陨石用完即弃）
(define vx8 (cp ZT))
(define vy8 (cp ZT))
;; 扫描线与 8 条边的交点（奇偶填充用，最多 8 个）
(define XC (cp ZT))

;; ---- 伪随机（LCG） --------------------------------------------------------
;; 状态恒 < 2048，乘法 < 2^19 —— wasm32 单精度下逐位精确（见 doc/AGENTS.md）。
(define lcg 1)
(define rnd
  (lambda ()
    {
      (set! lcg (mod (+ (* lcg 33) 7) 2048))
      (/ lcg 2048.0)
    }))

;; 用宿主时间戳折叠出种子（mod 会把参数转浮点、低位被抹平，故用位运算）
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
      (set! i 0)
      (while (< i 8) {
        (set! lcg (mod (+ (* lcg 33) 7) 2048))
        (set! i (+ i 1))
      })
    }))

;; ============================================================================
;; 版面（320×240 设计基准 → 运行期现算的相对几何）
;; ============================================================================
;; 解释器没有 min/max/let；算术恒二元。
(define mini (lambda (a b) (if (< a b) a b)))
(define maxi (lambda (a b) (if (> a b) a b)))
(define rint (lambda (x) (Math.round x)))
;; 设计 px → 屏幕 px（厚度/间距/夹边/半径；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (maxi (rint (* n K)) 1))))
;; 文字宽度：交宿主按**该字号**实测（非基准档位下宿主可能切到比例字体）
(define twp (lambda (px s) (Gfx.text_width_px px s)))
;; 字模度量：行高 / 墨高（墨高 = CJK「中」的基线上高 + 基线下深）
(define line_h_of
  (lambda (px fb)
    {
      (define fi (Gfx.font_info_px px))
      (if (list? fi) (maxi (rint (get_item fi 2)) 1) fb)
    }))
(define ink_h_of
  (lambda (px fb)
    {
      (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; 20013 = U+4E2D「中」
      (if (list? gm) (maxi (rint (+ (get_item gm 1) (get_item gm 2))) 1) fb)
    }))

;; 顶栏内部件（跟着 HTX 走；放不下时 layout_init 把 HTX 逐 px 收小后重跑这函数）
(define hud_geom
  (lambda ()
    {
      (define gw 0)
      (define fw 0)
      (define g 0)
      (define lw 0)
      (set! INKH (ink_h_of HTX INKM))
      (set! SDW (maxi (rint (twp HTX "0")) 1))
      ;; 按钮高：充满顶栏（上下各留 2K），且至少装得下一行字
      (set! BTH (maxi (- HUD_H (* 2 (u 2))) (+ INKH (* 2 (u 1)))))
      ;; 左区：「波 N」+「分 MMMMM」——数字位数固定，版面不随分数变长而跳动
      (set! g (u 1))
      (set! gw (twp HTX "波"))
      (set! fw (twp HTX "分"))
      (set! SC_X (u 4))
      (set! X_WAVE (+ SC_X (+ gw g)))
      (set! X_FEN (+ X_WAVE (+ (* WAVE_ND SDW) (u 4))))
      (set! X_SCORE (+ X_FEN (+ fw g)))
      (set! SCORE_R (+ X_SCORE (* SCORE_ND SDW)))
      ;; 右区：三枚切换按钮按「退出」按钮左缘**右对齐**，宽度按实测标签撑开
      ;; （两个状态标签都量，切换时不改宽度）
      (set! AI_W (+ (maxi (twp HTX "手动") (twp HTX "自动")) (* 2 PADB)))
      (set! BAR_W (+ (maxi (twp HTX "常规弹幕") (twp HTX "无限弹幕")) (* 2 PADB)))
      (set! TOG_W (+ (maxi (twp HTX "无限命") (twp HTX "三条命")) (* 2 PADB)))
      (set! TOG_X (- EX_X (+ (u 4) TOG_W)))
      (set! BAR_X (- TOG_X (+ (u 4) BAR_W)))
      (set! AI_X (- BAR_X (+ (u 4) AI_W)))
      (set! AI_Y (Math.floor (/ (- HUD_H BTH) 2)))
      (set! BAR_Y AI_Y)
      (set! TOG_Y AI_Y)
      (set! AI_H BTH)
      (set! BAR_H BTH)
      (set! TOG_H BTH)
      ;; 生命图标（三枚 9×9 设计 px，步进 14）右对齐到「手动」按钮左侧；
      ;; 收起时（HUD_NOLIFE=1，极端字号兜底）不占位。
      (set! LIFE_Y (Math.floor (/ (- HUD_H (* 9 LS)) 2)))
      (set! lw (* 14 LS))
      (if (== HUD_NOLIFE 1)
          (set! LIFE_X (- AI_X (u 4)))
          (set! LIFE_X (- (- AI_X (u 4)) (+ (* 9 LS) (* 2 lw)))))
      (set! HUD_FIT (if (> SCORE_R (- LIFE_X (u 4))) 0 1))
    }))

;; 版面现算（启动一次；从后台/设置页回来时经 (EX.on_resume relayout) 再算一次——
;; 用户可能先去设置里改了字号）。一切屏幕 px 几何都在这里定下来。
(define layout_init
  (lambda ()
    {
      (define pxm 12)
      (define kx 0.0)
      (define ky 0.0)
      (define kf 0.0)
      ;; ---- ① 画布 / 比例 / 有效字号（与 evolution/vcodec/spectrogram 同口径）----
      (set! SW (maxi (rint (Gfx.width)) 1))
      (set! SH (maxi (rint (Gfx.height)) 1))
      (set! pxm (maxi (rint (Gfx.font_role_px 1)) 8))
      (set! kx (/ (* 1.0 SW) DW_BASE))
      (set! ky (/ (* 1.0 SH) DH_BASE))
      (set! SC (maxi (mini kx ky) 0.01))
      ;; 字号比分辨率档位大时把 K 抬起来（控件跟字一起长），但**不高过屏高比例**
      (set! kf (maxi (/ (* 1.0 pxm) 12.0) 1.0))
      (set! K (mini (maxi (mini kx ky) kf) ky))
      (if (< K 0.35) (set! K 0.35) #f)
      (set! PM (mini pxm (maxi (rint (* 12.0 K)) 8)))
      (set! LHM (line_h_of PM 15))
      (set! INKM (ink_h_of PM 11))
      (set! RP (maxi (rint (* 15.0 K)) LHM))
      ;; ---- ② 顶栏：高 = round(1.6 × 中号行高)（下限：容得下「退出」按钮）----
      ;; 先 (EX.set_bar_h 0) 让 exit.scm 用**当前字号**重算自己的按钮几何（拿到 btn_h），
      ;; 再定栏高，最后 (EX.set_bar_h 栏高) 让按钮在栏内垂直居中。
      (EX.set_bar_h 0)
      (set! HUD_H (maxi (rint (* 1.6 LHM)) EX.btn_h))
      (EX.set_bar_h HUD_H)
      (set! PT HUD_H)
      (set! PH (- SH PT))
      (set! EX_X (- SW (+ EX.btn_w EX.btn_margin)))
      ;; ---- ③ 顶栏内部件（放不下就逐 px 收小文本，下限 8 = 宿主最小字号）----
      (set! LS (u 1))
      (set! PADB (u 3))
      (set! HTX (mini PM 48))
      (set! SCORE_ND 5)
      (set! WAVE_ND 2)
      (set! HUD_NOLIFE 0)
      (hud_geom)
      ;; ① 先逐 px 收小顶栏文本（下限 8 = 宿主最小字号）。**收敛判据**：预置字库模式
      ;;    （320×240 的预置 12/12/16 档）下小于 12 的 px 会回落到 12px 字模，测量值
      ;;    不再变化——探到「这一档没变小」就跳出，避免空转 40 次。
      (set! SHRINK 1)
      (while (and (and (== SHRINK 1) (> HTX 8)) (== HUD_FIT 0))
        {
          (set! PREV_R SCORE_R)
          (set! HTX (- HTX 1))
          (hud_geom)
          (if (< SCORE_R PREV_R) #f (set! SHRINK 0))
        })
      ;; ② 还放不下：先收起生命图标，再减少数字预留位数（分数仍至少 3 位）
      (if (== HUD_FIT 0) { (set! HUD_NOLIFE 1) (hud_geom) } #f)
      (if (== HUD_FIT 0) { (set! SCORE_ND 3) (set! WAVE_ND 1) (hud_geom) } #f)
      ;; ---- ④ 游玩区 / 飞船 ----
      (set! SH_SCL (u 1))
      (set! SHIP_XM (* 12.0 K))
      (set! SHIP_YMAX (- SH (* 28.0 K)))
      (set! SHIP_YMIN (maxi (+ PT (* 4.0 K)) (- SH (* 112.0 K))))
      (if (> SHIP_YMIN SHIP_YMAX) (set! SHIP_YMIN SHIP_YMAX) #f)
      ;; ---- ⑤ 自动驾驶候选点 / 代价系数 ----
      (set! AI_SY (- SH (* 34.0 K)))
      (set! AI_Y1 (maxi SHIP_YMIN (- SH (* 68.0 K))))
      (set! AI_Y2 (maxi SHIP_YMIN (- SH (* 102.0 K))))
      (set! AI_X0 (* 14.0 K))
      (set! AI_STEP (/ (- SW (* 28.0 K)) 20.0))
      (set! AI_CS1 (/ 0.08 K))
      (set! AI_CS2 (/ 0.05 K))
      ;; ---- ⑥ 弹幕 / 子弹 ----
      (set! BSPACE (* 15.0 K))
      (set! BSTREAM_MAX (+ 1 (Math.floor (/ (- SW (* 12.0 K)) BSPACE))))
      (set! BULW (u 3))
      (set! BULH (u 7))
      (set! BULCW (u 1))
      (set! BULCH (u 5))
      (diag_layout)
    }))

;; 诊断行（e2e 探针据此重算版面公式；每次 layout_init 一条）
(define diag_layout
  (lambda ()
    {
      (display "[danmaku] layout screen=") (display SW) (display "x") (display SH)
      (display " k=") (display K)
      (display " sc=") (display SC)
      (display " pm=") (display PM)
      (display " lhm=") (display LHM)
      (display " inkm=") (display INKM)
      (display " rp=") (display RP)
      (display " hud=") (display HUD_H)
      (display " pt=") (display PT)
      (display " ph=") (display PH)
      (display " htx=") (display HTX)
      (display " inkh=") (display INKH)
      (display " u1=") (display (u 1))
      (display " sdw=") (display SDW)
      (display " snd=") (display SCORE_ND)
      (display " wnd=") (display WAVE_ND)
      (display " nolife=") (display HUD_NOLIFE)
      (display " fit=") (display HUD_FIT)
      (display " scx=") (display SC_X)
      (display " xwave=") (display X_WAVE)
      (display " xfen=") (display X_FEN)
      (display " xscore=") (display X_SCORE)
      (display " scorer=") (display SCORE_R)
      (display " bth=") (display BTH)
      (display " padb=") (display PADB)
      (display " ai=") (display AI_X) (display ",") (display AI_Y) (display ",")
      (display AI_W) (display ",") (display AI_H)
      (display " bar=") (display BAR_X) (display ",") (display BAR_Y) (display ",")
      (display BAR_W) (display ",") (display BAR_H)
      (display " tog=") (display TOG_X) (display ",") (display TOG_Y) (display ",")
      (display TOG_W) (display ",") (display TOG_H)
      (display " life=") (display LIFE_X) (display ",") (display LIFE_Y) (display ",")
      (display LS)
      (display " ex=") (display EX.btn_w) (display ",") (display EX.btn_h) (display ",")
      (display EX.btn_margin) (display ",") (display EX_X)
      (display " shx=") (display SHIP_XM)
      (display " shy=") (display SHIP_YMIN) (display ",") (display SHIP_YMAX)
      (display " shs=") (display SH_SCL)
      (display " bsp=") (display BSPACE)
      (display " bmax=") (display BSTREAM_MAX)
      (display " bul=") (display BULW) (display ",") (display BULH)
      (display " bulc=") (display BULCW) (display ",") (display BULCH)
      (display " ais=") (display AI_SY) (display ",") (display AI_Y1) (display ",")
      (display AI_Y2)
      (display " aix=") (display AI_X0) (display ",") (display AI_STEP)
      (newline)
    }))

;; ---- 陨石多边形的单位顶点（加载期算一次） --------------------------------
;; 3 种形状 × 8 顶点 = 24 项；顶点 k 的方向角固定为 k×45°，半径系数见 UF。
;; 运行时只需 (ca,sa) 旋转 + 乘半径，不需要任何三角函数（省 VM 指令）。
(define UF '(1.00 0.78 1.06 0.86 1.00 0.80 1.04 0.88
             0.86 1.12 0.76 1.04 0.90 1.10 0.78 1.02
             1.08 0.82 0.96 0.76 1.10 0.84 1.00 0.80))
;; 顶点方向的抖动（度）：固定 45° 步进 + 抖动，多边形才不会像"正八边形"
(define JA '(0 5 -4 3 -5 4 -3 6
             -6 3 5 -4 2 -5 4 -2
             4 -5 2 6 -3 5 -6 3))
(define UX (cp ZT))
(define UY (cp ZT))
(define ufi 0)
(define ufa 0.0)
(while (< ufi 24) {
  (set! ufa (* (+ (* (mod ufi 8) 45) (get_item JA ufi)) 0.0174532925))
  (set_item! UX ufi (* (get_item UF ufi) (Math.cos ufa)))
  (set_item! UY ufi (* (get_item UF ufi) (Math.sin ufa)))
  (set! ufi (+ ufi 1))
})

;; ---- 飞船半宽表（15 行，机头在上） --------------------------------------
(define HW '(0 1 1 2 2 3 4 5 6 7 9 11 12 13 13))

;; ---- 数字字模（运行期零字符串分配） -------------------------------------
(define DGS '("0" "1" "2" "3" "4" "5" "6" "7" "8" "9"))

(define ndigits
  (lambda (v)
    {
      (define n 1)
      (define t 10.0)
      (while (>= v t) {
        (set! t (* t 10.0))
        (set! n (+ n 1))
      })
      n
    }))

;; 画一个非负整数（pad 大于实际位数时左补零），返回占用像素宽度。
;; 字号显式给（fpx），不碰 (Gfx.set_font) 的进程级单例；步进问宿主实测，
;; 不再假设半角 7px（非基准档位/矢量字体下步进不同）。
(define draw_int
  (lambda (fpx v pad x y r g b)
    {
      (define n (ndigits v))
      (define nd (if (> pad n) pad n))
      (define ad (maxi (rint (twp fpx "0")) 1))
      (define t 1.0)
      (define k 1)
      (define i 0)
      (define d 0)
      (define rem v)
      (while (< k nd) {
        (set! t (* t 10.0))
        (set! k (+ k 1))
      })
      (while (< i nd) {
        (set! d (Math.floor (/ rem t)))
        (if (> d 9) (set! d 9) #f)
        (Gfx.draw_text_px fpx (get_item DGS d) (+ x (* i ad)) y r g b)
        (set! rem (- rem (* d t)))
        (set! t (/ t 10.0))
        (set! i (+ i 1))
      })
      (* nd ad)
    }))

;; ============================================================================
;; 游戏状态
;; ============================================================================

(define gt 0)                           ; 本 App 自己的游戏时钟（ms，累加 dt）
(define tnow 0)                         ; 本拍 System.timestamp
(define tlast 0)
(define dms 0)                          ; 本拍毫秒步长
(define dts 0.0)                        ; 本拍秒步长

(define playing 1)                      ; 1 出怪/开火，0 停止（结束态）
(define over 0)                         ; 1 = 游戏结束浮层
(define score 0)
(define best 0)
(define wave 1)
(define lives 3)
;; 生命模式：1 = 无限命（默认；撞毁只放烟花、扣命数为 0），0 = 三条命（现状）
;; 顶部 HUD 里的「无限命 / 三条命」按钮切换（点按 = 切换，不参与拖动/重开）
(define immortal 1)
;; 弹幕强度：0 = 常规弹幕（默认；1 条弹道，第 4 波起 3 条，射速间隔下限 78ms）
;;           1 = 无限弹幕（弹道数与射速都随波次增长，上限 = 屏宽 / 同屏弹数）
(define bmode 0)
;; 自动驾驶：0 = 手动（默认） 1 = 自动（AI 接管操船，见 ai_think）
(define ai_on 0)
(define ai_tx 160.0)                    ; AI 选定的目标位置（每拍重算）
(define ai_ty 206.0)
(define ai_bv 390.0)                    ; 本拍子弹速度（算瞄准提前量用）
;; 顶栏三枚切换按钮的矩形不在这里（AI_X/AI_Y/AI_W/AI_H、BAR_*、TOG_* 由 layout_init 现算）。
;; 注意：三枚按钮都落在顶栏**右半部**（改造前在 x ≥ 134）。宿主在屏幕左上角
;; （实测 x<20 且 y<100）那一小片区域的点按会走别的分支，Touch 电平到不了 App ——
;; 按钮放那儿会点不动。下面绘制/命中都读同一批几何（单一事实来源）。
(define ui_tap 0)                       ; 本拍是否有新的"按下"
(define ui_toggle 0)                    ; 本次按下落在哪个按钮上（0=无 / 1=生命 / 2=弹幕）
(define fire_t 0)                       ; 开火计时（ms）
(define spawn_left 0)                   ; 本波还没刷出的陨石数
(define spawn_t 0)                      ; 刷怪计时（ms）
(define wave_t 0)                       ; 波次间隔计时（ms）
(define banner_t 0.0)                   ; 「第 N 波」横幅剩余秒
(define hint_t 6.0)                     ; 操作提示剩余秒
(define invuln 0.0)                     ; 无敌剩余秒
(define flash 0.0)                      ; 受击红框剩余秒

(define ship_x 160.0)
(define ship_y 200.0)
(define tgo 0.0)                        ; 触点原始坐标
(define tgt 0.0)
(define tgx 0.0)                        ; 飞船目标位置
(define tgy 0.0)
(define down 0)                         ; 本拍触屏电平
(define prev_down 0)

(define nbul 0)
(define nast 0)
(define npart 0)

;; 跨函数临时量（按"谁写谁读"分前缀，绝不共用）
(define c_i 0) (define c_j 0) (define c_k 0) (define c_k2 0)
(define c_dx 0.0) (define c_dy 0.0) (define c_rr 0.0) (define c_hit 0)
(define g_row 0.0) (define g_rowmax 0.0)
(define g_xa 0.0) (define g_xb 0.0) (define g_xmn 0.0) (define g_xmx 0.0)
(define g_y0 0.0) (define g_y1 0.0) (define g_ux 0.0) (define g_uy 0.0)
(define g_ca 0.0) (define g_sa 0.0) (define g_cx 0.0) (define g_cy 0.0)
(define g_rr 0.0) (define g_sh 0) (define g_itr 0.0)
(define s_r 0.0) (define s_x 0.0) (define s_y 0.0) (define s_vy 0.0)
(define d_y 0.0) (define d_x 0.0)
(define _timer 0)

;; ============================================================================
;; 生成 / 回收（定长表的增删；删除用"末项覆盖"保持 O(1) 且不移动其它项）
;; ============================================================================

(define addbul
  (lambda (x y vy)
    (if (< nbul NBUL)
        {
          (set_item! bxx nbul x)
          (set_item! byy nbul y)
          (set_item! bvv nbul vy)
          (set! nbul (+ nbul 1))
        }
        #f)))

(define rmbul
  (lambda (i)
    {
      (set! nbul (- nbul 1))
      (set_item! bxx i (get_item bxx nbul))
      (set_item! byy i (get_item byy nbul))
      (set_item! bvv i (get_item bvv nbul))
    }))

(define addast
  (lambda (x y r vx vy ang spd shp knd)
    (if (< nast NAST)
        {
          (set_item! axx nast x)
          (set_item! ayy nast y)
          (set_item! arr nast r)
          (set_item! avx nast vx)
          (set_item! avy nast vy)
          (set_item! aang nast ang)
          (set_item! aspd nast spd)
          (set_item! ashp nast shp)
          (set_item! aknd nast knd)
          (set! nast (+ nast 1))
        }
        #f)))

(define rmast
  (lambda (i)
    {
      (set! nast (- nast 1))
      (set_item! axx i (get_item axx nast))
      (set_item! ayy i (get_item ayy nast))
      (set_item! arr i (get_item arr nast))
      (set_item! avx i (get_item avx nast))
      (set_item! avy i (get_item avy nast))
      (set_item! aang i (get_item aang nast))
      (set_item! aspd i (get_item aspd nast))
      (set_item! ashp i (get_item ashp nast))
      (set_item! aknd i (get_item aknd nast))
    }))

(define addpart
  (lambda (x y vx vy life)
    (if (< npart NPART)
        {
          (set_item! pxx npart x)
          (set_item! pyy npart y)
          (set_item! pvx npart vx)
          (set_item! pvy npart vy)
          (set_item! plf npart life)
          (set_item! pmx npart life)
          (set_item! pkd npart 0)
          (set! npart (+ npart 1))
        }
        #f)))

(define rmpart
  (lambda (i)
    {
      (set! npart (- npart 1))
      (set_item! pxx i (get_item pxx npart))
      (set_item! pyy i (get_item pyy npart))
      (set_item! pvx i (get_item pvx npart))
      (set_item! pvy i (get_item pvy npart))
      (set_item! plf i (get_item plf npart))
      (set_item! pmx i (get_item pmx npart))
      (set_item! pkd i (get_item pkd npart))
    }))

;; 爆炸：n 个粒子，随机方向、随机速度、随机寿命
(define burst
  (lambda (cx cy n spd frad)
    {
      (define i 0)
      (define a 0.0)
      (define s 0.0)
      ;; 中心闪光：寿命极短，半径随寿命收缩（存 pvx）
      (if (< npart NPART)
          {
            (addpart cx cy frad 0.0 0.20)
            ;; 注意下标：addpart 已把 npart 加一，闪光本身在 npart-1
            (set_item! pkd (- npart 1) 1)
          }
          #f)
      (while (< i n) {
        (set! a (* (rnd) 6.2831853))
        (set! s (* spd (+ 0.25 (rnd))))
        (addpart cx cy (* (Math.cos a) s) (* (Math.sin a) s)
                 (+ 0.42 (* 0.55 (rnd))))
        (set! i (+ i 1))
      })
    }))

;; 大陨石被击碎 → 分裂成两颗小的（撞毁飞船时也用它，视觉一致）
;; 半径/位移/速度全部 ×K（设计基值：12 / 3 / 45~80 / 26；分裂阈值 ≥ 12px）。
(define split_ast
  (lambda (i)
    {
      (define cx (get_item axx i))
      (define cy (get_item ayy i))
      (define rr (get_item arr i))
      (if (>= rr (* 12.0 K))
          (if (< nast (- NAST 2))
              {
                (addast (- cx (* 3.0 K)) cy (* rr 0.52)
                        (- 0.0 (* (+ 45.0 (* (rnd) 35.0)) K))
                        (+ (* (get_item avy i) 0.6) (* (rnd) (* 26.0 K)))
                        (* (rnd) 6.2831853) 1.6 (Math.floor (* (rnd) 3.0)) 0)
                (addast (+ cx (* 3.0 K)) cy (* rr 0.52)
                        (* (+ 45.0 (* (rnd) 35.0)) K)
                        (+ (* (get_item avy i) 0.6) (* (rnd) (* 26.0 K)))
                        (* (rnd) 6.2831853) -1.6 (Math.floor (* (rnd) 3.0)) 0)
              }
              #f)
          #f)
    }))

;; ============================================================================
;; 局面
;; ============================================================================

(define new_game
  (lambda ()
    {
      (define i 0)
      (set! playing 1)
      (set! over 0)
      (set! score 0)
      (set! wave 1)
      (set! lives 3)
      (set! fire_t 0)
      (set! spawn_left 6)
      (set! spawn_t 800)                ; 首只陨石立刻刷出
      (set! wave_t 0)
      (set! banner_t 2.4)               ; 开局横幅停久一点（首屏就能读到"第 1 波"）
      (set! hint_t 6.0)
      (set! invuln 1.2)
      (set! flash 0.0)
      (set! ship_x (/ SW 2.0))
      (set! ship_y (- SH (* 40.0 K)))       ; 设计 200（屏底上方 40）
      (set! ai_tx ship_x)
      (set! ai_ty AI_SY)
      (set! ai_bv (* 390.0 K))
      (set! nbul 0)
      (set! nast 0)
      (set! npart 0)
      ;; 星点重撒（速度 ×K：设计 9~43）
      (set! i 0)
      (while (< i NSTAR) {
        (set_item! stx i (+ (* 2.0 K) (* (rnd) (- SW (* 4.0 K)))))
        (set_item! sty i (+ PT (* (rnd) PH)))
        (set_item! stv i (* (+ 9.0 (* (rnd) 34.0)) K))
        (set_item! stc i (Math.floor (* (rnd) 3.0)))
        (set! i (+ i 1))
      })
    }))

;; 刷一只陨石：半径 9~16K，横向随机，速度随波次递增（所有速度都 ×K：设计值 52/7/38 …）
(define spawn_one
  (lambda ()
    {
      (define r 0.0)
      (define x 0.0)
      (define y 0.0)
      (define vx 0.0)
      (define vy 0.0)
      (define kd 0)
      (if (and (>= wave 2) (< (rnd) (+ 0.12 (* wave 0.05))))
          ;; 横掠型：从左右边缘**横着**飞过（第 2 波起出现，概率随波次上升）。
          ;; 它飞在飞船的高度带上，垂直弹幕打不到它 —— 玩家必须移动飞船，
          ;; 让弹幕柱与它的航路相交，或者干脆躲开。这条机制是"不能一直蹲着"的关键。
          ;; （高度带设计 118~210 ⇒ 屏底上方 122~30）
          {
            (set! kd 1)
            (set! r (* (+ 7.0 (* (rnd) 5.0)) K))
            (set! y (+ (- SH (* 122.0 K)) (* (rnd) (* 92.0 K))))
            (set! vy (* (rnd) (* 14.0 K)))
            (if (> (rnd) 0.5)
                {
                  (set! x (- 0.0 (+ r (* 6.0 K))))
                  (set! vx (* (+ 100.0 (* (rnd) 60.0)) K))
                }
                {
                  (set! x (+ (+ SW r) (* 6.0 K)))
                  (set! vx (- 0.0 (* (+ 100.0 (* (rnd) 60.0)) K)))
                })
          }
          ;; 下落型
          {
            (set! kd 0)
            (set! r (* (+ 9.0 (* (rnd) 8.0)) K))
            (set! x (+ (* 15.0 K) (* (rnd) (- SW (* 30.0 K)))))
            (set! y (- 0.0 (+ r (* 4.0 K))))
            (set! vx (* (- (* (rnd) 90.0) 45.0) K))
            (set! vy (* (+ (+ 52.0 (* wave 7.0)) (* (rnd) 38.0)) K))
          })
      (addast x y r vx vy (* (rnd) 6.2831853)
              (* (+ 0.5 (* (rnd) 1.2)) (if (> (rnd) 0.5) 1.0 -1.0))
              (Math.floor (* (rnd) 3.0)) kd)
    }))

;; ============================================================================
;; 每拍推进
;; ============================================================================

(define upd_stars
  (lambda ()
    {
      (define i 0)
      (define y 0.0)
      (while (< i NSTAR) {
        (set! y (+ (get_item sty i) (* (get_item stv i) dts)))
        (if (> y SH) (set! y (+ y (- PT SH))) #f)
        (set_item! sty i y)
        (set! i (+ i 1))
      })
    }))

(define upd_parts
  (lambda ()
    {
      (define i 0)
      (define l 0.0)
      (define dr 0.0)
      (set! dr (- 1.0 (* 1.3 dts)))     ; 每秒约衰减到 0.27
      (while (< i npart) {
        (set! l (- (get_item plf i) dts))
        (if (<= l 0.0)
            (rmpart i)
            {
              (set_item! plf i l)
              (set_item! pxx i (+ (get_item pxx i) (* (get_item pvx i) dts)))
              (set_item! pyy i (+ (get_item pyy i) (* (get_item pvy i) dts)))
              (set_item! pvx i (* (get_item pvx i) dr))
              (set_item! pvy i (* (get_item pvy i) dr))
              (set! i (+ i 1))
            })
      })
    }))

(define upd_bullets
  (lambda ()
    {
      (define i 0)
      (define y 0.0)
      (while (< i nbul) {
        (set! y (+ (get_item byy i) (* (get_item bvv i) dts)))
        ;; 出了游玩区（HUD 下沿）即回收：否则子弹会在**屏幕上方**命中陨石，
        ;; 爆炸与得分都发生在看不见的地方（实测第一版就是这样）
        (if (< y PT)
            (rmbul i)
            {
              (set_item! byy i y)
              (set! i (+ i 1))
            })
      })
    }))

(define upd_asts
  (lambda ()
    {
      (define i 0)
      (define x 0.0)
      (define y 0.0)
      (define r 0.0)
      (define px0 0.0)
      (while (< i nast) {
        (set! r (get_item arr i))
        (set! px0 (get_item axx i))
        (set! x (+ px0 (* (get_item avx i) dts)))
        (set! y (+ (get_item ayy i) (* (get_item avy i) dts)))
        (if (== (get_item aknd i) 1)
            ;; 横掠型：不反弹，飞出左右边缘即回收（设计值：半径 + 14）
            (if (or (< x (- 0.0 (+ r (* 14.0 K)))) (> x (+ (+ SW r) (* 14.0 K))))
                (rmast i)
                {
                  (set_item! axx i x)
                  (set_item! ayy i y)
                  (set_item! aang i (+ (get_item aang i) (* (get_item aspd i) dts)))
                  (set! i (+ i 1))
                })
            ;; 下落型：掉出下缘即回收；撞左右壁反弹（只在"从里往外穿"时翻向，
            ;; 否则刚生成在屏幕外的陨石会被立刻弹回去）
            (if (> y (+ SH r))
                (rmast i)
                {
                  (if (and (< x r) (>= px0 r))
                      {
                        (set! x r)
                        (set_item! avx i (- 0.0 (get_item avx i)))
                      }
                      #f)
                  (if (and (> x (- SW r)) (<= px0 (- SW r)))
                      {
                        (set! x (- SW r))
                        (set_item! avx i (- 0.0 (get_item avx i)))
                      }
                      #f)
                  (set_item! axx i x)
                  (set_item! ayy i y)
                  (set_item! aang i (+ (get_item aang i) (* (get_item aspd i) dts)))
                  (set! i (+ i 1))
                })
      )
      })
    }))

;; 弹道数随波次增长：1 条 → 每波 +1.5 条 → 上限 = 屏宽能放下的条数（BSPACE 间隔）
(define fstreams
  (lambda ()
    {
      (define n 0)
      (set! n (+ 1 (Math.floor (* (- wave 1) 1.5))))
      (if (< n 1) (set! n 1) #f)
      (if (> n BSTREAM_MAX) (set! n BSTREAM_MAX) #f)
      n
    }))

;; 弹速随波次略增（上限 620K：再快就会出现"跳弹"，一帧跨过 20px 以上。设计值 620/20）
(define fbspd
  (lambda ()
    {
      (define v 0)
      (set! v (+ 390 (* wave 15)))
      (if (> v 620) (set! v 620) #f)
      (* v K)
    }))

;; 开火：一发「齐射」= st 条弹道，以飞船为中心按固定间隔向两侧展开、夹在游玩区内。
;; 两种强度（HUD 按钮切换）：
;;   常规（默认）—— 1 条弹道（第 4 波起 3 条、间隔 9px），射速间隔下限 78ms；
;;   无限       —— 弹道数 1 → 每波 +1.5 条 → 上限 = 屏宽能放下的条数；射速间隔下限 20ms，
;;                 **允许低于一拍**（一拍内最多 3 轮齐射），不再被 33ms 的刷新节拍卡住。
(define upd_fire
  (lambda ()
    {
      (define fi 0)
      (define nv 0)
      (define st 0)
      (define i 0)
      (define off 0.0)
      (define bxp 0.0)
      (define bv 0.0)
      (define bsp 0.0)
      (set! fire_t (+ fire_t dms))
      (if (== bmode 1)
          {
            (set! st (fstreams))
            (set! bsp BSPACE)
            (set! bv (fbspd))
            (set! fi (- 118 (* wave 7)))
            (if (< fi 20) (set! fi 20) #f)
          }
          {
            (set! st (if (>= wave 4) 3 1))
            (set! bsp (* 9.0 K))          ; 设计：三弹道间隔 9px
            (set! bv (* 390.0 K))
            (set! fi (- 122 (* wave 5)))
            (if (< fi 78) (set! fi 78) #f)
          })
      (set! nv 0)
      (while (and (>= fire_t fi) (< nv 3)) {
        (set! fire_t (- fire_t fi))
        (set! nv (+ nv 1))
        (set! i 0)
        (while (< i st) {
          (set! off (* (- i (/ (- st 1) 2.0)) bsp))
          (set! bxp (+ ship_x off))
          (if (< bxp (* 6.0 K)) (set! bxp (* 6.0 K)) #f)
          (if (> bxp (- SW (* 6.0 K))) (set! bxp (- SW (* 6.0 K))) #f)
          (addbul bxp (- ship_y (* 12 SH_SCL)) (- 0.0 bv))
          (set! i (+ i 1))
        })
      })
      ;; 积压封顶：卡顿之后不要"欠账"式连喷
      (if (> fire_t (* fi 3)) (set! fire_t (* fi 3)) #f)
    }))

;; 刷怪 / 波次推进：本波清场后隔 900ms 进入下一波
(define upd_waves
  (lambda ()
    {
      (define iv 0)
      (define n 0)
      (if (> spawn_left 0)
          {
            (set! iv (- 780 (* wave 70)))
            (if (< iv 300) (set! iv 300) #f)
            (set! spawn_t (+ spawn_t dms))
            (if (>= spawn_t iv)
                {
                  (set! spawn_t 0)
                  (set! spawn_left (- spawn_left 1))
                  (spawn_one)
                }
                #f)
          }
          (if (== nast 0)
              {
                (set! wave_t (+ wave_t dms))
                (if (>= wave_t 900)
                    {
                      (set! wave (+ wave 1))
                      (set! n (+ 4 (* 2 wave)))
                      (set! spawn_left n)
                      (set! spawn_t 0)
                      (set! wave_t 0)
                      (set! banner_t 1.3)
                      ;; 清场奖励：每波 +5×波次，避免"只靠击碎"单调
                      (set! score (+ score (* 5 wave)))
                    }
                    #f)
              }
              #f)
      )
    }))

;; 子弹 × 陨石
(define collide_bullets
  (lambda ()
    {
      (define i 0)
      (define j 0)
      (define hit 0)
      (while (< i nbul) {
        (set! hit -1)
        (set! j 0)
        (while (< j nast) {
          (if (== hit -1)
              {
                (set! c_dx (- (get_item bxx i) (get_item axx j)))
                (set! c_dy (- (get_item byy i) (get_item ayy j)))
                (set! c_rr (get_item arr j))
                (set! c_rr (+ c_rr (* 3.0 K)))     ; 命中容差：设计 3px
                (if (< (+ (* c_dx c_dx) (* c_dy c_dy)) (* c_rr c_rr))
                    (set! hit j)
                    #f)
              }
              #f)
          (set! j (+ j 1))
        })
        (if (== hit -1)
            (set! i (+ i 1))
            {
              (set! score (+ score (if (>= (get_item arr hit) (* 12.0 K)) 20 10)))
              (burst (get_item axx hit) (get_item ayy hit)
                     (+ 6 (Math.floor (/ (get_item arr hit) K))) (* 90.0 K)
                     (* (get_item arr hit) 1.3))
              (split_ast hit)
              (rmast hit)
              (rmbul i)                  ; 不推进 i：末项已搬到这里
            })
      })
    }))

;; 陨石 × 飞船
(define collide_ship
  (lambda ()
    {
      (define j 0)
      (define r 0.0)
      (while (< j nast) {
        (set! c_dx (- ship_x (get_item axx j)))
        (set! c_dy (- ship_y (get_item ayy j)))
        (set! r (+ (get_item arr j) (* 6.0 K)))     ; 飞船碰撞半径：设计 6px
        (if (and (<= invuln 0.0) (< (+ (* c_dx c_dx) (* c_dy c_dy)) (* r r)))
            {
              (burst ship_x ship_y 16 (* 130.0 K) (* 18.0 K))
              (burst (get_item axx j) (get_item ayy j) 8 (* 90.0 K) (get_item arr j))
              (rmast j)
              (if (== immortal 0) (set! lives (- lives 1)) #f)
              (set! invuln 1.8)
              (set! flash 0.2)
              (if (and (== immortal 0) (<= lives 0))
                  {
                    (set! lives 0)
                    (set! playing 0)
                    (set! over 1)
                    (burst ship_x ship_y 30 (* 190.0 K) (* 28.0 K))
                  }
                  #f)
            }
            #f)
        (set! j (+ j 1))
      })
    }))

;; ============================================================================
;; 绘制
;; ============================================================================

;; 画一条线：垂直/水平线段一律按坐标升序传下去。
;; 为什么需要这层归一（实测踩到的宿主缺陷）：gfx_draw_line 的**慢路径**（非 RGB565
;; 帧缓冲，WASM GUI 就是 RGB888）历史上用 int32 与 uint32 混比来控制循环，
;; 反向竖线（y1 > y2）递减到 -1 后会被提升成 4294967295，比较恒真 → 死循环。
;; 已经修了 graphics.c（见 doc/AGENTS.md），但这里仍做归一：一是双保险，
;; 二是让本 App 不依赖宿主某条路径的实现细节。
(define line_xy
  (lambda (x1 y1 x2 y2 r g b)
    {
      (define l1x x1)
      (define l1y y1)
      (define l2x x2)
      (define l2y y2)
      (if (and (== x1 x2) (> y1 y2))
          {
            (set! l1y y2)
            (set! l2y y1)
          }
          #f)
      (if (and (== y1 y2) (> x1 x2))
          {
            (set! l1x x2)
            (set! l2x x1)
          }
          #f)
      (Gfx.draw_line l1x l1y l2x l2y r g b)
    }))

(define draw_stars
  (lambda ()
    {
      (define i 0)
      (define c 0)
      (while (< i NSTAR) {
        (set! c (get_item stc i))
        (if (== c 0)
            (Gfx.fill_rect (Math.floor (get_item stx i)) (Math.floor (get_item sty i)) (u 1) (u 1) 90 100 130)
            (if (== c 1)
                (Gfx.fill_rect (Math.floor (get_item stx i)) (Math.floor (get_item sty i)) (u 1) (u 1) 150 165 195)
                (Gfx.fill_rect (Math.floor (get_item stx i)) (Math.floor (get_item sty i)) (u 2) (u 1) 225 232 245)))
        (set! i (+ i 1))
      })
    }))

;; 一颗陨石：旋转 → 扫描线填充 → 描边 → 陨坑
(define draw_ast
  (lambda (j)
    {
      (define cx 0.0)
      (define cy 0.0)
      (define rr 0.0)
      (define sh 0)
      (define ca 0.0)
      (define sa 0.0)
      (define k 0)
      (define k2 0)
      (define row 0.0)
      (define ymin 0.0)
      (define ymax 0.0)
      (define nc 0)
      (define si 0)
      (define sj 0)
      (define sv 0.0)
      (define y0 0.0)
      (define y1 0.0)
      (define xa 0.0)
      (define xb 0.0)
      (define ux 0.0)
      (define uy 0.0)
      (define cr 0)
      (define cg 0)
      (define cb 0)
      (define qr 0)
      (define qg 0)
      (define qb 0)
      (set! cx (get_item axx j))
      (set! cy (get_item ayy j))
      (set! rr (get_item arr j))
      (set! sh (get_item ashp j))
      (if (== sh 0) { (set! cr 118) (set! cg 110) (set! cb 98) } #f)
      (if (== sh 1) { (set! cr 104) (set! cg 100) (set! cb 114) } #f)
      (if (== sh 2) { (set! cr 124) (set! cg 104) (set! cb 92) } #f)
      ;; 顶点：单位坐标绕 (0,0) 旋转 → 乘半径 → 平移。每颗陨石只算一次 (ca,sa)。
      (set! ca (Math.cos (get_item aang j)))
      (set! sa (Math.sin (get_item aang j)))
      (set! k 0)
      (while (< k 8) {
        (set! ux (get_item UX (+ (* sh 8) k)))
        (set! uy (get_item UY (+ (* sh 8) k)))
        (set_item! vx8 k (+ cx (* rr (- (* ux ca) (* uy sa)))))
        (set_item! vy8 k (+ cy (* rr (+ (* ux sa) (* uy ca)))))
        (set! k (+ k 1))
      })
      ;; 扫描线填充：每 2 行求一次水平跨度（星形多边形 → 取最小/最大交点即内区间）
      (set! ymin (get_item vy8 0))
      (set! ymax (get_item vy8 0))
      (set! k 1)
      (while (< k 8) {
        (if (< (get_item vy8 k) ymin) (set! ymin (get_item vy8 k)) #f)
        (if (> (get_item vy8 k) ymax) (set! ymax (get_item vy8 k)) #f)
        (set! k (+ k 1))
      })
      (set! row (Math.floor ymin))
      (if (< row 0.0) (set! row 0.0) #f)
      (while (<= row ymax) {
        ;; 顶光：行在中心上方最亮、两侧居中、下方最暗（每行一次比较，几乎免费）
        (if (< row (- cy (* 0.35 rr))) {
          (set! qr (+ cr 16)) (set! qg (+ cg 16)) (set! qb (+ cb 14))
        } #f)
        (if (and (>= row (- cy (* 0.35 rr))) (< row (+ cy (* 0.45 rr)))) {
          (set! qr cr) (set! qg cg) (set! qb cb)
        } #f)
        (if (>= row (+ cy (* 0.45 rr))) {
          (set! qr (- cr 20)) (set! qg (- cg 20)) (set! qb (- cb 18))
        } #f)
        ;; ① 收集本扫描线与 8 条边的交点（半开区间 [y0,y1)，顶点不会被算两次）
        (set! nc 0)
        (set! k 0)
        (while (< k 8) {
          (set! k2 (if (== k 7) 0 (+ k 1)))
          (set! y0 (get_item vy8 k))
          (set! y1 (get_item vy8 k2))
          (if (or (and (<= y0 row) (> y1 row)) (and (<= y1 row) (> y0 row)))
              {
                (set! xa (get_item vx8 k))
                (set! xb (+ xa (/ (* (- row y0) (- (get_item vx8 k2) xa)) (- y1 y0))))
                (set_item! XC nc xb)
                (set! nc (+ nc 1))
              }
              #f)
          (set! k (+ k 1))
        })
        ;; ② 交点排序（插入排序；一个扫描线只有 2~4 个交点）
        (set! si 1)
        (while (< si nc) {
          (set! sv (get_item XC si))
          (set! sj si)
          (while (and (> sj 0) (> (get_item XC (- sj 1)) sv)) {
            (set_item! XC sj (get_item XC (- sj 1)))
            (set! sj (- sj 1))
          })
          (set_item! XC sj sv)
          (set! si (+ si 1))
        })
        ;; ③ 奇偶规则成对填充（凹多边形也正确，不会被"最大跨度"填掉缺口）
        (set! si 0)
        (while (< (+ si 1) nc) {
          (set! xa (get_item XC si))
          (set! xb (get_item XC (+ si 1)))
          (if (> xb xa)
              {
                (if (< xa 0.0) (set! xa 0.0) #f)
                (if (> xb (- SW 1.0)) (set! xb (- SW 1.0)) #f)
                (if (< row (- SH 1.0))
                    (Gfx.fill_rect (Math.floor xa) row (- (Math.floor xb) (Math.floor xa)) 1 qr qg qb)
                    #f)
              }
              #f)
          (set! si (+ si 2))
        })
        (set! row (+ row 1.0))
      })
      ;; 描边：8 条边（只画完全落在屏内的，避免 draw_line 的 uint32 负坐标坑）
      (set! k 0)
      (while (< k 8) {
        (set! k2 (if (== k 7) 0 (+ k 1)))
        (if (and (and (>= (get_item vx8 k) 0.0) (>= (get_item vy8 k) 0.0))
                 (and (and (<= (get_item vx8 k) (- SW 1.0)) (<= (get_item vy8 k) (- SH 1.0)))
                      (and (and (>= (get_item vx8 k2) 0.0) (>= (get_item vy8 k2) 0.0))
                           (and (<= (get_item vx8 k2) (- SW 1.0)) (<= (get_item vy8 k2) (- SH 1.0))))))
            (line_xy (Math.floor (get_item vx8 k)) (Math.floor (get_item vy8 k))
                     (Math.floor (get_item vx8 k2)) (Math.floor (get_item vy8 k2))
                     (+ cr 34) (+ cg 32) (+ cb 30))
            #f)
        (set! k (+ k 1))
      })
      ;; 陨坑（两个随多边形一起转的暗点）
      (if (and (> cy 0.0) (< cy SH))
          {
            (set! ux (- (* 0.28 ca) (* -0.18 sa)))
            (set! uy (+ (* 0.28 sa) (* -0.18 ca)))
            (Gfx.fill_circle (Math.floor (+ cx (* rr ux))) (Math.floor (+ cy (* rr uy)))
                             (Math.floor (* rr 0.26)) (- cr 34) (- cg 32) (- cb 30))
            (set! ux (- (* -0.22 ca) (* 0.24 sa)))
            (set! uy (+ (* -0.22 sa) (* 0.24 ca)))
            (Gfx.fill_circle (Math.floor (+ cx (* rr ux))) (Math.floor (+ cy (* rr uy)))
                             (Math.floor (* rr 0.18)) (- cr 30) (- cg 28) (- cb 26))
          }
          #f)
    }))

(define draw_asts
  (lambda ()
    {
      (define i 0)
      (while (< i nast) {
        (draw_ast i)
        (set! i (+ i 1))
      })
    }))

(define draw_bullets
  (lambda ()
    {
      (define i 0)
      (define x 0.0)
      (define y 0.0)
      (while (< i nbul) {
        (set! x (get_item bxx i))
        (set! y (get_item byy i))
        ;; 设计：外焰 3×7（以弹心为中线）、亮芯 1×5（缩进 1px）。宽/高跟 K 缩放。
        (Gfx.fill_rect (- x (* 0.5 (- BULW 1))) y BULW BULH 255 168 40)
        (Gfx.fill_rect (- x (* 0.5 (- BULCW 1))) (+ y (* 1.0 K)) BULCW BULCH 255 250 215)
        (set! i (+ i 1))
      })
    }))

(define draw_parts
  (lambda ()
    {
      (define i 0)
      (define t 0.0)
      (define fr 0)
      (while (< i npart) {
        (set! t (/ (get_item plf i) (get_item pmx i)))
        (if (== (get_item pkd i) 1)
            {
              (set! fr (Math.floor (* (get_item pvx i) t)))
              (if (> fr 0)
                  {
                    (Gfx.fill_circle (Math.floor (get_item pxx i)) (Math.floor (get_item pyy i)) fr 255 168 66)
                    (if (> fr (u 2)) (Gfx.fill_circle (Math.floor (get_item pxx i)) (Math.floor (get_item pyy i)) (- fr (u 2)) 255 220 130) #f)
                    (if (> fr (u 4)) (Gfx.fill_circle (Math.floor (get_item pxx i)) (Math.floor (get_item pyy i)) (- fr (u 4)) 255 250 224) #f)
                  }
                  #f)
            }
            (if (> t 0.66)
            (Gfx.fill_rect (- (get_item pxx i) (* 0.5 (u 2))) (- (get_item pyy i) (* 0.5 (u 2))) (u 2) (u 2) 255 240 170)
                (if (> t 0.33)
                    (Gfx.fill_rect (- (get_item pxx i) (* 0.5 (u 2))) (- (get_item pyy i) (* 0.5 (u 2))) (u 2) (u 2) 255 150 55)
                    (Gfx.fill_rect (get_item pxx i) (get_item pyy i) (u 1) (u 1) 168 70 44))))
        (set! i (+ i 1))
      })
    }))

;; 飞船：逐行渐变三角机身 + 座舱 + 尾焰
;; 设计：15 行×1px（行色沿 i 线性渐变）、半宽查 HW 表（最大 13）、机头在 ship_y−12、
;; 机尾在 ship_y+2。缩放后每行 SH_SCL 像素高、半宽 round(HW[i]×K)。
(define draw_ship
  (lambda ()
    {
      (define i 0)
      (define hw 0)
      (define rr 0)
      (define gg 0)
      (define bb 0)
      (define fh 0)
      (define sy0 0.0)
      (set! sy0 (- ship_y (* 12 SH_SCL)))
      (set! i 0)
      (while (< i 15) {
        (set! hw (rint (* (get_item HW i) K)))
        (set! rr (- 150 (* i 7)))
        (set! gg (- 240 (* i 9)))
        (set! bb (- 255 (* i 5)))
        (Gfx.fill_rect (- ship_x hw) (+ sy0 (* i SH_SCL)) (+ (* hw 2) 1) SH_SCL rr gg bb)
        (set! i (+ i 1))
      })
      ;; 机翼高光（设计：(±12, +1) → (0, −6)）
      (line_xy (Math.floor (- ship_x (* 12.0 K))) (Math.floor (+ ship_y (* 1.0 K)))
               (Math.floor ship_x) (Math.floor (- ship_y (* 6.0 K))) 60 130 210)
      (line_xy (Math.floor (+ ship_x (* 12.0 K))) (Math.floor (+ ship_y (* 1.0 K)))
               (Math.floor ship_x) (Math.floor (- ship_y (* 6.0 K))) 60 130 210)
      ;; 座舱（设计：中心 −4、半径 2）
      (Gfx.fill_circle (Math.floor ship_x) (Math.floor (- ship_y (* 4.0 K))) (u 2) 245 252 255)
      ;; 尾焰（长度每帧抖动 = 闪烁；设计 4~9px、宽 6/2、从 +3 起）
      (set! fh (+ (u 4) (Math.floor (* (* 5.0 K) (rnd)))))
      (Gfx.fill_rect (- ship_x (* 3.0 K)) (+ ship_y (* 3.0 K)) (u 6) fh 255 140 40)
      (Gfx.fill_rect (- ship_x (* 1.0 K)) (+ ship_y (* 3.0 K)) (u 2) (+ fh (* 3.0 K)) 255 226 130)
    }))

;; 敌我识别用的小飞船图标（生命数）：设计 9×9，按 LS 放大（三层：3/7/9 宽）
(define draw_life
  (lambda (x y)
    {
      (Gfx.fill_rect (+ x (* 3 LS)) y (* 3 LS) (* 3 LS) 140 235 255)
      (Gfx.fill_rect (+ x LS) (+ y (* 3 LS)) (* 7 LS) (* 3 LS) 70 170 230)
      (Gfx.fill_rect x (+ y (* 6 LS)) (* 9 LS) (* 3 LS) 40 105 195)
    }))

;; 顶栏：高 HUD_H、底部一条分隔线；左侧「波 N 分 MMMMM」+ 生命图标，右侧三枚切换
;; 按钮（右对齐到右上角「退出」按钮左侧）。文字与按钮都在栏内垂直居中：
;;   · 文字 → 墨迹盒：y = (HUD_H − INKH) / 2
;;   · 按钮 → 矩形：(HUD_H − BTH) / 2，标签在按钮内按墨迹居中
;; 几何全部来自 layout_init / hud_geom（绘制与命中判定同一批变量）。
;; 与设计版的一处差异：标签**水平居中**（原来是固定左内边距，字号/字宽变化时会溢出）。
(define hud_label_x
  (lambda (bx bw s)
    (+ bx (Math.floor (/ (- bw (twp HTX s)) 2)))))
(define draw_hud
  (lambda ()
    {
      (define ty 0)
      (define lx 0)
      (define i 0)
      (set! ty (Math.floor (/ (- HUD_H INKH) 2)))
      (Gfx.fill_rect 0 0 SW HUD_H 14 16 30)
      (Gfx.fill_rect 0 (- HUD_H (u 1)) SW (u 1) 36 42 70)
      ;; 自动驾驶按钮（点按切换）：手动 = 石板灰，自动 = 绿底
      (if (== ai_on 1)
          {
            (Gfx.fill_rect AI_X AI_Y AI_W AI_H 40 110 74)
            (Gfx.draw_rect AI_X AI_Y AI_W AI_H 96 190 140)
          }
          {
            (Gfx.fill_rect AI_X AI_Y AI_W AI_H 46 56 78)
            (Gfx.draw_rect AI_X AI_Y AI_W AI_H 108 124 156)
          })
      (hud_label_x_do AI_X AI_W (if (== ai_on 1) "自动" "手动") AI_Y)
      ;; 左区读数：波 N 分 MMMMM
      (Gfx.draw_text_px HTX "波" SC_X ty 140 190 245)
      (draw_int HTX wave WAVE_ND X_WAVE ty 225 240 255)
      (Gfx.draw_text_px HTX "分" X_FEN ty 140 190 245)
      (draw_int HTX score SCORE_ND X_SCORE ty 240 244 250)
      ;; 弹幕强度按钮（点按切换）：常规 = 石板灰，无限 = 青底（与"无限"同一套色语言）
      (if (== bmode 1)
          {
            (Gfx.fill_rect BAR_X BAR_Y BAR_W BAR_H 24 78 96)
            (Gfx.draw_rect BAR_X BAR_Y BAR_W BAR_H 74 158 186)
          }
          {
            (Gfx.fill_rect BAR_X BAR_Y BAR_W BAR_H 46 56 78)
            (Gfx.draw_rect BAR_X BAR_Y BAR_W BAR_H 108 124 156)
          })
      (hud_label_x_do BAR_X BAR_W (if (== bmode 1) "无限弹幕" "常规弹幕") BAR_Y)
      ;; 生命模式按钮（点按切换）：无限命 = 青底，三条命 = 琥珀底
      (if (== immortal 1)
          {
            (Gfx.fill_rect TOG_X TOG_Y TOG_W TOG_H 24 78 96)
            (Gfx.draw_rect TOG_X TOG_Y TOG_W TOG_H 74 158 186)
          }
          {
            (Gfx.fill_rect TOG_X TOG_Y TOG_W TOG_H 96 66 28)
            (Gfx.draw_rect TOG_X TOG_Y TOG_W TOG_H 194 146 72)
          })
      (hud_label_x_do TOG_X TOG_W (if (== immortal 1) "无限命" "三条命") TOG_Y)
      ;; 生命图标：只在"三条命"模式下有意义（无限命时扣不了命，图标只会一直亮着）
      (if (and (== immortal 0) (== HUD_NOLIFE 0))
          {
            (set! lx (* 14 LS))
            (set! i 0)
            (while (< i 3) {
              (if (>= lives (+ i 1)) (draw_life (+ LIFE_X (* i lx)) LIFE_Y) #f)
              (set! i (+ i 1))
            })
            (if (> lives 3)
                (draw_int HTX lives 1 (+ (+ LIFE_X (* 3 lx)) (u 1)) ty 190 220 245)
                #f)
          }
          #f)
    }))

;; 按钮标签：水平居中 + 在按钮矩形内按墨迹居中（两者共用同一条中线）
(define hud_label_x_do
  (lambda (bx bw s by)
    (Gfx.draw_text_px HTX s
      (hud_label_x bx bw s)
      (+ by (Math.floor (/ (- BTH INKH) 2)))
      235 244 250)))

;; 波次横幅（居中；设计：纵向约在游玩区 38.5% 处）
(define draw_banner
  (lambda ()
    {
      (define nd 0)
      (define w0 0)
      (define w1 0)
      (define w2 0)
      (define x0 0.0)
      (define y0 0.0)
      (set! nd (ndigits wave))
      (set! w0 (twp PM "第"))
      (set! w1 (* nd (maxi (rint (twp PM "0")) 1)))
      (set! w2 (twp PM "波"))
      (set! x0 (Math.floor (- (/ SW 2.0) (/ (+ w0 (+ w1 w2)) 2.0))))
      (set! y0 (- (+ PT (Math.floor (* 0.385 PH))) (Math.floor (/ INKM 2))))
      (Gfx.draw_text_px PM "第" (Math.floor x0) y0 255 232 150)
      (draw_int PM wave 1 (Math.floor (+ x0 w0)) y0 255 232 150)
      (Gfx.draw_text_px PM "波" (Math.floor (+ (+ x0 w0) w1)) y0 255 232 150)
    }))

;; 游戏结束浮层（点按屏幕重开）：宽 = 0.725×屏宽、四行按行距 RP 排，在游玩区居中
(define draw_game_over
  (lambda ()
    {
      (define bw 0)
      (define bh 0)
      (define bx 0)
      (define by 0)
      (define ad 0)
      (define ty 0)
      (set! ad (maxi (rint (twp PM "0")) 1))
      (set! bw (maxi (rint (* 0.725 SW)) (u 60)))
      (if (> bw (- SW (* 4 (u 4)))) (set! bw (- SW (* 4 (u 4)))) #f)
      (set! bh (+ (* 4 RP) (* 2 (u 6))))
      (set! bx (Math.floor (/ (- SW bw) 2)))
      (set! by (- (+ PT (Math.floor (/ PH 2))) (Math.floor (/ bh 2))))
      (if (< by PT) (set! by PT) #f)
      (Gfx.fill_rect bx by bw bh 12 14 30)
      (Gfx.draw_rect bx by bw bh 190 82 82)
      ;; 四行：标题 / 得分 / 最佳 / 提示（逐行居中、每行内按墨迹居中）
      (set! ty (+ (+ by (u 6)) (Math.floor (/ (- RP INKM) 2))))
      (Gfx.draw_text_px PM "游戏结束"
        (- (+ bx (Math.floor (/ bw 2))) (Math.floor (/ (twp PM "游戏结束") 2))) ty 255 120 110)
      (draw_pair "得分" score 150 200 245 240 244 250 bx bw by ad 1)
      (draw_pair "最佳" best 150 200 245 210 220 240 bx bw by ad 2)
      (Gfx.draw_text_px PM "点按屏幕重开"
        (- (+ bx (Math.floor (/ bw 2))) (Math.floor (/ (twp PM "点按屏幕重开") 2)))
        (+ (+ by (u 6)) (+ (* 3 RP) (Math.floor (/ (- RP INKM) 2)))) 200 214 235)
    }))

;; 浮层里的一行「标签 + 数字」：整行（标签+间隔+数字）水平居中
(define draw_pair
  (lambda (lbl v lr lg lb vr vg vb bx bw by ad row)
    {
      (define wl 0)
      (define wv 0)
      (define x0 0)
      (define ty 0)
      (define nd 0)
      (set! wl (twp PM lbl))
      (set! nd (ndigits v))
      (set! wv (* nd ad))
      (set! x0 (Math.floor (- (+ bx (Math.floor (/ bw 2))) (/ (+ wl (+ (u 4) wv)) 2))))
      (set! ty (+ (+ by (u 6)) (+ (* row RP) (Math.floor (/ (- RP INKM) 2)))))
      (Gfx.draw_text_px PM lbl x0 ty lr lg lb)
      (draw_int PM v 1 (+ (+ x0 wl) (u 4)) ty vr vg vb)
    }))

(define render
  (lambda ()
    {
      (define hy 0)
      (Gfx.fill_rect 0 PT SW PH 6 8 20)
      (draw_stars)
      (draw_asts)
      (draw_bullets)
      (draw_parts)
      (if (== over 1)
          #f
          (if (> invuln 0.0)
              (if (== (mod (Math.floor (/ invuln 0.08)) 2) 1)
                  (draw_ship)
                  #f)
              (draw_ship)))
      (draw_hud)
      (if (and (> banner_t 0.0) (== over 0)) (draw_banner) #f)
      (if (and (> hint_t 0.0) (== over 0))
          {
            (set! hy (- (- SH (* 3.0 K)) LHM))
            (Gfx.draw_text_px PM "拖动飞船 自动开火"
              (- (Math.floor (/ SW 2)) (Math.floor (/ (twp PM "拖动飞船 自动开火") 2)))
              (+ hy (Math.floor (/ (- LHM INKM) 2))) 96 118 156)
          }
          #f)
      (if (> flash 0.0)
          {
            (Gfx.draw_rect 0 PT SW PH 220 70 70)
            (Gfx.draw_rect (u 1) (+ PT (u 1)) (- SW (* 2 (u 1))) (- PH (* 2 (u 1))) 150 40 40)
          }
          #f)
      (if (== over 1) (draw_game_over) #f)
      (EX.draw_button)
      (Gfx.refresh)
    }))

;; ============================================================================
;; 输入：触屏拖动（电平采样，慢节奏 App 比边沿锁存稳）
;;   · 手指在哪儿，飞船就跟到哪儿——但**上抬 26px**，否则整艘船被指尖盖住；
;;   · 平滑跟随系数 0.42/拍（30fps 下约 4 拍到位）：既跟手又不抖；
;;   · 结局态下「松手再按」才重开（避免撞击那一下立刻重来）。
;; ============================================================================

;; ============================================================================
;; 自动驾驶（AI）—— 先保命，再尽量多打
;;
;; 每个候选点 (x, y) 算一个代价，取代价最小的作为本拍的目标位置：
;;   ① 威胁项 —— 对每颗陨石解一次"未来碰撞时间"：把飞船视作钉在候选点的静止圆，
;;      陨石按当前速度直线运动，求 |dx+vx·t| < R 与 |dy+vy·t| < R 同时成立的最早 t
;;      （R = 陨石半径 + 9）。t < 1.6s 就记代价，按平方增长；t < 0.4s 再加一笔硬罚。
;;      横掠型陨石（vy≈0）走同一条公式（y 轴区间退化），所以它也是被认真躲的。
;;   ② 瞄准项 —— 对"还来得及打"的陨石（1.2s < 到达候选高度的时间 < 4s），把弹幕柱
;;      对准它届时所在的列（±11px）就给一点负代价：弹幕柱对准了才打得掉。
;;   ③ 平滑项 —— 离飞船当前位置（x、y 都算）越远越贵一点，避免每拍横跳。
;;
;; **必须两维**：横掠型陨石会横扫整个 x 宽度，横着躲是躲不掉的（实测第一版 1D 版
;; 在 3 条命模式下 2 分钟就被横掠型连撞三次）—— 它只能靠**上下错开**躲。故候选点
;; 先试贴下方的常规高度，只有在常规高度"确实不安全"（最小代价仍偏高）时才追加两个
;; 更高高度再比一遍，避免每拍都做 63×N 的全量计算。
;;
;; 代价：常规情况 21 × ≤20 次判定（每次几次除法），实测单拍 +8~12k 条 VM 指令；
;;       被逼进垂直躲避时最多 63 × ≤20（≈+30k）。AI 是可选开关，手操时零开销。
;; ============================================================================

;; 候选点几何（AI_SY / AI_Y1 / AI_Y2 / AI_X0 / AI_STEP）与代价系数
;; （AI_CS1 / AI_CS2）全部是 **layout_init 现算的全局量**（本文件开头的「画面几何」一节），
;; 因为它们的基准值（206/172/138/14/14.6 px）本身就是 320×240 的版面比例。

;; 候选点 (cand, candy) 的代价（越小越安全/越利于输出）
;; 尺度约定：距离项用 AI_CS1/AI_CS2（= 设计系数 / K），于是代价与"设计 px"同一量纲；
;; 阈值（9/16/14/13/20 px）全部 ×K 换成屏幕 px；纯时间/比例项（uu/tw/wa）不缩放。
(define ai_cost
  (lambda (cand candy)
    {
      (define cost 0.0)
      (define j 0)
      (define rr 0.0)
      (define dx 0.0)
      (define dy 0.0)
      (define vx 0.0)
      (define vy 0.0)
      (define txa 0.0)
      (define txb 0.0)
      (define tya 0.0)
      (define tyb 0.0)
      (define t0 0.0)
      (define t1 0.0)
      (define tw 0.0)
      (define tc 0.0)
      (define tb 0.0)
      (define ta 0.0)
      (define xa 0.0)
      (define r2 0.0)
      (define v2 0.0)
      (define ts 0.0)
      (define qx 0.0)
      (define qy 0.0)
      (define dm 0.0)
      (define du 0.0)
      (define uu 0.0)
      (set! cost (* AI_CS1 (+ (Math.abs (- cand ship_x)) (Math.abs (- candy ship_y)))))
      ;; 粘性：离上一拍的目标越远略贵 —— 少在两块陨石之间来回横跳，把"在路上"的时间换成命中
      (set! cost (+ cost (* AI_CS2 (Math.abs (- cand ai_tx)))))
      (set! j 0)
      (while (< j nast) {
        (set! rr (+ (get_item arr j) (* 9.0 K)))
        (set! dx (- (get_item axx j) cand))
        (set! dy (- (get_item ayy j) candy))
        (set! vx (get_item avx j))
        (set! vy (get_item avy j))
        ;; x 轴：|dx + vx·t| < rr 的时间区间（无解时 txb 置 -1）
        (set! txa 0.0)
        (set! txb 999.0)
        (if (> vx 0.01)
            {
              (set! txa (/ (- (- 0.0 rr) dx) vx))
              (set! txb (/ (- rr dx) vx))
            }
            #f)
        (if (< vx -0.01)
            {
              (set! txa (/ (- rr dx) vx))
              (set! txb (/ (- (- 0.0 rr) dx) vx))
            }
            #f)
        (if (and (< (Math.abs vx) 0.01) (>= (Math.abs dx) rr)) (set! txb -1.0) #f)
        ;; y 轴同理
        (set! tya 0.0)
        (set! tyb 999.0)
        (if (> vy 0.01)
            {
              (set! tya (/ (- (- 0.0 rr) dy) vy))
              (set! tyb (/ (- rr dy) vy))
            }
            #f)
        (if (< vy -0.01)
            {
              (set! tya (/ (- rr dy) vy))
              (set! tyb (/ (- (- 0.0 rr) dy) vy))
            }
            #f)
        (if (and (< (Math.abs vy) 0.01) (>= (Math.abs dy) rr)) (set! tyb -1.0) #f)
        ;; 两轴区间求交 → 最早碰撞时刻
        (set! t0 0.0)
        (if (> txa t0) (set! t0 txa) #f)
        (if (> tya t0) (set! t0 tya) #f)
        (set! t1 999.0)
        (if (< txb t1) (set! t1 txb) #f)
        (if (< tyb t1) (set! t1 tyb) #f)
        ;; 近距罚（平滑）：0.9s 内"最近接近距离"小于安全圈 R2 = 半径+16 就开始扣分 ——
        ;; 光看"会不会撞"不够：擦着过去（余量 2px）也算安全，下一拍任何移动都可能撞上。
        (set! r2 (+ (get_item arr j) (* 16.0 K)))
        (set! v2 (+ (* vx vx) (* vy vy)))
        (set! ts 0.0)
        (if (> v2 0.0001)
            {
              (set! ts (/ (- 0.0 (+ (* dx vx) (* dy vy))) v2))
              (if (< ts 0.0) (set! ts 0.0) #f)
              (if (> ts 0.9) (set! ts 0.9) #f)
            }
            #f)
        (set! qx (+ dx (* vx ts)))
        (set! qy (+ dy (* vy ts)))
        (set! dm (Math.sqrt (+ (* qx qx) (* qy qy))))
        (if (< dm r2)
            {
              (set! uu (- 1.0 (/ dm r2)))
              (set! cost (+ cost (* 80.0 (* uu uu))))
              (set! cost (+ cost (/ (* 120.0 uu) (+ 0.4 ts))))
            }
            #f)
        ;; 硬罚：1.6s 窗口内确实会撞上，按平方增长；0.4s 内再加一笔
        (if (and (<= t0 t1) (< t0 1.0))
            {
              (set! tw (- 1.0 t0))
              (set! cost (+ cost (* 200.0 (* tw tw))))
            }
            #f)
        (if (and (<= t0 t1) (< t0 0.35)) (set! cost (+ cost 300.0)) #f)
        ;; 瞄准项（**进攻**）：把弹幕柱对准陨石"子弹飞到它那个高度时它会在的列"。
        ;; 提前量必须用**子弹飞行时间** tb = (飞船高度 − 陨石高度)/弹速 —— 老版本误用了
        ;; "陨石落到飞船高度的时间"，提前量大了 5~8 倍，AI 于是总在对着空气开火，看起来
        ;; 就是"远处有石头也不出击、只待原地躲"。
        ;; 价值随"它压到头顶还剩多久"上升（ta 越小越值钱）：一颗弹就能拆掉威胁，越近越急；
        ;; 远处也给足基础分，AI 才会主动跑过去打。
        (if (< (get_item ayy j) (- candy (* 14.0 K)))
            {
              (set! tb (/ (- candy (get_item ayy j)) ai_bv))
              (set! xa (+ (get_item axx j) (* vx tb)))
              (set! du (Math.abs (- xa cand)))
              (if (< du (* 13.0 K))
                  {
                    (set! ta (/ (- candy (get_item ayy j)) (if (> vy (* 20.0 K)) vy (* 20.0 K))))
                    (if (> ta 4.5) (set! ta 4.5) #f)
                    ;; 距离梯度：正对着最值钱，偏 13px 以上就不值钱
                    (set! cost (- cost (* (- 1.0 (/ du (* 13.0 K))) (/ 120.0 (+ 0.6 ta)))))
                  }
                  #f)
            }
            #f)
        (set! j (+ j 1))
      })
      cost
    }))

(define ai_think
  (lambda ()
    {
      (define ci 0)
      (define pass 0)
      (define cand 0.0)
      (define cy 0.0)
      (define cost 0.0)
      (define bestc 99999.0)
      (define bestx (* 0.5 SW))
      (define besty 0.0)
      (set! ai_bv (if (== bmode 1) (fbspd) (* 390.0 K)))
      (set! ci 0)
      (while (< ci 21) {
        (set! cand (+ AI_X0 (* ci AI_STEP)))
        (set! cost (+ (ai_cost cand AI_SY)
                      (* 0.8 (ai_cost (+ ship_x (* AI_STEPK (- cand ship_x))) 
                                      (+ ship_y (* AI_STEPK (- AI_SY ship_y)))))))
        (if (< cost bestc)
            {
              (set! bestc cost)
              (set! bestx cand)
              (set! besty AI_SY)
            }
            #f)
        (set! ci (+ ci 1))
      })
      ;; 常规高度"确实不安全"→ 再比两个更高的高度（躲横掠型陨石只能靠上下错开）
      (if (> bestc 25.0)
          {
            (set! pass 0)
            (while (< pass 2) {
              (set! cy (if (== pass 0) AI_Y1 AI_Y2))
              (set! ci 0)
              (while (< ci 21) {
                (set! cand (+ AI_X0 (* ci AI_STEP)))
                (set! cost (+ (ai_cost cand cy)
                              (* 0.8 (ai_cost (+ ship_x (* AI_STEPK (- cand ship_x)))
                                              (+ ship_y (* AI_STEPK (- cy ship_y)))))))
                (if (< cost bestc)
                    {
                      (set! bestc cost)
                      (set! bestx cand)
                      (set! besty cy)
                    }
                    #f)
                (set! ci (+ ci 1))
              })
              (set! pass (+ pass 1))
            })
          }
          #f)
      (set! ai_tx bestx)
      (set! ai_ty besty)
    }))

;; 按钮命中判定（帧缓冲像素坐标）
(define hit_rect
  (lambda (px py rx ry rw rh)
    (if (and (and (>= px rx) (< px (+ rx rw)))
             (and (>= py ry) (< py (+ ry rh))))
        1
        0)))

;; 切换弹幕强度（顺手把开火计时清零：切换后从"满间隔"起算，不会立刻喷一发）
(define toggle_barrage
  (lambda ()
    {
      (set! bmode (if (== bmode 1) 0 1))
      (set! fire_t 0)
    }))

;; 切换生命模式：切到哪一边都先把命数复位成 3（避免"三条命"接手时只剩 1 条）
(define toggle_mode
  (lambda ()
    {
      (set! immortal (if (== immortal 1) 0 1))
      (set! lives 3)
    }))

(define input
  (lambda ()
    {
      (define sm 0.42)
      (set! down (if (Touch.is_pressed) 1 0))
      (set! ui_tap (if (and (== down 1) (== prev_down 0)) 1 0))
      (set! ui_toggle 0)
      (if (== ui_tap 1)
          {
            (if (== (hit_rect (Touch.x) (Touch.y) AI_X AI_Y AI_W AI_H) 1) (set! ui_toggle 3) #f)
            (if (== (hit_rect (Touch.x) (Touch.y) BAR_X BAR_Y BAR_W BAR_H) 1) (set! ui_toggle 2) #f)
            (if (== (hit_rect (Touch.x) (Touch.y) TOG_X TOG_Y TOG_W TOG_H) 1) (set! ui_toggle 1) #f)
          }
          #f)
      ;; 目标：默认原地不动；手指在游玩区里则跟手（上抬 26px 设计 → ×K）
      (set! tgx ship_x)
      (set! tgy ship_y)
      (if (and (== down 1) (> (Touch.y) PT))
          {
            (set! tgo (Touch.x))
            (set! tgt (Touch.y))
            (set! tgx tgo)
            (set! tgy (- tgt (* 26.0 K)))
          }
          #f)
      ;; 手动接管：自动模式下在游玩区按下 → 立刻交还手动（HUD 按钮不算）
      (if (and (== ui_tap 1) (== ai_on 1) (> (Touch.y) PT)) (set! ai_on 0) #f)
      ;; AI 接管操船（自动驾驶时忽略触屏拖动，但 HUD 按钮照常可用）
      (if (== ai_on 1)
          {
            (ai_think)
            (set! tgx ai_tx)
            (set! tgy ai_ty)
          }
          #f)
      (if (< tgy SHIP_YMIN) (set! tgy SHIP_YMIN) #f)
      (if (> tgy SHIP_YMAX) (set! tgy SHIP_YMAX) #f)
      (set! sm (if (== ai_on 1) AI_STEPK 0.42))
      (set! ship_x (+ ship_x (* (- tgx ship_x) sm)))
      (set! ship_y (+ ship_y (* (- tgy ship_y) sm)))
      (if (< ship_x SHIP_XM) (set! ship_x SHIP_XM) #f)
      (if (> ship_x (- SW SHIP_XM)) (set! ship_x (- SW SHIP_XM)) #f)
      (if (< ship_y SHIP_YMIN) (set! ship_y SHIP_YMIN) #f)
      (if (> ship_y SHIP_YMAX) (set! ship_y SHIP_YMAX) #f)
    }))

;; ============================================================================
;; 主循环：一拍 = 采样输入 → 推进 → 整帧重绘
;; ============================================================================

(define tick
  (lambda ()
    {
      (EX.check)
      (set! tnow (System.timestamp))
      (set! dms (- tnow tlast))
      (set! tlast tnow)
      (if (< dms 0) (set! dms 0) #f)
      (if (> dms DT_MAX) (set! dms DT_MAX) #f)
      (set! dts (/ dms 1000.0))
      (set! gt (+ gt dms))

      (input)

      (if (== ui_toggle 1) (toggle_mode) #f)
      (if (== ui_toggle 2) (toggle_barrage) #f)
      (if (== ui_toggle 3) (set! ai_on (if (== ai_on 1) 0 1)) #f)

      (if (== over 1)
          {
            ;; 结局：松手后的一次按下 = 重开（落在模式按钮上的那一下只切模式）
            (if (and (== ui_tap 1) (== ui_toggle 0))
                (new_game)
                #f)
          }
          {
            (upd_stars)
            (upd_parts)
            (upd_bullets)
            (upd_asts)
            (if (== playing 1)
                {
                  (upd_fire)
                  (upd_waves)
                  (collide_bullets)
                }
                #f)
            (collide_ship)
            ;; 计时器（秒）
            (if (> invuln 0.0) (set! invuln (- invuln dts)) #f)
            (if (> flash 0.0) (set! flash (- flash dts)) #f)
            (if (> banner_t 0.0) (set! banner_t (- banner_t dts)) #f)
            (if (> hint_t 0.0) (set! hint_t (- hint_t dts)) #f)
          })

      (set! prev_down down)
      (if (> score best) (set! best score) #f)
      (render)
    }))

;; ============================================================================
;; 启动
;; ============================================================================

;; 从后台/设置页回来时再算一次版面（用户可能先去设置里改了字号），然后重绘。
;; 顺手把飞船夹回新的游玩区（分辨率/栏高变了，旧坐标可能落在区外）。
(define relayout
  (lambda ()
    {
      (layout_init)
      (if (< ship_x SHIP_XM) (set! ship_x SHIP_XM) #f)
      (if (> ship_x (- SW SHIP_XM)) (set! ship_x (- SW SHIP_XM)) #f)
      (if (< ship_y SHIP_YMIN) (set! ship_y SHIP_YMIN) #f)
      (if (> ship_y SHIP_YMAX) (set! ship_y SHIP_YMAX) #f)
      (render)
    }))

(reseed)
(layout_init)             ; 版面先算（含 (EX.set_bar_h …)：首帧就用缩放后的按钮几何）
(new_game)
(EX.install_with render)  ; 「留下」之后重绘以擦掉退出对话框残影
(EX.on_resume relayout)   ; 从后台/设置页回来：重算版面 + 重绘
(set! tlast (System.timestamp))
(tick)
(set! _timer (System.set_interval TICK_MS tick))
