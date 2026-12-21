;@id=dict
;@title=词典
;@version=2026-12-20
;; ============================================================================
;; 词典（Dict）—— 灵机应用程序 · 英汉词典（C 版 ui_dict.c 的灵机重实现）
;;
;; 功能与 C 版对齐：
;;   · 前缀检索（大小写不敏感）：输入 "ab" 列出词典里所有以 ab 开头的词条；
;;   · 候选表最多 64 条（与 C 版 UI_DICT_MATCH_MAX 一致），点选/回车进入详情；
;;   · 详情页（与 C 版同构）：正文第一行是词条（青色）、接着音标与释义，
;;     正文用宿主**大号**字模（其余界面用中号）；页脚「上一个 / 下一个」翻词条，
;;     支持按住连发；右上角「返回」回查询界面（硬 A/ESC 在本页同样是"上一层"）。
;;
;; 版面：**任意逻辑分辨率 / 任意字号**（2026-12-13 改造，见下方"版面"一节）。
;;   以 320×240 + 中号 12px 的实测版面为设计基准，全部几何由 (layout_init) 现算：
;;   K = min(W/320, H/240) 管厚度量（边距/间距/圆角/内衬），竖向行量跟字体行高，
;;   **顶栏、输入栏、键盘按钮高都 = round(1.6 × 中号行高)**，栏内文字与按钮一律
;;   按墨迹盒垂直居中；字号取宿主语义档位（中号 = 界面、大号 = 详情正文），
;;   文字宽度一律问宿主实测（换矢量字体后不能再用"半角 7 / 全角 12"估算）。
;;
;; 与 C 版的差异，以及为什么（三条都是被灵机的运行环境"逼"出来的取舍）：
;;
;;  1) **索引**：C 版把 CSV 全量扫描成 2.4MB 的二进制索引（ecdict.idx）再做二分。
;;     灵机侧做不到：本地库 (native Fs) 只给文本文件 API，二进制 .idx 无法可靠
;;     逐字节解析；13 万条索引项在 Scheme 堆里也要几十 MB。本实现改用**稀疏块
;;     索引**（约 500 项 / 60KB 堆，按 16KB 分块定向探测建立，不做全量扫描），
;;     查询仍是"索引定位块 → 块内精细定位 → 前缀顺序枚举"，只是块内定位改用
;;     十几次小窗口探测替代十几 KB 文本扫描（桌面实测单次查询 3~9ms）。细节与
;;     权衡见 app/lib/dict_index.scm 的头注释（数据层单独成模块，便于与 C 版/
;;     Python 真值逐条比对）。
;;
;;  2) **软键盘**：不复用 C 层 ui_softkbd.c，改为本文件内自绘的 QWERTY 键盘——
;;     26 字母 + 退格(DEL) + 输入(ENTER) + 空格(SPACE) + Shift，键帽是**分立的
;;     圆角矩形**（圆角半径 2 设计 px，外圈 1 设计 px 描边），键面字取中号档位
;;     （键窄/字大放不下时自动收小字号，(fit_kf) 逐档试算）。
;;     触屏语义：按下武装（键帽高亮）→ 在同一键上松手才生效，按住拖走可取消。
;;     Shift 是"粘滞一格"：打出一个大写字母后自动松开（手机键盘惯例）。
;;
;;  3) **候选表**：复用灵机侧已有的菜单控件组件 app/lib/menu_list.scm（高亮行、
;;     拖动滚动、滚动条、轻点选中），不再自己写一套列表。注意绘制顺序：菜单控件
;;     的视口边界是"半行"，滚动时它会画出视口上/下各一个半行，因此必须先画候选表、
;;     再用页眉/查询行/键盘底板把它们盖掉（见 draw_query 的注释）。
;;
;; 数据文件：dict/ecdict.csv（相对业务资源根；桌面/WASM 为
;;   $PLATFORM_ROOT_DIR/dict/ecdict.csv，掌机为 SD 卡 /dict/ecdict.csv）。
;;   词典目录里自带的 ecdict.idx 本实现不使用（原因见上），因此 CSV 更新后
;;   无需重建任何缓存。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数、无一元取负、无 let/map/
;;   append/apply、define 无过程简写、块内不 define、'() 是模块级静态槽（空表一律
;;   用 (cdr '(0)) 现造）、/ 与 mod 恒返回浮点（下标一律 Math.floor）、cond 子句
;;   只吃一个表达式。热路径上不做整串拼接（manual §3.4：整串拼接会制造大量短命
;;   对象），故"状态行 / 查询行"等文本只在取值变化时重建。
;; ============================================================================

(native Gfx)
(native Touch)
(native Key)
(native String)
(native Math)
(native System)
(native App)

(import EX "app/lib/exit.scm")         ; 硬 A/ESC → 全局退出确认框 + 右上角「退出」按钮
(import ML "app/lib/menu_list.scm")    ; 候选表控件（高亮/滚动/点选）
(import TXT "app/lib/chat_text.scm")   ; 硬换行 / 控制字符清理（折行宽度由本文件按像素实测）
(import TV "app/lib/text_view.scm")    ; 通用文本显示控件（显示/折行/滚动条/拖动/惯性）
(import DI "app/lib/dict_index.scm")   ; 词典数据层（稀疏索引 + 前缀查询 + 字段解析）

;; ============================================================================
;; 常量
;; ============================================================================

(define PFX_MAX 31)              ; 前缀长度上限（词典最长词条 31 字节）
(define REP_DELAY 380)           ; 按住翻词条：首次后的等待（ms）
(define REP_PERIOD 130)          ; 按住翻词条：随后的连发周期（ms）

;; ============================================================================
;; 版面：以 320x240 + 中号 12px 为**设计基准**，任意分辨率 / 任意字号相对现算
;;
;; 口径（与 doc/AGENTS.md 各 App 的分辨率适配条目一致）：
;;   · K = min(W/320, H/240) —— **厚度量**（边距/间距/圆角/内衬）的等比因子；
;;   · 竖向「行量」跟**字体行高**：顶栏、输入栏、键盘按钮高一律
;;     round(1.6 x 中号行高)，栏内文字与按钮一律**按墨迹盒垂直居中**；
;;   · 字号取宿主**语义档位**：(Gfx.font_role_px 1) 中号（界面）、
;;     (Gfx.font_role_px 2) 大号（详情正文）—— 320x240->12/16、480x360->18/24、
;;     480x480->18/24、640x480->24/32、960x720->36/48，用户可在设置页再调；
;;   · 文字一律 (Gfx.draw_text_px) 显式给字号，宽度问宿主实测
;;     ((Gfx.text_width_px))：换矢量字体后「半角 7 / 全角 12」的估算必然错位；
;;   · 下面每个量的**初值 = 320x240 + 中号 12px 下的现值**（退化情形——如
;;     (Gfx.width) 读不到——仍有一份可用版面）；(layout_init) 在启动与从后台
;;     恢复时按「画布尺寸 + 宿主字号」重算一遍。
;; ============================================================================

(define DW 320.0)                ; 设计基准宽
(define DH 240.0)                ; 设计基准高

(define PM 12)                   ; 中号字号（界面全局：页眉/查询行/候选表/键面/页脚）
(define PM_WANT 12)              ; 宿主给的中号字号（未降档时 = PM）
(define LH 15)                   ; 中号行高（候选表行高）
(define IH 11)                   ; 中号墨高（「中」的基线上高 + 下深）
(define GAPT 2)                  ; 中号字模「行顶 -> 墨迹」空隙（菜单控件居中补偿）
(define BODY_PX 16)              ; 详情正文（宿主大号档位）
(define BODY_LH 18)              ; 正文行高
(define BODY_IH 15)              ; 正文墨高
(define K 1.0)                   ; 设计 px -> 屏幕 px 的等比因子
(define EK 1.0)                  ; 退出/返回按钮的缩放比 = max(1, K)（exit.scm 的口径）
(define EXH 17)                  ; 右上角按钮高 = max(16EK, 中号行高 + 2EK)（镜像 exit.scm）

(define BAR_H 24)                ; 顶栏 = 输入栏 = 键盘按钮高 = round(1.6 x 中号行高)
(define HDR_H 24)                ; 页眉高（= BAR_H，沿用旧名）
(define QRY_Y 24)                ; 查询行顶
(define QRY_H 24)                ; 查询行高（= BAR_H）
(define LIST_Y 48)               ; 候选表顶（= 页眉 + 查询行）
(define LIST_H 75)               ; 候选表高（整行数 x LH）
(define PLATE_Y 123)             ; 键盘底板顶（= 候选表下沿）
(define KB_Y0 132)               ; 键盘首行顶
(define KB_H 24)                 ; 键高（= BAR_H；极端字号下才压缩）
(define KB_STEP 27)              ; 键行步进（= KB_H + 键间距）
(define KB_M 3)                  ; 键盘左右边距
(define KB_G 3)                  ; 键间距
(define KB_KF 12)                ; 键面字号（放不下时 < PM）
(define KB_KP 5)                 ; 键面文字左右内衬
(define KB_TP 4)                 ; 键盘块顶部留白（底板顶 -> 首行键顶）
(define KB_BM 3)                 ; 键盘块底部留白（末行键底 -> 屏底）
(define DET_Y 26)                ; 详情正文起点（BAR_H + 2K）
(define DET_LINES 10)            ; 详情一屏行数
(define DET_FOOT_Y 216)          ; 详情页脚顶（= SH - BAR_H）
(define DET_BTN_H 16)            ; 页脚按钮高
(define DET_BTN_W 62)            ; 页脚按钮宽
(define DET_BTN_Y 220)           ; 页脚按钮顶（页脚内垂直居中）
(define DET_TP 4)                ; 页脚按钮上下内衬
(define FOOT_L_X 4)              ; 「上一个」左边
(define FOOT_R_X 254)            ; 「下一个」左边
(define BACK_W 36)               ; 详情页右上角「返回」按钮（与宿主退出按钮同尺寸）
(define BACK_H 17)
(define BACK_X 280)
(define BACK_Y 3)
(define TXT_X 4)                 ; 页眉标题左缘
(define STS_X 60)                ; 页眉状态文字左缘
(define STS_MAXW 220)            ; 页眉状态文字可用宽（到「退出」按钮左缘为止）
(define EXL 270)                 ; 右上角「退出」按钮的左缘（app/lib/exit.scm 的公式镜像）
(define QRY_X 6)                 ; 查询行文字左缘
(define DET_TX 6)                ; 正文左缘
(define DET_MAXW 308)            ; 正文可用像素宽

;; 键的动作码：>= 32 是"上屏这个字符码"，其余是功能键
(define K_SHIFT 1001)
(define K_DEL 1002)
(define K_SPACE 1003)
(define K_ENTER 1004)

;; 配色（深色主题，与便签/文件管理器同一色系）
(define C_BG_R 16)   (define C_BG_G 19)   (define C_BG_B 25)
(define C_HDR_R 30)  (define C_HDR_G 38)  (define C_HDR_B 52)
(define C_TXT_R 225) (define C_TXT_G 231) (define C_TXT_B 241)
(define C_DIM_R 140) (define C_DIM_G 150) (define C_DIM_B 166)
(define C_KEY_R 46)  (define C_KEY_G 55)  (define C_KEY_B 74)    ; 键帽底色
(define C_EDG_R 86)  (define C_EDG_G 97)  (define C_EDG_B 124)   ; 键帽描边
(define C_KON_R 96)  (define C_KON_G 132) (define C_KON_B 196)   ; 按下/Shift 亮态
(define C_QRY_R 255) (define C_QRY_G 226) (define C_QRY_B 74)    ; 查询前缀（黄）
(define C_WRD_R 120) (define C_WRD_G 200) (define C_WRD_B 255)   ; 词条（青）

;; ============================================================================
;; 状态
;; ============================================================================

(define SW 320)
(define SH 240)
(define matches (cdr '(0)))      ; 当前候选：(词条 记录偏移)
(define pfx "")                  ; 查询前缀（原样大小写）
(define qline "_")               ; 查询行显示文本（前缀 + 光标）
(define status "")               ; 页眉状态（候选数/提示）
(define shift 0)                 ; Shift 粘滞状态
(define page 0)                  ; 0=查询 1=详情 2=错误
(define err_line1 "")
(define err_line2 "")
(define dirty 1)                 ; 需要重绘
(define ts 0)                    ; 定时器编号
(define keys (cdr '(0)))         ; 键表：(标签 动作 x y w h)
(define armed -1)                ; 触屏按下时武装的键下标（-1 无）

;; 详情页状态
(define d_word "")
(define d_phon "")
(define d_def "")
(define d_lines (cdr '(0)))      ; 折行后的正文行（第 0 行是音标）
(define d_records (cdr '(0)))    ; 带颜色的行记录（喂给通用文本控件）
(define d_view (TV.new))         ; 详情正文的通用文本显示控件
(TV.set_auto_bottom d_view #f)
(TV.set_scrollbar d_view #t)
(TV.set_scrollbar_colors d_view 34 40 52 96 116 148)
(TV.set_scrollbar_border d_view #f 0 0 0)
(TV.set_scrollbar_style d_view #f 0 8)
(TV.set_wrap_mode d_view 0)
(define d_scroll 0)
(define d_idx 0)                 ; 当前词条在候选表中的下标
(define d_prev 0)                ; 详情页触屏上一拍是否按住
(define d_last 0)                ; 上一拍触点 y
(define d_y0 0)                  ; 本次按下的起始 y（轻点判定）
(define d_moved 0)               ; 本次按住期间累计位移
(define d_btn 0)                 ; 按住中的按钮：0 无 / 1 上一个 / 2 下一个 / 3 返回
(define d_rep_at 0)              ; 下一次连发时刻（ms）

;; ============================================================================
;; 小工具（只放界面侧用得上的；数据层在 app/lib/dict_index.scm）
;; ============================================================================

(define new_list (lambda () (cdr '(0))))
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
;; 设计 px -> 屏幕 px（**厚度量**：边距/间距/圆角/内衬）
(define ksc (lambda (n) (Math.round (* (* 1.0 n) K))))

;; ---- 宿主字模度量（一律现问宿主，不假设字模种类）----------------------
;; 行高/基线来自 (Gfx.font_info_px px) -> (半角步进 全角步进 行高 基线)；
;; 墨高与「行顶 -> 墨迹」空隙来自 (Gfx.glyph_metrics id 20013)（20013 = U+4E2D「中」）：
;;   墨高 = 基线上高 + 下深；空隙 = 基线 - 基线上高。
;; 空隙是给菜单控件（menu_list）做垂直居中补偿用的：它算出的 ty 是**行框顶**，
;; 而 (Gfx.draw_text) 的 y 是**墨迹顶**（内部会减掉同样的空隙），两边对齐后
;; 整列文字的墨迹才落在行框中线上。
(define fpx (lambda (px) (+ 512 px)))   ; 显式像素字号的 font id（GFX_FONT_PX）
(define font_lh
  (lambda (px)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (get_item fi 2)) (+ px 3))))
(define font_ink
  (lambda (px)
    (define gm (Gfx.glyph_metrics (fpx px) 20013))
    (if (list? gm) (max2 1 (+ (get_item gm 1) (get_item gm 2))) px)))
(define font_gap
  (lambda (px)
    (define fi (Gfx.font_info_px px))
    (define gm (Gfx.glyph_metrics (fpx px) 20013))
    (define g 0.0)
    (if (if (list? fi) (list? gm) #f)
        (set! g (- (get_item fi 3) (get_item gm 1)))
        #f)
    (if (< g 0.0) (set! g 0.0) #f)
    (Math.round g)))
(define font_half
  (lambda (px)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (get_item fi 0)) 7)))
(define font_full
  (lambda (px)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (get_item fi 1)) 12)))

;; 在 [y, y+h) 里按**墨迹盒**垂直居中：返回 (Gfx.draw_text_px) 的 y（= 墨迹顶）。
;; 按行框居中会整体偏上（CJK 行框含降部留白）。
(define vtop (lambda (px y h) (+ y (Math.floor (/ (- h (font_ink px)) 2)))))

;; 以 (cx,cy) 为**中心**画一行字（墨迹盒垂直居中 + 水平居中）；宽了就贴左缘。
(define ctext
  (lambda (px s cx cy r g b)
    (define w (Gfx.text_width_px px s))
    (Gfx.draw_text_px px s (- cx (Math.floor (/ w 2)))
                       (- cy (Math.floor (/ (font_ink px) 2))) r g b)
    #t))

;; 按像素宽裁字（放得下原样返回，放不下以 … 收尾）：给「状态」这类可裁的文本用。
;; 极端字号下（如 320x240 + 中号 24px）状态文字会顶到右上角的「退出」按钮上。
(define clip_px
  (lambda (px s maxw)
    (define n (String.length s))
    (define i 0)
    (define w 0.0)
    (define cw 0.0)
    (define cut -1)
    (if (<= (Gfx.text_width_px px s) maxw)
        s
        {
          (while (and (< i n) (< cut 0)) {
            (set! cw (* 1.0 (Gfx.text_width_px px (String.charAt s i))))
            (if (> (+ w cw) maxw) (set! cut i) #t)
            (set! w (+ w cw))
            (set! i (+ i 1))
          })
          (if (< cut 1) "" (String.concat (String.slice s 0 cut) "…"))
        })))

;; 候选表控件（menu_list）注入的文本度量：字符串宽 / 单字宽（都问宿主实测）
(define mtxt (lambda (s) (Gfx.text_width_px PM s)))
(define mchr (lambda (cp) (Gfx.text_width_px PM (String.fromCharCode cp))))

;; 把 src 的全部元素追加到 dst 尾部（dst 被原地 push）
(define push_all
  (lambda (dst src)
    (define n (length src))
    (define i 0)
    (while (< i n) {
      (push dst (get_item src i))
      (set! i (+ i 1))
    })
    dst))

;; ---- 释义折行 ------------------------------------------------------------
;; 复用 chat_text 的硬换行(TXT.hard_lines) 与控制字符清理(TXT.clean)，只把"软折行"
;; 自己写一遍：TXT.wrap_lines 严格按半角单位切断，会出现"上一行以（喂 结尾、下一行只剩
;; 一个 )"的孤字行（本词典释义里很常见）。这里按**像素宽**折行：对每个字符问宿主实测
;; 字宽（不用「半角 n 个单位」的估算，矢量字体下必错），且**不在收尾标点前断行**
;; （右括号/右引号/句读等），允许该行略微超宽。

(define is_tail
  (lambda (c)
    (cond ((== c 41) #t)     ; )
          ((== c 93) #t)     ; ]
          ((== c 125) #t)    ; }
          ((== c 44) #t)     ; ,
          ((== c 46) #t)     ; .
          ((== c 59) #t)     ; ;
          ((== c 58) #t)     ; :
          ((== c 33) #t)     ; !
          ((== c 63) #t)     ; ?
          ((== c 12289) #t)  ; 、
          ((== c 12290) #t)  ; 。
          ((== c 65292) #t)  ; ，
          ((== c 65294) #t)  ; ．
          ((== c 65307) #t)  ; ；
          ((== c 65306) #t)  ; ：
          ((== c 65281) #t)  ; ！
          ((== c 65311) #t)  ; ？
          ((== c 65289) #t)  ; ）
          ((== c 12301) #t)  ; 」
          ((== c 12299) #t)  ; 〉
          ((== c 12309) #t)  ; 】
          ((== c 8250) #t)   ; ›
          ((== c 8217) #t)   ; ’
          ((== c 8221) #t)   ; ”
          (else #f))))

(define wrap_para
  (lambda (line maxw out)
    (define n (String.length line))
    (define i 0)
    (define u 0.0)
    (define start 0)
    (define c 0)
    (define w 0.0)
    (define g "")
    (while (< i n) {
      (set! g (String.charAt line i))   ; 注意：charAt 是（串 下标），charCodeAt 是（下标 串）
      (set! c (String.charCodeAt i line))
      (set! w (* 1.0 (Gfx.text_width_px BODY_PX g)))
      ;; 严格保证行长不超过 maxw：收尾标点超宽时也在标点前断行（旧版为避头点
      ;; 放行 is_tail 会让该行实际超出版心宽，文字溢出到右侧外面）
      (if (and (> (+ u w) maxw) (> i start))
          {
            (push out (String.slice line start i))
            (set! start i)
            (set! u 0.0)
          }
          #f)
      (set! u (+ u w))
      (set! i (+ i 1))
    })
    (if (< start n) (push out (String.slice line start n)) #f)
    (if (== n 0) (push out "") #f)
    out))

(define wrap_text
  (lambda (s maxw)
    (define hs (TXT.hard_lines s))
    (define n (length hs))
    (define i 0)
    (define out (new_list))
    (if (< maxw 1) (set! maxw 1) #f)
    (while (< i n) {
      (set! out (wrap_para (TXT.clean (get_item hs i)) maxw out))
      (set! i (+ i 1))
    })
    out))

;; ---- 音标转写 ------------------------------------------------------------
;; 12px 字模只有 ASCII + CJK，本词典音标用到的 18 个 IPA 字符全都没有字形，
;; 直接画会满屏 '?'。这里按"传统词典的 ASCII 音标"习惯做一次显示层转写
;; （只影响显示，不动数据；θ 字模里有，走 else 分支原样保留）。

(define ipa_map
  (lambda (c)
    (cond ((== c 618) "i")      ; ɪ
          ((== c 712) "'")      ; ˈ 主重音
          ((== c 716) ",")      ; ˌ 次重音
          ((== c 720) ":")      ; ː 长音
          ((== c 601) "e")      ; ə
          ((== c 604) "e:")     ; ɜ
          ((== c 603) "e")      ; ɛ
          ((== c 650) "u")      ; ʊ
          ((== c 652) "u")      ; ʌ
          ((== c 596) "o")      ; ɔ
          ((== c 594) "o")      ; ɒ
          ((== c 593) "a")      ; ɑ
          ((== c 230) "a")      ; æ
          ((== c 643) "sh")     ; ʃ
          ((== c 658) "zh")     ; ʒ
          ((== c 331) "ng")     ; ŋ
          ((== c 240) "dh")     ; ð
          (else (String.fromCharCode c)))))

(define ipa_ascii
  (lambda (s)
    (define n (String.length s))
    (define i 0)
    (define c 0)
    (define out "")
    (while (< i n) {
      (set! c (String.charCodeAt i s))
      (if (< c 128)
          (set! out (String.concat out (String.charAt s i)))
          (set! out (String.concat out (ipa_map c))))
      (set! i (+ i 1))
    })
    out))

;; ============================================================================
;; 候选表：查询 + 重建菜单控件
;; ============================================================================

(define rebuild
  (lambda ()
    (define rows (new_list))
    (define n 0)
    (define i 0)
    (set! matches (DI.query pfx))
    (set! n (length matches))
    (if (== n 0)
        (if (== (String.length pfx) 0)
            (set! status "输入字母检索")
            (set! status "无匹配词条"))
        (if (>= n (DI.match_max))
            (set! status (String.concat (String.atom_to_string n) "+ 条"))
            (set! status (String.concat (String.atom_to_string n) " 条"))))
    ;; 候选表控件：有匹配给候选行，否则给一行提示（复用同一套绘制与高亮）
    (if (== n 0)
        {
          (push rows (ML.item (if (== (String.length pfx) 0)
                                  "（输入前缀以检索）"
                                  "（无匹配词条）")
                              150 158 172 0 0 150 158 172))
          (ML.reset rows LH)
        }
        {
          (set! i 0)
          (while (< i n) {
            (push rows (ML.item (get_item (get_item matches i) 0)
                                205 214 230 0 0 255 255 255))
            (set! i (+ i 1))
          })
          (ML.reset rows LH)
        })
    ;; 诊断行（浏览器探针据此验证检索结果，不必去认帧缓冲里的字）
    (display "[dict] query pfx=") (display pfx)
    (display " n=") (display n)
    (display " status=") (display status)
    (newline)
    (set! dirty 1)
    #t))

;; ============================================================================
;; 详情：取字段 → 折行 → 展示
;; ============================================================================

(define sync_dict_view
  (lambda ()
    (TV.set_geom d_view DET_TX DET_Y DET_MAXW (max2 1 (- DET_FOOT_Y DET_Y)))
    (TV.set_font d_view BODY_PX BODY_LH)
    (TV.set_text_dy d_view (max2 0 (Math.floor (/ (- BODY_LH BODY_IH) 2))))
    (TV.set_scrollbar_geom d_view -1 (max2 2 (ksc 2)))
    (TV.set_scrollbar_style d_view #f 0 (max2 8 (ksc 8)))
    #t))

(define build_detail
  (lambda ()
    (define ph "")
    (define i 0)
    (define ln "")
    (set! d_lines (new_list))
    ;; 与 C 版一致：正文第一行是**词条**（青色），接着音标（暗色）、一个空行、释义正文
    (push d_lines d_word)
    (if (> (String.length d_phon) 0)
        (set! ph (String.concat "/" (String.concat (ipa_ascii d_phon) "/")))
        (set! ph ""))
    (push d_lines ph)
    (push d_lines "")
    (push_all d_lines (wrap_text d_def DET_MAXW))
    ;; 转成带颜色行表（词条青色 / 音标暗色 / 释义正文常规色）
    (set! d_records (new_list))
    (while (< i (length d_lines)) {
      (set! ln (get_item d_lines i))
      (if (== i 0)
          (push d_records (TV.make_line ln C_WRD_R C_WRD_G C_WRD_B))
          (if (== i 1)
              (push d_records (TV.make_line ln C_DIM_R C_DIM_G C_DIM_B))
              (push d_records (TV.make_line ln C_TXT_R C_TXT_G C_TXT_B))))
      (set! i (+ i 1))
    })
    (sync_dict_view)
    (TV.set_lines d_view d_records)
    #t))

;; 打开展示候选表第 idx 条
(define open_detail
  (lambda (idx)
    (define e #null)
    (define flds #null)
    (set! d_idx idx)
    (set! e (get_item matches idx))
    (set! flds (DI.entry (get_item e 1)))
    (if (null? flds)
        {
          (set! d_word (get_item e 0))
          (set! d_phon "")
          (set! d_def "（读取该词条失败）")
        }
        {
          (set! d_word (get_item flds 0))
          (set! d_phon (get_item flds 1))
          (set! d_def (get_item flds 2))
          (if (== (String.length d_word) 0) (set! d_word (get_item e 0)) #f)
        })
    (set! d_scroll 0)
    ;; 注意：**不要**在这里重置 d_prev / d_btn —— 它们是"本次触屏手势"的状态，
    ;; 而按住翻词条时每一步都会走到这里（重置会让连发退化成每个节拍一次，
    ;; 且按住高亮会闪掉）。
    (build_detail)
    (TV.scroll_home d_view)
    (set! page 1)
    (set! dirty 1)
    ;; 诊断行（浏览器探针据此验证详情页与折行，不必去认帧缓冲里的字）
    (display "[dict] detail idx=") (display d_idx)
    (display " word=") (display d_word)
    (display " lines=") (display (length d_lines))
    (newline)
    ;; 详情页右上角是「返回」：撤掉宿主登记的退出按钮热区，否则点它会变成退出请求
    (App.set_exit_button 0 0 0 0)
    #t))

;; 详情页翻词条（dir=-1 上一个 / 1 下一个，端点钳制）
(define detail_step
  (lambda (dir)
    (define n (length matches))
    (define k (+ d_idx dir))
    (if (>= k 0)
        (if (< k n) (open_detail k) #f)
        #f)))

;; 详情页滚动（像素；由通用文本控件维护滚动位置/钳制/惯性）
(define detail_scroll_by
  (lambda (px)
    (sync_dict_view)
    (TV.scroll_by d_view px)
    (set! dirty 1)
    #t))

;; ============================================================================
;; 键盘：QWERTY，分立圆角矩形键帽（半径 2px），12px 抗锯齿字模
;;
;; 键表项 = (标签 动作 x y w h)。动作 >= 32 表示"上屏该字符码"，否则是功能键码。
;; 每行按"权重"分配宽度：先求单位宽，再取整，最后整行居中。
;; ============================================================================

(define add_row
  (lambda (labels actions weights y)
    (define n (length labels))
    (define i 0)
    (define sw 0)
    (define avail 0)
    (define unit 0.0)
    (define w 0)
    (define tw 0)
    (define x 0.0)
    (while (< i n) {
      (set! sw (+ sw (get_item weights i)))
      (set! i (+ i 1))
    })
    (set! avail (- (- SW (* 2 KB_M)) (* (- n 1) KB_G)))
    (set! unit (/ avail sw))
    (set! i 0)
    (while (< i n) {
      (set! tw (+ tw (Math.floor (* unit (get_item weights i)))))
      (set! i (+ i 1))
    })
    (set! x (+ KB_M (Math.floor (/ (- avail tw) 2))))
    (set! i 0)
    (while (< i n) {
      (set! w (Math.floor (* unit (get_item weights i))))
      (push keys (cons (get_item labels i)
                       (cons (get_item actions i)
                             (cons x (cons y (cons w (cons KB_H (new_list))))))))
      (set! x (+ x w))
      (set! x (+ x KB_G))
      (set! i (+ i 1))
    })
    #t))

(define build_keys
  (lambda ()
    (set! keys (new_list))
    ;; 第 1 行：q w e r t y u i o p
    (add_row '("Q" "W" "E" "R" "T" "Y" "U" "I" "O" "P")
             '(113 119 101 114 116 121 117 105 111 112)
             '(1 1 1 1 1 1 1 1 1 1) KB_Y0)
    ;; 第 2 行：a s d f g h j k l
    (add_row '("A" "S" "D" "F" "G" "H" "J" "K" "L")
             '(97 115 100 102 103 104 106 107 108)
             '(1 1 1 1 1 1 1 1 1) (+ KB_Y0 KB_STEP))
    ;; 第 3 行：SHIFT z x c v b n m DEL
    (add_row '("SHIFT" "Z" "X" "C" "V" "B" "N" "M" "DEL")
             '(1001 122 120 99 118 98 110 109 1002)
             '(1.6 1 1 1 1 1 1 1 1.6) (+ KB_Y0 (* 2 KB_STEP)))
    ;; 第 4 行：SPACE ENTER
    (add_row '("SPACE" "ENTER")
             '(1003 1004)
             '(4 2.2) (+ KB_Y0 (* 3 KB_STEP)))
    #t))

;; 键面标签在当前字号下是否都放得下（键宽 − 两侧内衬）
(define kf_fits
  (lambda ()
    (define n (length keys))
    (define i 0)
    (define ok 1)
    (define k #null)
    (define room 0)
    (while (and (< i n) (== ok 1)) {
      (set! k (get_item keys i))
      (set! room (- (get_item k 4) (* 2 KB_KP)))
      (if (> (Gfx.text_width_px KB_KF (get_item k 0)) room) (set! ok 0) #f)
      (set! i (+ i 1))
    })
    ok))

;; 键面字号：默认中号；键高装不下一行字、或标签宽超键宽，就逐档收小，
;; 下限 8px（字体系统的 FONT_SCALE_MIN_PX）。正常字号/分辨率下 KB_KF = PM。
(define fit_kf
  (lambda ()
    (define vp (max2 1 (ksc 2)))     ; 键面文字上下最小留白
    (set! KB_KF PM)
    (while (and (> KB_KF 8) (> (font_lh KB_KF) (- KB_H (* 2 vp))))
      (set! KB_KF (- KB_KF 1)))
    (while (and (> KB_KF 8) (== (kf_fits) 0))
      (set! KB_KF (- KB_KF 1)))
    #t))

;; 屏幕坐标 → 键下标（不在任何键上返回 -1）
(define kb_hit
  (lambda (px py)
    (define n (length keys))
    (define i 0)
    (define k #null)
    (define r -1)
    (while (< i n) {
      (set! k (get_item keys i))
      (if (and (>= px (get_item k 2)) (< px (+ (get_item k 2) (get_item k 4))))
          (if (and (>= py (get_item k 3)) (< py (+ (get_item k 3) (get_item k 5))))
              (if (< r 0) (set! r i) #f)
              #f)
          #f)
      (set! i (+ i 1))
    })
    r))

;; 编辑：上屏一个字符码（Shift 生效时转大写，并在打完一格后自动松开）
(define insert_ch
  (lambda (code)
    (define c code)
    (if (== shift 1)
        (if (and (>= code 97) (<= code 122)) (set! c (- code 32)) #f)
        #f)
    (if (< (String.length pfx) PFX_MAX) {
      (set! pfx (String.concat pfx (String.fromCharCode c)))
      (set! qline (String.concat pfx "_"))
      (set! shift 0)
      (rebuild)
    } #f)
    #t))

(define do_del
  (lambda ()
    (if (> (String.length pfx) 0) {
      (set! pfx (String.slice pfx 0 (- (String.length pfx) 1)))
      (set! qline (String.concat pfx "_"))
      (rebuild)
    } #f)
    #t))

;; 回车：打开当前选中的候选词条
(define open_selected
  (lambda ()
    (define n (length matches))
    (define k 0)
    (if (> n 0) {
      (set! k (ML.sel_of))
      (if (>= k n) (set! k (- n 1)) #f)
      (if (>= k 0) (open_detail k) #f)
    } #f)
    #t))

;; 键动作分发
(define activate
  (lambda (i)
    (define k (get_item keys i))
    (define a (get_item k 1))
    (if (== a K_SHIFT)
        { (set! shift (if (== shift 0) 1 0))
          (set! dirty 1) }
        (if (== a K_DEL) (do_del)
            (if (== a K_SPACE) (insert_ch 32)
                (if (== a K_ENTER) (open_selected)
                    (insert_ch a)))))
    #t))

;; ============================================================================
;; 绘制
;; ============================================================================

(define draw_header
  (lambda (title)
    (Gfx.fill_rect 0 0 SW HDR_H C_HDR_R C_HDR_G C_HDR_B)
    ;; 栏内文字按**墨迹盒**垂直居中（见 vtop）；左缘 4 设计 px
    (Gfx.draw_text_px PM title TXT_X (vtop PM 0 HDR_H) C_TXT_R C_TXT_G C_TXT_B)
    #t))

;; 一个键帽：外圈 1px 描边 + 内凹圆角矩形（圆角半径 2 设计 px；"分立圆角矩形"的要求）
;; 键面字取 (KB_KF)（中号档位，放不下时由 (fit_kf) 收小），墨迹盒居中于键帽。
(define draw_key
  (lambda (k on)
    (define x (get_item k 2))
    (define y (get_item k 3))
    (define w (get_item k 4))
    (define h (get_item k 5))
    (define rr (max2 1 (ksc 2)))
    (define e (max2 1 (ksc 1)))
    (define fr C_KEY_R)
    (define fg C_KEY_G)
    (define fb C_KEY_B)
    (if (== on 1) {
      (set! fr C_KON_R)
      (set! fg C_KON_G)
      (set! fb C_KON_B)
    } #f)
    (Gfx.rounded_rect x y w h rr rr rr rr C_EDG_R C_EDG_G C_EDG_B 1)
    (Gfx.rounded_rect (+ x e) (+ y e) (- w (* 2 e)) (- h (* 2 e)) rr rr rr rr fr fg fb 1)
    (ctext KB_KF (get_item k 0) (+ x (Math.floor (/ w 2))) (+ y (Math.floor (/ h 2)))
           C_TXT_R C_TXT_G C_TXT_B)
    #t))

(define draw_kb
  (lambda ()
    (define n (length keys))
    (define i 0)
    (define k #null)
    (define a 0)
    (define on 0)
    ;; 键盘底板：从候选表下沿铺到屏底（与候选区分色，并盖掉候选表下边界的半行）
    (Gfx.fill_rect 0 PLATE_Y SW (- SH PLATE_Y) 20 23 30)
    (while (< i n) {
      (set! k (get_item keys i))
      (set! a (get_item k 1))
      (set! on 0)
      (if (== i armed) (set! on 1) #f)
      (if (and (== a K_SHIFT) (== shift 1)) (set! on 1) #f)
      (draw_key k on)
      (set! i (+ i 1))
    })
    #t))

(define draw_query
  (lambda ()
    (Gfx.fill_rect 0 0 SW SH C_BG_R C_BG_G C_BG_B)
    ;; 候选表控件用**进程级字模**（(Gfx.draw_text)）绘制：先切到中号 px 字模，
    ;; 与 (layout_init) 喂给 (ML.metrics) 的度量同源。
    (Gfx.set_font (fpx PM))
    ;; 绘制顺序即叠加顺序（图形层没有裁剪矩形）：候选表控件的视口边界是"半行"，
    ;; 滚动时它会画出视口上/下各一个半行，因此必须先画候选表，再用页眉、查询行、
    ;; 键盘底板把它们盖掉（menu_list 的约定：「边界上的半行由调用方随后覆盖绘制」）。
    (ML.draw)
    (draw_header "电子词典")
    (Gfx.draw_text_px PM (clip_px PM status STS_MAXW) STS_X (vtop PM 0 HDR_H)
                      C_DIM_R C_DIM_G C_DIM_B)
    ;; 查询行（前缀 + 光标）
    (Gfx.fill_rect 0 QRY_Y SW QRY_H 22 26 34)
    (Gfx.draw_text_px PM qline QRY_X (vtop PM QRY_Y QRY_H) C_QRY_R C_QRY_G C_QRY_B)
    ;; 软键盘（内部先铺底板，盖掉候选表下边界的半行）
    (draw_kb)
    (EX.draw_button)
    ;; 撤掉宿主登记的「退出」热区：本 App 每拍 33ms，(EX.check) 自己的电平判定足够
    ;; 可靠（宿主热区是给星历那种 1000ms/拍的慢 App 准备的）。留着它会有一个坑：
    ;; 从详情页点右上角「返回」时，宿主是在**触摸 UP 沿（带去抖，晚几帧）**才做热区
    ;; 命中判定的，而那时我们已回到查询页并重新登记了热区，于是同一次点按被误判成
    ;; "退出"→ 弹全局确认框。清掉热区后，退出按钮仍由 (EX.check) 正常处理。
    (App.set_exit_button 0 0 0 0)
    (Gfx.refresh)
    #t))

;; 详情页右上角「返回」按钮（回词条查询界面）：与宿主退出按钮同尺寸同位置，
;; 但语义是"上一层"，故不用 (EX.draw_button)——那枚按钮会把点按变成**退出请求**。
;; 几何（位置/宽/高）由 (layout_init) 现算，并在**页眉内垂直居中**。
(define draw_back_btn
  (lambda ()
    (define rr (max2 1 (ksc 2)))
    (if (== d_btn 3)
        (Gfx.rounded_rect BACK_X BACK_Y BACK_W BACK_H rr rr rr rr C_KON_R C_KON_G C_KON_B 1)
        (Gfx.rounded_rect BACK_X BACK_Y BACK_W BACK_H rr rr rr rr C_KEY_R C_KEY_G C_KEY_B 1))
    (ctext PM "返回" (+ BACK_X (Math.floor (/ BACK_W 2)))
           (+ BACK_Y (Math.floor (/ BACK_H 2)))
           C_TXT_R C_TXT_G C_TXT_B)
    #t))

;; 页脚按钮：**无边框**的圆角矩形，按住时换底色（连发期间持续高亮）。bx 是左缘。
(define draw_foot_btn
  (lambda (id label bx)
    (define rr (max2 1 (ksc 2)))
    (if (== d_btn id)
        (Gfx.rounded_rect bx DET_BTN_Y DET_BTN_W DET_BTN_H rr rr rr rr C_KON_R C_KON_G C_KON_B 1)
        (Gfx.rounded_rect bx DET_BTN_Y DET_BTN_W DET_BTN_H rr rr rr rr C_KEY_R C_KEY_G C_KEY_B 1))
    (ctext PM label (+ bx (Math.floor (/ DET_BTN_W 2)))
           (+ DET_BTN_Y (Math.floor (/ DET_BTN_H 2)))
           C_TXT_R C_TXT_G C_TXT_B)
    #t))

(define draw_detail
  (lambda ()
    (define idx_txt "")
    (Gfx.fill_rect 0 0 SW SH C_BG_R C_BG_G C_BG_B)
    ;; 页眉、页脚、按钮用中号档位；正文（含词条）用大号档位
    (draw_header "电子词典")
    (draw_back_btn)
    (sync_dict_view)
    (TV.draw d_view)
    ;; 页脚：上一个 / 序号 / 下一个（页脚 = 底栏，高 = 1.6 x 中号行高）
    (Gfx.fill_rect 0 DET_FOOT_Y SW (- SH DET_FOOT_Y) 24 28 38)
    (draw_foot_btn 1 "上一个" FOOT_L_X)
    (draw_foot_btn 2 "下一个" FOOT_R_X)
    (set! idx_txt (String.concat (String.atom_to_string (+ d_idx 1))
                                 (String.concat "/" (String.atom_to_string (length matches)))))
    (ctext PM idx_txt (Math.floor (/ SW 2))
           (+ DET_FOOT_Y (Math.floor (/ (- SH DET_FOOT_Y) 2)))
           C_DIM_R C_DIM_G C_DIM_B)
    (Gfx.refresh)
    #t))

(define draw_error
  (lambda ()
    (define cy (Math.floor (/ SH 2)))
    (Gfx.fill_rect 0 0 SW SH C_BG_R C_BG_G C_BG_B)
    (draw_header "电子词典")
    (ctext PM err_line1 (Math.floor (/ SW 2)) (- cy (ksc 16)) C_TXT_R C_TXT_G C_TXT_B)
    (ctext PM err_line2 (Math.floor (/ SW 2)) (+ cy (ksc 8)) C_DIM_R C_DIM_G C_DIM_B)
    (EX.draw_button)
    (Gfx.refresh)
    #t))

(define draw_splash
  (lambda (msg)
    (Gfx.fill_rect 0 0 SW SH C_BG_R C_BG_G C_BG_B)
    (ctext PM msg (Math.floor (/ SW 2)) (Math.floor (/ SH 2)) C_TXT_R C_TXT_G C_TXT_B)
    (Gfx.refresh)
    #t))

(define draw_current
  (lambda ()
    (if (== page 1) (draw_detail)
        (if (== page 2) (draw_error)
            (draw_query)))
    #t))

;; ============================================================================
;; 输入
;; ============================================================================

;; 查询页触屏：按下武装键 → 在同一键上松手才生效（拖走即取消）
(define touch_query
  (lambda ()
    (if (Touch.take_press) (set! armed (kb_hit (Touch.x) (Touch.y))) #f)
    (if (Touch.take_release) {
      (if (>= armed 0)
          (if (== (kb_hit (Touch.x) (Touch.y)) armed)
              (activate armed)
              #f)
          #f)
      (set! armed -1)
    } #f)
    #t))

;; 详情页按钮命中：0 无 / 1 上一个 / 2 下一个 / 3 返回（几何全部取自 (layout_init) 现算）
(define det_hit
  (lambda (px py)
    (define r 0)
    (if (and (>= py DET_BTN_Y) (< py (+ DET_BTN_Y DET_BTN_H)))
        (if (and (>= px FOOT_L_X) (< px (+ FOOT_L_X DET_BTN_W)))
            (set! r 1)
            (if (and (>= px FOOT_R_X) (< px (+ FOOT_R_X DET_BTN_W)))
                (set! r 2)))
        #f)
    (if (and (== r 0) (>= px BACK_X) (< px (+ BACK_X BACK_W)))
        (if (and (>= py BACK_Y) (< py (+ BACK_Y BACK_H))) (set! r 3) #f)
        #f)
    r))

;; 详情页的"回查询页"（「返回」按钮、页眉轻点、硬 A/ESC 三条路都走它）
(define detail_back
  (lambda ()
    (set! page 0)
    (set! d_btn 0)
    (set! dirty 1)
    #t))

;; 触发一次翻词条（按住连发也走它）
(define foot_fire
  (lambda (id)
    (if (== id 1) (detail_step -1) (detail_step 1))
    #t))

;; 详情页触屏：拖动滚动；轻点页眉 / 右上角「返回」回查询页；页脚按钮翻词条，
;; 且**按住连发**（380ms 后每 130ms 一次，与掌机/手机长按翻页的手感一致）。
(define touch_detail
  (lambda ()
    (define now (System.timestamp))
    (define hit 0)
    (define r 0)
    (define ty 0)
    (sync_dict_view)
    (set! r (TV.track d_view))
    (if (== r 1) (set! dirty 1) #f)
    (if (Touch.is_pressed) {
      (set! hit (det_hit (Touch.x) (Touch.y)))
      (if (== d_prev 0) {
        (set! d_prev 1)
        (set! d_y0 (Touch.y))
        (set! d_moved 0)
        (set! d_btn hit)
        (if (and (== d_btn 1) (> (length matches) 0)) (foot_fire 1) #f)
        (if (and (== d_btn 2) (> (length matches) 0)) (foot_fire 2) #f)
        (set! d_rep_at (+ now REP_DELAY))
        (set! dirty 1)
      } {
        (if (> d_btn 0)
            ;; 按住按钮：手指移出按钮即取消（与虚拟键盘同一语义）
            (if (not (== hit d_btn))
                {
                  (set! d_btn 0)
                  (set! dirty 1)
                }
                (if (and (or (== d_btn 1) (== d_btn 2)) (>= now d_rep_at))
                    {
                      (foot_fire d_btn)
                      (set! d_rep_at (+ now REP_PERIOD))
                    }
                    #f))
            ;; 正文拖动由通用文本控件（TV.track）处理；这里只累计轻点位移
            {
              (set! ty (Touch.y))
              (if (> (Math.abs (- ty d_y0)) d_moved)
                  (set! d_moved (Math.abs (- ty d_y0)))
                  #f)
            })
      })
    } {
      (if (== d_prev 1) {
        (set! d_prev 0)
        (if (and (== d_btn 3) (== (det_hit (Touch.x) (Touch.y)) 3))
            (detail_back)
            (if (and (== d_btn 0) (< d_moved 8) (< d_y0 HDR_H))
                (detail_back)
                #f))
        (set! d_btn 0)
        (set! dirty 1)
      } #f)
    })
    #t))

;; 查询页的按键：字母/空格上屏、退格删字、回车选词、↑↓ 移动候选高亮
(define key_query
  (lambda (k)
    (define done 0)
    (if (and (>= k 97) (<= k 122)) { (insert_ch k) (set! done 1) } #f)
    (if (and (== done 0) (>= k 65) (<= k 90)) { (insert_ch (+ k 32)) (set! done 1) } #f)
    (if (and (== done 0) (== k 32)) { (insert_ch 32) (set! done 1) } #f)
    (if (and (== done 0) (or (== k 8) (== k 127))) { (do_del) (set! done 1) } #f)
    (if (and (== done 0) (== k 13)) { (open_selected) (set! done 1) } #f)
    (if (and (== done 0) (or (== k 1) (== k 3)))
        { (ML.move -1) (set! dirty 1) (set! done 1) } #f)
    (if (and (== done 0) (or (== k 2) (== k 4)))
        { (ML.move 1) (set! dirty 1) (set! done 1) } #f)
    done))

;; 详情页的按键：←→ / ↑↓ 翻词条，退格/回车/ESC 回查询页，换行滚动一行
(define key_detail
  (lambda (k)
    (if (or (== k 1) (== k 3)) (detail_step -1)
        (if (or (== k 2) (== k 4)) (detail_step 1)
            (if (or (== k 8) (== k 127) (== k 13) (== k 27))
                { (set! page 0) (set! dirty 1) }
                (if (== k 10) (detail_scroll_by BODY_LH) #f))))))

;; 实体键盘（浏览器物理键盘 / 掌机 16 键矩阵 / 终端）：一拍内可能积压多个按下沿
(define handle_keys
  (lambda ()
    (define k 0)
    (define stop 0)
    (while (== stop 0) {
      (set! k (Key.take_press))
      (if (== k 0)
          (set! stop 1)
          (if (== page 0) (key_query k)
              (if (== page 1) (key_detail k) #f)))
    })
    #t))

;; ============================================================================
;; 主循环
;; ============================================================================

(define on_tick
  (lambda ()
    ;; 硬 A/ESC：在**详情页**是"回查询页"（本模块自己消费返回请求，因此这一拍
    ;; 不能同时调 EX.check —— 否则它会拿同一份请求去弹退出确认框）；
    ;; 查询页/错误页仍交给 app/lib/exit.scm 走全局退出确认。
    (if (== page 1)
        (if (App.back_requested) (detail_back) #f)
        (EX.check))
    (handle_keys)
    (if (== page 0) {
      (touch_query)
      (if (>= (ML.step_touch) 0) (open_selected)
          (set! dirty 1))
    } (if (== page 1) (touch_detail) #f))
    (if (== dirty 1) {
      (set! dirty 0)
      (draw_current)
    } #f)
    #t))

;; ============================================================================
;; 版面现算：设计基准（320x240 / 中号 12px） -> 画布尺寸 + 宿主字号
;;
;; 启动与从后台/设置页恢复时各算一次（幂等）。全部几何量都在这里被 set!，
;; 绘制与命中测试一律读这些量，代码里不再出现写死的坐标。
;; 320x240 + 中号 12px 下每条公式都化简回改造前的原值（见各变量的初值）。
;; ============================================================================

;; 按给定字号算一遍全套几何（PM / BODY_PX 由调用方给，其余量全在这里 set!）。
;; 返回键高 KB_H —— 「极端字号降档」循环据它判断键盘是否还点得动。
(define layout_try
  (lambda (pm bpx)
    (define kbh 0)
    (define need 0)
    (define rows 0)
    (define rpad 0)
    ;; ② 字号与字模度量：中号管界面、大号管详情正文（宿主语义档位，钳在 8..48）
    (set! PM pm)
    (set! BODY_PX bpx)
    (set! LH (font_lh PM))
    (set! IH (font_ink PM))
    (set! GAPT (font_gap PM))
    (set! BODY_LH (font_lh BODY_PX))
    (set! BODY_IH (font_ink BODY_PX))
    ;; ③ 顶栏 = 输入栏 = 键盘按钮高 = round(1.6 x 中号行高)
    ;;    另加两条下限（与 cnn/bird/vcodec/emergence 的顶栏同一处理）：
    ;;      ① 装得下一行字（IH + 2）；
    ;;      ② 装得下右上角「退出」按钮——它的高由 app/lib/exit.scm 按
    ;;         k = max(1, min(W/320,H/240)) 算成 max(16k, 中号行高 + 2k) 并在栏内居中。
    ;;         字号远小于分辨率时（如 960x720 + 12px 字）它比 1.6 行高更高，
    ;;         此时宁可栏高一点，也不让按钮越出栏外。
    ;;    注意：EXH 按**宿主给的中号档位**（PM_WANT）算——那枚按钮的字号由 exit.scm
    ;;    固定取语义中号，不跟本 App 的降档走，栏高必须容得下它。
    (set! EXH (max2 (Math.round (* 16.0 EK))
                    (+ (font_lh PM_WANT) (Math.round (* 2.0 EK)))))
    (set! BAR_H (max2 (max2 (Math.round (* 1.6 LH)) (+ IH 2))
                      (+ EXH (Math.round (* 2.0 EK)))))
    (set! HDR_H BAR_H)
    (set! QRY_Y BAR_H)
    (set! QRY_H BAR_H)
    (set! LIST_Y (+ QRY_Y QRY_H))
    ;; ④ 键盘（4 行）：厚度量跟 K；键高先取 BAR_H，两栏 + 一行候选都放不下
    ;;    （小屏 + 超大字号）时才压键高，宁可键矮也不让键盘跑出屏外
    (set! KB_G (max2 1 (ksc 3)))
    (set! KB_M (max2 1 (ksc 3)))
    (set! KB_KP (max2 2 (ksc 5)))
    (set! KB_TP (max2 2 (ksc 4)))
    (set! KB_BM (max2 1 (ksc 3)))
    (set! KB_H BAR_H)
    (set! need (- (- SH (* 2 BAR_H)) (+ (+ LH KB_TP) (+ KB_BM (* 3 KB_G)))))
    (set! kbh (Math.floor (/ need 4.0)))
    (if (< kbh KB_H) (set! KB_H (max2 1 kbh)) #f)
    (set! KB_STEP (+ KB_H KB_G))
    (set! KB_Y0 (- (- SH KB_BM) (+ (* 4 KB_H) (* 3 KB_G))))
    ;; ⑤ 候选表：吃顶栏与键盘之间的全部剩余高度，**整行数**（余数留给键盘上方留白）
    (set! rows (Math.floor (/ (- KB_Y0 (+ LIST_Y KB_TP)) (* 1.0 LH))))
    (if (< rows 1) (set! rows 1) #f)
    (set! LIST_H (* rows LH))
    (if (> (+ LIST_Y LIST_H) (- KB_Y0 KB_TP))
        (set! LIST_H (max2 1 (- (- KB_Y0 KB_TP) LIST_Y)))
        #f)
    (set! PLATE_Y (+ LIST_Y LIST_H))
    ;; ⑥ 详情页：正文区在「顶栏下 -> 页脚上」之间，页脚 = 底栏（同样 1.6 行高）
    (set! DET_Y (+ BAR_H (max2 1 (ksc 2))))
    (set! DET_FOOT_Y (- SH BAR_H))
    (set! DET_TP (max2 1 (ksc 4)))
    (set! DET_BTN_H (max2 (+ IH 2) (- BAR_H (* 2 DET_TP))))
    (set! DET_BTN_Y (+ DET_FOOT_Y (Math.floor (/ (- BAR_H DET_BTN_H) 2))))
    (set! rpad (max2 3 (ksc 8)))
    (set! DET_BTN_W (max2 (ksc 62) (+ (Gfx.text_width_px PM "上一个") (* 2 rpad))))
    (set! FOOT_L_X (max2 1 (ksc 4)))
    (set! FOOT_R_X (- (- SW FOOT_L_X) DET_BTN_W))
    (set! DET_LINES (max2 1 (Math.floor (/ (- DET_FOOT_Y DET_Y) (* 1.0 BODY_LH)))))
    ;; ⑦ 详情页右上角「返回」：与「退出」同尺寸同位置（同一套 EK/EXH 公式），页眉内居中
    (set! BACK_H EXH)
    (set! BACK_W (max2 (Math.round (* 36.0 EK))
                       (+ (Gfx.text_width_px PM "返回") (* 2 (max2 3 (Math.round (* 6.0 EK)))))))
    (set! BACK_X (- (- SW (max2 1 (Math.round (* 4.0 EK)))) BACK_W))
    (set! BACK_Y (max2 0 (Math.floor (/ (- BAR_H BACK_H) 2))))
    ;; ⑧ 文字左缘（厚度量）与正文可用宽
    (set! TXT_X (max2 1 (ksc 4)))
    (set! QRY_X (max2 1 (ksc 6)))
    (set! DET_TX (max2 1 (ksc 6)))
    (set! STS_X (+ (+ TXT_X (Gfx.text_width_px PM "电子词典")) (max2 4 (ksc 8))))
    ;; 右上角「退出」按钮的左缘：exit.scm 按 k = max(1, min(W/320,H/240)) 放大
    ;; （宽 = max(46k, 「退出」宽 + 8k)、距右缘 4k），这里镜像同一公式，用于给状态
    ;; 文字留出可用宽——极端字号下状态才不会被按钮压住。
    (set! EXL (- (- SW (Math.round (* 4.0 EK)))
                 (max2 (Math.round (* 46.0 EK))
                       (+ (Gfx.text_width_px PM "退出") (Math.round (* 8.0 EK))))))
    (set! STS_MAXW (max2 8 (- (- EXL (max2 4 (ksc 4))) STS_X)))
    (set! DET_MAXW (max2 8 (- SW (* 2 DET_TX))))
    ;; ⑨ 候选表控件：几何按 K 放大；度量喂**中号 px 字模**（墨高居中 + 行顶空隙补偿）
    (ML.set_scale K)
    (ML.metrics (font_half PM) (font_full PM) IH 0 GAPT)
    (ML.set_measure mtxt mchr)
    (ML.geom 0 LIST_Y SW LIST_H)
    KB_H))

;; 现算全套版面：画布 + 宿主字号 -> (layout_try) -> 极端字号降档 -> 键位/键面字号 -> 诊断行
(define layout_init
  (lambda ()
    (define pm0 12)
    (define bpx0 16)
    ;; ① 画布与厚度比
    (set! SW (max2 1 (Math.round (Gfx.width))))
    (set! SH (max2 1 (Math.round (Gfx.height))))
    (set! K (min2 (/ (* 1.0 SW) DW) (/ (* 1.0 SH) DH)))
    (if (< K 0.1) (set! K 0.1) #f)
    (set! EK (max2 K 1.0))
    ;; ② 宿主语义档位（钳在字体系统的 8..48）
    (set! pm0 (clampv (Math.round (Gfx.font_role_px 1)) 8 48))
    (set! bpx0 (clampv (Math.round (Gfx.font_role_px 2)) 8 48))
    (set! PM_WANT pm0)
    (layout_try pm0 bpx0)
    ;; ③ 极端字号降档（小屏 + 超大字号，如 320x240 + 中号 48px）：三条栏都按 1.6 行高
    ;;    会高到把键盘挤成一条缝（实测键高只剩 1px，完全点不动）。此时**逐 px 收回界面
    ;;    字号**（正文按同比例收），直到键高够一根手指——与 airport/vcodec/bird 的
    ;;    「字号降档兜底」同一处理。正常搭配下 KB_H = BAR_H ≫ 下限，循环一次都不跑。
    ;;    下限 = max(中号墨高 + 2, 16 设计 px)，**每次重算**（字号在变小，墨高也在变）。
    (while (and (> PM 8) (< KB_H (max2 (+ IH 2) (ksc 16))))
      (layout_try (- PM 1)
                  (clampv (Math.round (* 1.0 (* bpx0 (/ (- PM 1) pm0)))) 8 48)))
    ;; ⑩ 软键盘键位与键面字号
    (build_keys)
    (fit_kf)
    (diag)
    #t))

;; 从后台 / 设置页（可能刚改过字号）回到本 App：重算版面 + 重建候选表 + 重绘
(define relayout_resume
  (lambda ()
    (layout_init)
    (EX.set_bar_h HDR_H)
    (rebuild)
    (draw_current)
    #t))

;; 诊断行（浏览器探针 / 宿主回归台据此核对几何，不必自己重算公式）
(define diag
  (lambda ()
    (display "[dict] layout screen=") (display SW) (display "x") (display SH)
    (display " k=") (display (Math.to_fixed K 3))
    (display " pm=") (display PM)
    (display " pmw=") (display PM_WANT)
    (display " lh=") (display LH)
    (display " ih=") (display IH)
    (display " bar=") (display BAR_H)
    (display " qry=") (display QRY_Y) (display ",") (display QRY_H)
    (display " list=") (display LIST_Y) (display ",") (display LIST_H)
    (display " plate=") (display PLATE_Y)
    (display " kby=") (display KB_Y0)
    (display " kbh=") (display KB_H)
    (display " kbs=") (display KB_STEP)
    (display " kbm=") (display KB_M)
    (display " kbg=") (display KB_G)
    (display " kf=") (display KB_KF)
    (display " dety=") (display DET_Y)
    (display " detn=") (display DET_LINES)
    (display " bpx=") (display BODY_PX)
    (display " blh=") (display BODY_LH)
    (display " bih=") (display BODY_IH)
    (display " foot=") (display DET_FOOT_Y)
    (display " btn=") (display DET_BTN_W) (display ",") (display DET_BTN_H)
    (display " btny=") (display DET_BTN_Y)
    (display " btns=") (display FOOT_L_X) (display ",") (display FOOT_R_X)
    (display " back=") (display BACK_X) (display ",") (display BACK_Y)
    (display ",") (display BACK_W) (display ",") (display BACK_H)
    (display " exh=") (display EXH)
    (display " sts=") (display STS_X) (display ",") (display STS_MAXW)
    (display " exl=") (display EXL)
    (display " qx=") (display QRY_X) (display " tx=") (display DET_TX)
    (display " maxw=") (display DET_MAXW)
    (newline)
    #t))

;; ============================================================================
;; 启动
;; ============================================================================

(define boot
  (lambda ()
    (layout_init)
    ;; 右上角「退出」按钮在页眉内垂直居中（exit.scm 自己算 floor((栏高 − 按钮高)/2)）
    (EX.set_bar_h HDR_H)
    ;; 从后台 / 设置页（可能刚改过字号）回来：重算版面 + 重建候选表 + 重绘
    (EX.on_resume relayout_resume)
    (if (< (DI.open) 0)
        {
          (set! page 2)
          (set! err_line1 "未找到词典文件")
          (set! err_line2 "请把 ecdict.csv 放到 dict/ 目录")
          (draw_current)
        }
        {
          (draw_splash "正在建立索引……")
          (set! page 0)
          (rebuild)
          (draw_current)
        })
    (set! ts (System.set_interval 33 on_tick))
    #t))

(boot)

;; 硬 A/ESC → 宿主全局退出确认框；确认后本实例在帧末销毁（本 App 无落盘状态）
(EX.install_with draw_current)
