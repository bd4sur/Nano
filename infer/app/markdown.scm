;@id=markdown
;@title=MD阅读器
;@version=2026-12-20
;; ============================================================================
;; Markdown 阅读器 —— 灵机应用程序（解析 / 排版 / 渲染全部用 Scheme 实现）
;;
;; ---- 任意分辨率 / 任意字体 / 任意字号（2026-12-10）--------------------------
;; 改造前：320×240 + 内置 12px/16px 固定字模，几何与字宽全部写死（等宽假设）。
;; 现在：**版面比例取自 320×240 基准，尺寸由「画布 + 宿主字号」现算**，几何寄存器全部
;; 由 boot 的 layout_init 写好（换字号/从后台恢复时重算），绘制代码只读它们：
;;   · 画布 SW/SH = (Gfx.width)/(Gfx.height)；SC = min(W/320, H/240) 只用于线宽/描边；
;;   · **正文**字号 = 宿主语义档位（设置里可选小/中/大：0/1/2，默认中号），
;;     行高/基线/墨迹空隙/墨高全部问宿主（Gfx.font_info / Gfx.glyph_metrics）；
;;   · **界面**（页眉/页脚/面板/按钮）恒用中号：需求规定「顶栏底栏高 = 1.6 × 中号行高」，
;;     所以界面字必须与栏高同源（正文选大号也不会把顶栏挤破）；
;;   · 字号相关的间距/缩进/装饰由**行高**推（0.4×行高留白、0.65×行高按钮内缩…），
;;     见本文件「版面」段与 md_layout 的 U_K/pu；
;;   · **文本宽度一律问宿主**（Gfx.text_width_px / Gfx.glyph_metrics + 单字缓存），
;;     并把同一套度量注入 md_layout（(MDL.set_measure …)）——矢量字体不是等宽的，
;;     'W' 与 'i' 步进差一倍，只有实测才能保证折行既不越界也不提前折；
;;   · 公式跟着正文字号缩放：tex 引擎的 em 基准 = 正文字号 / 12（见 math_build）；
;;     行内公式的纵向预算（MDL.set_imath_metrics）与绘制基线同源（LINE_ASC）。
;;   · **公式字形来自 TeX 自备的矢量字库**（app/lib/tex_font.scm 光栅化 MathJax 字体，
;;     与参考实现 infer/web/jslib/mathjax/ 同源）：与正文同字号自动缩放、不再依赖宿主
;;     全局字模，也没有"位图放大"的糊边（正文字体仍用宿主字模/矢量字体）。
;; 绘制一律用 (Gfx.draw_text_px)/(Gfx.draw_text_centered_px) 显式给字号：宿主全局字模
;; (Gfx.set_font) 是进程级静态量，共用控件（退出按钮/菜单组件/选择器）都会改它。
;; 验证：tools/e2e/browser/probe_markdown_res.js 五档分辨率 × 多组字号（正文不越界、
;;      页眉页脚比例、公式宽度、滚动/复原、无 pageerror）；宿主 test_app.py 全绿。
;;
;; 结构（四个模块，各管一段，可分别单测）：
;;   app/lib/md_parse.scm   文本 → 块树（块级规则表 + 行内规则表，扩展点见其文件头）
;;   app/lib/md_layout.scm  块树 → 显示行（行 = 高度/背景/段列表；段自带绝对 x 与宽度）
;;   app/lib/md_stream.scm  分段流式读取（大文件底座：字节流 → 段；见其文件头）
;;   app/lib/md_view.scm    分段视图（段缓存 / 锚点滚动 / 预取 / 高度估算 / 目录）
;;   本文件                 绘制 + 交互（滚动/翻页/点链接/退出）
;;
;; 配色（深色 / 明亮，设置面板里切换，选择记在 data/md-theme.txt）：
;;   **所有颜色都来自通用调色板 app/lib/theme.scm**——一套主题 = 一张「键 → (r g b)」表；
;;   本文件在切换主题时一次性把颜色取进 P_xxx 变量（见下方「配色」一节），
;;   绘制路径零查表开销。**加一套新配色 = 在 theme.scm 里追加一段**，本文件不用改；
;;   设置面板按 (TH.count)/(TH.name) 自动列出全部主题。
;;
;; 大文件（≤1MB）怎么读：**不再整篇解析+整篇排版**，而是
;;   ① 打开：只切出并排版**第一段**（4KB 源码，首屏 ~90ms），其余段在后台按拍建索引；
;;   ② 滚动：视口附近的若干段被排版并缓存（上限 CACHE_LINES 行），段内滚动零重排，
;;      跨界时才布局相邻段（预取保证提前一两屏就做好了）；
;;   ③ 段高度只有排版过才精确：未访问段按"码点数 × 实测校准系数"估算，而滚动位置由
;;      **锚点 (段号, 段内 dy)** 决定，所以估算被修正时画面不跳；页眉百分比在索引
;;      未覆盖全文时显示 "≈"。
;;   实测（WASM，池 32MB / heap 16MB）：1MB 文档开屏 ~90ms、堆 ~5.8MB、翻页 0.4ms/屏；
;;   而改造前整篇物化在 128KB 就接近 16MB 上限、1MB 需要 >60MB 与 ~15s。
;;
;; 启动两拍（先安抚，再干活）：见 boot / boot_work / draw_splash。
;;   ① boot 只设几何、画一屏「启动提示」就 return（并装好常规拍）；
;;   ② 读字模记录、续读上次文档、切首段、**解析 + 排版首段（~60-136ms）** 全放到
;;      第一个常规拍（boot_work）里，做完再交回常规循环（同一条定时器，相位不变）。
;;   为什么要分拍而不是「在 boot 里画一帧就接着干」：宿主导入 App 时先把屏幕 soft_clear
;;   成纯黑，而 WASM 的 (Gfx.refresh) 只是同步 putImageData —— 浏览器要等 JS 栈退空才
;;   合成，所以留在 boot 里画的那一帧用户根本看不到（掌机/桌面的 SPI/直接上屏看得见）。
;;   跨一拍让出 = 栈退空 = 提示真的上屏。代价只有一拍（TICK_MS = 60ms）。
;;
;; 节拍两档（60ms / 16ms）：静止阅读 60ms 省电；**手指拖动、滚轮缓动期间**提到 16ms
;;   （跟手的上限就是节拍频率）。实测拖动 15fps→52~57fps（900KB 文档因字型栅格化
;;   占满一拍，只到 ~40fps）；滚轮一格 28px 缓动 5 拍 ≈77ms。见 pace_tick。
;;
;; 甩滑惯性（触屏松手后继续滑，见 fling_start / handle_fling）：
;;   速度取**近几拍的 EMA**（不是整段手势平均）→ 慢慢停下再松手不会甩出去；按下即
;;   刹车；惯性期间节拍保持 16ms；撞到上/下边界立即停（不回弹）。参数对齐宿主列表
;;   （app/lib/filepicker.scm 的 P_FLING_*）：阈值 320px/s、每 16ms 保留 0.88、
;;   初速上限 2.8px/ms、衰减到 0.05px/ms 停。一次快甩多滑 ~60~150px。
;;
;; 鼠标滚轮/触控板（只 WASM GUI 有）：走**原生滚轮通道**而不是合成手指——
;;   合成手指在长文档上有三个结构性缺陷（走不出画布 / 重按被合进上一段手势 → 凭空
;;   一段反向位移 / 首格位移被整段丢掉），实测 5 格只前进 56px（应 140px）。
;;   boot 里 (Touch.wheel_enable) 认领后，页面把滚轮的像素增量**原样**交过来
;;   （(Touch.wheel)，正 = 内容上滚），本文件每拍取走、按 WHEEL_GAIN 缓动落位
;;   （handle_wheel），并在有滚动期间把节拍提到 16ms（整屏重绘的 60ms 拍会把
;;   缓动压成 16fps 的跳动）。实测一格恰好 28px、正反严格 1:1，且不再有反向位移。
;;   掌机/桌面返回 wheel_available = #f，WHEEL_OK 恒 0，以下逻辑全部走空。
;;
;; 支持的子集：# 1~3 级标题、**加粗**、`行内代码`、无序列表（**可嵌套**）、[链接](url)、
;;   围栏代码块、分隔线、**表格**（GFM：列对齐、单元格内行内样式、自动列宽、单元格内
;;   折行）、**引用块**（可嵌套、内部可放任意块）、**块级数学公式**（$$...$$）、
;;   **行内数学公式**（$...$，见下）、段落。有序列表留有扩展位。
;;
;; 段落规则（2026-11-24）：块内的**单个换行符 = 段内换行**——不分段、不留段间距，
;;   只有**空行**才分段（细节见 app/lib/md_parse.scm 的「段落规则」）。因此手写的一行
;;   一行（诗歌、地址、清单、按列硬折的中文）会原样保持换行；按 80 列硬折的英文段落
;;   也会每行断一次，这是本规则的既定语义。
;;
;; 两种阅读模式（2026-11-24，设置里可切，选择记在 data/md-mode.txt）：
;;   · **富文本**：按 Markdown 解析排版（标题/列表/表格/公式/图片…全生效）；
;;   · **纯文本**：一行一行原样显示——不解析任何 Markdown 语法，空行也占一行，
;;     超宽折行、制表符按 4 空格展开（见 md_layout 的 lay_plain）。用于读代码/日志/配置。
;;   三种选择：0 自动（`.md`/`.markdown` → 富文本，其它一律纯文本）、1 强制富文本、
;;   2 强制纯文本。**每次打开文档都重算一次**，所以换了后缀不同的文件会自动换模式；
;;   设置里的选择对**任何后缀**都生效（强制项）。
;;
;; 数学公式（块级与行内共用一套引擎，见 app/lib/tex_*.scm）：
;;   · 块级：$$ 单行 $$ 或 $$ + 若干行 + $$；解析端只产出 (math 源串)，排版端按注入的
;;     度量回调定行高与居中位置（超宽则按比例缩小字号**重排**到与屏幕等宽）；
;;   · 行内：$...$ / 段落中间的 $$...$$，解析端产出 (imath 源串)；排版端以同一行文字的
;;     **基线**为对齐基准，公式比文字高时用「上方空行 + 抬高本行行高」真实让位
;;     （见 md_layout 的 IMATH_ASC/DSC），超高/超宽同样按比例缩小字号重排；
;;   · 绘制端都画缓存的 op 流（行内段带 em，按 (源串 em) 命中同一份缓存），不重排。
;;   引擎侧的 Markdown 来源容错（在 tex_parse 里）：行分隔符写成 `\\\\`（转义后两个记号）
;;   按一个处理、末尾空行丢弃——所以从网页源码里拷下来的 align/cases 能直接排对。
;;
;; 标题的视觉区分：**字号不变**（Markdown 的层级不用字号表达），靠"伪粗体 + 装饰"：
;; H1 粗体 + 通栏横线（0.13 × 行高粗）；H2 粗体 + 左侧装饰竖线（0.2 × 行高，主题色）；
;; H3 粗体 + 文字下划线。装饰的粗细/间距都随行高缩放（见 md_layout 的 pu）。
;;
;; 文档来源（都走 Fs 真文件链路）——**没有内置示例**，能读的文档一律来自文件系统：
;;   · 启动时默认打开**上次打开的文档**：路径记在 data/md-last.txt（用户数据目录），
;;     每次成功打开一篇就覆盖写一次；启动时读回并用 (Fs.exists) 校验，存在就直接续读；
;;   · 读不到记录 / 文件已不在 → 显示空状态提示（没有文档可看），由用户自己挑一篇；
;;   · 挑文档的唯一入口是**底栏「打开」按钮**（触屏）→ 可复用的文件选择器
;;     （app/lib/filepicker.scm），在**整个资源根**里挑**任意文件**——**不做扩展名
;;     筛选**：任何文件都按文本读入、按 Markdown 解析排版（.txt/.log/源码/配置都能直接
;;     看，二进制文件会显示成乱码字，但不会崩：读不出来/超 1MB 走提示文案）。
;;     选目录仍可点进去（选择器里目录永远排在文件前面）；
;;   · **被别的 App 拉起**（App.launch_with，例如 app/filemgr.scm 选中文本/代码文件）：
;;     启动参数 = 待打开文件的宿主绝对路径，boot / 每拍开头由 (App.launch_arg)
;;     取走（一次即清零），直接打开该文档（成功后同样写回 data/md-last.txt）——
;;     见下方 launch_open。记录的是**原样路径**（相对资源根或宿主绝对路径皆可），
;;     读回时只做一次 (Fs.exists) 判断，不做路径换算。
;;
;; 交互：
;;   · **底栏右侧「打开」按钮**（触屏）= 弹出文件选择器；没有打开文档时，点按正文
;;     或按 Enter 也直接弹出选择器（空状态下整屏只有这一件事可做）；
;;   · 触屏拖动 = 滚动（手指移动多少滚多少）；轻点链接 = 弹窗显示目标地址；
;;   · 实体键盘 ↑↓ 滚动一行，←/→ 翻一页；
;;   · 右上角「退出」按钮 / 硬 A(ESC) —— 由 app/lib/exit.scm 统一接管。
;;
;; 解释器约束（manual.md，逐条遵守）：算术恒二参数；无 let/cond 多表达式；
;;   '() 是模块级静态槽（空表一律 (cdr '(0)) 现造）；push 返回 #undefined 不可赋值；
;;   循环里不用 (set! i 末值) 当 break，一律用 stop 标志。
;; ============================================================================

(native Gfx)
(native Key)
(native Touch)
(native Fs)
(native String)
(native Math)
(native System)
(native Table)
(native Ui)
(native App)
(import EX "app/lib/exit.scm")
(import FP "app/lib/filepicker.scm")
(import FSX "app/lib/fsx.scm")
(import MD "app/lib/md_parse.scm")
(import MDL "app/lib/md_layout.scm")
(import MDV "app/lib/md_view.scm")
(import ML "app/lib/menu_list.scm")
(import TH "app/lib/theme.scm")   ;; 通用调色板（深色/明亮…；加新配色只改这个模块）
;; 数学公式排版引擎（与 app/mathjax.scm 共用同一套：LaTeX → 语法树 → 盒子 → op 流）
(import P "app/lib/tex_parse.scm")
(import L "app/lib/tex_layout.scm")
(import D "app/lib/tex_draw.scm")
(import B "app/lib/tex_base.scm")

;; ---- 版面：320×240 设计比例 × 宿主字号 × 任意分辨率 ------------------------
;;
;; 本文件原按 **320×240 固定分辨率 + 内置 12px/16px 固定字模**写死了全部几何。现在全部
;; 由三个现测量推出来（`layout_init` 在启动时与每次换字号/恢复时重算）：
;;   ① 画布 (Gfx.width)/(Gfx.height)；
;;   ② 宿主**语义字号档位**（小/中/大，px 由宿主按逻辑分辨率预置、用户可调）；
;;   ③ SC = min(W/320, H/240) —— 只用于线宽/描边/命中容差这类「厚度」量。
;;
;; 下列是 320×240 + 中号 12px（行高 15、基线 12、行顶→墨迹 2）基准下量到的比例：
;;
;;   元素（基准 px）              相对度量                                 基准现值
;;   正文左右留白 6               = 0.4 × 正文行高                           6
;;   页眉 18 / 页脚 16            = 1.6 × **中号**行高（需求）                24 / 24
;;   页眉标题墨迹顶 3             = 栏内垂直居中                              —
;;   正文行高 15 / 折行宽 308     = 字模行高 / 屏宽 − 2×留白                    同
;;   底栏按钮 44×14（打开）       = 标签实测宽 + 2×0.65×行高、高 1.2×行高     44×18
;;   底栏按钮间距 4               = 0.27 × 行高                                4
;;   滚动条宽 3 / 滑块下限 10     = 0.2 × 行高 / 0.67 × 行高                   3 / 10
;;   目录面板首行 26              = 页眉高 + 0.55 × 行高                       26→32
;;   设置面板标题行 30            = 页眉高 + 0.8 × 行高                        30→36
;;   菜单行高 24                  = 1.6 × 界面行高                             24
;;   行内公式上下余量 6           = 0.4 × 正文行高                             6
;;   行内代码药丸高 13            = 正文行高 − 2                               13
;;   伪粗体横移 1                 = max(1, 0.07 × 正文字号)                    1
;;
;; 运行期可变量（全部由 layout_init 写好，绘制代码只读）：
(define SW 320)        ;; 屏宽（屏幕 px）
(define SH 240)        ;; 屏高
(define SC 1.0)        ;; 厚度比例 = min(W/320, H/240)
(define KS 1.0)        ;; 退出按钮缩放 = max(1.0, SC)（与 app/lib/exit.scm 同口径）
;; 正文（阅读）字号：走宿主**语义档位**（默认中号），用户可在设置面板里换成小/大号
(define ROLE 1)        ;; 正文档位：0 = 小号、1 = 中号、2 = 大号
(define FZB 12)        ;; 正文字号（屏幕 px）
(define LHB 15)        ;; 正文行高
(define BASB 12)       ;; 正文基线（行顶→基线）
(define GAPB 2)        ;; 正文行顶→墨迹顶
(define INKB 12)       ;; 正文墨高（基线以上 + 以下）
;; 界面字号：页眉/页脚/面板/按钮**恒为中号**（顶栏高按需求取 1.6 × 中号行高，
;; 所以界面文字必须用中号才落在栏内；正文选大号时也不会把页眉挤破）
(define FZH 12)        ;; 界面字号（屏幕 px，= 中号）
(define LHH 15)        ;; 界面行高
(define GAPH 2)        ;; 界面行顶→墨迹顶
(define INKH 12)       ;; 界面墨高
;; 栏与正文
(define TOP_H 24)      ;; 页眉高 = 1.6 × 中号行高（另加下限：退出按钮必须落在栏内）
(define BOT_H 24)      ;; 页脚高（同上）
(define PAD_X 6)       ;; 正文左右留白
(define CW 308)        ;; 正文宽 = SW - 2*PAD_X
(define LINE_ASC 11)   ;; 行顶 → 文字基线（与 MDL 的 LINE_ASC 同值，行内公式对齐用）
(define IMATH_PAD 6)   ;; 行内公式允许比文字盒上下各多占的像素
(define TEXT_PAD 1)    ;; 文字框顶相对行框顶的偏移（给 (Gfx.draw_text_px) 的 y）
;; 底栏按钮（2026-12-10 起按标签实测宽现算，见 setup_buttons）
(define BTN_H 18)      ;; 按钮高
(define BTN_GAP 4)     ;; 按钮间距
(define open_bw 46) (define toc_bw 46) (define set_bw 46)
(define open_bx 270) (define toc_bx 222) (define set_bx 178) (define btn_y 219)
(define btn_padx 10)  ;; 按钮标签左右内缩（极端字号下会被压缩到 2）
;; 滚动条
(define SB_W 3)
(define SB_MIN 10)
;; 右上角「退出」按钮（app/lib/exit.scm）的占位：页眉右侧要为它（与百分比）让位，
;; 页眉高也要保证它完整落在栏内。两个量的公式与 exit.scm 的 scale_geom 同源
;; （那边按 k = max(1, min(W/320,H/240)) 放大，这边照抄同一套），见 layout_init 的 ③。
(define EXW 50)     ;; 按钮宽 + 右边距
(define EXH 18)     ;; 按钮高
(define EXB 18)     ;; 按钮底边 y
;; 伪粗体横移（字模只有一套 alpha，粗体 = 同一行向右重复描）
(define BOLD_DX 1)

;; ---- 小工具（分辨率/字号无关）------------------------------------------
(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))

;; 基准像素量 → 当前像素量（按厚度比例 SC，至少 1px）
(define ssc (lambda (n) (max2 1 (Math.round (* n SC)))))
;; 与**行高**成比例的量（间距/内边距：随字号也随分辨率走）
(define lsc (lambda (nh n) (max2 1 (Math.round (* n (/ nh 15.0))))))
;; 与退出按钮（app/lib/exit.scm 的 k = max(1, min(W/320,H/240))）同一口径的缩放
(define ksc (lambda (n) (max2 1 (Math.round (* n KS)))))

;; 单篇文档的字节上限：1MB。
;; 为什么能放开到 1MB：本阅读器已改为**分段流式**——文档按 4KB 源码切成段，只有
;; 视口附近的若干段会被解析/排版并缓存在堆上（见 app/lib/md_stream.scm 与
;; app/lib/md_view.scm）。实测（WASM，32MB 池 / 16MB heap）：每 KB 源码要 ~40KB 堆
;; （块树）+ ~26KB（显示行，折合 ~1.1KB/显示行）+ ~15ms；整篇物化在 128KB 时就已
;; 接近 16MB 上限，1MB 需要 >60MB —— 所以必须分段，而不是放大上限。
(define DOC_MAX 1048576)  ;; 1MB

;; 分段参数（实测：布局 4KB 源码 ≈ 60ms ≈ 一个 GUI 节拍，段内滚动零重排）
(define SEG_TARGET 4096)      ;; 目标段大小（字节）；切点落在围栏外的空行处
(define CACHE_LINES 4000)     ;; 段缓存显示行上限（≈4MB 堆，见 md_view.scm）

;; 「上次打开的文档」记录文件（用户数据目录；相对业务资源根，与其它 App 的
;; data/xxx.txt 同一约定：桌面/WASM 在 /home/bd4sur/linglong/data/ 下，掌机在 SD 卡根）。
;; 内容就是一行路径（不写换行），可能是资源根相对路径，也可能是拉起方给的宿主绝对路径。
(define LAST_PATH "data/md-last.txt")

;; ---- 配色（通用调色板 app/lib/theme.scm）----------------------------------
;;
;; 全部颜色都来自主题表，本文件**不写死任何色值**：切换主题时一次性把要用的颜色
;; 取进下面这些 P_xxx 模块变量（每个是 (r g b) 三元列表），绘制路径只读变量——
;; 调色板的查表是线性的，放进每帧的绘制循环会拖慢低端设备。
;;
;; 加一套新配色 = 在 app/lib/theme.scm 的主题表里追加一段（**本文件不用改一行**，
;; 设置面板按 (TH.count)/(TH.name) 自动多列出那一行）；本文件只按自己的键名取色，
;; 键集合与 theme.scm 的注释一致。
;;
;; 注意：**深色主题的色值同时是端到端测试的像素判据契约**
;; （infer/tools/e2e/browser/regress_markdown.js 的 probe 里那一串 RGB），
;; 改那些色值必须同步改那处判据。
(define THEME_PATH "data/md-theme.txt")  ;; 上次选择的主题（用户数据目录，同 md-font.txt）
(define theme_id 0)        ;; 当前主题 id（0 = 深色，1 = 明亮；共 (TH.count) 套）
(define theme_saved -1)    ;; 已落到 THEME_PATH 的 id（-1 = 还不知道）；见 apply_theme

;; 页面/栏
(define P_PAGE_BG (cdr '(0)))
(define P_HEADER_BG (cdr '(0)))
(define P_HEADER_TEXT (cdr '(0)))
(define P_HEADER_DIM (cdr '(0)))
(define P_FOOTER_BG (cdr '(0)))
(define P_FOOTER_TEXT (cdr '(0)))
;; 正文样式（按 MDL.ST_* 取；见 set_style_color）
(define P_BODY (cdr '(0)))
(define P_BOLD (cdr '(0)))
(define P_CODE (cdr '(0)))
(define P_LINK (cdr '(0)))
(define P_H1 (cdr '(0)))
(define P_H2 (cdr '(0)))
(define P_H3 (cdr '(0)))
(define P_CODEBLOCK (cdr '(0)))
(define P_BULLET (cdr '(0)))
(define P_TABLE_SEP (cdr '(0)))
(define P_QUOTE_BAR (cdr '(0)))
(define P_HR (cdr '(0)))
(define P_H2BAR (cdr '(0)))
(define P_IMAGE_TEXT (cdr '(0)))
(define P_MATH (cdr '(0)))
(define P_IMATH (cdr '(0)))
;; 块背景与行内装饰
(define P_BG_CODE (cdr '(0)))
(define P_BG_TABLE (cdr '(0)))
(define P_BG_RULE (cdr '(0)))
(define P_PILL_BG (cdr '(0)))
(define P_LINK_UL (cdr '(0)))
(define P_H3_UL (cdr '(0)))
(define P_IMG_DASH (cdr '(0)))
;; 滚动条（阅读页）
(define P_SB_TRACK (cdr '(0)))
(define P_SB_THUMB (cdr '(0)))
;; 底栏按钮（打开/目录/设置）
(define P_BTN_BG (cdr '(0)))
(define P_BTN_BORDER (cdr '(0)))
(define P_BTN_TEXT (cdr '(0)))
;; 右上角按钮（宿主「退出/返回」与面板「返回」共用）
(define P_EXIT_BG (cdr '(0)))
(define P_EXIT_BORDER (cdr '(0)))
(define P_EXIT_TEXT (cdr '(0)))
(define P_EXIT_ACTIVE (cdr '(0)))
;; 面板（目录/设置）
(define P_PANEL_BG (cdr '(0)))
(define P_TOC_L1 (cdr '(0)))
(define P_TOC_L2 (cdr '(0)))
(define P_TOC_L3 (cdr '(0)))
(define P_TOC_S1 (cdr '(0)))
(define P_TOC_S2 (cdr '(0)))
(define P_TOC_S3 (cdr '(0)))
;; 通用菜单组件（app/lib/menu_list.scm）
(define P_MENU_HL (cdr '(0)))
(define P_MENU_BAR (cdr '(0)))
(define P_MENU_THUMB (cdr '(0)))
(define P_LAMP_ON (cdr '(0)))
(define P_LAMP_OFF (cdr '(0)))
;; 启动提示
(define P_BUSY_SLOT (cdr '(0)))
(define P_BUSY_BAR (cdr '(0)))

;; 把当前主题的颜色全部取出来。只在**切换主题时**调用（不是每帧）。
(define load_palette
  (lambda ()
    (set! P_PAGE_BG (TH.get 'page_bg))
    (set! P_HEADER_BG (TH.get 'header_bg))
    (set! P_HEADER_TEXT (TH.get 'header_text))
    (set! P_HEADER_DIM (TH.get 'header_dim))
    (set! P_FOOTER_BG (TH.get 'footer_bg))
    (set! P_FOOTER_TEXT (TH.get 'footer_text))
    (set! P_BODY (TH.get 'body))
    (set! P_BOLD (TH.get 'bold))
    (set! P_CODE (TH.get 'code))
    (set! P_LINK (TH.get 'link))
    (set! P_H1 (TH.get 'h1))
    (set! P_H2 (TH.get 'h2))
    (set! P_H3 (TH.get 'h3))
    (set! P_CODEBLOCK (TH.get 'codeblock))
    (set! P_BULLET (TH.get 'bullet))
    (set! P_TABLE_SEP (TH.get 'table_sep))
    (set! P_QUOTE_BAR (TH.get 'quote_bar))
    (set! P_HR (TH.get 'hr))
    (set! P_H2BAR (TH.get 'h2bar))
    (set! P_IMAGE_TEXT (TH.get 'image_text))
    (set! P_MATH (TH.get 'math))
    (set! P_IMATH (TH.get 'imath))
    (set! P_BG_CODE (TH.get 'bg_code))
    (set! P_BG_TABLE (TH.get 'bg_table))
    (set! P_BG_RULE (TH.get 'bg_rule))
    (set! P_PILL_BG (TH.get 'pill_bg))
    (set! P_LINK_UL (TH.get 'link_ul))
    (set! P_H3_UL (TH.get 'h3_ul))
    (set! P_IMG_DASH (TH.get 'img_dash))
    (set! P_SB_TRACK (TH.get 'sb_track))
    (set! P_SB_THUMB (TH.get 'sb_thumb))
    (set! P_BTN_BG (TH.get 'btn_bg))
    (set! P_BTN_BORDER (TH.get 'btn_border))
    (set! P_BTN_TEXT (TH.get 'btn_text))
    (set! P_EXIT_BG (TH.get 'exit_bg))
    (set! P_EXIT_BORDER (TH.get 'exit_border))
    (set! P_EXIT_TEXT (TH.get 'exit_text))
    (set! P_EXIT_ACTIVE (TH.get 'exit_active))
    (set! P_PANEL_BG (TH.get 'panel_bg))
    (set! P_TOC_L1 (TH.get 'toc_l1))
    (set! P_TOC_L2 (TH.get 'toc_l2))
    (set! P_TOC_L3 (TH.get 'toc_l3))
    (set! P_TOC_S1 (TH.get 'toc_s1))
    (set! P_TOC_S2 (TH.get 'toc_s2))
    (set! P_TOC_S3 (TH.get 'toc_s3))
    (set! P_MENU_HL (TH.get 'menu_hl))
    (set! P_MENU_BAR (TH.get 'menu_bar))
    (set! P_MENU_THUMB (TH.get 'menu_thumb))
    (set! P_LAMP_ON (TH.get 'lamp_on))
    (set! P_LAMP_OFF (TH.get 'lamp_off))
    (set! P_BUSY_SLOT (TH.get 'busy_slot))
    (set! P_BUSY_BAR (TH.get 'busy_bar))
    #t))

;; ---- 用色小工具 ----------------------------------------------------------
;; 调色板给的是 (r g b) 三元列表，而 Gfx 的接口收三个分量；下面四个包装把
;; "取分量"收在一处，绘制代码里只剩颜色名，读起来就是配色表。
(define fr
  (lambda (x y w h c)
    (Gfx.fill_rect x y w h (get_item c 0) (get_item c 1) (get_item c 2))))

(define drct
  (lambda (x y w h c)
    (Gfx.draw_rect x y w h (get_item c 0) (get_item c 1) (get_item c 2))))

;; ---- 文本：一律显式给字号（不吃 (Gfx.set_font) 的单例状态）-----------------
;;
;; 用 draw_text_px / draw_text_centered_px 而不是 (Gfx.set_font) + (Gfx.draw_text)：
;; 后者是**宿主进程级静态量**，共用的控件（退出按钮菜单组件选择器）都会改它，
;; 本 App 的顺序里一旦别的组件先画过，正文就会用错字号。显式 px 也没有副作用。
;; 正文（正文段 / 表格 / 代码块）用正文号，页眉页脚面板按钮用界面号（中号）。
(define tx
  (lambda (s x y c)
    (Gfx.draw_text_px FZB s x y (get_item c 0) (get_item c 1) (get_item c 2))))

(define txh
  (lambda (s x y c)
    (Gfx.draw_text_px FZH s x y (get_item c 0) (get_item c 1) (get_item c 2))))

;; 居中文字（启动提示用；居中标志固定为 1，与改造前一致）
(define txc
  (lambda (fsize s x y c)
    (Gfx.draw_text_centered_px fsize s x y
                               (get_item c 0) (get_item c 1) (get_item c 2) 1)))

;; 栏内文字的**墨迹顶**（页眉/页脚/按钮标签共用）。
;;
;; 按「墨迹盒」居中：ink_top = (栏高 − 墨高)/2。为什么不是按行框居中：行框里有字体自带
;; 的非对称留白（WASM 的 12px 烧录字模行高 15、墨高 11，上 2 下 2；矢量字体 12px 行高 16、
;; 墨高 12，上 1 下 3……），按行框居中会让文字在各种字体/字号下**忽高忽低**（实测 960×720
;; 上偏高 1.5px、320×240 矢量字体偏低 1px）。`Gfx.draw_text_px` 的 y 参数就是墨迹顶
;; （见 am_native_Gfx.c 的 native_text_top_gap），所以这里直接用墨高算。
(define bar_text_y
  (lambda (bar_h) (max2 0 (Math.floor (/ (- bar_h INKH) 2)))))
(define footer_text_y (lambda () (+ (- SH BOT_H) (bar_text_y BOT_H))))

;; ---- 文本度量（宿主真实字模步进，不做等宽假设）----------------------------
;;
;; 以前的阅读器假定字模等宽（ASCII 半角 / 其余全角）；现在字号、字体都可变，
;; 折行与裁剪必须问宿主。两个缓存：单字宽按码点缓存（正文里汉字高度重复），
;; 文本宽直接问宿主（与绘制逐像素一致：两边都是各字符步进之和）。
(define cw_cache_b (Table.make))   ;; 码点 → 正文号单字宽
(define cw_cache_h (Table.make))   ;; 码点 → 界面号单字宽
(define cw_cache_b_bold (Table.make))   ;; 码点 → 正文号 Bold 单字宽

(define cw_b
  (lambda (cp)
    (define w (Table.get cw_cache_b cp))
    (if (number? w) w
        { (set! w (get_item (Gfx.glyph_metrics (+ 512 FZB) cp) 0))
          (Table.set cw_cache_b cp w)
          w })))

(define cw_h
  (lambda (cp)
    (define w (Table.get cw_cache_h cp))
    (if (number? w) w
        { (set! w (get_item (Gfx.glyph_metrics (+ 512 FZH) cp) 0))
          (Table.set cw_cache_h cp w)
          w })))

;; 正文号 Bold 的宿主度量。真实 Bold 的 ASCII/标点步进与 Regular 不同（CJK 相同），
;; 所以行内粗体必须用单独的字宽缓存；没有配套 Bold 字体时宿主走合成粗体，步进与
;; Regular 相同，这里自然退化为同一组数字。
(define cw_b_bold
  (lambda (cp)
    (define w (Table.get cw_cache_b_bold cp))
    (if (number? w) w
        { (set! w (get_item (Gfx.glyph_metrics (Gfx.font_bold (+ 512 FZB)) cp) 0))
          (Table.set cw_cache_b_bold cp w)
          w })))

;; 整串宽：单字符走缓存，多字符问宿主（字形服务内部就是这么累加的，无 kerning）
(define tw_b
  (lambda (s)
    (define n (String.length s))
    (if (== n 0) 0
        (if (== n 1) (cw_b (String.charCodeAt 0 s)) (Gfx.text_width_px FZB s)))))

(define tw_b_bold
  (lambda (s)
    (define n (String.length s))
    (if (== n 0) 0
        (if (== n 1) (cw_b_bold (String.charCodeAt 0 s))
            (Gfx.text_width_px_w FZB 1 s)))))

(define tw_h
  (lambda (s)
    (define n (String.length s))
    (if (== n 0) 0
        (if (== n 1) (cw_h (String.charCodeAt 0 s)) (Gfx.text_width_px FZH s)))))

;; 字模度量：行高/基线/墨高/行顶→墨迹空隙。档位 id 是 0x100|role（见 graphics.h），
;; 取不到时退化为 12px 字模的常量（不报错，宁可版面退化也不能黑屏）。
(define ink_gap_of
  (lambda (fid)
    (define fi (Gfx.font_info fid))
    (define gm (Gfx.glyph_metrics fid 20013))   ;; 20013 = U+4E2D「中」
    (define g 0.0)
    (if (if (list? fi) (list? gm) #f)
        (set! g (- (get_item fi 3) (get_item gm 1)))
        #f)
    (if (< g 0.0) (set! g 0.0) #f)
    (Math.round g)))

(define line_h_of
  (lambda (fid)
    (define fi (Gfx.font_info fid))
    (if (list? fi) (max2 (get_item fi 2) 1) 15)))

(define ink_h_of
  (lambda (fid)
    (define gm (Gfx.glyph_metrics fid 20013))
    (if (list? gm) (max2 (+ (get_item gm 1) (get_item gm 2)) 1) 12)))

(define bas_of
  (lambda (fid)
    (define fi (Gfx.font_info fid))
    (if (list? fi) (max2 (get_item fi 3) 1) 12)))

;; 字模的代表性步进（`font_info` 的 第1项 = 'i' 的步进、第2项 = '中' 的步进）。
;; 只给 md_layout 做“没注入度量时”的兜底估算用；实际排版走注入的宿主度量。
(define half_of
  (lambda (fid)
    (define fi (Gfx.font_info fid))
    (if (list? fi) (max2 (get_item fi 0) 1) 7)))
(define full_of
  (lambda (fid)
    (define fi (Gfx.font_info fid))
    (if (list? fi) (max2 (get_item fi 1) 1) 12)))

;; ---- 版面重算（启动时一次 / 换字号一次 / 从后台恢复时一次）------------------
;;
;; 只算几何与度量，**不碰已打开的文档**——换字号需要重排版，那一步在 apply_font 里
;; （清公式缓存 → 保留锚点 → 重开文档）。
;; 底栏三个按钮的几何：宽 = 标签实测宽 + 2×内缩，从右往左排。
;;
;; 极端字号兜底（如 320×240 上把中号调到 48px，两个汉字就 96px）：三个标签本身就要
;; 288px，加上内缩/间距/边距会超出屏宽 → **逐步压缩内缩**（最少 1px/侧），仍不够再把
;; 间距与右边距压到最小。这样按钮永远不会跑出屏幕（跑出去就点不到了），代价只是标签
;; 贴着边框（btn_label 会按内宽裁剪）。正常字号下压不动，几何与「标签宽 + 0.65×行高内缩」
;; 完全一致。
(define setup_buttons
  (lambda ()
    (define tws 0)
    (define padx 0)
    (define gap 0)
    (define marg 0)
    (define total 0)
    (define guard 0)
    (set! BTN_H (max2 1 (Math.round (* 1.2 LHH))))
    (set! tws (+ (+ (tw_h "打开") (tw_h "目录")) (tw_h "设置")))
    (set! gap (max2 1 (Math.round (* 0.27 LHH))))
    (set! marg (max2 1 (Math.round (* 0.4 LHH))))
    (set! padx (max2 1 (Math.round (* 0.65 LHH))))
    (set! guard 0)
    (while (and (> padx 1) (< guard 400))
      { (set! total (+ tws (+ (* 6 padx) (+ (* 2 gap) marg))))
        (if (> total SW)
            (set! padx (- padx 1))
            (set! guard 400))
        (set! guard (+ guard 1)) })
    ;; 内缩压到 1 还放不下：把间距与右边距也压到最小
    (if (> (+ tws (+ 6 (+ (* 2 gap) marg))) SW)
        { (set! gap 1) (set! marg 2) }
        #f)
    (set! BTN_GAP gap)
    (set! btn_padx padx)
    (set! open_bw (+ (tw_h "打开") (* 2 padx)))
    (set! toc_bw (+ (tw_h "目录") (* 2 padx)))
    (set! set_bw (+ (tw_h "设置") (* 2 padx)))
    (set! open_bx (- SW (+ open_bw marg)))
    (set! toc_bx (- open_bx (+ toc_bw gap)))
    (set! set_bx (- toc_bx (+ set_bw gap)))
    (set! btn_y (+ (- SH BOT_H) (Math.floor (/ (- BOT_H BTN_H) 2))))
    #t))

;; 按钮标签：水平居中，并按按钮内宽裁剪（内缩被压缩到极限时标签会略宽于按钮）
(define btn_label
  (lambda (s bx bw y c)
    (define inner 0)
    (define t "")
    ;; clip_text 会为「…」预留一个字宽；按钮这里"刚好放得下"就该原样画，所以把预留量
    ;; 补回去（内缩被压到最小时按钮恰好等于标签宽，不补的话会莫名其妙裁成「设…」）。
    (set! inner (- bw (* 2 btn_padx)))
    (set! t (MDL.clip_text s (+ inner (tw_h "…"))))
    (txh t (+ bx (Math.floor (/ (- bw (tw_h t)) 2))) y c)))

(define layout_init
  (lambda ()
    (define fid 0)
    (define fidh 0)
    ;; ① 画布与厚度比例
    (set! SW (max2 (Gfx.width) 1))
    (set! SH (max2 (Gfx.height) 1))
    (set! SC (min2 (/ SW 320.0) (/ SH 240.0)))
    (if (< SC 0.4) (set! SC 0.4) #f)
    (set! KS (max2 SC 1.0))
    ;; ② 字号：正文走阅读档位，界面恒为中号（顶栏/底栏 = 1.6 × 中号行高，务必同一档）
    (set! fid (+ 256 ROLE))
    (set! fidh (+ 256 1))
    (set! FZB (max2 (Gfx.font_role_px ROLE) 1))
    (set! LHB (line_h_of fid))
    (set! BASB (bas_of fid))
    (set! GAPB (ink_gap_of fid))
    (set! INKB (ink_h_of fid))
    (set! FZH (max2 (Gfx.font_role_px 1) 1))
    (set! LHH (line_h_of fidh))
    (set! GAPH (ink_gap_of fidh))
    (set! INKH (ink_h_of fidh))
    ;; ③ 页眉/页脚：需求 = **1.6 × 中号行高**。另加下限：右上角「退出」按钮的几何由
    ;;    app/lib/exit.scm 按 k = max(1, min(W/320,H/240)) 缩放（宽 max(46k, 标签宽+8k)、
    ;;    高 max(16k, 行高+2k)），并且**在栏内垂直居中**（见下面的 (EX.set_bar_h)）——
    ;;    所以栏高至少要容得下它（上下各留 1k）；字号远小于分辨率时 1.6 × 行高 会比它还矮。
    (set! EXH (max2 (ksc 16) (+ LHH (ksc 2))))
    (set! EXW (+ (max2 (ksc 46) (+ (tw_h "退出") (ksc 8))) (ksc 4)))
    (set! TOP_H (max2 (Math.round (* 1.6 LHH)) (+ EXH (ksc 2))))
    (set! BOT_H TOP_H)
    (set! EXB (+ (max2 0 (Math.floor (/ (- TOP_H EXH) 2))) EXH))   ;; 按钮底边（文档/诊断用）
    ;; ④ 正文几何：留白跟正文行高走，行内公式的上/下余量同比例
    (set! PAD_X (max2 1 (Math.round (* 0.4 LHB))))
    (set! CW (- SW (* 2 PAD_X)))
    (set! TEXT_PAD (max2 0 (- GAPB 1)))   ;; 传给 draw_text_px 的 y（= 行框顶 + 它）
    (set! LINE_ASC (- BASB 1))            ;; 行顶 → 文字基线（与 draw_text_px 同口径）
    (set! IMATH_PAD (max2 2 (Math.round (* 0.4 LHB))))
    (set! BOLD_DX (max2 1 (Math.round (* 0.07 FZB))))
    (set! SB_W (max2 1 (Math.round (* 0.2 LHB))))
    (set! SB_MIN (max2 4 (Math.round (* 0.667 LHB))))
    (set! pill_h (max2 1 (- LHB 2)))
    ;; ⑤ 字宽缓存作废（字号/字体变了），重新注入度量
    (set! cw_cache_b (Table.make))
    (set! cw_cache_h (Table.make))
    (MDL.set_font_metrics (half_of fid) (full_of fid) LHB)
    (MDL.set_measure_w tw_b cw_b tw_b_bold cw_b_bold)
    (MDL.set_imath_metrics (+ LINE_ASC IMATH_PAD)
                           (+ (+ (- LHB LINE_ASC) IMATH_PAD) 0)
                           LINE_ASC)
    (MDL.set_view_h (view_h))
    (MDV.set_pad_x PAD_X)      ;; 链接命中测试要知道正文左边缘（段的 x 是相对值）
    ;; 公式引擎：基准字号 = 16px × (正文字号 / 12)，即公式随正文一起缩放
    ;; （320×240 + 12px 正文下 em 基准 = 1，与改造前逐像素一致）
    (L.set_emul (/ (+ 0.0 FZB) 12.0))
    ;; 共用菜单组件（目录/设置）：几何按 SC 放大，度量喂界面号字模
    (ML.set_scale SC)
    (ML.metrics (half_of fidh) (full_of fidh) INKH TEXT_PAD GAPH)
    (ML.set_measure tw_h cw_h)
    ;; 全局字模（菜单组件、文件选择器用 (Gfx.draw_text)）：切到界面号
    (Gfx.set_font (+ 512 FZH))
    (setup_buttons)
    (set! TOC_TOP (+ TOP_H (Math.round (* 0.55 LHH))))
    (set! SET_TOP (+ TOP_H (Math.round (* 0.8 LHH))))
    ;; 栏内的**按钮**也跟文字同一条中线：右上角「退出」（exit.scm）与面板里的「返回」
    ;; （menu_list.scm）都由这里告知页眉高，它们自己算 floor((栏高−按钮高)/2)。
    (EX.set_bar_h TOP_H)
    (ML.set_bar_h TOP_H)
    (display "MDLAYOUT screen=") (display SW) (display "x") (display SH)
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " role=") (display ROLE)
    (display " fzb=") (display FZB) (display " lhb=") (display LHB)
    (display " gapb=") (display GAPB) (display " fzh=") (display FZH)
    (display " lhh=") (display LHH)
    (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
    (display " pad=") (display PAD_X) (display " cw=") (display CW)
    (display " btn=") (display open_bw) (display "x") (display BTN_H)
    (display " btn_y=") (display btn_y)
    (display " bxO=") (display open_bx)
    (display " bxT=") (display toc_bx)
    (display " bxS=") (display set_bx)
    (display " imath=") (display IMATH_PAD)
    (display " inkb=") (display INKB)
    (display " exw=") (display EXW) (display " exb=") (display EXB)
    (display " toc_top=") (display TOC_TOP)
    (display " set_top=") (display SET_TOP)
    (display " menu_row=") (display (menu_row_h))
    (display " bw=") (display toc_bw)
    (newline)
    #t))

;; 菜单条目（ml = app/lib/menu_list.scm 的 item：文本 r g b 缩进 指示灯 选中 r g b）
(define ml_item
  (lambda (text c indent lamp csel)
    (ML.item text (get_item c 0) (get_item c 1) (get_item c 2) indent lamp
             (get_item csel 0) (get_item csel 1) (get_item csel 2))))

;; ---- 主题：切换 / 记忆 ---------------------------------------------------

;; 把主题同步给**共用的**控件（菜单组件的选中底色/滚动条/指示灯/返回键、宿主的退出键）
;; 以及数学公式排版引擎的线段混合方式。这些控件默认就是深色主题的色值，所以不切主题时
;; 它们逐像素不变。
(define apply_shared_colors
  (lambda ()
    (ML.set_colors P_MENU_HL P_MENU_BAR P_MENU_THUMB P_LAMP_ON P_LAMP_OFF
                   P_EXIT_BG P_EXIT_BORDER P_EXIT_TEXT)
    (EX.set_style P_EXIT_BG P_EXIT_BORDER P_EXIT_TEXT P_EXIT_ACTIVE)
    ;; 公式里的矢量符号（根号/括号/⊢ ↔ ⟨⟩…）是**抗锯齿直线**画的，混合方式必须跟着
    ;; 底色走：加色（3）在深底上像"发光笔画"，但在浅底上会把深色墨迹加成**纯白**
    ;; （明亮主题下整条符号消失）。这里直接按页面底色的亮度自动选，新加主题不用管。
    (D.set_blend (line_blend_for P_PAGE_BG))
    #t))

;; 线条混合方式（(Gfx.draw_line_aa_mode) 的 mode）：深底 3 = 加色，浅底 1 = 按覆盖率
;; 不透明混合。判据是页面底色的 ITU-R BT.601 亮度（299R+587G+114B，阈值 128/255）。
;; 用"底色亮度"而不是主题 id：**加一套新配色不必再告诉这里该用哪种混合**。
(define line_blend_for
  (lambda (c)
    (define y (+ (* 299 (get_item c 0))
                 (+ (* 587 (get_item c 1)) (* 114 (get_item c 2)))))
    (if (> y 128000) 1 3)))

;; 应用主题 id（越界/非法 → 不生效）。三件事：取色 → 同步共用控件 → 记住选择。
;; 只改颜色，**不重排版**（排版与颜色无关），所以换主题是零成本的即时操作。
(define apply_theme
  (lambda (id)
    (if (TH.select id)
        { (load_palette)
          (apply_shared_colors)
          (set! theme_id (TH.current))
          ;; 只在「磁盘上的值与本次要用的不同」时才写盘（与 apply_font 同一套路）：
          ;; 冷启动时 load_theme 已把读到的值记进 theme_saved，这次就变成空操作。
          (if (== theme_id theme_saved)
              #f
              { (Fs.write THEME_PATH (String.atom_to_string theme_id))
                (set! theme_saved theme_id) })
          (display "MDTHEME id=") (display theme_id)
          (display " name=") (display (TH.name theme_id)) (newline) }
        #f)
    #t))

;; 启动时读回上次的选择。记录缺失/被改坏（不是合法主题 id）→ 用默认主题 0。
;;
;; 判“解析失败”用 (number? v)，**不是 (null? v)**：String.parseNumber 失败时返回的是
;; #undefined（manual §6.2.6），而 (null? #undefined) 为假——用 null? 会把 #undefined
;; 当成合法值交给 (Math.floor)，直接抛运行时错误（实测：data/md-theme.txt 末尾多一个
;; 换行就整个 App 启动即死）。load_font_pref / load_mode 里同样的坑已一并改掉。
(define load_theme
  (lambda ()
    (define s (Fs.read THEME_PATH))
    (define v #f)
    (define id 0)
    (if (null? s) #f
        { (set! v (String.parseNumber (trim_ws s)))   ;; 容忍用户编辑器留下的换行
          (if (number? v)
              { (set! v (Math.floor v))
                ;; 先确认是合法 id 再记进 theme_saved：否则 apply_theme 会以为
                ;; "磁盘上就是这个值"而跳过写盘，下次启动还得重来一遍。
                (if (TH.select v)
                    { (set! theme_saved v)
                      (set! id v) }
                    #f) }
              #f) })
    (apply_theme id)
    #t))

;; ---- 显示模式（富文本 / 纯文本）------------------------------------------
;; 见文件头「两种阅读模式」：
;;   mode_pref = 0 自动（按后缀：.md/.markdown → 富文本，其它 → 纯文本）
;;               1 强制富文本   2 强制纯文本     （落盘 data/md-mode.txt）
;;   rich_mode = 当前文档的**有效**模式（1 富文本 / 0 纯文本）——每次 open_path 重算。
(define MODE_PATH "data/md-mode.txt")
(define MODE_AUTO 0)
(define MODE_RICH 1)
(define MODE_PLAIN 2)
(define MODE_ROWS 3)        ;; 设置面板里"显示"占几行（自动/富文本/纯文本）
(define mode_pref MODE_AUTO)
(define mode_saved -1)      ;; 已落盘的 mode_pref（-1 = 还不知道）；避免重复写盘
(define rich_mode 1)

;; 有效模式：自动时看后缀（md/markdown，大小写不敏感、无后缀 → 纯文本），否则看强制项
(define mode_for_path
  (lambda (p)
    (if (== mode_pref MODE_AUTO)
        (if (== (FSX.ext_match (FSX.leaf p) "md,markdown") 1) 1 0)
        (if (== mode_pref MODE_RICH) 1 0))))

;; 把有效模式装进三个下层模块（md_view 会转给 md_parse / md_stream），并打诊断行
(define apply_rich_mode
  (lambda (r)
    (set! rich_mode r)
    (MDV.set_plain (if (== r 1) 0 1))
    (display "MDMODE rich=") (display rich_mode)
    (display " pref=") (display mode_pref) (newline)
    #t))

(define mode_name
  (lambda (i)
    (if (== i MODE_AUTO) "自动（按后缀）"
        (if (== i MODE_RICH) "富文本" "纯文本"))))

;; 落盘（只在变化时写；冷启动读到合法值时 mode_saved 已就位 → 空操作）
(define save_mode
  (lambda ()
    (if (== mode_pref mode_saved)
        #f
        { (Fs.write MODE_PATH (String.atom_to_string mode_pref))
          (set! mode_saved mode_pref) })
    #t))

;; 启动时读回上次的选择；缺失/被改坏（非 0..2）→ 自动
(define load_mode
  (lambda ()
    (define s (Fs.read MODE_PATH))
    (define v #f)
    (if (null? s) #f
        { (set! v (String.parseNumber (trim_ws s)))
          (if (number? v)
              { (set! v (Math.floor v))
                (if (and (>= v 0) (<= v 2))
                    { (set! mode_pref v)
                      (set! mode_saved v) }
                    #f) }
              #f) })
    #t))

;; 设置面板里选中某个显示模式：立即对**当前文档**生效（重新解析排版、保留阅读位置），
;; 并落盘供下次启动沿用。三种选择对任何文件后缀都成立（"自动"才看后缀）。
(define set_mode_pref
  (lambda (p)
    (if (and (>= p 0) (<= p 2))
        { (set! mode_pref p)
          (save_mode)
          (if (== MDV_ok 1)
              (reopen_keep 1)
              (if (> (String.length cur_path) 0)
                  (open_path cur_path cur_title)
                  (open_prompt))) }
        #f)
    #t))

;; 重新打开当前文档并尽量留在原处（换字模 / 换显示模式后）：
;; 锚点是 (段号, 段内 dy)，ratio 用来把 dy 按行高变化换算（换模式时行高不变 → 1）。
(define reopen_keep
  (lambda (ratio)
    (define a #f)
    (define seg 0)
    (define dy 0)
    (set! a (MDV.anchor))
    (set! seg (get_item a 0))
    (set! dy (Math.floor (* (get_item a 1) ratio)))
    (open_path cur_path cur_title)
    (if (== MDV_ok 1)
        { (MDV.set_anchor seg dy)
          (MDV.ensure seg)
          (sync_scroll) }
        #f)
    #t))

;; ---- 正文样式 → 颜色 -----------------------------------------------------

;; 正文段（按样式查色）。字重已改由 draw_seg 的 bold_seg? 走真实 Bold/宿主合成粗体，
;; style_weight 仅为历史字段保留（不再参与绘制）。
(define cr 205) (define cg 214) (define cb 228) (define style_weight 1)

;; 把调色板颜色装进 cr/cg/cb（绘制端与 tex_draw 都读这三个）
(define use
  (lambda (c)
    (set! cr (get_item c 0))
    (set! cg (get_item c 1))
    (set! cb (get_item c 2))
    #t))

;; 与 md_layout 的 style_is_bold 同一口径：正文加粗 + H1/H2；H3 保持常规 + 下划线。
(define bold_seg?
  (lambda (st)
    (or (== st MDL.ST_BOLD) (== st MDL.ST_H1) (== st MDL.ST_H2))))

(define set_style_color
  (lambda (st)
    (if (== st MDL.ST_BODY)
        { (use P_BODY) (set! style_weight 1) } #f)
    (if (== st MDL.ST_BOLD)
        { (use P_BOLD) (set! style_weight 2) } #f)
    (if (== st MDL.ST_CODE)
        { (use P_CODE) (set! style_weight 1) } #f)
    (if (== st MDL.ST_LINK)
        { (use P_LINK) (set! style_weight 1) } #f)
    ;; 注意：「伪粗体」= 同一行按 BOLD_DX 偏移重复描（字模没有粗体字形）。
    ;; 描 3 次对汉字会糊成一团（笔画粘连），故最多描 2 次；标题层级差异靠
    ;; 颜色深浅（各主题按自己的对比度调 h1/h2/h3）+ 段前留白 + 分隔线表达。
    (if (== st MDL.ST_H1)
        { (use P_H1) (set! style_weight 2) } #f)
    (if (== st MDL.ST_H2)
        { (use P_H2) (set! style_weight 2) } #f)
    (if (== st MDL.ST_H3)
        { (use P_H3) (set! style_weight 1) } #f)
    (if (== st MDL.ST_CODEBLOCK)
        { (use P_CODEBLOCK) (set! style_weight 1) } #f)
    (if (== st MDL.ST_BULLET)
        { (use P_BULLET) (set! style_weight 1) } #f)
    (if (== st MDL.ST_TABLE_SEP)
        { (use P_TABLE_SEP) (set! style_weight 1) } #f)
    (if (== st MDL.ST_QUOTE_BAR)
        { (use P_QUOTE_BAR) (set! style_weight 1) } #f)
    ;; 表格的上下框线 / 表头下框线（只在表格宽度内画）
    (if (== st MDL.ST_HR)
        { (use P_HR) (set! style_weight 1) } #f)
    ;; 二级标题左侧装饰竖线（深色主题 #66ccff）
    (if (== st MDL.ST_H2BAR)
        { (use P_H2BAR) (set! style_weight 1) } #f)
    ;; 行内图片的降级占位文本（一期不支持行内插图）
    (if (== st MDL.ST_IMAGE_TEXT)
        { (use P_IMAGE_TEXT) (set! style_weight 1) } #f)
    ;; 块级/行内数学公式：与 mathjax 同档的前景色
    (if (== st MDL.ST_MATH)
        { (use P_MATH) (set! style_weight 1) } #f)
    (if (== st MDL.ST_IMATH)
        { (use P_IMATH) (set! style_weight 1) } #f)
    #t))

;; ---- 状态 ----------------------------------------------------------------

(define MDV_ok 0)              ;; 1 = 流式文档（md_view），0 = 提示文案（notice）
(define notice_lines (cdr '(0)))  ;; 提示文案的显示行（整篇排版，内容极小）
(define notice_h 0)           ;; 提示文案总高
(define toc_scanned 0)        ;; 目录已覆盖的段数（= 索引推进到的段数，诊断/进度）
(define toc_gen_seen -1)      ;; 已反映到 toc_items 的目录世代号（增量刷新用）
;; 面板关闭后的若干帧里把宿主「退出」热区清零（>0 生效）：
;;   面板的「返回」键与阅读页的「退出」键**同位置**，而宿主的退出热区判定发生在触摸**边沿**
;;   （早于 App 的下一拍）。面板关闭的那一帧阅读页会重新登记热区，于是同一次点按会被宿主
;;   再判成"返回请求"，进而在阅读页弹出全局退出确认框（WASM 实测踩到）。静音几帧即可，
;;   阅读页的退出键本身仍由 EX 的电平兜底路径响应，不丢功能。
(define exitbtn_mute 0)
(define content_h 0)          ;; 全文档总高（像素；未索引部分为估算，仅用于滚动条/百分比）
(define scroll 0)             ;; 纵向滚动偏移（像素，**由锚点派生**的只读快照）
(define cur_title "")         ;; 当前文档标题（没有文档时为 App 名）
(define cur_path "")          ;; 当前文档路径（"" = 没有打开文档；换字模后据此重新排版）
(define ts 0)                 ;; 定时器编号

;; ---- 启动首帧（先安抚，再干活）----------------------------------------------
;; boot 只画提示并立刻 return，重活交给**第一个常规拍**（boot_work）——完整理由见文件头
;; 「启动两拍」。这里只留两个状态量：
;;   · boot_stage：0 = 还没有内容（只能画启动提示）；1 = 阅读页 / 空状态提示可用。
;;     on_tick 的头一拍、EX 的重绘回调 draw_screen、open_path 的具名提示都看这一位。
;;   · splash_msg：启动提示的第二行。boot 里是通用的「正在启动…」，open_path 拿到具体
;;     文档后改写成「正在排版 xxx.md…」。
;; 注意：**不额外装一个“短启动拍”**。曾经试过 boot 装 16ms、boot_work 做完再换回 60ms，
;; 结果常规拍的相位整体漂移了几帧（宿主的周期定时器按“触发时刻 + interval”重排，见
;; app/verlet.scm 文件头），端到端用例里按帧注入的轻点就落在了两次采样之间。
;; 现在 boot 装的仍是 TICK_MS 的常规拍（与改造前逐字一致），只在回调头上多一个阶段
;; 判断：相位、节奏、set_tick 的用法全部不变。
(define boot_stage 0)
(define splash_msg "正在启动…")
;; 「正在排版 xxx.md…」这一帧只在文档够大时才画（见 open_path）：小于这个值，排版本身
;; 只几十 ms，多推一帧全屏是净亏损（掌机 SPI 推一屏约 30ms）。
(define SPLASH_MIN_BYTES 32768)

;; ---- 节拍（本 App 的每拍周期）----------------------------------------------
;; 阅读页每拍重绘整屏：**常规 60ms（≈16fps）够省电，但跟手场景不够用**——
;; 拖动与滚轮缓动的跟手上限就是节拍频率，60ms 的拍子再准也只能 16fps 地跳
;; （实测拖动每拍 6.5~19.4px 的大步）。所以两档：
;;   · 60ms（TICK_MS）——静止阅读/后台索引；
;;   · 16ms（FAST_TICK_MS，≈60Hz）——手指按住有位移、滚轮缓动未完成、
;;     以及文件选择器活动期间（它自己要求 16ms）。
;; 节拍的提升是**统一决策**的（见 pace_tick）：早期把 set_tick 散布在多处，两处
;; 各自 set_tick 会互相改回去（2026-11-20 那次选择器就因此掉到 16fps）。
;; 另外组件本身不装定时器（上游每轮事件循环对同一进程只触发一个定时器回调，
;; 同进程两个 interval 会互相错开、两拍都掉到 ~64ms，实测）。
(define TICK_MS 60)
(define tick_ms TICK_MS)    ;; 当前节拍周期（set_tick 的幂等判据，见下）
(define set_tick
  (lambda (ms)
    ;; 幂等：值没变就什么都不做。滚轮每拍都要“确认节拍”（见 handle_wheel），
    ;; 不判等会每拍 clear+set 一次定时器（无谓的堆分配，且节拍相位被反复重置）。
    (if (== ms tick_ms)
        #f
        { (System.clear_interval ts)                 ;; 安全：回调体在 fire_expired_timers
          (set! ts (System.set_interval ms on_tick)) ;; 返回之后才执行，不会 UAF
          (set! tick_ms ms) })))

;; ---- 输入状态 ------------------------------------------------------------

(define prev_down 0)          ;; 上一拍触屏电平
(define drag_last 0)          ;; 上一拍触点 y
(define drag_total 0)         ;; 本次按压累计位移（判定"拖动 or 轻点"）
(define press_x 0)
(define press_y 0)
(define key 0)
(define hit_url "")
(define dyy 0)

;; ---- 滚轮（原生通道，WASM GUI 专有）--------------------------------------
;; 背景：宿主的 GUI 滚动控件直接吃 key_event->wheel_dy（按像素落位），而灵机 App
;; 只能看触屏电平。页面过去对 App 运行态把滚轮**合成为一根手指**，对长文档有三个
;; 结构性缺陷（详见 am_native_Touch.h 的 (Touch.wheel_enable)）：合成手指走不出画布
;; （每 4 格重按一次）、重按被合进上一段手势（触点从画布顶“瞬移”回中心 = 一段凭空
;; 的反向位移）、起手点（中心 → 首格）的位移与 DOWN 同一拍而被整段丢掉。实测在
;; 320x240 / 60ms 拍下：滚 5 格只前进 56px（应 140px），继续滚还会倒回去。
;;
;; 现在：boot 里认领原生通道（wheel_enable），页面不再合成手指，而是把像素增量
;; **原样**交过来（一格 100 deltaY = 28 像素；页面不做平滑，平滑由下面 handle_wheel
;; 在本 App 自己的拍子里做）。
;; 节拍：见下方「跟手节拍」——有滚轮活动期间同样提到 FAST_TICK_MS。
;; 掌机/桌面没有滚轮源（wheel_available=#f），WHEEL_OK 恒 0，下面全部走空，
;; 行为与改造前完全一致。
(define WHEEL_OK 0)            ;; 1 = 本平台有原生滚轮通道且已认领
(define WHEEL_IDLE_TICKS 9)    ;; 连续多少拍没滚轮增量就回常规节拍（9×16ms ≈ 144ms）
(define WHEEL_GAIN 0.45)       ;; 一拍吃掉剩余量的比例（≈ GUI 滚轮通道的手感：一格 ~90ms 走完）
(define wheel_total 0)         ;; 本拍取到的滚轮增量（帧缓冲像素，正 = 内容上滚）
(define wheel_rest 0)          ;; 还没落位的剩余量（缓动用；整数值，必然归零）
(define wheel_idle 0)          ;; 连续多少拍没收到滚轮增量

;; ---- 跟手节拍（触屏拖动 / 滚轮缓动共用）------------------------------------
;; 常规拍 60ms 是为了「整屏重绘」省电（~16fps）；但**拖动跟手的上限就是拍子**：
;; 60ms 拍只能 16fps，手指移动被量化成 6~20px 的大步（实测：慢拖每拍 6.5px、
;; 快拖 19.4px，拍间隔 66.6ms）——这就是“拖动不够丝滑”的全部原因。
;; 所以：手指按住且有位移、或滚轮缓动没走完时，把节拍提到 FAST_TICK_MS（≈60Hz）；
;; 安静 DRAG_IDLE_TICKS 拍后回常规。与文件选择器的做法一致（它自己也提到 16ms），
;; 但**统一由 pace_tick 一个地方决定**——两个地方各自 set_tick 会互相改回去。
(define FAST_TICK_MS 16)       ;; 跟手期间的节拍（≈60Hz）
(define DRAG_IDLE_TICKS 15)    ;; 按住不动多少拍后放手（15×16ms ≈ 240ms，盖住拖顿一下）
(define drag_moved 0)          ;; 本拍触屏拖动有没有真的产生位移（handle_touch 置位）
(define drag_idle 0)           ;; 连续多少拍没有拖动位移

;; ---- 甩滑惯性（松手后继续滑）----------------------------------------------
;; 手感参数对齐宿主列表（app/lib/filepicker.scm 的 P_FLING_*、app/filemgr.scm）：
;;   · 速度用**近几拍的指数滑动平均**估，不是整段手势的平均速度——缓慢停下来的拖动
;;     不该再甩出去；松手前 120ms 内没动过就干脆不甩；
;;   · 按下即刹车（打断惯性），且这一下松手不算点按（drag_total 已保证）；
;;   · 惯性期间节拍保持 16ms（见 pace_tick），撞到上/下边界立即停（不做回弹）。
;; 速度单位是 **px/ms**（与节拍无关）：每拍推进量 = v × 实测 dt，浏览器掉帧不会让
;; 惯性变慢或变远（这就是 verlet 那条"别把物理绑在拍子上"的同一条教训）。
;; 注意：下三个速度阀值是 **320×240 基准的 px/ms**，实际用时乘 SC（分辨率越高，
;; 同样"一屏 / 秒"的手感对应的像素速度越大），见 fling_start/handle_fling。
(define FLING_MIN_V 0.20)      ;; 松手速度低于它不甩（px/ms ≈ 320px/s ≈ filepicker 的 5px/16ms）
(define FLING_VMAX 2.8)        ;; 初速上限（px/ms ≈ 45px/16ms，同 filepicker 的 VMAX）
(define FLING_VMIN 0.05)       ;; 衰减到它以下就停（px/ms ≈ 0.8px/16ms）
(define FLING_DECAY 0.88)      ;; 每 16ms 的速度保留系数（同 filepicker 的 FRICTION）
(define FLING_STALE_MS 120)    ;; 松手前这么久没动过 → 不甩
(define FLING_EMA 0.4)         ;; 速度 EMA 的新样本权重（≈ 4 拍记忆，~64ms）
(define fling_v 0)             ;; 当前惯性速度（px/ms，正 = 内容上滚）
(define fling_acc 0)           ;; 未落位的亚像素（让慢速长距离推进不丢余量）
(define fling_t 0)             ;; 上一拍推进的时刻（System.timestamp）
(define drag_v 0)              ;; 拖动速度 EMA（px/ms，正 = 内容上滚）
(define drag_vt 0)             ;; 上一次**真实位移**的时刻（速度 EMA 的 dt 基准 + 甩滑新鲜度）

;; ---- 小工具 --------------------------------------------------------------

(define new_list (lambda () (cdr '(0))))
(define mk4 (lambda (a b c d) (cons a (cons b (cons c (cons d (cdr '(0))))))))
(define mk7 (lambda (a b c d e f g)
  (cons a (cons b (cons c (cons d (cons e (cons f (cons g (cdr '(0)))))))))))

;; ---- 几何：可视高度 / 最大滚动 / 收口 ------------------------------------

(define view_h
  (lambda ()
    (- (- SH TOP_H) BOT_H)))

;; 滚动位置由 md_view 的锚点 (段号, 段内 dy) 决定；这里只做"读快照"与"刷新全局量"。
;; 统一的滚动入口：流式文档交给 md_view（跨界自动按需布局），
;; 提示文案按像素直接夹取（内容极小，无分段）。
(define scroll_by_px
  (lambda (px)
    (if (== MDV_ok 1)
        { (MDV.scroll_by px (view_h))
          (sync_scroll) }
        { (set! scroll (+ scroll px))
          (if (< scroll 0) (set! scroll 0) #f)
          (if (> scroll (max_scroll)) (set! scroll (max_scroll)) #f)
          (sync_scroll) })
    #t))

(define sync_scroll
  (lambda ()
    (set! scroll (if (== MDV_ok 1) (MDV.top_y) scroll))
    (set! content_h (if (== MDV_ok 1) (MDV.total_height) notice_h))
    #t))

(define max_scroll
  (lambda ()
    (define m (- (if (== MDV_ok 1) (MDV.total_height) notice_h) (view_h)))
    (if (< m 0) 0 m)))

(define clamp_scroll
  (lambda ()
    (sync_scroll)
    #t))

;; ---- 上次打开的文档（data/md-last.txt）----------------------------------
;;
;; 记录「上次成功打开的文档路径」，供下次从主菜单冷启动时直接续读。要点：
;;   · 只记**成功的打开**（读失败/超上限不覆盖旧记录，免得一次误触把记忆抹掉）；
;;   · 路径**原样存取**：可能来自文件选择器（资源根相对路径 "doc/a.md"），也可能
;;     来自别的 App 的启动参数（宿主绝对路径 "/home/bd4sur/linglong/doc/a.md"）；
;;     (Fs.exists) 两种写法都认，所以不需要换算/拼接；
;;   · 写失败（只读文件系统）只影响「下次能不能续读」，不影响本次阅读；
;;   · 读回时去掉首尾空白——用户可能用编辑器打开/改过这个文件。

(define is_space
  (lambda (c) (or (== c 32) (== c 9) (== c 10) (== c 13))))

(define trim_ws
  (lambda (s)
    (define n (String.length s))
    (define b 0)
    (define e n)
    (define stop 0)
    (while (and (< b e) (== stop 0))
      { (if (is_space (String.charCodeAt b s)) (set! b (+ b 1)) (set! stop 1)) })
    (set! stop 0)
    (while (and (> e b) (== stop 0))
      { (if (is_space (String.charCodeAt (- e 1) s)) (set! e (- e 1)) (set! stop 1)) })
    (String.slice s b e)))

;; 读回上次的路径；没有记录/读失败 → 空串
(define last_path_load
  (lambda ()
    (define s (Fs.read LAST_PATH))
    (if (null? s) "" (trim_ws s))))

;; 覆盖写上次的路径（空串不写：没打开过任何文档时不该制造一条空记录）
(define last_path_save
  (lambda (p)
    (if (> (String.length p) 0)
        { (Fs.write LAST_PATH p)
          (display "MDLAST save ") (display p) (newline) }
        #f)
    #t))

;; 把提示文案做成一个段落块（复用同一条解析路径，免得手工构造 AST）
(define notice_blocks
  (lambda (line1 line2)
    (MD.parse_lines (cons line1 (cons "" (cons line2 (cdr '(0))))))))

;; ---- 图片支持（方案 A：宿主解码；方案 D：取不到时画虚线框兜底）----------
;;
;; 分工（详见 doc/Markdown插图渲染可行性调研.md）：
;;   · 解析端只产出 (image 路径 alt)，不碰文件；
;;   · 排版端通过下面的 (doc_image_size) 度量回调拿原始尺寸，按正文宽等比缩放，
;;     产出一行"高度 = 图片高"的显示行（段样式 ST_IMAGE，段里带路径与 alt）；
;;   · 绘制端只调 (Gfx.draw_image ...) 让宿主解码+缩放+落屏——像素永不进解释器堆；
;;     返回 #f（文件缺失/格式不支持）时画虚线框 + alt 文本兜底。
;;
;; 路径规则：Markdown 习惯是"以文档所在目录为基准"。文档路径形如 "doc/x.md" 时
;; 基准是 "doc/"，根目录文档基准是空串；Gfx 的路径规则与 Fs 一致（相对资源根）。
(define doc_dir "")     ;; 当前文档所在目录（含结尾 '/'；根目录为空串）

(define set_doc_dir
  (lambda (path)
    (define n (String.length path))
    (define i 0)
    (define cut -1)
    (while (< i n)
      { (if (== (String.charCodeAt i path) 47) (set! cut i) #f)   ;; '/'
        (set! i (+ i 1)) })
    (if (< cut 0) (set! doc_dir "") (set! doc_dir (String.slice path 0 (+ cut 1))))))

;; Markdown 里的图片引用 → 资源根相对路径。
;; 查找顺序：① 以 '/' 开头 → 宿主绝对路径，原样交给 Gfx；② 相对**文档所在目录**；
;; ③ 回退到**资源根**（`icon/xxx.png` 这类公共资源常放在根下，而文档在 doc/ 里，
;;    又不能写 "../icon/..."——Fs/Gfx 的路径规则明确拒绝 ".."）。
(define image_path
  (lambda (p)
    (define r "")
    (if (== (String.length p) 0) p
        (if (== (String.charCodeAt 0 p) 47) p
            { (set! r (String.concat doc_dir p))
              (if (Fs.exists r) r
                  (if (Fs.exists p) p r)) }))))

;; 排版期的度量回调：(路径) → (宽 高) | #f
;; 注意 (Gfx.image_size ...) 失败时返回 #null，而 #null 在本解释器里是**真值**，
;; 这里统一归一成 #f，排版端只需判真假/类型即可（见 md_layout 的 lay_image）。
(define doc_image_size
  (lambda (p)
    (define r (Gfx.image_size (image_path p)))
    (if (null? r) #f r)))

;; ---- 数学公式（复用 app/lib/tex_*：LaTeX → 语法树 → 盒子 → op 流）----------
;;
;; 与数学公式 App（app/mathjax.scm）同一套引擎，只换输入源：
;;   · 解析：md_parse 把 `$$...$$` 解析成块级 (math 源串)、把 `$...$` 解析成行内
;;     (imath 源串)（本文件不碰 Markdown 语法）；
;;   · 度量：md_layout 调下面的 (doc_math_measure 源串 最大宽 最大高) 拿
;;     (宽 上高 下深 em)：块级公式按正文宽居中、**超宽就等比缩小 em 重排**（不是位图
;;     缩放，字形仍落在字模的清晰尺度上）；行内公式额外受行高约束（maxh，见
;;     md_layout 的 IMATH_ASC/DSC），保证它落在一行文字里不撑破段落；
;;   · 绘制：取缓存的 op 流直接画，**不重排**——滚动/翻页时每帧只做"换缓冲 + 一遍
;;     顺序绘制"，否则每帧重排公式会明显掉帧。
;;
;; 缓存键 = (源串 em)：同一段 LaTeX 在不同宽度/行高约束下会有不同的 em（块级按页宽、
;; 行内按行高），键里带 em 才不会张冠李戴；绘制端拿到段里的 em 直接命中同一份 op 流。
;; 行内公式一条屏幕可能同时出现十几条，缓存上限因此调到 48（每条 ~1-2KB op）。
;;
;; 缓存条目 = (源串 em 宽 上高 下深 op流 操作数)。tex_base 的操作缓冲是模块级单例，
;; 绘制前用 (B.set_ops 缓存流 操作数) 换回去；缓存的流此后只读（排版器每次 layout
;; 都先 reset，不会原地改旧流）。
(define MATH_CACHE_MAX 48)
;; 超长公式的最小缩放（相对**基准 em**：正文 12px 时 = 0.20；再小已不可读，超出部分靠裁剪）
(define MATH_MIN_K 0.20)
(define math_cache (cdr '(0)))  ;; (源串 em 宽 上高 下深 op流 操作数)，最近加入的在前

;; 公式的**基准 em**：tex 引擎的 em=1 对应 16px 字。本阅读器把公式跟着正文字号缩：
;; 正文 12px → 基准 em 1（与改造前逐像素一致）；正文 18px → 1.5；正文 36px → 3。
;; 于是超宽/超高时的“缩小到位”也是相对这个基准算的，不会因为字号而变形。
(define math_base_em (lambda () (/ (+ 0.0 FZB) 12.0)))

;; 按 (源串 em) 找缓存条目；em < 0 表示"只要源串匹配的那一条"（诊断/兼容用）
(define math_cache_find
  (lambda (src em)
    (define n (length math_cache))
    (define i 0)
    (define e #f)
    (define r #f)
    (while (and (< i n) (not r))
      { (set! e (get_item math_cache i))
        (if (String.equals (get_item e 0) src)
            (if (< em 0) (set! r e)
                (if (< (B.absf (- (get_item e 1) em)) 0.0005) (set! r e) #f))
            #f)
        (set! i (+ i 1)) })
    r))

(define math_cache_clear (lambda () (set! math_cache (cdr '(0))) #t))

;; 插入一条（尾部是最久未用的，满了就丢尾部）
(define math_cache_put
  (lambda (e)
    (define out (new_list))
    (define n (length math_cache))
    (define i 0)
    (while (and (< i n) (< i (- MATH_CACHE_MAX 1)))
      { (push out (get_item math_cache i))
        (set! i (+ i 1)) })
    (set! math_cache (cons e out))
    #t))

;; 以指定 em 排一条公式并缓存
(define math_build_em
  (lambda (src em)
    (define box #f)
    (define w 0.0)
    (define h 0.0)
    (define d 0.0)
    (define e #f)
    (L.set_emul em)
    (set! box (L.layout (P.parse src) 0))
    (set! w (get_item box 0))
    (set! h (get_item box 1))
    (set! d (get_item box 2))
    (set! e (mk7 src em w h d B.ops (B.count)))
    (math_cache_put e)
    e))

;; 排一条公式并满足约束：先按**基准 em** 排，再按 maxw/maxh 等比缩小 em **重排**。
;;   · maxw 是宽度上限（块级 = 正文宽；行内 = 本块正文宽）；
;;   · maxh > 0 是高度上限（行内 = 一行文字能容的上下空间；块级传 0 = 不限）。
;; 度量取整会让缩放不严格线性，因此最多补 3 轮迭代（常规一~两轮就到位）。
(define math_build
  (lambda (src maxw maxh)
    (define e #f)
    (define w 0.0)
    (define h 0.0)
    (define d 0.0)
    (define em 1.0)
    (define emin 0.2)
    (define k 0.0)
    (define round 0)
    (set! em (math_base_em))
    (set! emin (* em MATH_MIN_K))
    (set! e (math_build_em src em))
    (set! w (get_item e 2))
    (set! h (get_item e 3))
    (set! d (get_item e 4))
    (while (and (or (> w maxw) (and (> maxh 0.0) (> (+ h d) maxh))) (< round 3))
      { (set! k 1.0)
        (if (> w maxw) (set! k (B.mn k (/ maxw w))) #f)
        (if (and (> maxh 0.0) (> (+ h d) maxh))
            (set! k (B.mn k (/ maxh (+ h d))))
            #f)
        (set! em (* em k))
        (if (< em emin) (set! em emin) #f)
        (set! e (math_build_em src em))
        (set! w (get_item e 2))
        (set! h (get_item e 3))
        (set! d (get_item e 4))
        (set! round (+ round 1)) })
    ;; 诊断行（端到端测试据此断言"公式真的排了、长公式被缩放"）。
    ;; 刻意**不打印公式源码**：LaTeX 里的 \r \n \t 在 (display) 时会被解释成控制
    ;; 字符（实测 \right 会输出一个 CR，把日志行切碎、带歪端到端断言），只打长度。
    (display "MDMATH em=") (display em)
    (display " w=") (display w)
    (display " h=") (display h)
    (display " maxw=") (display maxw)
    (display " len=") (display (String.length src)) (newline)
    e))

;; 缓存里找一条**已满足约束**的条目（源串相同、宽不超、高不超）；没有返回 #f
(define math_find_fit
  (lambda (src maxw maxh)
    (define n (length math_cache))
    (define i 0)
    (define e #f)
    (define r #f)
    (define ok #f)
    (while (and (< i n) (not r))
      { (set! e (get_item math_cache i))
        (if (String.equals (get_item e 0) src)
            { (set! ok (<= (get_item e 2) maxw))
              (if (and ok (> maxh 0.0))
                  (if (> (+ (get_item e 3) (get_item e 4)) maxh) (set! ok #f) #f)
                  #f)
              (if ok (set! r e) #f) }
            #f)
        (set! i (+ i 1)) })
    r))

;; 取（或现排）一条满足约束的公式缓存条目
(define math_entry
  (lambda (src maxw maxh)
    (define e (math_find_fit src maxw maxh))
    (if e e (math_build src maxw maxh))))

;; 注入给 md_layout 的度量回调：(源串 最大宽 最大高) → (宽 上高 下深 em) | #f
(define doc_math_measure
  (lambda (src maxw maxh)
    (define hh (if (undefined? maxh) 0 maxh))
    (define e (math_entry src maxw hh))
    (if e (mk4 (get_item e 2) (get_item e 3) (get_item e 4) (get_item e 1)) #f)))

;; 画一条行内公式（绘制端已把 cr/cg/cb 按 ST_IMATH 设好）。
;; 基线跟**同一行的文字基线**对齐（y 是行顶）；裁剪矩形就是公式盒本身。
;; 段里带的 em 就是排版时用的那个 em，因此这里是纯缓存命中（缓存被挤掉才重排）。
(define draw_imath
  (lambda (src x y em)
    (define e (math_cache_find src em))
    (define w 0)
    (define h 0)
    (define d 0)
    (define base 0)
    (if e #f (set! e (math_build_em src em)))
    (if e
        { (set! w (Math.ceil (get_item e 2)))
          (set! h (get_item e 3))
          (set! d (get_item e 4))
          (set! base (+ y LINE_ASC))
          ;; 盒子顶边 = 基线 - 上高（y 向下为正）；裁剪矩形略放宽容抗锯齿笔画
          (Gfx.set_clip (- x (ssc 2)) (- (- base h) (ssc 2))
                        (+ w (* 2 (ssc 2))) (+ (+ h d) (* 2 (ssc 2))))
          (D.set_view (- x (ssc 2)) (- (- base h) (ssc 2))
                      (+ w (* 2 (ssc 2))) (+ (+ h d) (* 2 (ssc 2))))
          (B.set_ops (get_item e 5) (get_item e 6))
          (D.draw x base cr cg cb)
          (Gfx.reset_clip) }
        #f)
    #t))

;; 画一条块级公式。
;; 裁剪矩形 = 公式行（左右放宽容抗锯齿线段），与 mathjax 的视口裁剪同一机制。
(define draw_math
  (lambda (src x y h)
    (define e (math_entry src CW 0))
    (define bw 0)
    (define bh 0)
    (if e
        { (set! bw (Math.ceil (get_item e 2)))
          (set! bh (get_item e 3))
          (Gfx.set_clip (- x (ssc 2)) y (+ bw (* 2 (ssc 2))) h)
          (D.set_view (- x (ssc 2)) y (+ bw (* 2 (ssc 2))) h)
          (B.set_ops (get_item e 5) (get_item e 6))
          (D.draw x (+ y (+ MDL.MATH_PAD bh)) cr cg cb)
          (Gfx.reset_clip) }
        #f)
    #t))

;; 虚线框兜底（方案 D）：沿矩形边画亮/暗相间的短线段 + alt 文本（尺寸随厚度比例缩放）
(define draw_dashed_rect
  (lambda (x y w h c)
    (define k 0)
    (define on 1)
    (define dsh 0)
    (define lw 0)
    (set! dsh (ssc 3))
    (set! lw (ssc 1))
    (while (< k w)
      { (if (== on 1)
            { (fr (+ x k) y dsh lw c)
              (fr (+ x k) (- (+ y h) lw) dsh lw c) }
            #f)
        (set! on (if (== on 1) 0 1))
        (set! k (+ k dsh)) })
    (set! k 0)
    (set! on 1)
    (while (< k h)
      { (if (== on 1)
            { (fr x (+ y k) lw dsh c)
              (fr (- (+ x w) lw) (+ y k) lw dsh c) }
            #f)
        (set! on (if (== on 1) 0 1))
        (set! k (+ k dsh)) })
    #t))

(define draw_image_missing
  (lambda (x y w h alt)
    (draw_dashed_rect x y w h P_IMG_DASH)
    (tx (MDL.clip_text (if (> (String.length alt) 0)
                            (String.concat "[图片] " alt)
                            "[图片缺失]")
                       (- w (* 2 (ssc 4))))
        (+ x (ssc 4)) (+ y (Math.floor (/ (- h LHB) 2)))
        P_IMAGE_TEXT)
    #t))

;; ---- 打开文档：读文本 → 解析 → 排版 --------------------------------------

;; 按**路径**打开（冷启动续读、文件选择器、被别的 App 拉起，三条路共用这一条链路）。
;;
;; 两种显示模式：
;;   stream（正常）：一切交给 md_view —— 打开时只切出并布局**第一段**（首屏 ~60-80ms），
;;                   其余段在后台按拍建索引，滚动时按需布局（见 on_tick / handle_touch）。
;;   notice（兜底）：文件读不出来/超上限时，把两条提示排成一个小文档（整篇排版，
;;                   内容只有两段），仍用同一套绘制代码。
(define open_path
  (lambda (path title)
    (define fsize 0)
    (define ok #f)
    (define msg #f)
    ;; 换文档：旧公式缓存的 op 流不再需要。必须在 MDV.open 之前清——
    ;; 打开时会立刻排版首段（公式在那一刻就会排好并进缓存）。
    (math_cache_clear)
    (set! cur_title title)
    (set! cur_path path)
    (set_doc_dir path)
    ;; 显示模式：按后缀/强制项算一次再打开（必须在 MDV.open 之前——它决定解析方式）
    (apply_rich_mode (mode_for_path path))
    (set! fsize (Fs.size path))
    (if (null? fsize)
        (set! msg (notice_blocks "读取失败：文件不存在或不可读。"
                                 "点底栏「打开」重新选一个文件。"))
        (if (> fsize DOC_MAX)
            (set! msg (notice_blocks
                        (String.concat "文档过大（"
                                       (String.concat (String.atom_to_string fsize) " 字节）："))
                        "本阅读器上限 1MB。"))
            { ;; 首帧安抚：告诉用户正在排的是哪一篇。只有**大文档**才画：
              ;;   · 掌机上这一帧落在 MDV.open（首段解析 + 排版）之前，正好把等待时间显示满；
              ;;   · 小文档排版本身只几十 ms，多推一帧全屏反而白花一次 SPI（320×240 ≈ 30ms）；
              ;;   · WASM 上这帧看不见（栈不退空不合成），但只有 5 个 Gfx 调用，可忽略。
              (if (and (== boot_stage 0) (> fsize SPLASH_MIN_BYTES))
                  { (set! splash_msg (String.concat "正在排版 "
                                                    (String.concat (FSX.leaf path) "…")))
                    (draw_splash) }
                  #f)
              (set! ok (MDV.open path CW doc_image_size SEG_TARGET CACHE_LINES))
              (if ok #f (set! msg (notice_blocks "读取失败。" "文件可能已被删除或不可读。"))) }))
    (open_finish ok msg)
    #t))

;; 空状态：没有任何可续读的文档时的提示页（由用户自己挑一篇）。
;; 复用 open_finish 的 notice 路径（整篇排版），所以点按/键盘的落点与错误提示一致：
;; 底栏「打开」、点按正文、Enter 三条路都通向文件选择器。
(define open_prompt
  (lambda ()
    (set! cur_title "Markdown 阅读器")
    (set! cur_path "")
    (set_doc_dir "")
    (open_finish #f (notice_blocks "还没有打开文档。"
                                   "点底栏「打开」选一个文件（任意类型，按文本打开）；也可点按本页或按 Enter。"))
    (display "MDEMPTY") (newline)
    #t))

;; 冷启动（无启动参数）：续读上次的文档；记录缺失/文件已不在 → 空状态提示。
(define boot_open
  (lambda ()
    (define p (last_path_load))
    (if (and (> (String.length p) 0) (Fs.exists p))
        { (display "MDLAST resume ") (display p) (newline)
          (open_path p (FSX.strip_ext (FSX.leaf p))) }
        { (display "MDLAST none ") (display p) (newline)
          (open_prompt) })
    #t))

;; 打开完成后的公共收尾（正常/兜底两条路共用）
(define open_finish
  (lambda (ok msg)
    (set! img_seen -1)
    (set! toc_items (cdr '(0)))
    (set! toc_open 0)
    (set! toc_scanned 0)
    (set! scroll 0)
    (if ok
        { (set! MDV_ok 1)
          (set! notice_lines (cdr '(0)))
          (set! notice_h 0)
          (index_work IDX_BYTES)         ;; 开屏后立刻推进一点索引（目录/估算随之更新）
          (set! toc_gen_seen -1)
          ;; 成功打开才记住路径：失败（缺文件/超上限）不应抹掉上次的好记录
          (last_path_save cur_path) }
        { (set! MDV_ok 0)
          (set! notice_lines (MDL.layout msg CW doc_image_size))
          (set! notice_h (MDL.total_height notice_lines)) })
    (sync_scroll)
    ;; 诊断行（宿主 stdout / 浏览器控制台；端到端测试据此断言解析与排版规模）
    (display "MDSTAT blocks=")
    (display (if (== MDV_ok 1) (MDV.blocks_total) 1))
    (display " lines=")
    (display (if (== MDV_ok 1) (MDV.lines_total) (length notice_lines)))
    (display " images=")
    (display (if (== MDV_ok 1) (MDV.images) 0))
    (display " height=")
    (display content_h)
    (display " title=")
    (display cur_title)
    (display " seg=")
    (display (if (== MDV_ok 1) (MDV.count) 0))
    ;; 内存/分段诊断（工具链与回归测试用于守"不涨池也能读大文件"的预算）
    (display " heap=")
    (display (get_item (System.memstat) 3))
    (display " cache=")
    (display (if (== MDV_ok 1) (MDV.cache_lines) 0))
    (display " mode=")
    (display (if (== rich_mode 1) "rich" "plain"))
    (newline)
    #t))

;; ---- 文件选择器（可复用组件 app/lib/filepicker.scm）---------------------
;; 用户挑文档的唯一入口：在整棵资源树里浏览，选中即按上面的同一条链路打开。
;; 活动期间**不调 (EX.check)**——返回请求归选择器消费（= 取消选择）。

;; 底栏三个按钮：「打开」（最右）/「目录」/「设置」。几何全部由 (setup_buttons) 按
;; 界面行高与**标签实测宽**现算（见 layout_init）：320×240 基准下 = 44×18，右缘距屏缘 6。

(define hit_open_btn
  (lambda (px py)
    (if (and (>= px open_bx) (< px (+ open_bx open_bw)))
        (if (and (>= py btn_y) (< py (+ btn_y BTN_H))) 1 0)
        0)))

;; 按钮标签的墨迹顶：水平居中由 btn_label 负责；纵向按**墨迹盒**在按钮内居中，
;; 与栏内文字同一条中线（见 bar_text_y 的说明）。
(define btn_text_y
  (lambda () (+ btn_y (max2 0 (Math.floor (/ (- BTN_H INKH) 2))))))

(define draw_open_btn
  (lambda ()
    (fr open_bx btn_y open_bw BTN_H P_BTN_BG)
    (drct open_bx btn_y open_bw BTN_H P_BTN_BORDER)
    (btn_label "打开" open_bx open_bw (btn_text_y) P_BTN_TEXT)
    #t))

(define start_picker
  (lambda ()
    { (display "MDOPEN picker") (newline)
      ;; 扩展名过滤传 ""（全部）：本阅读器能把**任何**文件当文本打开（见文件头
      ;; 「文档来源」），所以选择器里也应当一个不落地列出来。
      (FP.start "打开文件" "")
      ;; 选择器活动期间提速到 60Hz（拖动跟手，见 TICK_MS 处注释）
      (set_tick (FP.tick_ms)) }))

;; 选择器每拍：0 进行中 / 1 已选中 / 2 已取消
(define tick_picker
  (lambda ()
    (define r 0)
    (define picked "")
    (set! r (FP.step))
    (if (== r 1)
        { (set! picked (FP.result))
          (FP.reset)
          (set_tick TICK_MS)          ;; 选择器结束：回到常规节拍
          (display "MDOPEN picked ") (display picked) (newline)
          (open_path picked (FSX.strip_ext (FSX.leaf picked))) }
        #f)
    (if (== r 2)
        { (FP.reset)
          (set_tick TICK_MS)
          (draw_all) }
        #f)
    #t))

;; ---- 目录（TOC）---------------------------------------------------------
;; 策略与主流低资源长文本阅读器一致：**快速打开 → 流式渲染 → 后台异步扫全文建目录**。
;;
;;   · 打开时只切/排第一段（~90ms），用户立刻可读；与此同时 `bg_work` 每拍用
;;     IDX_BYTES 的预算往后切段，**切段时顺手提取该段标题**（md_view.scan 里的
;;     headings_of：只判行首 '#'，跳过围栏与引用块，不解析不排版、不额外读盘）
;;     ⇒ 目录是索引的副产品，1MB 文档约 5s 就长齐（实测 153 → 2221 条）。
;;   · 段真正被排版时，md_view 会用**布局给出的精确 y** 覆盖该段的廉价条目。
;;   · 面板打开期间索引继续跑（IDX_BYTES_TOC 放大预算，面板渲染很轻），并用
;;     目录世代号 `(MDV.toc_gen)` 做**增量刷新**——只有条目真的变了才重建列表，
;;     不每拍 O(条目数) 重算；条目只追加在尾部，选中项下标不会失效。
;;   · 标题栏在未扫完时显示 "n 条 · x%"；跳转 = 设锚点 → 布局该段 → 用标题文本
;;     把估算 dy 精修到精确 y（见 md_view.toc_jump）。
;;
;; 面板是全屏覆盖式：自己消费输入与推屏；活动期间**不调 (EX.check)**，
;; 返回请求（硬 A/ESC）改为"关闭面板"（与文件选择器同一思路）。

(define toc_items (cdr '(0)))   ;; 当前文档目录：(层级 段号 种类 数值 文本) 的列表
(define toc_open 0)             ;; 1 = 面板打开
(define TOC_TOP 26)             ;; 条目区起始 y（layout_init 按页眉高现算）
(define MENU_ROW_K 1.6)         ;; 菜单项高度 = 界面行高 × 1.6（触屏点按更好按）

;; 菜单行高（共用组件 app/lib/menu_list.scm 的条目高；行内文字居中由组件按
;; (ML.metrics 传入的墨高/内缩/空隙) 自己算，这里只给行高）。
(define menu_row_h (lambda () (max2 1 (Math.floor (* LHH MENU_ROW_K)))))
(define hit_toc_btn
  (lambda (px py)
    (if (and (>= px toc_bx) (< px (+ toc_bx toc_bw)))
        (if (and (>= py btn_y) (< py (+ btn_y BTN_H))) 1 0)
        0)))

(define draw_toc_btn
  (lambda ()
    (fr toc_bx btn_y toc_bw BTN_H P_BTN_BG)
    (drct toc_bx btn_y toc_bw BTN_H P_BTN_BORDER)
    (btn_label "目录" toc_bx toc_bw (btn_text_y) P_BTN_TEXT)
    #t))

(define toc_refresh
  (lambda ()
    (set! toc_items (MDV.toc_list))
    #t))

;; 目录条目 → 通用菜单条目（样式全在这里配：层级颜色 / 缩进 / 高亮态颜色）
;;   一级最亮、二三级渐暗；缩进按层级；被高亮时用同色系的更深（深色主题）/更深（明亮）一档。
;;   颜色全部来自调色板（toc_l1..3 常态、toc_s1..3 选中态）。
(define toc_menu_items
  (lambda ()
    (define n (length toc_items))
    (define i 0)
    (define it #f)
    (define lvl 0)
    (define out (new_list))
    (define txt "")
    (while (< i n)
      { (set! it (get_item toc_items i))
        (set! lvl (get_item it 0))
        (set! txt (get_item it 4))
        (if (== lvl 1)
            (push out (ml_item txt P_TOC_L1 (- lvl 1) 0 P_TOC_S1))
            (if (== lvl 2)
                (push out (ml_item txt P_TOC_L2 (- lvl 1) 0 P_TOC_S2))
                (push out (ml_item txt P_TOC_L3 (- lvl 1) 0 P_TOC_S3))))
        (set! i (+ i 1)) })
    out))

;; 打开面板：选中项默认落在"当前阅读位置之前最近的标题"上。
;; 条目形状 = (层级 段号 种类 数值 文本)；种类 0 = 段内精确 y，1 = 段内码点偏移（估算）。
(define toc_open_panel
  (lambda ()
    (define n 0)
    (define i 0)
    (define it #f)
    (define seg 0)
    (define a (MDV.anchor))
    (define aseg (get_item a 0))
    (define ady (get_item a 1))
    (define near 0)
    (toc_refresh)
    (set! toc_gen_seen (MDV.toc_gen))
    (set! n (length toc_items))
    (set! i 0)
    (while (< i n)
      { (set! it (get_item toc_items i))
        (set! seg (get_item it 1))
        (if (< seg aseg)
            (set! near i)
            (if (and (== seg aseg) (== (get_item it 2) 0) (<= (get_item it 3) ady))
                (set! near i)
                #f))
        (set! i (+ i 1)) })
    ;; 交给通用菜单组件：条目样式 + 行高（字号行高 × 1.6）+ 视口（页眉与页脚之间）
    (ML.reset (toc_menu_items) (menu_row_h))
    (ML.geom 0 TOC_TOP SW (- (- SH BOT_H) TOC_TOP))
    (ML.back_top_right SW)          ;; 菜单自己的返回键（右上角，与阅读页「退出」同位）
    (App.set_exit_button 0 0 0 0)   ;; 停用宿主「退出」热区（右上角归本面板，避免误触全局退出）
    (ML.set_sel near)
    (set! toc_open 1)
    (display "MDTOC n=") (display n) (newline)
    #t))

(define toc_close
  (lambda ()
    (set! toc_open 0)
    (set! exitbtn_mute 4)      ;; 见 exitbtn_mute 注释
    #t))

;; 跳到第 i 条（视图层负责：设锚点 → 布局该段 → 用标题文本精修到精确 y）
(define toc_jump
  (lambda (i)
    (define n (length toc_items))
    (if (and (>= i 0) (< i n))
        { (MDV.toc_jump i)
          (sync_scroll)
          (display "MDJUMP i=") (display i) (newline)
          (set! toc_open 0) }
        #f)
    #t))

;; 面板绘制：底色 → **列表（组件绘制，含拖动滚动/高亮/滚动条）** → 页眉页脚盖住边界半行
(define draw_toc_panel
  (lambda ()
    (define n (length toc_items))
    (define hx 0)
    (fr 0 0 SW SH P_PANEL_BG)
    (ML.draw)
    (if (== n 0)
        (txh (MDL.clip_text (if (MDV.toc_done) "（本文没有 1~3 级标题）" "（正在扫描全文标题…）")
                            (- SW (* 2 PAD_X)))
             PAD_X TOC_TOP P_HEADER_DIM)
        #f)
    ;; 页眉：标题 + 条目数/扫描进度（左对齐排在标题后，右侧留给返回键）
    (fr 0 0 SW TOP_H P_HEADER_BG)
    (txh "目录" PAD_X (bar_text_y TOP_H) P_HEADER_TEXT)
    (set! hx (+ (+ PAD_X (tw_h "目录")) (Math.round (* 0.5 LHH))))
    (if (not (MDV.toc_done))
        (txh (String.concat (String.atom_to_string n)
                            (String.concat " 条 · "
                              (String.concat (String.atom_to_string (MDV.index_progress)) "%")))
             hx (bar_text_y TOP_H) P_HEADER_DIM)
        (txh (String.concat (String.atom_to_string n) " 条")
             hx (bar_text_y TOP_H) P_HEADER_DIM))
    (ML.draw_back)
    (fr 0 (- SH BOT_H) SW BOT_H P_FOOTER_BG)
    (txh (MDL.clip_text "拖动/↑↓ 选择 · 点按跳转 · 右上返回" (- CW (ssc 8)))
         PAD_X (footer_text_y) P_FOOTER_TEXT)
    (Gfx.refresh)
    #t))

(define apply_key_toc
  (lambda (k)
    (if (== k 1) (ML.move (- 0 1)) #f)
    (if (== k 2) (ML.move 1) #f)
    (if (== k 3) (ML.page (- 0 1)) #f)
    (if (== k 4) (ML.page 1) #f)
    (if (== k 13) (toc_jump (ML.sel_of)) #f)
    (if (== k 27) (toc_close) #f)
    #t))

(define tick_toc
  (lambda ()
    (define hit 0)
    { ;; 返回请求归面板消费（= 关闭面板），不交给 EX 去弹退出确认
      (if (App.back_requested) (toc_close) #f)
      (set! key (Key.take_press))
      (while (not (== key 0))
        { (apply_key_toc key)
          (set! key (Key.take_press)) })
      ;; 触屏：拖动 = 滑动滚动（1:1 跟手）；轻点条目 = 选中并跳转；
      ;; 轻点页眉/页脚区 = 关闭（组件只报"视口内的条目"，区外由这里处理）
      (set! hit (ML.step_touch))
      (if (>= hit 0)
          (toc_jump hit)
          (if (== hit -2)
              (if (== (ML.hit_back (ML.tap_x) (ML.tap_y)) 1) (toc_close) #f)  ;; 右上返回键
              #f))
      ;; 面板打开期间**索引继续跑**（预算放大）：全文目录几秒内补齐，
      ;; 条目只会追加在尾部，选中项下标不会失效。
      (index_work IDX_BYTES_TOC)
      ;; 只在"目录世代号变化"时重建条目表（避免每拍 O(条目数) 重建）
      (if (not (== (MDV.toc_gen) toc_gen_seen))
          { (set! toc_gen_seen (MDV.toc_gen))
            (toc_refresh)
            (set! toc_scanned (MDV.toc_scanned_count))
            ;; 增量换表：组件保留滚动位置与选中项（条目只追加在尾部）
            (ML.set_items (toc_menu_items))
            (ML.ensure_sel) }
          #f)
      (draw_toc_panel) }))

;; ---- 设置（模态框）-------------------------------------------------------
;;
;; 第一个设置项：**阅读字号**。宿主把字号分成三个语义档位（小/中/大），每档的 px 由宿主
;; 按逻辑分辨率预置、用户还能在系统设置里调；本 App 只是选「用哪一档当正文」，因此
;; 无论宿主字号怎么变（包括换矢量字体后行高变），版面都会跟着重排：
;;   ① layout_init 重算全部几何与度量（行高/基线/留白/页眉页脚/按钮/公式 em 基准）；
;;   ② 清空段缓存重排版当前文档（折行位置、行高、表格列宽、目录 y 全都会变），
;;      阅读位置按锚点比例保留。
;; 选择（档位 0/1/2）写入 data/md-font.txt，下次启动沿用（旧版本的 0/1/2 也是这三个数，
;; 只是含义从「字模 id」变成了「字号档位」）。

(define FONT_PATH "data/md-font.txt")
(define font_saved -1)   ;; 已经落到 data/md-font.txt 里的档位（-1 = 还不知道）
(define pill_h 13)       ;; 行内代码药丸底高（layout_init 里 = 正文行高 − 2）

(define SET_TOP 30)
(define settings_open 0)

(define hit_set_btn
  (lambda (px py)
    (if (and (>= px set_bx) (< px (+ set_bx set_bw)))
        (if (and (>= py btn_y) (< py (+ btn_y BTN_H))) 1 0)
        0)))

;; 档位名（行表里显示）
(define font_name
  (lambda (id)
    (if (== id 0) "小号"
        (if (== id 1) "中号"
            (if (== id 2) "大号" "?")))))

;; 应用阅读字号档位：重算版面 → （有文档时）重排版并保留阅读位置。
;; 注意：**镜头/面板的界面字号恒为中号**（见 layout_init 的 ②），所以换正文档位不会
;; 把顶栏/底栏挤破——顶栏高始终 = 1.6 × 中号行高。
(define apply_font
  (lambda (id)
    (define old_h LHB)
    (define keep_a #f)
    (define keep_ratio 1)
    (if (and (>= id 0) (<= id 2))
        { (set! ROLE id)
          (layout_init)
          ;; 只在「文件里的值与本次要用的不同」时才写盘（同 apply_theme 的套路）：
          ;; 冷启动时 load_font_pref 已把读到的值记进 font_saved，这里就是空操作。
          (if (== id font_saved)
              #f
              { (Fs.write FONT_PATH (String.atom_to_string id))
                (set! font_saved id) })
          (display "MDFONT role=") (display id)
          (display " name=") (display (font_name id))
          (display " fzb=") (display FZB)
          (display " lhb=") (display LHB) (newline)
          ;; 换字号后所有段的折行/行高都变了：清空段缓存重来，但**保留阅读位置**——
          ;; 锚点按「段号 + 段内 dy 比例」换算（新行高/旧行高）。
          ;; 没有打开文档时：有错误提示就重排提示文案，否则什么都不做。
          (if (== MDV_ok 1)
              { (set! keep_a (MDV.anchor))
                (set! keep_ratio (/ (+ 0.0 LHB) (max2 old_h 1)))
                (open_path cur_path cur_title)
                (if (== MDV_ok 1)
                    { (MDV.set_anchor (get_item keep_a 0)
                                      (Math.floor (* (get_item keep_a 1) keep_ratio)))
                      (MDV.ensure (get_item keep_a 0))
                      (sync_scroll) }
                    #f) }
              (if (> (String.length cur_path) 0)
                  (open_path cur_path cur_title)
                  (if (> (length notice_lines) 0) (open_prompt) #f))) }
        #f)
    #t))

;; 启动时读回上次的选择（只**定档位**，不碰文档）：必须在第一帧之前跑，
;; 启动提示与后续所有几何都按最终字号算。注意三个坑：
;;   ① 记录缺失（Fs.read 返回 #null）→ 用中号（1）。
;;   ② 记录被改坏（内容不是 0/1/2、只写了半截、末尾多了换行）时 (String.parseNumber)
;;      返回 **#undefined**（manual §6.2.6）。用 (number? v) 判失败，不能用 (null? v)：
;;      后者对 #undefined 为假，会让 (Math.floor #undefined) 直接抛运行时错误。
;;   ③ 读到合法值就先记进 font_saved，让 apply_font 跳过重复写盘（见上）。
;; 应用顺序：先进 ROLE 再 layout_init（度量全部由 ROLE 推导），最后调用方再跑一次
;; layout_init 也无害（幂等）。
(define load_font_pref
  (lambda ()
    (define s (Fs.read FONT_PATH))
    (define v #f)
    (define ok 0)
    (if (null? s) #f
        { (set! v (String.parseNumber (trim_ws s)))   ;; 容忍用户编辑器留下的换行
          (if (number? v)
              { (set! v (Math.floor v))
                (if (and (>= v 0) (<= v 2))
                    { (set! ROLE v)
                      (set! font_saved v)
                      (set! ok 1) }
                    #f) }
              #f) })
    (if (== ok 0) { (set! ROLE 1) (set! font_saved -1) } #f)
    (layout_init)
    ;; 诊断行（e2e 据此断言"启动时就应用了记录里的阅读字号"；与 apply_font 同一个前缀）
    (display "MDFONT role=") (display ROLE)
    (display " name=") (display (font_name ROLE))
    (display " fzb=") (display FZB)
    (display " lhb=") (display LHB)
    (display " boot") (newline)
    #t))

;; 设置面板：同样交给通用菜单组件（一列"带琴键指示灯"的单选行）。
;;   行表 = **前 3 行是阅读字号档位，其后每个主题一行**（行文本自带小节名，比如
;;   "字号 中号" / "配色 明亮"）——这样加设置项或加配色只是往列表里追加行，
;;   不必为"分组标题"再发明一种不可选的行。指示灯：当前项实心、其余空心。
(define FONT_ROWS 3)      ;; 行表里"阅读字号"占前几行（其余是主题/显示模式；下标由此推算）

(define settings_rows (lambda () (+ (+ FONT_ROWS (TH.count)) MODE_ROWS)))

;; 设置面板的行高：比目录的 (menu_row_h) 矮一点（基准矮 2px）—— 8 行（3 字号 + 2 配色
;; + 3 显示）要在一屏内摆完；字号放大后会自动超出一屏，交给组件滚动。
;; 注意：本解释器没有 max/min 内建（只有 Math.mx/Math.mn 之类），这里手写取大
(define settings_row_h
  (lambda ()
    (define h (- (menu_row_h) (ssc 2)))
    (if (< h LHH) LHH h)))
(define settings_view_y (lambda () (+ SET_TOP (Math.round (* 1.2 LHH)))))
(define settings_view_h (lambda () (- (- SH BOT_H) (settings_view_y))))

(define settings_menu_items
  (lambda ()
    (define i 0)
    (define nt 0)
    (define out (new_list))
    (while (< i FONT_ROWS)
      { (push out (ml_item (String.concat "字号 " (font_name i))
                           P_TOC_L1 0 (if (== i ROLE) 2 1) P_TOC_S1))
        (set! i (+ i 1)) })
    (set! i 0)
    (set! nt (TH.count))
    (while (< i nt)
      { (push out (ml_item (String.concat "配色 " (TH.name i))
                           P_TOC_L1 0 (if (== i theme_id) 2 1) P_TOC_S1))
        (set! i (+ i 1)) })
    ;; 显示模式：自动（按后缀）/ 富文本 / 纯文本
    (set! i 0)
    (while (< i MODE_ROWS)
      { (push out (ml_item (String.concat "显示 " (mode_name i))
                           P_TOC_L1 0 (if (== i mode_pref) 2 1) P_TOC_S1))
        (set! i (+ i 1)) })
    out))

;; 激活行表里的第 i 行：前 FONT_ROWS 行是字模，其后每个配色一行，最后 MODE_ROWS 行是
;; 显示模式（自动 / 富文本 / 纯文本）。
;; 返回 #t/#f（#f 仅用于越界；本解释器里 0 是真值，所以不能用 0/1 当结果）。
(define settings_activate
  (lambda (i)
    (define nt (TH.count))
    (if (and (>= i 0) (< i FONT_ROWS))
        (apply_font i)
        (if (and (>= i FONT_ROWS) (< i (+ FONT_ROWS nt)))
            (apply_theme (- i FONT_ROWS))
            (if (and (>= i (+ FONT_ROWS nt)) (< i (settings_rows)))
                (set_mode_pref (- i (+ FONT_ROWS nt)))
                #f)))
    #t))

(define draw_settings
  (lambda ()
    (fr 0 0 SW SH P_PANEL_BG)
    ;; 列表（组件绘制：高亮行只有底色，无左侧竖条；指示灯在左）
    (ML.set_items (settings_menu_items))
    (ML.draw)
    ;; 小节标签（页眉页脚最后画，盖住边界半行）
    (txh "外观" PAD_X SET_TOP P_HEADER_DIM)
    (fr 0 0 SW TOP_H P_HEADER_BG)
    (txh "设置" PAD_X (bar_text_y TOP_H) P_HEADER_TEXT)
    (ML.draw_back)
    (fr 0 (- SH BOT_H) SW BOT_H P_FOOTER_BG)
    ;; 页脚右侧顺带报出当前**有效**的显示模式（自动时可能与"显示"行的选择不同：
    ;; 例如自动 + 打开的是 .txt → 这里显示"纯文本"）
    (txh (MDL.clip_text (String.concat "↑↓ 选择 · 点按切换 · "
                                       (if (== rich_mode 1) "富文本" "纯文本"))
                        (- SW (* 2 PAD_X)))
         PAD_X (footer_text_y) P_FOOTER_TEXT)
    (Gfx.refresh)
    #t))

(define settings_open_panel
  (lambda ()
    (ML.reset (settings_menu_items) (settings_row_h))
    (ML.geom 0 (settings_view_y) SW (settings_view_h))
    (ML.back_top_right SW)
    (App.set_exit_button 0 0 0 0)   ;; 同上：右上角归设置面板自己的返回键
    (ML.set_sel ROLE)             ;; 高亮项默认落在当前阅读字号上
    (set! settings_open 1)
    (display "MDSET open") (newline)
    #t))

(define apply_key_settings
  (lambda (k)
    (if (== k 1) (ML.move (- 0 1)) #f)
    (if (== k 2) (ML.move 1) #f)
    (if (== k 3) (ML.page (- 0 1)) #f)
    (if (== k 4) (ML.page 1) #f)
    (if (== k 13) (settings_activate (ML.sel_of)) #f)
    (if (== k 27) { (set! settings_open 0) (set! exitbtn_mute 4) } #f)
    #t))

(define tick_settings
  (lambda ()
    (define hit 0)
    { (if (App.back_requested) { (set! settings_open 0) (set! exitbtn_mute 4) } #f)
      (set! key (Key.take_press))
      (while (not (== key 0))
        { (apply_key_settings key)
          (set! key (Key.take_press)) })
      ;; 触屏：拖动 = 滑动滚动（条目不多，但手感一致）；
      ;; 轻点条目 = 选中并立即应用（字模 → 重排版；配色 → 只换色，本拍就重绘）；
      ;; 轻点页眉右上角 = 关闭
      (set! hit (ML.step_touch))
      (if (>= hit 0)
          (settings_activate (ML.sel_of))
          (if (== hit -2)
              (if (== (ML.hit_back (ML.tap_x) (ML.tap_y)) 1)
                  { (set! settings_open 0) (set! exitbtn_mute 4) }
                  #f)
              #f))
      (draw_settings) }))

(define draw_set_btn
  (lambda ()
    (fr set_bx btn_y set_bw BTN_H P_BTN_BG)
    (drct set_bx btn_y set_bw BTN_H P_BTN_BORDER)
    (btn_label "设置" set_bx set_bw (btn_text_y) P_BTN_TEXT)
    #t))

;; ---- 绘制：单个段 --------------------------------------------------------

;; 段 = (文本 样式 x 宽 url)；行内代码画药丸底、链接画下划线、项目符号画方块。
;; 颜色全部来自调色板（主题可切）；**深色主题的那几个色值**同时是端到端测试的
;; 像素判据契约（tools/e2e/markdown/test_app.py、tools/e2e/browser/regress_markdown.js），
;; 改色请同步改那两处。
(define draw_seg
  (lambda (sg y h)
    (define txt (get_item sg 0))
    (define st (get_item sg 1))
    (define x (+ PAD_X (get_item sg 2)))
    (define w (get_item sg 3))
    (define k 0)
    (set_style_color st)
    (if (== st MDL.ST_BULLET)
        (Gfx.fill_rect (+ x (ssc 4))
                       (+ y (Math.floor (/ (- LHB (ssc 3)) 2)))
                       (ssc 3) (ssc 3) cr cg cb)
        #f)
    (if (== st MDL.ST_TABLE_SEP)
        (Gfx.fill_rect x y (max2 1 w) h cr cg cb)
        #f)
    ;; 块级图片：交给宿主解码（带 LRU 缓存），失败就走虚线框兜底（方案 D）
    (if (== st MDL.ST_IMAGE)
        { (if (Gfx.draw_image (image_path (get_item sg 4)) x y w h)
              #f
              (draw_image_missing x y w h txt)) }
        #f)
    (if (== st MDL.ST_IMAGE_MISSING)
        (draw_image_missing x y w h txt)
        #f)
    (if (== st MDL.ST_HR)
        (Gfx.fill_rect x y w (max2 1 h) cr cg cb)
        #f)
    (if (== st MDL.ST_QUOTE_BAR)
        (Gfx.fill_rect x y w h cr cg cb)
        #f)
    (if (== st MDL.ST_H2BAR)
        (Gfx.fill_rect x y w h cr cg cb)
        #f)
    ;; 数学公式：按缓存的 op 流直接画（不重排）
    ;;   块级：x/行高由 md_layout 定好；行内：4 格是 em，基线对齐本行文字基线
    (if (== st MDL.ST_MATH)
        (draw_math txt x y h)
        #f)
    (if (== st MDL.ST_IMATH)
        (draw_imath txt x y (get_item sg 4))
        #f)
    (if (and (> (String.length txt) 0) (== st MDL.ST_CODE))
        (fr (- x 1) (+ y TEXT_PAD) (+ w 2) pill_h P_PILL_BG)
        #f)
    ;; 链接下划线：文字基线（行顶 + LINE_ASC）再往下 3px，与字形留出呼吸感。
    ;; 下划线的粗细随厚度比例 SC 走（1px 发丝线在 960×720 上看不见）。
    (if (and (> (String.length txt) 0) (== st MDL.ST_LINK))
        (fr x (+ y (+ LINE_ASC (lsc LHB 3))) w (ssc 1) P_LINK_UL)
        #f)
    ;; 三级标题：文字下划线（比字形淡一档，避免和链接下划线混淆；同样下移）
    (if (and (> (String.length txt) 0) (== st MDL.ST_H3))
        (fr x (+ y (+ LINE_ASC (lsc LHB 2))) w (ssc 1) P_H3_UL)
        #f)
    ;; 图片段（ST_IMAGE / ST_IMAGE_MISSING）的 alt 与公式段的源串都不走通用文字绘制
    (if (and (> (String.length txt) 0)
             (not (== st MDL.ST_IMAGE))
             (not (== st MDL.ST_IMAGE_MISSING))
             (not (== st MDL.ST_MATH))
             (not (== st MDL.ST_IMATH)))
        (if (bold_seg? st)
            ;; 真实 Bold（有配套字体）或宿主合成粗体；不再用"右移重复描"的伪粗体。
            (Gfx.draw_text_px_w FZB 1 txt x (+ y TEXT_PAD) cr cg cb)
            (Gfx.draw_text_px FZB txt x (+ y TEXT_PAD) cr cg cb))
        #f)
    #t))

;; ---- 绘制：单行（背景 + 各段）-------------------------------------------

(define draw_line
  (lambda (ln y)
    (define h (get_item ln 0))
    (define bg (get_item ln 1))
    (define segs (get_item ln 2))
    (define i 0)
    (if (== bg MDL.BG_CODE)
        (fr (- PAD_X (ssc 4)) y (+ CW (* 2 (ssc 4))) h P_BG_CODE)
        #f)
    (if (== bg MDL.BG_TABLE)
        (fr (- PAD_X (ssc 4)) y (+ CW (* 2 (ssc 4))) h P_BG_TABLE)
        #f)
    (if (== bg MDL.BG_RULE)
        (fr PAD_X y CW h P_BG_RULE)
        #f)
    (while (< i (length segs))
      { (draw_seg (get_item segs i) y h)
        (set! i (+ i 1)) })
    #t))

;; ---- 绘制：正文 ----------------------------------------------------------
;; 页眉/页脚后画，天然遮住越界的半行（图形层没有裁剪矩形，靠绘制顺序裁剪）。

(define draw_content
  (lambda ()
    (if (== MDV_ok 1)
        (draw_content_stream)
        (draw_content_notice))))

;; 流式文档：只遍历**缓存里的段**（视口 ± 若干屏），且段内一越界就收工。
;; 这与"整篇从第 0 行开始累加 y"的旧实现相比，每帧成本与文档大小无关。
(define draw_content_stream
  (lambda ()
    (define vt (MDV.top_y))
    (define n (MDV.n_cached))
    (define j 0)
    (define m #f)
    (define lines #f)
    (define i 0)
    (define y 0)
    (define bottom (- SH BOT_H))
    (define ln #f)
    (define stop 0)
    (while (< j n)
      { (set! m (MDV.cached j))
        (set! y (+ TOP_H (- (get_item m 1) vt)))     ;; 段首行的屏幕 y
        (set! lines (get_item m 3))
        (set! i 0)
        (set! stop 0)
        (while (and (< i (length lines)) (== stop 0))
          { (set! ln (get_item lines i))
            (if (> y bottom)
                (set! stop 1)                        ;; 屏外：本段收工
                (if (< (+ y (get_item ln 0)) TOP_H)
                    #f                               ;; 整行在页眉之上：跳过
                    (draw_line ln y)))
            (set! y (+ y (get_item ln 0)))
            (set! i (+ i 1)) })
        (set! j (+ j 1)) })
    #t))

;; 提示文案（内容只有两段，整篇排版即可）
(define draw_content_notice
  (lambda ()
    (define n (length notice_lines))
    (define i 0)
    (define y 0)
    (define ln #f)
    (define bottom (- SH BOT_H))
    (define stop 0)
    (set! y (- TOP_H scroll))
    (while (and (< i n) (== stop 0))
      { (set! ln (get_item notice_lines i))
        (if (> y bottom)
            (set! stop 1)
            (if (< (+ y (get_item ln 0)) TOP_H)
                #f
                (draw_line ln y)))
        (set! y (+ y (get_item ln 0)))
        (set! i (+ i 1)) })
    #t))

;; ---- 绘制：页眉 / 页脚 / 滚动条 -----------------------------------------

(define draw_header
  (lambda ()
    (define pct 0)
    (define mx (max_scroll))
    (define txt "100%")
    (define ty 0)
    (define px 0)
    (define room 0)
    (fr 0 0 SW TOP_H P_HEADER_BG)
    (set! ty (bar_text_y TOP_H))
    ;; 右侧预留：右上角「退出」按钮（app/lib/exit.scm：宽 46k、右边距 4k）+ 百分比
    (set! room (+ EXW (ssc 4)))
    (set! px (- (- SW room) (tw_h txt)))
    (if (> mx 0)
        { (set! pct (Math.floor (/ (* (MDV.top_y) 100) (MDV.total_height))))
          (if (> pct 100) (set! pct 100) #f)
          ;; 索引还没走到文件尾时百分比是**估算**，用 ≈ 如实标注（宁可不精确也要诚实）
          (set! txt (if (MDV.scan_done)
                        (String.concat (String.atom_to_string pct) "%")
                        (String.concat "≈" (String.concat (String.atom_to_string pct) "%")))) }
        #f)
    (set! px (- (- SW room) (tw_h txt)))
    (if (< px (+ PAD_X (ssc 8))) (set! px (+ PAD_X (ssc 8))) #f)
    (txh txt px ty P_HEADER_DIM)
    ;; 标题按可用宽度裁剪（右边留给百分比与右上角的「退出」按钮）
    (Gfx.draw_text_px_w FZH 1 (MDL.clip_text cur_title (- (- px PAD_X) (ssc 4)))
                        PAD_X ty
                        (get_item P_HEADER_TEXT 0) (get_item P_HEADER_TEXT 1)
                        (get_item P_HEADER_TEXT 2))
    #t))

(define draw_footer
  (lambda ()
    (define ty 0)
    (define room 0)
    (fr 0 (- SH BOT_H) SW BOT_H P_FOOTER_BG)
    (set! ty (footer_text_y))
    ;; 提示文字的可用宽 = 左侧留白 → 「设置」按钮左边（再给底栏按钮让位）
    (set! room (- (- set_bx PAD_X) (ssc 4)))
    (if (< room (ssc 24)) (set! room (ssc 24)) #f)
    (if (== MDV_ok 1)
        (txh (MDL.clip_text "拖动/↑↓ 滚动" room) PAD_X ty P_FOOTER_TEXT)
        (txh (MDL.clip_text "点按/Enter 选文档" room) PAD_X ty P_FOOTER_TEXT))
    (if (and (== MDV_ok 1) (> (MDV.toc_count) 0))
        (draw_toc_btn)      ;; 底栏右侧偏左：目录（仅阅读页且有标题时）
        #f)
    (draw_set_btn)    ;; 设置（App 级：阅读字号 + 配色 + 显示模式）
    (draw_open_btn)   ;; 底栏右侧：打开选择器（挑文档的入口）
    #t))

(define draw_scrollbar
  (lambda ()
    (define vh 0)
    (define mx 0)
    (define th 0)
    (define bar 0)
    (define by 0)
    (set! mx (max_scroll))
    (if (> mx 0)
        { (set! vh (view_h))
          (set! th (MDV.total_height))
          (set! bar (Math.floor (/ (* vh vh) th)))
          (if (< bar SB_MIN) (set! bar SB_MIN) #f)
          (if (> bar vh) (set! bar vh) #f)
          (set! by (+ TOP_H (Math.floor (/ (* (MDV.top_y) (- vh bar)) mx))))
          (fr (- SW SB_W) TOP_H SB_W vh P_SB_TRACK)
          (fr (- SW SB_W) by SB_W bar P_SB_THUMB) }
        #f)
    #t))

;; ---- 绘制总入口 ----------------------------------------------------------

(define draw_all
  (lambda ()
    (if (== settings_open 1)
        (draw_settings)         ;; 设置面板：整屏归它（含推屏）
        (if (== toc_open 1)
            (draw_toc_panel)    ;; 目录面板
            (draw_page)))))

(define draw_page
  (lambda ()
    (fr 0 0 SW SH P_PAGE_BG)
    (draw_content)          ;; 正文（没打开文档时就是提示文案）
    (draw_scrollbar)
    (draw_header)
    (draw_footer)
    (EX.draw_button)
    ;; 面板刚关闭的几帧：把宿主热区清零，避免同一次点按被"面板返回键 + 宿主退出键"重复解释
    (if (> exitbtn_mute 0)
        { (App.set_exit_button 0 0 0 0)
          (set! exitbtn_mute (- exitbtn_mute 1)) }
        #f)
    (Gfx.refresh)
    #t))

;; ---- 绘制：启动提示（第一帧，不依赖任何已打开的文档）------------------------
;;
;; 只做一件事：用几个 Gfx 调用把「机器在忙、在看哪一篇」画出来并推屏。
;; 配色取自**当前主题**（深色主题下与宿主 ui_scheme_app.c 的 app_draw_start_screen
;; 逐色一致：同一块底 14/17/22、同一个忙条色 96/160/235；明亮主题下换纸白底——
;; 此时宿主那张启动图仍是深色，过渡会闪一下，但比"阅读页是亮的却在深色提示上等"
;; 更自然）。字号显式给出（界面号 = 20px 相对比例 ≈ 改造前的 16px 标题），
;; 不依赖全局字模状态——启动时 layout_init 刚把它设成界面号。
(define draw_splash
  (lambda ()
    (define cx 0)
    (define cy 0)
    (set! cx (Math.floor (/ SW 2)))
    (set! cy (Math.floor (/ SH 2)))
    (fr 0 0 SW SH P_PAGE_BG)
    (txc FZH "MD阅读器" cx (- cy (Math.round (* 1.5 LHH))) P_HEADER_TEXT)
    (txc LHH splash_msg cx (+ cy (Math.round (* 0.15 LHH))) P_HEADER_DIM)
    (fr (- cx (Math.round (* 4.27 LHH))) (+ cy (Math.round (* 1.6 LHH)))
        (Math.round (* 8.53 LHH)) (ssc 3) P_BUSY_SLOT)    ;; 忙条槽
    (fr (- cx (Math.round (* 4.27 LHH))) (+ cy (Math.round (* 1.6 LHH)))
        (Math.round (* 2.8 LHH)) (ssc 3) P_BUSY_BAR)      ;; 忙条亮段（静态）
    (Gfx.refresh)
    #t))

;; EX 的重绘回调必须是这个分发器，而不是 draw_all：
;;   退出确认框选「留下」、从后台/挂起恢复、从别的 App 返回——都会调一次重绘，
;;   而那时可能还没进入阅读页（boot_stage = 0），draw_all 会画出一张“空阅读页”。
(define draw_screen
  (lambda ()
    { (if (== boot_stage 1) (draw_all) (draw_splash))
      #t }))

;; ---- 交互：链接命中测试 --------------------------------------------------
;; 返回命中的链接目标（空串表示没点中）。行/段都是排版期定死的绝对坐标，
;; 因此命中测试就是"滚动偏移 + 行高累加"的算术。
(define hit_link
  (lambda (px py)
    ;; 屏幕 y → 文档绝对 y 需要减去页眉高度：视图层的 top 参数按"内容坐标原点"给
    (if (== MDV_ok 1)
        (MDV.hit_link px py (- (MDV.top_y) TOP_H))
        "")))

;; 阅读区轻点：命中链接 → 弹窗显示地址（模态期间解释器进程挂起，界面照常刷新）
(define tap_reader
  (lambda (px py)
    (if (< py TOP_H) #f
        (if (>= py (- SH BOT_H)) #f
            { (set! hit_url (hit_link px py))
              (if (> (String.length hit_url) 0)
                  { ;; 诊断行：端到端测试据此断言"点链接确实命中并取了目标地址"
                    (display "MDLINK ") (display hit_url) (newline)
                    (Ui.message_titled "链接目标" hit_url) }
                  #f) }))))

;; ---- 交互：触屏（拖动滚动 / 轻点）---------------------------------------

;; 没有打开文档（空状态/错误提示）时，正文区轻点 = 直接弹文件选择器：
;; 此时整屏只有“挑一篇文档”这一件事可做，不必非去点底栏那个小按钮。
(define handle_touch
  (lambda ()
    (define vnow 0)
    (define vdt 16)
    (set! drag_moved 0)
    (if (Touch.is_pressed)
        { (if (== prev_down 0)
              { (set! prev_down 1)
                (set! drag_total 0)
                (set! drag_last (Touch.y))
                (set! press_x (Touch.x))
                (set! press_y (Touch.y))
                ;; 按下即刹车：打断正在跑的惯性（手指接管，立刻跟手）
                (fling_stop)
                (set! drag_v 0)
                (set! drag_vt (System.timestamp))
                ;; 按下沿就把节拍提到 16ms（见 pace_tick）：否则第一段位移仍按 60ms
                ;; 采样，一次拖动的**开头**会先跳一大步（实测快拖首拍 66ms/22px），
                ;; 中段才变顺——手感上"起步发滞"。
                (set! drag_idle 0) }
              #f)
          (set! dyy (- (Touch.y) drag_last))
          (set! drag_last (Touch.y))
          (set! drag_total (+ drag_total dyy))
          (if (not (== dyy 0)) (set! drag_moved 1) #f)
          ;; 速度 EMA（px/ms，正 = 内容上滚）：**只在真有位移的拍**更新，dt 也取
          ;; 「距上一次位移」——因为 WASM 触屏松手后会做亚帧点按锁存（hal_touch_wasm.c
          ;; 的 WASM_TOUCH_LATCH_FRAMES：松手后仍有几拍报"按下"、坐标不动），
          ;; 若把这几拍的 dy=0 也喂进 EMA，刚甩出去的速度会被自己磨掉一半。
          (if (not (== dyy 0))
              { (set! vnow (System.timestamp))
                (set! vdt (ms_dt drag_vt vnow))
                (set! drag_v (+ (* drag_v (- 1 FLING_EMA))
                                (* FLING_EMA (/ (- 0 dyy) vdt))))
                (set! drag_vt vnow) }
              #f)
          (if (== MDV_ok 1)
              { (scroll_by_px (- 0 dyy))
                (sync_scroll) }
              #f) }
        { (if (== prev_down 1)
              { (set! prev_down 0)
                (if (< (Math.abs drag_total) (ssc 8))
                    (if (== (hit_set_btn press_x press_y) 1)
                        { (settings_open_panel) }
                        (if (== (hit_open_btn press_x press_y) 1)
                        (start_picker)
                        (if (and (== (hit_toc_btn press_x press_y) 1)
                                 (== MDV_ok 1)
                                 (> (MDV.toc_count) 0))
                            (toc_open_panel)
                            (if (== MDV_ok 1)
                                (tap_reader press_x press_y)
                                (start_picker)))))
                    ;; 真拖动过：够快就起甩（慢停下来的不算，见 fling_start）
                    (fling_start)) }
              #f) })
    #t))

;; ---- 交互：滚轮（原生通道）-------------------------------------------
;; 平滑在这里做（页面只把像素增量原样交过来）——本 App 的拍子会在 16/60ms 之间切，
;; 页面替它定平滑节奏只会两层缓动叠在一起。一拍走「剩余量的 WHEEL_GAIN」，
;; 剩余 ≤2px 时一次走完（**保证必然归零**：否则永远差最后一点点，节拍就回不到 60ms）。
;; 注意与滚动位置的关系：320×240 基准下轮滚一格 = 28px ≈ 两行（其他分辨率由页面
;; 按 min(W/320,H/240) 等比放大），一格 ~90ms 缓动到位（与宿主 GUI 的滚动控件同手感）。
;; 方向：wheel_dy > 0 = 内容上滚 = scroll_by_px 的正方向。
(define wheel_step_px
  (lambda ()
    (define r wheel_rest)
    (define a (Math.abs r))
    (define s 0)
    (if (<= a (ssc 2))
        (set! s r)
        { (set! s (Math.round (* r WHEEL_GAIN)))
          (if (== s 0) (set! s (if (> r 0) 1 -1)) #f) })
    (set! wheel_rest (- r s))
    s))

(define handle_wheel
  (lambda ()
    (define px 0)
    ;; 面板/选择器是**本拍**由 handle_touch 刚打开的（on_tick 分支选择发生在它之前）：
    ;; 此时输入归面板，滚轮既不落位也不动节拍（节拍见 pace_tick，判据同源）；
    ;; 剩余量丢掉，免得退出面板时凭空多滚一段。
    (if (or (FP.active) (== settings_open 1) (== toc_open 1))
        { (set! wheel_rest 0)
          (set! wheel_idle WHEEL_IDLE_TICKS) }
        { (if (not (== wheel_total 0))
              { (fling_stop)   ;; 滚轮是主动定位：先刹车，再按像素缓动
                ;; 页面已按逻辑分辨率把滚轮增量换算成**屏幕像素**（320×240 基准一格 28px，
                ;; 非基准分辨率按 min(W/320,H/240) 等比放大），这里直接落位即可，勿再乘 SC。
                (set! wheel_rest (+ wheel_rest wheel_total))
                (set! wheel_idle 0) }
              (set! wheel_idle (+ wheel_idle 1)))
          (if (not (== wheel_rest 0))
              { (set! px (wheel_step_px))
                (if (not (== px 0))
                    (scroll_by_px px)   ;; 它内部已调 sync_scroll
                    #f) }
              #f) })
    #t))

;; ---- 甩滑惯性：实现 ------------------------------------------------------
(define cur_scroll
  (lambda () (if (== MDV_ok 1) (MDV.top_y) scroll)))

;; 两次取时刻之间的毫秒差：钳到 [4,120]（0/负值=同一毫秒或 27 位时间戳回绕 → 按一拍算）
(define ms_dt
  (lambda (t0 t1)
    (define d (- t1 t0))
    (if (< d 0) 16 (if (< d 4) 4 (if (> d 120) 120 d)))))

;; t1 是否在 t0 之后 limit 毫秒内（回绕当作"刚刚"，不会误判成"很久没动"而丢掉甩滑）
(define ms_recent
  (lambda (t0 t1 limit)
    (define d (- t1 t0))
    (if (< d 0) #t (if (> d limit) #f #t))))

;; 停掉惯性（并给 e2e 一行可断言的收尾诊断）
(define fling_stop
  (lambda ()
    (if (not (== fling_v 0))
        { (set! fling_v 0)
          (set! fling_acc 0)
          (display "MDFLING end=") (display (Math.floor (cur_scroll))) (newline) }
        #f)
    #t))

;; 松手时若够快就起甩（drag_v 是松手前的速度 EMA，正 = 内容上滚）
(define fling_start
  (lambda ()
    (define v drag_v)
    (if (and (>= (Math.abs drag_total) (ssc 8))
             (>= (Math.abs v) (* FLING_MIN_V SC))
             (ms_recent drag_vt (System.timestamp) FLING_STALE_MS))
        { (if (> v (* FLING_VMAX SC)) (set! v (* FLING_VMAX SC)) #f)
          (if (< v (- 0 (* FLING_VMAX SC))) (set! v (- 0 (* FLING_VMAX SC))) #f)
          (set! fling_v v)
          (set! fling_acc 0)
          (set! fling_t (System.timestamp))
          (display "MDFLING start=") (display (Math.floor (cur_scroll))) (newline) }
        #f)
    #t))

;; 每拍推进惯性：撞边界 / 速度衰减到阈值以下就停。放在 handle_touch 之后调——新按下
;; 会先把 fling_v 清零（刹车），所以这里不会和拖动抢滚动位置。
;; dt 用**实测墙钟差**（不是"每拍固定 16ms"）：掉帧/长帧不会让惯性变慢变远。
;; 但 dt 太离谱（负数=27 位时间戳回绕、>150ms=App 刚从后台恢复或某拍卡死）时不补步，
;; 直接停——否则一恢复就会瞬移好几屏。
(define handle_fling
  (lambda ()
    (define now 0)
    (define raw 0)
    (define dt 16)
    (define px 0)
    (define before 0)
    (if (not (== fling_v 0))
        { (set! now (System.timestamp))
          (set! raw (- now fling_t))
          (if (or (< raw 0) (> raw 150))
              (fling_stop)
              { (set! dt (ms_dt fling_t now))
                (set! fling_t now)
                (set! fling_acc (+ fling_acc (* fling_v dt)))
                (set! px (Math.round fling_acc))
                (set! fling_acc (- fling_acc px))
                (if (not (== px 0))
                    { (set! before (cur_scroll))
                      (scroll_by_px px)
                      (sync_scroll)
                      ;; 位置没动 = 撞到顶部/底部：立即停（不做橡皮筋回弹）
                      (if (== (cur_scroll) before) (fling_stop) #f) }
                    #f)
                (if (not (== fling_v 0))
                    { (set! fling_v (* fling_v (Math.pow FLING_DECAY (/ dt 16.0))))
                      (if (< (Math.abs fling_v) (* FLING_VMIN SC)) (fling_stop) #f) }
                    #f) }) }
        #f)
    #t))

;; ---- 节拍：跟手/缓动时提速（**唯一**的 set_tick 决策点）----------------------
;; 必须在 handle_touch / handle_wheel 之后调——它们会更新 drag_moved / fling_v /
;; wheel_rest / wheel_idle。放在两处各自 set_tick 会互相改回去（选择器那次就是这样掉到 16fps 的）。
(define pace_tick
  (lambda ()
    ;; 面板/选择器自己管节拍（选择器要 16ms 跟手）：本拍刚被 handle_touch 打开时
    ;; 绝不能动，否则会把 start_picker 刚设的 16ms 改回 60ms——下一拍就走面板分支，
    ;; 再没人纠正，选择器整段只能跑 16fps。
    (if (or (FP.active) (== settings_open 1) (== toc_open 1))
        #f
        { (if (== drag_moved 1)
              (set! drag_idle 0)
              (set! drag_idle (+ drag_idle 1)))
          (if (or (and (== prev_down 1) (< drag_idle DRAG_IDLE_TICKS))
                  (not (== fling_v 0))
                  (not (== wheel_rest 0))
                  (< wheel_idle WHEEL_IDLE_TICKS))
              (set_tick FAST_TICK_MS)
              (set_tick TICK_MS)) })
    #t))

;; ---- 交互：键盘 ----------------------------------------------------------

;; 阅读页：↑↓ 滚一行、←→ 翻页；没有文档时 Enter 弹选择器（鼠标/触屏之外的键盘路径）。
;; Esc 不在这里处理（由 app/lib/exit.scm 的 (EX.check) 接管）。
(define apply_key
  (lambda (k)
    (if (== MDV_ok 1)
        { (if (== k 1) { (scroll_by_px (- 0 LHB)) (sync_scroll) } #f)
          (if (== k 2) { (scroll_by_px LHB) (sync_scroll) } #f)
          (if (== k 3) { (scroll_by_px (- 0 (view_h))) (sync_scroll) } #f)
          (if (== k 4) { (scroll_by_px (view_h)) (sync_scroll) } #f) }
        (if (== k 13) (start_picker) #f))
    #t))

(define handle_keys
  (lambda ()
    (set! key (Key.take_press))
    (while (not (== key 0))
      { (apply_key key)
        (set! key (Key.take_press)) })
    #t))

;; ---- 主循环 --------------------------------------------------------------

;; ---- 后台异步工作（流式加载的第二半：**阅读不被打断，索引/目录在后面追**）------
;; 每拍做两件事，各有预算，保证 GUI 不掉帧：
;;   ① **索引**：从当前位置往后切段（只读块 + 切行 + 顺手提取标题，≈0.2~4ms/段）。
;;      索引是**目录的副产品**——扫到哪，目录就完整到哪，所以不需要"打开目录时再
;;      全篇扫一遍"的二次读盘；页眉百分比也随索引推进从估算变成实测。
;;      预算按字节给（IDX_BYTES），文档多大都不改变单拍开销。
;;   ② **预取**：把锚点相邻的一段排版进缓存（≈60ms，正好一拍），滚动才不卡。
;; 方向跟随阅读位置：段内剩余不足一屏时优先预取下一段。
(define IDX_BYTES 12288)       ;; 每拍索引预算（字节）≈ 3 段
(define IDX_BYTES_TOC 40960)   ;; 目录面板打开时的索引预算（面板渲染轻，可以快点）

(define index_work
  (lambda (budget_bytes)
    (define b0 (MDV.bytes_indexed))
    (define segs 0)
    (define go 1)
    (while (and (== go 1) (< segs 16))
      { (if (and (not (MDV.scan_done))
                 (< (- (MDV.bytes_indexed) b0) budget_bytes))
            { (if (> (MDV.index_step 1) 0)
                  (set! segs (+ segs 1))
                  (set! go 0)) }
            (set! go 0)) })
    segs))

;; 后台/滚动时新排出来的段里画了几张图（诊断行 MDIMG，e2e 据它断言「资源根回退」
;; 真的把插图取到了；MDSTAT 只在打开时打一次，那时插图段往往还没排到）
(define img_seen -1)

(define bg_work
  (lambda ()
    (define a #f)
    (define seg 0)
    (define dy 0)
    (define dir 1)
    (define ni 0)
    (if (== MDV_ok 1)
        { (index_work IDX_BYTES)
          (set! a (MDV.anchor))
          (set! seg (get_item a 0))
          (set! dy (get_item a 1))
          ;; 段内剩余不足一屏 → 预取下一段；否则预取上一段（回滚更顺）
          (if (< (- (MDV.height seg) dy) (view_h))
              (set! dir 1)
              (set! dir -1))
          (if (== (MDV.prefetch dir) 0)
              (MDV.prefetch (- 0 dir))
              #f)
          (set! ni (MDV.images))
          (if (not (== ni img_seen))
              { (set! img_seen ni)
                (display "MDIMG images=") (display ni) (newline) }
              #f) }
        #f)
    #t))

;; ---- 启动参数（App → App 拉起） ------------------------------------------
;;
;; 拉起方（例如 app/filemgr.scm 选中 .md/.txt 后点「进入」）用 (App.launch_with
;; "markdown" 路径) 把控制权交给本 App，并约定参数 = **待打开文件的宿主绝对路径**
;; （(native Fs)/Gfx 的路径规则：'/' 开头 = 宿主绝对路径，原样使用）。
;;
;; (App.launch_arg) 是**取走即清零**的（同 (App.back_requested)）：每一条参数只
;; 消费一次，没参数时返回 #null。两处消费点：
;;   · boot_work 里（启动第二拍）——被冷启动拉起：直接打开参数指定的文档（不读
;;     data/md-last.txt）；
;;   · on_tick 开头——后台实例被**再次拉起**（换一篇文档）：重新走同一条打开链路。
;; 为什么用绝对路径而不是资源根相对路径：参数要跨 App 传递，接收方的「当前目录」
;; 概念与发起方无关；绝对路径在桌面 / WASM MEMFS / 掌机 SD 上语义一致，且图片
;; 相对路径的基准（见 set_doc_dir）能从绝对路径直接推出来。
(define launch_open
  (lambda ()
    (define a (App.launch_arg))
    ;; 注意返回值必须是 **#t/#f**：本解释器里只有 #f 为假，0 是**真值**
    ;; （见 manual 附录 C 与 am_vm 的 `condition != AM_VALUE_FALSE`），
    ;; 写 "返回 1/0" 会让 (if (launch_open) ...) 永远走真分支。
    (if (null? a)
        #f
        (if (== (String.length a) 0)
            #f
            { ;; 面板/选择器一律收起：新文档要立刻接管画面与输入
              (set! settings_open 0)
              (set! toc_open 0)
              (FP.reset)
              ;; 公式缓存与上一次的文档路径都归 open_path 管（它会清缓存、成功后落盘）
              (open_path a (FSX.strip_ext (FSX.leaf a)))
              (display "MDLAUNCH ") (display a) (newline)
              #t }))))

(define on_tick
  (lambda ()
    ;; 滚轮（见文件头的滚轮说明）：每拍先把本拍到达的增量取走，并幂等重新声明认领
    ;; （宿主在新实例冷启动时会清掉认领，重复声明无副作用）。**只在这里取走**：
    ;; 面板/启动拍期间增量被直接丢弃，不会攒到回阅读页时一下子跳一大段；
    ;; **选择器例外**——它活动时增量转交给它（(FP.set_wheel)，由它自己缓动着滚
    ;; 选文件列表）——否则鼠标滚轮在选文件时就完全无效了。
    (if (== WHEEL_OK 1)
        { (Touch.wheel_enable)
          (set! wheel_total (Touch.wheel)) }
        (set! wheel_total 0))
    ;; 启动第二拍：画完启动提示的那一帧已经上屏（栈退空 → 浏览器合成），现在才真正
    ;; 读盘 + 排版首段。做完 boot_stage = 1，下一拍开始就是常规阅读循环。
    ;; 这一拍**不**处理键/触屏（提示页上没有可点的东西），也不装新定时器：
    ;; 用的就是 boot 装的这条 TICK_MS 定时器，相位不变。
    (if (== boot_stage 0)
        (boot_work)
        (if (launch_open)
            { (draw_all) }        ;; 被再次拉起：已经换了文档，本拍直接画新画面
                                  ;;（只有“换文档”这一拍跳过 EX.check；挂起的返回请求会在下一拍照常被消费）
            (if (FP.active)
                { (FP.set_wheel wheel_total)   ;; 选择器自己缓动落位（见上方滚轮注释）
                  (tick_picker) }      ;; 选择器活动期间：输入/绘制全归它，EX 不抢返回请求
                (if (== settings_open 1)
                    (tick_settings)    ;; 设置面板同理（返回请求 = 关闭面板）
                    (if (== toc_open 1)
                        (tick_toc)     ;; 目录面板（返回请求 = 关闭面板）
                        { (EX.check)
                          (handle_keys)
                          (handle_touch)
                          (handle_wheel)
                          (handle_fling)
                          (pace_tick)
                          (bg_work)
                          (sync_scroll)
                          (draw_all) })))))))

;; ---- 启动 ----------------------------------------------------------------
;;
;; 两拍：本函数只把几何算好 + 读几字节的主题记录（配色必须赶在第一帧之前）、画一屏
;; 启动提示、装好常规拍就 return；一切会阻塞的工作（读字模记录 / 读上次文档记录 /
;; 切首段 / **解析 + 排版首段**）都在 boot_work 里，即这条定时器的第一下。理由见文件头「启动两拍」：WASM 的 (Gfx.refresh) 只写
;; canvas 的 backing store，浏览器要等 JS 栈退空才合成——只有 return 出去，这一帧才真的
;; 上屏。代价一拍（TICK_MS = 60ms），换来「点开就有反馈」。
(define boot
  (lambda ()
    { ;; ① 版面：画布尺寸 → 厚度比例 → 字号档位 → 全部几何/度量寄存器（layout_init）。
      ;;    必须在**第一帧之前**跑完：启动提示就是按当前的页宽/字号画的。
      (layout_init)
      ;; 阅读字号也在这里先定：只是读一个几字节的记录（无记录就用中号），
      ;; 不重排任何文档（boot_work 里才真正打开文档，那时再用最终字号）。
      (load_font_pref)
      (layout_init)
      ;; 滚轮原生通道（见文件头「滚轮」）：WASM GUI 有，掌机/桌面/串口键盘没有
      ;; （返回 #f → WHEEL_OK 保持 0，滚轮/拖动全部走原路）。
      ;; 必须在装定时器之前认领：页面收到第一个 wheel 事件时就要知道该走哪条通路。
      (if (Touch.wheel_available)
          (if (Touch.wheel_enable) (set! WHEEL_OK 1) #f)
          #f)
      ;; 诊断行（e2e 据此断言“滚轮通道认领成功/未启用”，与 MDBOOT 同类）：
      ;; 掌机/桌面恒为 0，浏览器里应为 1。
      (display "MDWHEEL ok=") (display WHEEL_OK) (newline)
      ;; 主题（配色）也要在**第一帧之前**就位：启动提示页用的是同一套调色板
      ;; （否则选了亮色主题的机器会先闪一下深色启动页）。读一个几字节的记录文件，
      ;; 代价远小于一次推屏，不影响 boot 的“尽快上屏”初衷。
      (load_theme)
      ;; 显示模式（富文本/纯文本）也在这里读回：boot_work 里打开文档时要按它解析
      (load_mode)
      (MDL.set_math_measure doc_math_measure)  ;; 打开公式排版能力（必须在排版之前）
      (draw_splash)                           ;; ① 启动提示：几个 Gfx 调用，<1ms
      (display "MDBOOT splash t=") (display (System.timestamp)) (newline)
      ;; ② 装常规拍就 return（回调包一层 lambda 注册：wasm32 上“自由变量很多的
      ;;    模块级闭包”直接当定时器回调会一次都不被调用，见 app/doom.scm）。
      ;;    这一拍的第一下就是 boot_work（重活），之后是常规阅读循环。
      (set! ts (System.set_interval TICK_MS (lambda () (on_tick)))) }))

;; 启动第二拍（重活）。注意这里仍然走**完全同一条**打开链路：
;; (launch_open) 消费启动参数（拉起方给的文档），否则 (boot_open) 续读上次的文档；
;; 两条路都落到 open_path → open_finish，所以 MDSTAT/MDLAUNCH/MDLAST/MDEMPTY
;; 这些诊断行的内容与顺序与改造前完全一致（只多了 MDBOOT 两行）。
(define boot_work
  (lambda ()
    { ;; 阅读字号已在 boot 里读回并应用（load_font_pref → layout_init）；这里不再重复。
      ;; 启动分两条路（没有内置示例，也没有文档列表）：
      ;;   · 被拉起（启动参数 = 待读文件）→ 直接打开它；
      ;;   · 从主菜单冷启动 → 续读 data/md-last.txt 里的上次文档；
      ;;     记录缺失或文件已不在 → 空状态提示（用户自己点「打开」挑一篇）。
      (if (launch_open)
          #f
          (boot_open))
      (set! boot_stage 1)      ;; 内容就绪：on_tick / draw_screen / 具名提示从此都走阅读页
      (draw_screen)           ;; 首帧真正的阅读页（或空状态/错误提示页）
      (display "MDBOOT ready t=") (display (System.timestamp)) (newline) }))

(EX.install_with draw_screen)
(boot)