;; ============================================================================
;; 康威生命游戏（Conway's Game of Life）—— 人工生命合集 emergence.scm 的「生命游戏」页
;;
;; 本文件原本是独立 App（app/gol.scm）。2026-11 并入 app/emergence.scm 后**降格为库**：
;;   · 不再自己装定时器、不再刷屏、不再管退出按钮——节拍与推屏由宿主 App 负责；
;;   · 对外只有四个入口：init（一次性初始化）/ tick（演进一代）/ draw（整屏重绘，
;;     不演进）/ budget（本页需要的单帧时间片）。
;; 状态（world-a/world-b/cur/gen）就是模块级变量：宿主切到别的页时只是不再调 tick，
;; 状态原地保留，切回来接着演化（「切换尽量保持状态不变」）。
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx 本地库
;; 参考实现：ui_app.c 的 STATE_GAMEOFLIFE（C 版）：双缓冲原地写、环绕边界、
;; 50% 随机撒种、每帧演进一代。本版与之一致：每轮事件循环演进一代（= 每帧一代）。
;;
;; ---------------------------------------------------------------------------
;; 性能设计（2026-11 重写；同规模 40×30 下每代 342k VM 指令 → 96k，wasm32 上
;; 8.4 ms/代 → 0.79 ms/代，约 10.6×）
;;
;; 上一版的三个成本来源（解释器插桩按 opcode 归因实测）：
;;   ① **每格 9 次闭包调用**：cell-at 被 neighbours 调 8 次、自身判定再调 1 次。
;;      每次 λ 调用要分配闭包帧并走调用/返回，wasm32 上约 160 ns，9 次/格就占了
;;      全部开销的 ~2/3；
;;   ② **热循环里访问模块级变量**：模块顶层 define 在闭包体内是「自由变量快照」，
;;      每次读取都要沿闭包链 deref（约 30 ns，是本地槽位的 3 倍）。上一版每格
;;      要读 ROWS/COLS 等模块量 ~6 次（全代 6.8 万次 deref）；
;;   ③ **mod 求环绕下标**：每次邻域读取两次 fmod（浮点取余），全代 2.16 万次。
;;
;; 本版的对策：
;;   · **padding 环形缓冲**：世界按 (COLS+2)×(ROWS+2) 存放，四周多一圈镜像副本，
;;     每代结束把逻辑区的末行/首行、末列/首列抄到环带上（见 mirror）。于是热循环里
;;     任何环绕运算都不需要——8 个邻居全是 idx+常量（±1、±(PW-1)、±PW、±(PW+1)），
;;     一次加法即得下标。与 lenia.scm 的 padding 卷积同一手法；
;;   · **单层循环体、零闭包调用**：整个演进内联在 step 里，每格只有 8 次 get_item
;;     + 7 次加法 + 1 次 set_item!，没有一次过程调用；
;;   · **常量搬进本地槽位**：cols/rows/pw/d41… 一律在 evolve 开头 define 成本地槽位，
;;     热循环只读槽位，不走 deref；
;;   · **规则化简**：alive = (n==3) ? 1 : (n==2 ? 自身 : 0)——邻居数恰为 2 时
;;     “是否存活”就等于“自身是否存活”，于是省掉无条件读取自身与一次比较；
;;     存活计数直接 count += alive（alive ∈ {0,1}）；
;;   · **网格避开两条栏**：细胞从顶栏下方开始铺、到页签栏上方为止，两大块 chrome 下面
;;     不白算格子（顶栏高 / 页签栏高都由 alife_layout.scm 统一给）。
;;
;; 于是可以负担细网格与快节拍：CELL=3 → 106×64 = 6784 格（ESP32 取 6 px），每帧一代
;; （浏览器 rAF 下 60 代/秒；一代 ~600k 指令 ≈ 4 ms）。网格规模只由 CELL 一个数
;; 决定（它跟 K 等比缩放，所以各档逻辑分辨率下格数基本恒定）；时间片申请随之缩放。
;;
;; 顶栏与 C 版**同内容**：`康威生命游戏 | 迭代:N | 存活:M | 密度:D.DD%`，一行字居中在
;; 顶栏（高 = round(1.6×中号行高)，由 app/lib/alife_layout.scm 统一算）。旧版是 12px 高
;; 的点阵字条；现在字号跟宿主语义中号、宽度超了就以 … 收尾（见 (status) 的分段排版）。
;;
;; 节拍由宿主定：宿主每收到一次定时器回调（≈每个宿主帧行一次）就调一次本模块的 tick，
;; 即“每帧一代”，与 C 版语义一致。
;;
;; 单帧预算：宿主每帧只驱动解释器一个时间片（默认 312500 条指令）。本页一代需要
;; ~700k → 超过默认值就会被抢占拆到下一帧（帧率不变，但推进速度直接减半）。
;; 故由**宿主**在切到本页时按 budget 申请 (App.set_timeslice ...)（87 指令/格 +
;; 35% 余量；宿主把值夹在默认值的 1/10 ~ 4 倍之间）。
;;
;; 其它实现要点（沿用上一版已验证的结论）：
;;   · 世界为一维列表（解释器列表是数组存储，get_item/set_item! O(1)）；
;;   · 双缓冲零分配：seed 一次性 push 构建两页（'() 字面量是模块级静态槽，
;;     仅可安全 push 一次），此后每代 set_item! 原地写目标页并翻页；
;;   · 栈纪律：解释器行“单值栈纪律”——任何表达式求值后恰好在操作数栈留 1 个值。
;;     Gfx 绘图函数与 push/set_item! 为语句型（弹参后压 1 个 #undefined，由编译器
;;     在语句位置弹出），仍直接写在语句位置即可；
;;   · 算术一律二元嵌套（本解释器编译器对多元乘法只发射一次 mul）。
;;
;; 规则（B3/S23）：活细胞邻居数为 2 或 3 时存活；死细胞恰有 3 个邻居时新生。
;; 正确性交叉验证：padding 版与上一版（mod 环绕）在同一种子下逐代比对 60 代、
;; 逐格一致（见 tools/e2e/perf/gol_verify.scm）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native App)     ; 只为 (App.platform) 做分辨率降级

(import AL "app/lib/alife_layout.scm")   ; 共用版面：顶栏/页签栏高、内容区、字号、K
(AL.ensure)
(define max2 AL.max2)

;; ---- 网格参数 --------------------------------------------------------------
;; 版面全部由 alife_layout.scm 给：顶栏 = AL.TOP_H、页签栏 = AL.TAB_H（两者同高，
;; = round(1.6×中号行高)），两者之间是内容区 AL.CONT_Y .. AL.CONT_Y+AL.CONT_H。
;; 网格把内容区铺满（不足一格的余量平分到两侧，所以格阵在内容区里居中）。
;;
;; CELL（细胞边长像素）跟 K 等比缩放，并按平台取两档 —— 解释器每代成本 ≈「格数 × 87
;; 条 VM 指令」，而宿主每帧只有一个时间片，格子越细单帧越贵；但 CELL ∝ K 时
;; 格数基本恒定（列数 = W/CELL ≈ 106，行数 ≈ 内容区高/CELL），所以任何分辨率下
;; 单帧成本都跟 320×240 同档：
;;   · 桌面 / 浏览器（wasm-gui / web / tty / linux）：3×K px（320×240 → 3px，106×64）；
;;   · ESP32（m5esp）：6×K px —— 解释器比桌面慢约一个数量级，细格会把单帧拖到几十毫秒。
;; 「退出」按钮归宿主（并入 emergence.scm 后它画在底部页签栏的右端）。

(define AW AL.SW)                ; 画布宽
(define CELL (if (String.equals (App.platform) "m5esp")
                 (max2 4 (AL.sx 6))
                 (max2 2 (AL.sx 3))))
(define COLS (max2 1 (Math.floor (/ (* 1.0 AW) CELL))))
(define ROWS (max2 1 (Math.floor (/ (* 1.0 AL.CONT_H) CELL))))
(define CELLS (* COLS ROWS))
(define GX (Math.floor (/ (* 1.0 (- AW (* COLS CELL))) 2)))              ; 水平居中偏移
(define GY (+ AL.CONT_Y (Math.floor (/ (* 1.0 (- AL.CONT_H (* ROWS CELL))) 2))))
(define PW (+ COLS 2))           ; padding 宽度（左右各 1 列镜像）
(define PH (+ ROWS 2))           ; padding 高度（上下各 1 行镜像）
(define N (* PW PH))

;; ---- 单帧预算：一代必须在一个时间片内跑完 ---------------------------------
;; 宿主每帧只驱动解释器一个时间片（默认 312500 条 VM 指令，见 ui_scheme_app.c 的
;; MB_TIMESLICE_TICKS）。本页一代约「格数 × 87」条指令：桌面档 6784 格要 ~590k、
;; 早先 1200 格的版本只要 108k —— 超过默认值就会被抢占拆到下一帧，帧率不变但推进
;; 速度直接减半（60→30 代/秒）。故按格数算 budget（87 指令/格 + 35% 余量，随 CELL
;; 自动缩放），由宿主在切到本页时申请；宿主夹在默认值的 1/10 ~ 4 倍之间。

;; 本页需要的单帧时间片（宿主的 (App.set_timeslice budget) 取这个值）
(define budget (* CELLS 117))

;; ---- 世界状态：双缓冲两页 + 当前页码（0=A 1=B）与代数 ---------------------

(define world-a '())
(define world-b '())
(define cur 0)
(define gen 0)
(define alive-n 0)               ; 上一代的存活数（draw 复用它，不重算）

;; ---- 环形边界：把逻辑区的首末行/列镜像到 padding 环带 ----------------------
;; 顺序：先补左右两列（逐逻辑行），再整体补上下两行（逐列，含四角）——后者读的
;; 正是前者刚补好的行，因此四角一次到位。每代 2×(ROWS+COLS+2) 次 set_item!，
;; 相对每代数千格的计算量可忽略，但换来热循环里彻底没有环绕运算。

(define mirror
  (lambda (w) {
    (define pw PW)
    (define cols COLS)
    (define rows ROWS)
    (define ph PH)
    (define y 1)
    (define base 0)
    (define x 0)
    (while (< y (+ rows 1)) {
      (set! base (* y pw))
      (set_item! w base (get_item w (+ base cols)))              ; 左环带 ← 本行最右逻辑格
      (set_item! w (+ base (- pw 1)) (get_item w (+ base 1)))    ; 右环带 ← 本行最左逻辑格
      (set! y (+ y 1))
    })
    (set! x 0)
    (while (< x pw) {
      (set_item! w x (get_item w (+ x (* rows pw))))              ; 上环带 ← 末逻辑行
      (set_item! w (+ x (* (- ph 1) pw)) (get_item w (+ x pw)))   ; 下环带 ← 首逻辑行
      (set! x (+ x 1))
    })
  }))

;; ---- 随机撒种：50% 密度（同 C 版）；push 尾插保序，一次性构建两页 ----------
;; 环带先按随机值填（随后由 mirror 覆盖成镜像，逻辑区才是真正的初始状态）。

(define seed
  (lambda () {
    (define wa '())
    (define wb '())
    (define i 0)
    (define s 0)
    (while (< i N) {
      (set! s (if (< (Math.random) 0.5) 1 0))
      (push wa s)
      (push wb s)
      (set! i (+ i 1))
    })
    (set! world-a wa)
    (set! world-b wb)
    (mirror world-a)
    (mirror world-b)
  }))

;; ---- 顶部状态条：内容同 C 版，但版面跟宿主字号（一行，垂直居中）-----------
;; C 版（ui_app.c 的 STATE_GAMEOFLIFE）：
;;   swprintf(text, 100, L"康威生命游戏 | 迭代:%u | 存活:%u | 密度:%.2f%%", ...)
;;   gfx_draw_rectangle(gfx, 0, 0, w, 12, 39, 39, 39, 3);    ; mode 3 = **加色**混入
;;   gfx_draw_textline(gfx, text, 0, 0, 255, 255, 255, 1);   ; 12px 二值点阵、覆盖写
;; 本版：网格从 AL.CONT_Y 起铺（顶栏底下不铺格），条底恒为黑 → 加色与覆盖写在黑底上
;; 等价，直接 fill_rect 即可。文字改走显式 px 字号（宿主语义中号），墨迹在顶栏里
;; 垂直居中（AL.vcen）；四段用 AL.seg_add 顺排，放不下就 … 收尾，不溢出屏外。

;; 百分比两位小数（等价 printf "%.2f"）。
;; **不能用 atom_to_string 拼**：wasm32 的浮点尾数只有约 19 位，8.27 会打印成
;; "8.26999"（见 doc/AGENTS.md 的踩坑记录）。做法：先把百分比四舍五入成"百分位
;; 整数" q（如 827），再拆成整数段与两位小段分别转字符串。
(define pct2
  (lambda (num den) {
    ;; q = 百分位整数 = round(百分比 × 100)。先做浮点除法再乘 10000，避免整数溢出
    ;; （27 位 uint 上限约 1.34 亿，格数×10000 在大网格上会溢出）。
    (define q (Math.round (* 10000 (/ num den))))
    (define ip (Math.floor (/ q 100)))            ; 整数段
    (define fp (- q (* ip 100)))                  ; 小数两位（0..99）
    (String.concat (String.atom_to_string ip)
      (String.concat "." (if (< fp 10)
                             (String.concat "0" (String.atom_to_string fp))
                             (String.atom_to_string fp))))
  }))

(define status
  (lambda (alive_n) {
    (Gfx.fill_rect 0 0 AW AL.TOP_H 39 39 39)
    (AL.seg_begin AL.PAD (AL.vcen 0 AL.TOP_H) (- AW AL.PAD) (AL.sx 4))
    (AL.seg_add "康威生命游戏" 255 255 255)
    (AL.seg_add (String.concat "| 迭代:" (String.atom_to_string gen)) 255 255 255)
    (AL.seg_add (String.concat "| 存活:" (String.atom_to_string alive_n)) 255 255 255)
    (AL.seg_add (String.concat "| 密度:"
                  (String.concat (pct2 alive_n CELLS) "%")) 255 255 255)
  }))

;; ---- 演进一代：读当前页 → 规则计算 → set_item! 原地写目标页 → 翻页 --------
;; 只算不画。绘制（paint）由宿主在 tick 之后调用，或切页回来时单独调用——
;; 这样"重绘"与"演进"解耦，切页不会偷跑一代。

(define evolve
  (lambda () {
    (define src (if (== cur 0) world-a world-b))
    (define dst (if (== cur 0) world-b world-a))
    ;; 热循环用到的常量一律搬进本地槽位（模块级变量是自由变量快照，读取要走 deref）
    (define cols COLS)
    (define rows ROWS)
    (define pw PW)
    (define ph PH)
    (define d43 (+ PW 1))
    (define d42 PW)
    (define d41 (- PW 1))
    (define y 1)
    (define rowstart 0)
    (define rowend 0)
    (define idx 0)
    (define n 0)
    (define alive 0)
    (define count 0)
    (while (< y (+ rows 1)) {
      (set! rowstart (* y pw))
      (set! idx (+ rowstart 1))
      (set! rowend (+ rowstart (+ cols 1)))
      (while (< idx rowend) {
        ;; 8 邻域和（padding 布局 → 下标全是 idx±常量）
        (set! n (+ (get_item src (- idx d43))
                   (+ (get_item src (- idx d42))
                      (+ (get_item src (- idx d41))
                         (+ (get_item src (- idx 1))
                            (+ (get_item src (+ idx 1))
                               (+ (get_item src (+ idx d41))
                                  (+ (get_item src (+ idx d42))
                                     (get_item src (+ idx d43))))))))))
        ;; B3/S23（n==2 分支里的“自身”只在需要时读一次）
        (set! alive (if (== n 3) 1 (if (== n 2) (get_item src idx) 0)))
        (set_item! dst idx alive)
        (set! count (+ count alive))
        (set! idx (+ idx 1))
      })
      (set! y (+ y 1))
    })
    (mirror dst)
    (set! cur (if (== cur 0) 1 0))
    (set! gen (+ gen 1))
    (set! alive-n count)
  }))

;; ---- 绘制一代（不演进）：清屏 → 逐活格铺方块 → 顶栏 ----------------------
;; 上屏与演进分家：切页回来、退出确认框关闭后补帧都只走这一条路，不改变演化状态。

(define paint
  (lambda () {
    (define src (if (== cur 0) world-a world-b))
    (define cols COLS)
    (define rows ROWS)
    (define pw PW)
    (define cellpx CELL)
    (define gx GX)
    (define gy GY)
    (define y 1)
    (define rowstart 0)
    (define rowend 0)
    (define idx 0)
    (define py 0)
    (Gfx.clear)
    (while (< y (+ rows 1)) {
      (set! rowstart (* y pw))
      (set! idx (+ rowstart 1))
      (set! rowend (+ rowstart (+ cols 1)))
      (set! py (+ gy (* (- y 1) cellpx)))
      (while (< idx rowend) {
        (if (== (get_item src idx) 1)
            (Gfx.fill_rect (+ gx (* (- idx rowstart) cellpx)) py cellpx cellpx 0 255 255)
            #f)
        (set! idx (+ idx 1))
      })
      (set! y (+ y 1))
    })
    (status alive-n)
  }))

;; ---- 对外入口（宿主 App 只调这两个 + init/budget）------------------------

;; 一拍：演进一代 + 补画整屏
(define tick
  (lambda () {
    (evolve)
    (paint)
  }))

;; 只重绘（切页回来 / 模态框关闭后的补帧）
(define draw
  (lambda () {
    (paint)
  }))

;; 已推进的代数（诊断用：宿主切页时打一行，e2e 据此断言"切页不重置状态"）
(define steps
  (lambda () gen))

;; 一次性初始化：撒种 + 画首帧（宿主启动时调一次，之后状态一直留在本模块里）
(define init
  (lambda () {
    (seed)
    (paint)
    ;; 版面诊断行（浏览器探针据此核对几何，不必写死基准坐标）
    (display "[gol] grid cell=") (display CELL)
    (display " cols=") (display COLS)
    (display " rows=") (display ROWS)
    (display " x=") (display GX)
    (display " y=") (display GY)
    (display " w=") (display (* COLS CELL))
    (display " h=") (display (* ROWS CELL))
    (display " cells=") (display CELLS)
    (display " budget=") (display budget)
    (newline)
  }))

;; ---- 启动：本模块作为库被 import 时**不做任何事**（不装定时器、不刷屏）------
;;   旧版独立 App 在这一行的位置是：(seed) (step) (set! _timer ...) (EX.install)。
;;   现在这些职责全归宿主 app/emergence.scm。
