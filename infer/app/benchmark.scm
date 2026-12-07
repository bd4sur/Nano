;@id=benchmark
;@title=基准测试
;@version=2026-12-06
;; ============================================================================
;; 灵机跑分（Benchmark）—— 灵机应用程序 / Scheme App
;;
;; 目的：用一段纯灵机（Animac）Scheme 代码测量这台设备上「灵机解释器 + 本地库」
;; 的实际速度，给出 9 个分项成绩和一个加权总分。它测的是**解释执行这条路本身**：
;; VM 指令分发、函数调用/闭包、非尾递归、列表与散列表、字符串、浮点数学本地库、
;; 排序，以及经 Gfx 本地库落到帧缓冲的填充吞吐——任何一个灵机 App 都会踩到的那几层。
;;
;; ---- 分项（权重）------------------------------------------------------------
;;   ① 整数算术 (3)   加/减 + 循环开销：VM 指令分发的基本盘
;;   ② 函数调用 (3)   直接闭包调用 + 捕获变量的闭包调用
;;   ③ 递归 fib (3)   非尾递归 fib(16)：调用帧创建/销毁（深度 16，远低于 1024 帧上限）
;;   ④ 列表访问 (2)   get_item / set_item! 原地随机读写（本 VM 的列表是连续序列容器）
;;   ⑤ 散列表   (2)   Table.get / Table.set（哈希 + 本地库调用开销）
;;   ⑥ 字符串   (1)   String.charCodeAt / concat / slice（含短串驻留分配）
;;   ⑦ 浮点数学 (2)   Math.sqrt / sin / atan2（本地库调用 + 32 位宿主浮点）
;;   ⑧ 排序     (2)   160 元素原地快排（每次排序前用 LCG 重新填数）
;;   ⑨ 图形填充 (1)   Gfx.fill_rect 吞吐（本地库调用 + 帧缓冲写入）
;;
;; ---- 计时口径（本 App 的核心，改动前务必读懂）------------------------------
;;   宿主每帧只给解释器一个时间片（VM 指令条数上限），长计算会被**抢占分帧**：
;;   一段连续 Scheme 计算会跨越若干 GUI 帧，帧与帧之间隔着浏览器的 rAF 等待与渲染，
;;   这些空闲**不是**被测代码的开销，绝不能算进成绩。
;;   做法：把每个测试切成许多"块"（一块 = BLK 个单位），逐块记账，三关都过的块才算样本：
;;       tk0 = (Diag.tick)  gc0 = (Diag.gcs)     ; 块前
;;       跑这一块                                ; dt = (Diag.ms) 差值
;;       ① tk0 == (Diag.tick) —— 这一块没有跨帧（否则 dt 里混进了 rAF 空闲）
;;       ② gc0 == (Diag.gcs)   —— 这一块里没有 GC（否则 dt 里混进了回收/压缩的时间）
;;       ③ dt <= 当前最小 dt + 1ms —— "近最低档"过滤（见下）
;;   (Diag.tick) 是运行时 tick 计数，**每帧（每次 am_runtime_event_handler）加一**，
;;   所以"块前后 tick 不变"等价于"这一块在同一个时间片里跑完"，其 dt 是纯计算时间。
;;   跨帧的那一块被丢掉，由"累计有效时间 ≥ TGT_MS 就停"的循环自动补足——
;;   快机块小、块数多，慢机块大、块数少，**自动适配**。
;;   (Diag.ms) 是单调毫秒（不受 System.timestamp 在 wasm32 上 27 位截断的影响）。
;;
;;   为什么要③：本 VM 每 256 条指令做一次堆水位检查，堆用量在 30%~75% 时还要**遍历
;;   空闲链表**估碎片化；分配密集的项（函数调用/递归/排序，每次调用都在堆上分配绑定槽）
;;   会把这个代价摊进块时间，且随进程年龄放大。实测同一段代码的块时间会从 3ms 漂到 6ms，
;;   而**最小的一档**始终稳定。因此用"近最低档样本均值"而不是全部样本的均值：
;;   它测的正是"这段代码本身的执行速度"。
;;
;;   块大小先**校准**：从 1 个单位起按 2 的幂倍增，直到一块 ≥ CAL_MS 毫秒
;;   （块太小则毫秒计时被量化，误差大）；同样只认"没跨帧、没 GC"的校准样本。
;;
;; ---- 关于定时器（踩过的坑，别改回去）----------------------------------------
;;   整个 App 只在启动时注册**一个** `System.set_interval`，之后**永不重排**。
;;   实测：用 `(System.set_timeout …)` 自链（每拍重新注册下一个定时器）会让后续解释
;;   执行变慢——同一个纯算术循环的速率在 14 次自链里从 1321 k/s 掉到 555 k/s（2.4 倍，
;;   持续退化）；换成一次 `set_interval` 连跑 500 次触发则恒定在 1800 k/s 上下。
;;   跑分 App 恰恰靠重复执行同一段代码测速，重注册定时器会让"第二轮比第一轮慢"，
;;   所以这里必须是一注册的 interval（详见 doc/AGENTS.md 的 benchmark 条目）。
;;
;; ---- 计分 ------------------------------------------------------------------
;;   速率 = 有效样本里的单位总数 / 有效毫秒 = 千单位/秒（k/s）。
;;   分项得分 = 1000 × 速率 / 基准速率  ⇒ 基准机（本仓库开发机上的无头 Chromium
;;   WASM 目标）每项约 1000 分。总分 = 按权重求的加权平均。
;;   基准值写在 T_REF 里（wasm32 目标实测），因此同机分数可复现、跨设备可比。
;;   评级阈值见 grade。
;;
;; ---- 解释器约束（manual.md + doc/AGENTS.md，逐条遵守）-----------------------
;;   · 算术/比较**恒二元**：一元取负、三元相加都会静默污染操作数栈；本文件全部二元嵌套；
;;   · 没有 let / map / append / list / apply，没有变参 lambda；
;;   · lambda 体内的 define 每次调用都新建闭包环境——热路径的局部量一律在体首部声明，
;;     循环里只 set!；循环体内不写 define；
;;   · cond 每个子句只接受**单个**表达式（多句用花括号）；
;;   · while 循环体不是独立词法区域；
;;   · Math.bit_* 只收**无符号整数**（浮点会报错）——本文件一律用 mod 做取模/掩码，
;;     规避"整数 + 浮点"混用后的类型陷阱；
;;   · 32 位宿主（wasm32）浮点有效尾数只有约 19 位：参与比较/累加的量都控制在 2^19
;;     以下（LCG 的乘积、校验和都按这个上限设计）。
;;
;; ---- 交互 ------------------------------------------------------------------
;;   进入即自动跑一遍（本机实测约 5 秒；慢设备按计算量线性增长）；跑完显示总分 + 九项明细。
;;   结果页：点屏幕任意处（右上角「退出」按钮除外）→ 重跑一遍（同机重跑分数稳定在 ±1%）。
;;   退出走 (import EX "app/lib/exit.scm") 的统一流程（右上角按钮 / 硬 A=ESC）。
;;
;;   诊断行（每项一条 + 结束时一条，console 可见，e2e 脚本据此断言）：
;;     [bench] item=i name=... blk=... kept_n=... kept_ms=... tot_n=... rate=... score=... ck=...
;;     [bench] total=... grade=... scores=.../... rates=...
;; ============================================================================

(native App)
(native Diag)
(native Gfx)
(native Math)
(native String)
(native System)
(native Table)
(native Touch)

(import EX "app/lib/exit.scm")

;; ---- 测量参数 -------------------------------------------------------------
(define NT 9)              ;; 分项数
(define TGT_MS 200)        ;; 每项累计"有效测量"毫秒（纯计算时间）
(define CAL_MS 4)          ;; 校准目标：一块约 4ms
(define BLK_MAX 1048576)   ;; 一块的单位数上限
(define BLKT_MAX 6000)     ;; 单项块次上限（死循环兜底）
(define WALL_CAP 5000)     ;; 单项墙钟上限：慢设备缩短采样，口径不变

;; ---- 画布与字模 -----------------------------------------------------------
(define SW (Gfx.width))
(define SH (Gfx.height))
(define F12 (Gfx.font_info 1))     ;; 12px 抗锯齿：(半角步进 全角步进 行高 基线)
(define F16 (Gfx.font_info 2))     ;; 16px 抗锯齿
(define HW (get_item F12 0))       ;; 半角步进（12px）
(define FW (get_item F12 1))       ;; 全角步进（12px）
(define HW16 (get_item F16 0))     ;; 半角步进（16px）
(define LH 15)                     ;; 12px 行高（gfx_font_line_height(1)）

;; ---- 配色（写死的深色单色系，便于端到端像素断言；不依赖主题模块）----------
(define C_BG '(10 13 18))
(define C_TITLE '(120 200 245))
(define C_DIM '(110 124 146))
(define C_BODY '(205 214 228))
(define C_RULE '(40 52 70))
(define C_TOTAL '(255 214 120))
(define C_HL '(24 32 46))
(define C_GOOD '(126 220 140))
(define C_MID '(230 200 110))
(define C_BAD '(235 130 120))

;; ---- 分项元数据（并行表）-------------------------------------------------
(define T_NAME
  '("整数算术" "函数调用" "递归fib" "列表访问" "散列表" "字符串" "浮点数学" "排序" "图形填充"))
(define T_KEY
  '("arith" "call" "fib" "list" "table" "str" "math" "sort" "gfx"))
(define T_W '(3 3 3 2 2 1 2 2 1))
;; 基准速率（千单位/秒）：基准机 = 本仓库开发机（AMD Ryzen 7 8745H，Ubuntu 24.04）
;; 无头 Chromium（chromium-1248）的 WASM GUI 目标，**6 次实跑取中位数**
;; （同一页面连跑 4 轮 + 两个新页面各 1 轮；单轮散布 ±1%，连跑不退化）。
;; 仅作"1000 分"的标尺，不是硬性指标：换机器/换浏览器只需把这一行整体重标。
(define T_REF '(8293.7 2867.2 0.688 2256.3 1847.2 1301.0 3357.6 1.264 459.7))

;; ---- 全局状态 -------------------------------------------------------------
(define MODE 0)      ;; 0=未开始 1=测量中 2=已出分
(define CUR 0)       ;; 已完成的分项下标（测量中 = 正在测的那一项）
(define RATES 0)     ;; 各分项速率（千单位/秒）
(define SCORES 0)    ;; 各分项得分
(define TOTAL 0)     ;; 总分
(define T_SUITE 0)   ;; 本轮开始时刻（Diag.ms）
(define HDR "灵机跑分") ;; 页眉副标题（启动时拼一次，避免每帧分配）
(define PLAT "?")    ;; 平台标识
(define CK 0)        ;; 校验和（各 kernel 收口到这里，防止计算被空转掉）
(define TIMER 0)     ;; 周期定时器编号（仅诊断）

;; ---- 测量寄存器（全局：热路径不分配）--------------------------------------
(define BLK 1)       ;; 一块的单位数（校准得出）
(define KEPT_MS 0)   ;; 有效样本累计毫秒
(define KEPT_N 0)    ;; 有效样本块数
(define TOT_MS 0)    ;; 全部块累计毫秒（含跨帧，仅兜底用）
(define TOT_N 0)     ;; 全部块数
(define TK0 0)
(define GK0 0)
(define T0 0)
(define DT 0)
(define MIN_DT 0)
(define CTRY 0)

;; ============================================================================
;; 计时内核：run_kernel(编号, 单位数)
;; ============================================================================

;; ① 整数算术：每轮 4 次加减 + 循环开销。各量都限制在 5×n 以内（n 为块大小）。
(define k_arith
  (lambda (n)
    (define i 0)
    (define a 1)
    (define b 2)
    (define c 3)
    (define d 0)
    (while (< i n)
      {
        (set! a (+ a 1))
        (set! b (+ b 2))
        (set! c (- c 1))
        (set! d (- (+ a b) c))
        (set! i (+ i 1))
      })
    (set! CK (mod (+ CK (+ (+ a b) (+ c d))) 1048576.0))))

;; ② 函数调用：直接闭包 + 捕获变量闭包各一次
(define idfn (lambda (x) x))
(define mkadd (lambda (k) (lambda (x) (+ x k))))
(define add7 (mkadd 7))
(define k_call
  (lambda (n)
    (define i 0)
    (define a 1)
    (while (< i n)
      {
        (set! a (idfn a))
        (set! a (add7 a))
        (set! i (+ i 1))
      })
    (set! CK (mod (+ CK a) 1048576.0))))

;; ③ 非尾递归：fib(16) = 1597，约 3200 次调用/单位
;;    取 16 而不是 20：慢设备上 fib(20) 单块可能超过一个时间片（永远跨帧→采不到样本），
;;    fallback 口径会偏慢。16 的块在各档设备上都能落在一个时间片内。
(define fib
  (lambda (n)
    (if (< n 2)
        n
        (+ (fib (- n 1)) (fib (- n 2))))))
(define k_fib
  (lambda (n)
    (define i 0)
    (define s 0)
    (while (< i n)
      {
        (set! s (+ s (fib 16)))
        (set! i (+ i 1))
      })
    (set! CK (mod (+ CK s) 1048576.0))))

;; ④ 列表随机读写（原地；本 VM 的列表是连续序列容器，get_item/set_item! 为 O(1)）
(define LN 256)
(define LST 0)             ;; 启动时建表
(define k_list
  (lambda (n)
    (define i 0)
    (define j 0)
    (define v 0)
    (while (< i n)
      {
        (set! j (+ j 1))
        (if (>= j LN) (set! j 0) #f)
        (set! v (get_item LST j))
        (if (> v 100000) (set! v 0) #f)
        (set_item! LST j (+ v 1))
        (set! i (+ i 1))
      })
    (set! CK (mod (+ CK v) 1048576.0))))

;; ⑤ 散列表：64 个数字键上 get/set 循环
(define TK 64)
(define TBL 0)             ;; 启动时 Table.make 并预置 64 个键
(define k_table
  (lambda (n)
    (define i 0)
    (define j -1)
    (define v 0)
    (while (< i n)
      {
        (set! j (+ j 1))
        (if (>= j TK) (set! j 0) #f)
        (set! v (Table.get TBL j))
        (if (> v 100000) (set! v 0) #f)
        (Table.set TBL j (+ v 1))
        (set! i (+ i 1))
      })
    (set! CK (mod (+ CK v) 1048576.0))))

;; ⑥ 字符串：索引取码点 + 短串拼接（驻留分配）+ 切片
(define STR "灵机解释器 benchmark: the quick brown fox jumps over the lazy dog 0123456789")
(define SL 0)              ;; String.length STR（启动时算）
(define k_str
  (lambda (n)
    (define i 0)
    (define j 0)
    (define acc 0)
    (define s "")
    (while (< i n)
      {
        (set! j (+ j 7))
        (if (>= j SL) (set! j 0) #f)
        (set! acc (+ acc (String.charCodeAt j STR)))
        (if (> acc 200000) (set! acc 0) #f)
        (set! s (String.concat "benchmark" "case"))
        (set! s (String.slice STR 2 12))
        (set! acc (+ acc (String.length s)))
        (set! i (+ i 1))
      })
    (set! CK (mod (+ CK acc) 1048576.0))))

;; ⑦ 浮点数学：3 次本地库调用 + 1 次比较（x 恒在 [100,300]，19 位尾数下精确）
(define k_math
  (lambda (n)
    (define i 0)
    (define x 100.0)
    (define s 0.0)
    (while (< i n)
      {
        (set! x (+ x 0.5))
        (if (> x 300.0) (set! x 100.0) #f)
        (set! s (+ s (Math.atan2 (Math.sqrt x) (Math.sin x))))
        (set! i (+ i 1))
      })
    (set! CK (mod (+ CK (Math.floor s)) 1048576.0))))

;; ⑧ 排序：160 元素原地快排；每次排序前用 LCG 重新填数
;;    LCG：sd = (sd×253 + 11) mod 2048（乘积 < 2^19，float 精确；模 2^11 且乘数 ≡ 1 mod 4
;;    ⇒ 满周期），值域 0..2047 全为整数。
(define SN 160)
(define SLST 0)            ;; 启动时建表
(define SD 12345)
(define fill_sort
  (lambda ()
    (define i 0)
    (while (< i SN)
      {
        (set! SD (mod (+ (* SD 253) 11) 2048))
        (set_item! SLST i SD)
        (set! i (+ i 1))
      })))
(define qsort
  (lambda (lo hi)
    (define p 0)
    (define i 0)
    (define j 0)
    (define t 0)
    (if (< lo hi)
        {
          (set! p (get_item SLST hi))
          (set! i lo)
          (set! j lo)
          (while (< j hi)
            {
              (if (< (get_item SLST j) p)
                  {
                    (set! t (get_item SLST i))
                    (set_item! SLST i (get_item SLST j))
                    (set_item! SLST j t)
                    (set! i (+ i 1))
                  }
                  #f)
              (set! j (+ j 1))
            })
          (set! t (get_item SLST i))
          (set_item! SLST i (get_item SLST hi))
          (set_item! SLST hi t)
          (qsort lo (- i 1))
          (qsort (+ i 1) hi)
        }
        #f)))
(define k_sort
  (lambda (n)
    (define i 0)
    (while (< i n)
      {
        (fill_sort)
        (qsort 0 (- SN 1))
        (set! i (+ i 1))
      })
    (set! CK (mod (+ CK (get_item SLST 0)) 1048576.0))))

;; ⑨ 图形填充：两次 fill_rect（16x16 + 8x8），坐标在屏内循环
(define k_gfx
  (lambda (n)
    (define i 0)
    (define gx 0)
    (define gy 0)
    (while (< i n)
      {
        (set! gx (+ gx 11))
        (if (>= gx 300) (set! gx 0) #f)
        (set! gy (+ gy 7))
        (if (>= gy 220) (set! gy 0) #f)
        (Gfx.fill_rect gx gy 16 16 190 80 40)
        (Gfx.fill_rect (+ gx 8) (+ gy 8) 8 8 40 140 210)
        (set! i (+ i 1))
      })
    (set! CK (mod (+ CK i) 1048576.0))))

;; 分项派发（cond 每子句单表达式）
(define run_kernel
  (lambda (idx n)
    (cond ((== idx 0) (k_arith n))
          ((== idx 1) (k_call n))
          ((== idx 2) (k_fib n))
          ((== idx 3) (k_list n))
          ((== idx 4) (k_table n))
          ((== idx 5) (k_str n))
          ((== idx 6) (k_math n))
          ((== idx 7) (k_sort n))
          ((== idx 8) (k_gfx n))
          (else #f))))

;; ============================================================================
;; 测量：校准块大小 → 累积有效样本 → 速率
;; ============================================================================

;; 校准：找到让一块 ≥ CAL_MS 毫秒的单位数（2 的幂倍增；被抢占的块重测同一尺寸）
(define calibrate
  (lambda (idx)
    {
      (set! BLK 1)
      (set! DT 0)
      (set! CTRY 0)
      (while (and (< DT CAL_MS) (< BLK BLK_MAX) (< CTRY 40))
        {
          (set! TK0 (Diag.tick))
          (set! GK0 (Diag.gcs))
          (set! T0 (Diag.ms))
          (run_kernel idx BLK)
          (set! DT (- (Diag.ms) T0))
          (if (if (== TK0 (Diag.tick)) (== GK0 (Diag.gcs)) #f)
              (if (< DT CAL_MS) (set! BLK (* BLK 2)) #f)
              (set! CTRY (+ CTRY 1)))
        })
    }))

;; 累积测量：只把"块前后 tick 不变"的样本记入有效时间
(define accumulate
  (lambda (idx)
    (define wall0 (Diag.ms))
    {
      (set! KEPT_MS 0)
      (set! KEPT_N 0)
      (set! TOT_MS 0)
      (set! TOT_N 0)
      (set! MIN_DT 1000000)
      (while (and (< KEPT_MS TGT_MS) (< TOT_N BLKT_MAX) (< (- (Diag.ms) wall0) WALL_CAP))
        {
          (set! TK0 (Diag.tick))
          (set! GK0 (Diag.gcs))
          (set! T0 (Diag.ms))
          (run_kernel idx BLK)
          (set! DT (- (Diag.ms) T0))
          (set! TOT_MS (+ TOT_MS DT))
          (set! TOT_N (+ TOT_N 1))
          (if (if (== TK0 (Diag.tick)) (if (== GK0 (Diag.gcs)) (> DT 0) #f) #f)
              (if (< DT MIN_DT)
                  ;; 新纪录：从这一档重新累积（旧样本比它慢，混进来会拉低速率）
                  {
                    (set! MIN_DT DT)
                    (set! KEPT_MS DT)
                    (set! KEPT_N 1)
                  }
                  ;; 只收"近最低档"的样本：慢出来的那些是堆碎片扫描/边界让渡的代价，
                  ;; 与被测代码本身无关（见文件头"计时口径"）。
                  (if (<= DT (+ MIN_DT 1))
                      {
                        (set! KEPT_MS (+ KEPT_MS DT))
                        (set! KEPT_N (+ KEPT_N 1))
                      }
                      #f))
              #f)
        })
    }))

;; 速率（千单位/秒）。有效样本不足（极慢设备/极端抢占）时退化为全样本口径，
;; 至少给一个数而不是 0（该退化略偏慢，属已知近似）。
(define rate_of
  (lambda ()
    (if (>= KEPT_MS 20)
        (/ (* (* 1.0 KEPT_N) BLK) KEPT_MS)
        (if (> TOT_MS 0) (/ (* (* 1.0 TOT_N) BLK) TOT_MS) 0.0))))

;; ============================================================================
;; 数据初始化（启动时一次）
;; ============================================================================
(define new_zeros
  (lambda (n)
    (define l (cdr '(0)))     ;; 运行期新造的**动态**空表（'(0) 是静态字面量，cdr 复制出新表）
    (define i 0)
    (while (< i n)
      {
        (push l 0)
        (set! i (+ i 1))
      })
    l))

(define init_data
  (lambda ()
    {
      ;; 列表测试用的 256 元素表
      (set! LST (cdr '(0)))
      (define j 0)
      (while (< j LN)
        {
          (push LST 0)
          (set! j (+ j 1))
        })
      ;; 散列表：64 个数字键预置 0（避免热路径上判 #undefined）
      (set! TBL (Table.make))
      (set! j 0)
      (while (< j TK)
        {
          (Table.set TBL j 0)
          (set! j (+ j 1))
        })
      ;; 排序测试用的 160 元素表
      (set! SLST (cdr '(0)))
      (set! j 0)
      (while (< j SN)
        {
          (push SLST 0)
          (set! j (+ j 1))
        })
      (set! SD 12345)
      (fill_sort)
      (set! SL (String.length STR))
      (set! CK 0)
    }))

;; ============================================================================
;; 绘制
;; ============================================================================
(define text
  (lambda (s x y c)
    (Gfx.draw_text s x y (get_item c 0) (get_item c 1) (get_item c 2))))

;; 文本像素宽：ASCII 按半角步进、其余（CJK 等）按全角步进。
;; 本 App 的文案是中英混排（"评级 A"、"千单位/秒"），一律按半角算会把中文串
;; 估窄一半 → 右对齐后右端跑出屏幕（实测「得分」两个字被切掉）。
(define str_w
  (lambda (s)
    (define i 0)
    (define n (String.length s))
    (define w 0.0)
    (define c 0)
    (while (< i n)
      {
        (set! c (String.charCodeAt i s))
        (if (< c 128.0) (set! w (+ w HW)) (set! w (+ w FW)))
        (set! i (+ i 1))
      })
    w))

;; 右对齐（以 xr 为右边界）
(define text_r
  (lambda (s xr y c)
    (Gfx.draw_text s (- xr (str_w s)) y
                   (get_item c 0) (get_item c 1) (get_item c 2))))

;; 整数 n → 至少 w 位的零填充十进制串（拼小数位用）
(define pad_n
  (lambda (n w)
    (define s (String.atom_to_string n))
    (while (< (String.length s) w)
      (set! s (String.concat "0" s)))
    s))

;; 定点小数（手拼整数部分与小数位，**不用 (Math.to_fixed)**）：wasm32 的浮点是 32 位
;; （有效尾数约 19 位），(Math.to_fixed 0.946 3) 的实际值是 0.945999…，经 %g 打印成
;; "0.945999"（六位有效数字）。手拼只依赖整数，末尾不会出现噪声位。
(define fmt_dec
  (lambda (v w)
    (define sc (if (== w 1) 10.0 (if (== w 2) 100.0 1000.0)))
    (define ip (Math.floor v))
    (define fr (Math.floor (+ (* (- v ip) sc) 0.5)))
    (if (>= fr sc)
        {
          (set! ip (+ ip 1.0))
          (set! fr 0.0)
        }
        #f)
    (String.concat (String.concat (String.atom_to_string ip) ".") (pad_n fr w))))

;; 千单位/秒：大数留 1 位小数；小数（fib/排序的单位很大）留 3 位
(define fmt_rate
  (lambda (v)
    (if (>= v 10.0) (fmt_dec v 1) (fmt_dec v 3))))

;; 整数
(define fmt0
  (lambda (v) (String.atom_to_string (Math.floor v))))

;; 得分着色：≥1000 绿（达到基准机）/≥600 黄/更低红
(define score_color
  (lambda (v)
    (if (>= v 1000) C_GOOD (if (>= v 600) C_MID C_BAD))))

;; 评级：1000 分 = 基准机（正好落在 B，即"标准"）
(define grade
  (lambda (t)
    (cond ((>= t 1500) "S")
          ((>= t 1150) "A")
          ((>= t 900) "B")
          ((>= t 650) "C")
          ((>= t 400) "D")
          (else "E"))))

(define grade_color
  (lambda (t)
    (if (>= t 1150) C_GOOD (if (>= t 650) C_MID C_BAD))))

;; 已完成项的加权平均（测量中的实时总分）
(define partial_score
  (lambda ()
    (define i 0)
    (define wsum 0)
    (define acc 0.0)
    (if (== CUR 0)
        0.0
        {
          (while (< i CUR)
            {
              (set! wsum (+ wsum (get_item T_W i)))
              (set! acc (+ acc (* (get_item T_W i) (get_item SCORES i))))
              (set! i (+ i 1))
            })
          (Math.floor (/ acc wsum))
        })))

(define total_score
  (lambda ()
    (define i 0)
    (define wsum 0)
    (define acc 0.0)
    (while (< i NT)
      {
        (set! wsum (+ wsum (get_item T_W i)))
        (set! acc (+ acc (* (get_item T_W i) (get_item SCORES i))))
        (set! i (+ i 1))
      })
    (Math.floor (/ acc wsum))))

;; 表格一行：i 分项下标，y 行顶
(define draw_row
  (lambda (i y)
    {
      (if (and (== MODE 1) (== i CUR))
          (Gfx.fill_rect 4 (- y 2) (- SW 8) 15
                         (get_item C_HL 0) (get_item C_HL 1) (get_item C_HL 2))
          #f)
      (text (get_item T_NAME i) 8 y C_BODY)
      (if (< i CUR)
          {
            (text_r (fmt_rate (get_item RATES i)) 212 y C_BODY)
            (text_r (fmt0 (get_item SCORES i)) 312 y (score_color (get_item SCORES i)))
          }
          (if (and (== MODE 1) (== i CUR))
              {
                (text_r "测量中" 212 y C_TITLE)
                (text_r "…" 312 y C_DIM)
              }
              {
                (text_r "--" 212 y C_DIM)
                (text_r "--" 312 y C_DIM)
              }))
    }))

(define draw_screen
  (lambda ()
    (define i 0)
    (define y 0)
    (define big "0")
    (define tot 0.0)
    (define gr "?")
    {
      (Gfx.fill_rect 0 0 SW SH (get_item C_BG 0) (get_item C_BG 1) (get_item C_BG 2))

      ;; 页眉
      (text "灵机跑分" 8 3 C_TITLE)
      (text HDR 64 3 C_DIM)
      (Gfx.fill_rect 0 19 SW 1 (get_item C_RULE 0) (get_item C_RULE 1) (get_item C_RULE 2))

      ;; 总分区
      (set! tot (if (== MODE 2) TOTAL (partial_score)))
      (set! big (if (== MODE 0) "--" (if (and (== MODE 1) (== CUR 0)) "--" (fmt0 tot))))
      (text "总分" 8 23 C_DIM)
      (Gfx.draw_text_centered 2 big (+ 46 (* (String.length big) (* HW16 0.5))) 31
                              (get_item C_TOTAL 0) (get_item C_TOTAL 1) (get_item C_TOTAL 2) 1)
      ;; 还没有任何分项出分时（刚重跑）不显示评级，避免一上来就"评级 E"
      (if (if (== MODE 2) 1 (> CUR 0))
          {
            (set! gr (grade tot))
            (text_r (String.concat "评级 " gr) 312 23 (grade_color tot))
          }
          (text_r "评级 --" 312 23 C_DIM))
      (Gfx.fill_rect 0 42 SW 1 (get_item C_RULE 0) (get_item C_RULE 1) (get_item C_RULE 2))

      ;; 表头
      (text "项目" 8 44 C_DIM)
      (text_r "千单位/秒" 212 44 C_DIM)
      (text_r "得分" 312 44 C_DIM)

      ;; 九行
      (set! i 0)
      (while (< i NT)
        {
          (set! y (+ 59 (* i LH)))
          (draw_row i y)
          (set! i (+ i 1))
        })

      ;; 页脚
      (Gfx.fill_rect 0 196 SW 1 (get_item C_RULE 0) (get_item C_RULE 1) (get_item C_RULE 2))
      (if (== MODE 1)
          {
            (text (String.concat (String.concat "测量中 " (fmt0 (+ CUR 1))) "/9") 8 199 C_TITLE)
            (text (get_item T_NAME CUR) 84 199 C_BODY)
            (text_r (String.concat (fmt_dec (/ (- (Diag.ms) T_SUITE) 1000.0) 1) " 秒") 312 199 C_DIM)
            (text "基准 1000 = 参考机 WASM（加权平均）" 8 213 C_DIM)
          }
          (if (== MODE 2)
              {
                (text "点屏幕任意处 重新跑分" 8 199 C_DIM)
                (text_r (String.concat (fmt_dec (/ (- (Diag.ms) T_SUITE) 1000.0) 1) " 秒") 312 199 C_DIM)
                (text "基准 1000 = 参考机 WASM（加权平均）" 8 213 C_DIM)
              }
              {
                (text "准备中…" 8 199 C_DIM)
                (text_r (String.concat (fmt_dec (/ (- (Diag.ms) T_SUITE) 1000.0) 1) " 秒") 312 199 C_DIM)
                (text "基准 1000 = 参考机 WASM（加权平均）" 8 213 C_DIM)
              }))
    }))

(define redraw
  (lambda ()
    {
      (draw_screen)
      (EX.draw_button)
      (Gfx.refresh)
    }))

;; ============================================================================
;; 驱动
;; ============================================================================

;; 测一项：校准 → 累积 → 速率/得分 → 一次诊断输出
(define measure_item
  (lambda (i)
    (define rf 1.0)
    (define rt 0.0)
    (define sc 0.0)
    {
      (System.gc)
      (calibrate i)
      (accumulate i)
      (set! rt (rate_of))
      (set! rf (get_item T_REF i))
      ;; 只防除零：**不能**用 1.0 作下限——fib/排序的单位很大，基准速率小于 1（0.5 / 0.97），
      ;; 拿 1.0 夹一下会把这一项的得分直接砍半。
      (if (< rf 0.0001) (set! rf 0.0001) #f)
      (set! sc (Math.floor (/ (* 1000.0 rt) rf)))
      (set_item! RATES i rt)
      (set_item! SCORES i sc)
      (display "[bench] item=") (display i)
      (display " name=") (display (get_item T_KEY i))
      (display " blk=") (display BLK)
      (display " kept_n=") (display KEPT_N)
      (display " kept_ms=") (display KEPT_MS)
      (display " tot_n=") (display TOT_N)
      (display " rate=") (display (Math.to_fixed rt 3))
      (display " score=") (display sc)
      (display " ck=") (display (Math.floor CK))
      (newline)
    }))

(define print_total
  (lambda ()
    (define i 0)
    {
      (display "[bench] total=") (display TOTAL)
      (display " grade=") (display (grade TOTAL))
      (display " scores=")
      (while (< i NT)
        {
          (display (get_item SCORES i))
          (if (< (+ i 1) NT) (display "/") #f)
          (set! i (+ i 1))
        })
      (display " rates=")
      (set! i 0)
      (while (< i NT)
        {
          (display (Math.to_fixed (get_item RATES i) 3))
          (if (< (+ i 1) NT) (display "/") #f)
          (set! i (+ i 1))
        })
      (newline)
    }))

(define restart
  (lambda ()
    (define i 0)
    {
      (while (< i NT)
        {
          (set_item! RATES i 0.0)
          (set_item! SCORES i 0.0)
          (set! i (+ i 1))
        })
      (set! CUR 0)
      (set! TOTAL 0)
      (set! MODE 1)
      (set! T_SUITE (Diag.ms))
      (Touch.take_press)          ;; 清掉启动/上一次点按残留的按下沿
      (Touch.take_release)
      (redraw)
    }))

(define run_current
  (lambda ()
    {
      (redraw)                     ;; 先把"测量中"这一行亮出来
      (measure_item CUR)
      (set! CUR (+ CUR 1))
      (if (>= CUR NT) (set! TOTAL (total_score)) #f)
      (if (>= CUR NT)
          {
            (set! MODE 2)
            (print_total)
          }
          #f)
      (redraw)                     ;; 出分 / 下一项
    }))

;; 结果页上的点按是否落在右上角「退出」按钮里（那种点按归 EX，不重跑）
(define exit_tap
  (lambda ()
    (and (>= (Touch.x) (- SW 56)) (< (Touch.y) 22))))

(define tick
  (lambda ()
    {
      (EX.check)
      (cond ((== MODE 0) (restart))
            ((== MODE 1) (run_current))
            (else
             (if (Touch.take_press)
                 (if (exit_tap) #f (restart))
                 #f)))
    }))

;; ============================================================================
;; 启动
;; ============================================================================
(set! PLAT (App.platform))
(set! HDR (String.concat "灵机解释器 · " PLAT))
(set! RATES (new_zeros NT))
(set! SCORES (new_zeros NT))
(init_data)
;; 每帧时间片拉到上限（1.25M 指令）：测量期间尽量连续占用 CPU，帧边界越少、
;; 有效样本越多；代价是测量时界面刷新变慢（本 App 测量期间本来也不重绘）。
(App.set_timeslice 1250000)
(EX.install_with redraw)
(redraw)
;; 整个 App 只在启动时注册**一个**周期定时器，之后不再重排/重注册。
;; 为什么不能用 (System.set_timeout …) 自链：实测每注册一次新定时器（哪怕旧的已触发），
;; 后续**解释执行的指令开销都会变高**——同一个纯算术循环在 14 次 set_timeout 自链里从
;; 1321 k/s 掉到 555 k/s（2.4 倍，且持续退化）；换成一次 set_interval、连跑 500 次触发
;; 则恒定在 1800 k/s 上下（实测见 doc/AGENTS.md 的 benchmark 条目）。
;; 跑分 App 恰恰要靠"同一段代码反复跑"来测速，所以这里必须是**一次注册**的 interval。
(set! TIMER (System.set_interval 20 tick))
