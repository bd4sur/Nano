;; ============================================================================
;; dd.scm —— 手写数字条件扩散模型的**纯 Scheme** 推理内核（灵机 App 用）
;;
;; 模型：训练工程 pi_ctx/202612X1/digit-diffusion-16 的 tiny conditional DDPM
;;   （输出 16×16 灰度，UNet 16→8→4 三级，通道 16/32/72、块数 1/2/1、mid 1，
;;   379K 参数、单步前向 **10.1M MAC**（32×32 版的 59.1M 的 1/6），余弦调度 T=1000）。
;;   **网络拓扑以权重文件头为准**（`levels` / `mid`）：换模型只需重新导出权重文件。
;;
;; 本模块只做数值：权重文件解析、UNet 前向、ε→x̂₀、DDIM 更新、每步快照。
;; GUI（暗色主题、自适应布局、胶片条、交互）在 app/denoise.scm。**没有任何 C 侧实现**：
;; 权重是 app/lib/dd/weights.txt（纯文本，tools/export_dd_weights.py 生成），
;; 读文件只用现成的 (native Fs)，画图只用现成的 (native Gfx)。
;;
;; ---------------------------------------------------------------------------
;; 一、性能：一个必须知道的解释器特性（决定了本文件的写法）
;;
;;   实测（本机 x86-64 桌面解释器、wasm32 同量级）：
;;     · 紧凑内层循环 `out[i] += w*x[i]`            ≈ 6~8M 次乘加/秒
;;     · 同样的循环，但循环变量放在**模块级**            慢 3~4 倍（模块变量 400 个时 ≈5 倍）
;;     · 上面这个循环写在内层 lambda 里、只用形参与 lambda 体内的 define → 又是满速
;;   结论：**模块级变量在内层 lambda 里的访问是按名字线性查找的**（变量越多越慢），
;;   而形参 / lambda 体内的 define 是帧内局部量（快一个量级）。因此本文件的所有热循环
;;   （卷积、GroupNorm、SiLU、上采样、FiLM、DDIM 更新）一律只用**形参 + 体内 define**，
;;   模块级变量只保留状态（权重表、缓冲、采样状态）并只在冷路径上访问。
;;   照这样写，单步前向 ≈ 5 秒（10.1M MAC，wasm）；写错成"热循环用模块变量"会慢 5~15 倍。
;;
;; ---------------------------------------------------------------------------
;; 二、分片推进（call/cc 协程）
;;
;;   单步十几秒，而 WASM 主循环是单线程的：整步阻塞会让画面与触屏全部冻住。因此用
;;   **一等续体**把计算切成"每 ≈24000 次乘加让出一次"（≈3~4ms）：工作体在 (co_yield)
;;   处保存续体并回到调度器，宿主每帧调 (DD.tick) 恢复它。写法与 test/coroutine.scm
;;   同源；本解释器的续体可跨定时器回调重入（已实测）。
;;
;;   好处不止是"能重绘"：lambda 体内的局部变量**随续体一起存活**，所以分片不需要把
;;   循环状态写回全局——续体本身就是状态机。
;;
;;   载入同理：权重文件 1.24MB 分块解析，每读一个张量刷新一次进度。
;;
;; ---------------------------------------------------------------------------
;; 三、权重文件（app/lib/dd/weights.txt）
;;
;;   纯文本 token 流（空白分隔），因为 (native Fs) 只能读文本：
;;     DDW2 / ntensors N / arch H W T groups c0 c1 c2 c3 cemb temb nclass /
;;     macs <单步乘加数> / alpha T + T 个 ᾱ /
;;     每个张量： T <名字> <个数> q8 <通道数> + <通道数 个 scale> + <个数 个 int8>
;;                T <名字> <个数> f32 0        + <个数 个 fp32 小数>
;;   逐通道 int8 量化（scale = max|w[c,:]|/127）：1.24MB（fp32 文本要 4MB），
;;   载入时乘回浮点；小张量（bias / GroupNorm 的 γ,β / FiLM）保持 fp32。
;;   质量实测见 tools/dd_quant_test.js（0/3/5/7/9 与不量化无肉眼差别），
;;   与 JS 参考实现的逐值比对见 tools/dd_verify.py（同一噪声下 max|Δ|≈1e-3）。
;;
;; ---------------------------------------------------------------------------
;; 四、与 digit-diffusion/web/engine.js 的对应关系（逐函数同构）
;;
;;   engine.js                       本模块
;;   conv3x3 / conv3x3s2 / conv1x1   conv3x3 / conv3s2 / conv1x1
;;   groupNorm(8) / silu_ / linear   groupnorm / silu / linear
;;   film（h*(1+s)+t）               film
;;   upsample2x（最近邻）            upsample2x
;;   _resBlock / _up / _cond         resblock / up / cond_embed
;;   forward / timesteps('snr')      forward / pick_ts
;;   sampleGen（DDIM，η=0）          run_body + ddim_step
;;
;;   与 JS 版一样，最后一步没有 x_{-1}：DDIM 的输出就是该步的 x̂₀（页面里体现为
;;   "最后一步 x_t 与 x̂₀ 相同"）。
;;
;; 解释器约束（manual.md，逐条遵守）：算术恒二参数；无一元取负（写 (- 0.0 x)）；
;;   没有 let/list/append/map；0 是真值 → 布尔只用 #t/#f；/ 与 mod 恒返回浮点；
;;   get_item 越界返回 #undefined；**begin 是关键字**（不能用作变量名）。
;; ============================================================================

(native Fs)
(native Math)
(native String)
(native System)
(native Table)

;; ---- 模型元数据（载入时以权重文件头覆盖；这里只是默认值）-------------------

(define M_H 16)
(define M_W 16)
(define M_T 1000)
(define M_G 8)                  ; GroupNorm 分组数
(define M_LV 3)                 ; 编码器级数（16→8→4 三级）
(define M_MID 1)                ; 中间层 ResBlock 个数
(define CEMB 128)
(define TEMB 64)
(define NCLS 10)
(define HW 256)                 ; M_H × M_W
(define WORK_TOTAL 10088448.0)  ; 单步乘加数（进度条 100% 基准）
(define GN_EPS 0.00001)         ; GroupNorm 的 eps（engine.js: GEPS）

;; 拓扑（载入时由权重文件头填）：每级的通道数 / ResBlock 个数 / 边长 / H*W
(define CH 0)
(define BLK 0)
(define DIM 0)
(define HWL 0)

;; ---- 全局状态（刻意保持"少"：模块级变量在内层 lambda 里是线性查找）---------

(define WT 0)                   ; Table：张量名 → 浮点列表
(define AB 0)                   ; ᾱ[0..T-1]
(define TS 0)                   ; 本次采样的时间步
(define NOISE 0)                ; 本次采样的初始噪声（供"重放"复用）

(define XT 0) (define X0B 0) (define EPSB 0)          ; x_t / x̂₀ / ε̂（各 256）
(define S0 0) (define S1 0) (define S2 0) (define S3 0) ; 编码器各级（skip 用，按拓扑分配）
(define FA 0) (define FB 0)                            ; 解码器电平缓冲
(define R1 0) (define R2 0) (define R3 0)              ; ResBlock 内部临时
(define UP 0) (define CAT 0) (define PROJ 0)           ; 上采样 / 拼接 / 1×1 投影
(define FTM 0) (define SE 0) (define COND 0) (define H1 0) ; FiLM / 时间嵌入 / 条件
(define HS_XT 0) (define HS_X0 0)                      ; 每步快照（列表的列表）

;; ---- 协程（分片推进）------------------------------------------------------

(define CHUNK_MACS 400000.0)    ; 每个时间片的目标工作量（乘加数，≈50ms）
;;   为什么分片这么粗（实测教训）：每次 (co_yield) 都要捕获一份虚拟机续体，而本实现
;;   的续体链**不会及时回收**——测得的泄漏约 2.8KB/次（`(System.gc)` 也只能压到
;;   ~1.9KB/次）：4000 次让出就吃掉 11MB 堆。按"每 24000 次乘加让出"（≈4ms，原本
;;   想让进度条更平滑）算，单步要 2500 次让出、一张 8 步的图 2 万次 → 堆直接爆掉
;;   （症状是 "[allocator] VM segregated 分配失败" 刷屏后卡死）。
;;   改成"每片几十万乘加"（≈50ms）后泄漏可忽略：本模型单步 10.1M MAC → 每步约 25 片、
;;   一张 8 步的图约 200 次让出（≈0.4MB），而进度条 ~20Hz 刷新、触屏延迟 ≤50ms。
(define YIELD_MS 12)            ; 载入阶段（按墙钟）的让出预算
(define co_active #f)           ; 有工作体在跑
(define co_resume #f)           ; 工作体让出点的续体（#f = 还没开始）
(define co_back #f)             ; 回到调度器的续体
(define co_body #f)             ; 工作体
(define co_deadline 0)          ; 载入阶段的截止时刻
(define w_done 0.0)             ; 本步已完成的乘加量（进度条）

(define co_yield
  (lambda ()
    (call/cc (lambda (k) { (set! co_resume k) (co_back #f) }))))

;; 推进一个时间片：从上次让出点继续，直到工作体下一次让出（或正常返回）
(define co_tick
  (lambda ()
    (if co_active
        {
          (call/cc (lambda (k)
            { (set! co_back k)
              (if co_resume (co_resume 0) (co_body))
              (set! co_active #f) }))
          #t }
        #t)))

(define co_start
  (lambda (body)
    {
      (set! co_body body)
      (set! co_resume #f)
      (set! co_active #t)
      (set! co_deadline (+ (System.timestamp) YIELD_MS))
    }))

;; 载入阶段用墙钟预算（那里的工作单位是"token"，与乘加不同量纲）
(define maybe_yield
  (lambda ()
    (if (> (System.timestamp) co_deadline)
        { (co_yield) (set! co_deadline (+ (System.timestamp) YIELD_MS)) }
        #f)))

;; ---- 小工具 ---------------------------------------------------------------

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define sp (lambda (pre suf) (String.concat pre suf)))   ; 张量名拼接
(define ns (lambda (v) (String.atom_to_string (Math.round v))))  ; 整数 → 字符串（拼层名用）

;; 新列表（填 n 个 0.0）。'() 是静态槽，共享 push 会跨调用残留，故用 (cdr '(0))。
(define mklist
  (lambda (n)
    (define l (cdr '(0)))
    (define i 0)
    (while (< i n) { (push l 0.0) (set! i (+ i 1)) })
    l))

;; 拷贝 dst[doff..] = src[0..n) 与累加 dst += src（冷路径：每步几次）
(define copy_into
  (lambda (dst doff src n)
    (define i 0)
    (while (< i n) { (set_item! dst (+ doff i) (get_item src i)) (set! i (+ i 1)) })))

(define add_into
  (lambda (dst src n)
    (define i 0)
    (while (< i n)
      { (set_item! dst i (+ (get_item dst i) (get_item src i))) (set! i (+ i 1)) })))

;; 权重按名取（每层取一次；不在逐像素热路径上）
(define w (lambda (n) (Table.get WT n)))

;; ===========================================================================
;; 一、权重文件的分块词法扫描
;;   (native Fs) 单次最多 64KB，且按 UTF-8 解码 → 权重文件是纯 ASCII 文本。
;;   跨块被截断的 token 以 TK_CARRY 拼到下一块前面。
;; ===========================================================================

(define TK_PATH "")
(define TK_BUF "")
(define TK_POS 0)
(define TK_NEXT 0)
(define TK_EOF #f)
(define TK_CARRY "")

(define tk_fill
  (lambda ()
    (define rr 0)
    (set! rr (Fs.read_range TK_PATH TK_NEXT 60000))
    (if (null? rr)
        (set! TK_EOF #t)
        {
          (set! TK_NEXT (get_item rr 1))
          (set! TK_BUF (String.concat TK_CARRY (get_item rr 0)))
          (set! TK_CARRY "")
          (set! TK_POS 0)
          (if (== (String.length TK_BUF) 0) (set! TK_EOF #t) #f)
        })))

;; 取下一个 token（字符串）；文件尾返回 #f。
;; 空白判定用 c <= 32：权重文件全是 ASCII（数字、字母、'-'、'.'、空白）。
(define tk_next
  (lambda ()
    (define tok #f)
    (define len 0)
    (define e 0)
    (while (== tok #f) {
      (set! len (String.length TK_BUF))
      (while (and (< TK_POS len) (<= (String.charCodeAt TK_POS TK_BUF) 32))
        (set! TK_POS (+ TK_POS 1)))
      (set! len (String.length TK_BUF))
      (if (>= TK_POS len)
          (if TK_EOF
              break
              (tk_fill))
          {
            (set! e TK_POS)
            (while (and (< e len) (> (String.charCodeAt e TK_BUF) 32))
              (set! e (+ e 1)))
            (if (>= e len)
                (if TK_EOF
                    { (set! tok (String.slice TK_BUF TK_POS len))
                      (set! TK_POS len) }
                    { ;; token 被块边界截断：剩余留作 carry
                      (set! TK_CARRY (String.slice TK_BUF TK_POS len))
                      (set! TK_POS len)
                      (tk_fill) })
                { (set! tok (String.slice TK_BUF TK_POS e))
                  (set! TK_POS e) })
          })
    })
    tok))

;; 下一个 token 当数字读（解析失败按 0）
(define tk_num
  (lambda ()
    (define tok (tk_next))
    (define v #f)
    (if tok (set! v (String.parseNumber tok)) #f)
    (if (number? v) v 0)))

;; ===========================================================================
;; 二、权重载入（工作体：每读一个张量/每 4096 个数让出一次，UI 能看到进度）
;; ===========================================================================

(define ld_state 0)     ; 0=未开始 1=载入中 2=就绪 3=失败
(define ld_err "")
(define ld_ntensors 0)
(define ld_i 0)

(define ld_body
  (lambda ()
    (define ntensors 0)
    (define nab 0)
    (define i 0)
    (define n 0)
    (define cnt 0)
    (define mode "")
    (define name "")
    (define ns 0)
    (define k 0)
    (define q 0)
    (define inner 1.0)
    (define sc 0.0)
    (define lst 0)
    (define scs 0)
    (define v #f)
    (define nlv 0)
    (define h 0)
    (define mxcw 0) (define mxup 0) (define mxcat 0) (define mxproj 0)
    (define cw 0) (define cups 0) (define ccat 0) (define cproj 0)
    {
      ;; 头
      (tk_next)                            ; DDW3
      (tk_next) (set! ntensors (tk_num))   ; ntensors N
      (set! ld_ntensors ntensors)
      (tk_next)                            ; arch
      (set! M_H (tk_num)) (set! M_W (tk_num)) (set! M_T (tk_num)) (set! M_G (tk_num))
      (set! nlv (tk_num))                  ; 编码器级数
      (set! CEMB (tk_num)) (set! TEMB (tk_num)) (set! NCLS (tk_num))
      (set! M_LV nlv)
      (tk_next)                            ; levels
      (set! n (tk_num))                    ; （与 arch 里的级数重复，读掉）
      (set! CH (mklist nlv))
      (set! BLK (mklist nlv))
      (set! i 0)
      (while (< i nlv) {
        (set_item! CH i (tk_num))          ; 该级通道数
        (set_item! BLK i (tk_num))         ; 该级 ResBlock 个数
        (set! i (+ i 1))
      })
      (tk_next) (set! M_MID (tk_num))       ; 中间层 ResBlock 个数
      (tk_next) (set! WORK_TOTAL (tk_num))  ; macs
      (tk_next) (set! nab (tk_num))         ; alpha T
      (set! HW (* M_H M_W))

      ;; 结构自检（文件缺失/损坏时 tk_num 会读到 0，这里拦住并给出原因）
      (if (or (or (< M_H 8) (< M_W 8))
              (or (< M_T 2) (< ntensors 1))
              (or (< nlv 1) (> nlv 4))
              (or (== CH 0) (< (length CH) nlv)))
          {
            (set! ld_err "权重文件缺失或格式不符")
            (set! ld_state 3)
            (co_yield)
          }
          {
            ;; ᾱ 表
            (set! AB (mklist nab))
            (set! n 0)
            (while (< n nab) {
              (set_item! AB n (tk_num))
              (set! n (+ n 1))
              (if (== (mod n 2048) 0.0) (maybe_yield) #f)
            })

            ;; 张量（按 manifest 顺序）
            (set! WT (Table.make))
            (set! i 0)
            (while (< i ntensors) {
              (tk_next)                      ; T
              (set! name (tk_next))
              (set! cnt (tk_num))
              (set! mode (tk_next))
              (set! ns (tk_num))
              (set! lst (cdr '(0)))
              (if (String.equals mode "q8")
                  {
                    ;; 逐通道 int8：value = q * scale[floor(k / inner)]
                    (set! scs (cdr '(0)))
                    (set! k 0)
                    (while (< k ns) { (push scs (tk_num)) (set! k (+ k 1)) })
                    (set! inner (/ cnt ns))
                    (set! k 0)
                    (while (< k cnt) {
                      (set! q (tk_num))
                      (set! sc (get_item scs (Math.floor (/ k inner))))
                      (push lst (* q sc))
                      (set! k (+ k 1))
                      (if (== (mod k 4096) 0.0) (maybe_yield) #f)
                    })
                  }
                  {
                    (set! k 0)
                    (while (< k cnt) {
                      (push lst (tk_num))
                      (set! k (+ k 1))
                      (if (== (mod k 4096) 0.0) (maybe_yield) #f)
                    })
                  })
              (Table.set WT name lst)
              (set! i (+ i 1))
              (set! ld_i i)
              (maybe_yield)
            })

            ;; 各级尺寸（边长每级减半）与激活缓冲（一次分配，整局复用）
            (set! DIM (mklist nlv))
            (set! HWL (mklist nlv))
            (set! i 0)
            (set! h M_H)
            (while (< i nlv) {
              (set_item! DIM i h)
              (set_item! HWL i (* h h))
              (set! h (/ h 2))
              (set! i (+ i 1))
            })
            (set! XT (mklist HW))
            (set! X0B (mklist HW))
            (set! EPSB (mklist HW))
            ;; 编码器每级一份（skip 用；最多 4 级）
            (set! S0 (mklist (* (get_item CH 0) (get_item HWL 0))))
            (set! S1 (mklist (* (get_item CH 1) (get_item HWL 1))))
            (set! S2 (mklist 0))
            (set! S3 (mklist 0))
            (if (> nlv 2) (set! S2 (mklist (* (get_item CH 2) (get_item HWL 2)))) #f)
            (if (> nlv 3) (set! S3 (mklist (* (get_item CH 3) (get_item HWL 3)))) #f)
            ;; 临时缓冲按"最大的一级"分配
            (set! mxcw 0)
            (set! i 0)
            (while (< i nlv) {
              (set! cw (* (get_item CH i) (get_item HWL i)))
              (if (> cw mxcw) (set! mxcw cw) #f)
              (set! i (+ i 1))
            })
            (set! FA (mklist mxcw))
            (set! FB (mklist mxcw))
            (set! R1 (mklist mxcw))
            (set! R2 (mklist 0))
            (set! R3 (mklist mxcw))
            ;; 解码器缓冲：上采样 / 拼接 / 1×1 投影，按最大的那一级算
            (set! mxup 0)
            (set! mxcat 0)
            (set! mxproj 0)
            (set! i 0)
            (while (< i (- nlv 1)) {
              (set! cw (get_item HWL i))
              (set! cups (* (get_item CH (+ i 1)) cw))
              (set! ccat (* (+ (get_item CH (+ i 1)) (get_item CH i)) cw))
              (set! cproj (* (get_item CH i) cw))
              (if (> cups mxup) (set! mxup cups) #f)
              (if (> ccat mxcat) (set! mxcat ccat) #f)
              (if (> cproj mxproj) (set! mxproj cproj) #f)
              (set! i (+ i 1))
            })
            (set! UP (mklist mxup))
            (set! CAT (mklist mxcat))
            (set! PROJ (mklist mxproj))
            (set! FTM (mklist (* 2 mxcw)))
            (set! SE (mklist TEMB))
            (set! COND (mklist CEMB))
            (set! H1 (mklist CEMB))
            (set! HS_XT (cdr '(0)))
            (set! HS_X0 (cdr '(0)))

            (set! ld_state 2)
            (co_yield)
          })
    }))

;; ===========================================================================
;; 三、层算子
;;   ★ 热循环一律只用"形参 + lambda 体内的 define"（模块级变量在内层 lambda 里
;;     是按名字线性查找的，热路径上用会慢 5~10 倍，见文件头"一、性能"）。
;;   让出：每累计 YIELD_MACS 次乘加让出一次（局部计数 acc，只在过阈值时碰全局）。
;; ===========================================================================

;; ---- 3×3 / stride 1 / pad 1 -------------------------------------------------
;; 权重按"抽头"（(oc,ic,ky,kx)）取出后扫全图 —— 权重复用最大化（每个权重用 HW 次），
;; 内层循环只做 out[di] += wv * in[si] 与两个指针自增。
(define conv3x3
  (lambda (in cin cout H W wl bl out)
    (define HWv (* H W))
    (define oc 0) (define ic 0) (define ky 0) (define kx 0) (define y 0)
    (define y0 0) (define y1 0) (define x0 0) (define x1 0)
    (define si 0) (define di 0) (define se 0)
    (define wv 0.0) (define wb 0) (define bv 0.0) (define i 0) (define end 0)
    (define acc 0.0)
    ;; 每片处理多少个输出通道（cin×9×HW 次乘加/通道），至多整层
    (define ch 1)
    (define per (* (* cin 9) HWv))
    {
      (set! ch (Math.floor (/ CHUNK_MACS per)))
      (if (< ch 1) (set! ch 1) #f)
      (set! oc 0)
      (while (< oc cout) {
        (set! bv (get_item bl oc))
        (set! i (* oc HWv))
        (set! end (+ i HWv))
        (while (< i end) { (set_item! out i bv) (set! i (+ i 1)) })
        (set! ic 0)
        (while (< ic cin) {
          (set! wb (* (+ (* oc cin) ic) 9))
          (set! ky 0)
          (while (< ky 3) {
            (set! y0 (if (== ky 0) 1 0))
            (set! y1 (if (== ky 2) (- H 1) H))
            (set! kx 0)
            (while (< kx 3) {
              (set! wv (get_item wl (+ wb (+ (* ky 3) kx))))
              (set! x0 (if (== kx 0) 1 0))
              (set! x1 (if (== kx 2) (- W 1) W))
              (set! y y0)
              (while (< y y1) {
                (set! si (+ (+ (* ic HWv) (* (+ y (- ky 1)) W)) (+ (- kx 1) x0)))
                (set! di (+ (* oc HWv) (+ (* y W) x0)))
                (set! se (+ si (- x1 x0)))
                (while (< si se) {
                  (set_item! out di (+ (get_item out di) (* wv (get_item in si))))
                  (set! di (+ di 1))
                  (set! si (+ si 1))
                })
                (set! y (+ y 1))
              })
              (set! kx (+ kx 1))
            })
            (set! ky (+ ky 1))
          })
          (set! ic (+ ic 1))
        })
        (set! acc (+ acc per))
        (set! oc (+ oc 1))
        (if (or (== (mod oc ch) 0.0) (== oc cout)) {
          (set! w_done (+ w_done acc))
          (set! acc 0.0)
          (co_yield)
        } #f)
      })
      (set! w_done (+ w_done acc))
    }))

;; ---- 3×3 / stride 2 / pad 1 -------------------------------------------------
(define conv3s2
  (lambda (in cin cout H W wl bl out)
    (define HWv (* H W))
    (define H2 (/ H 2)) (define W2 (/ W 2)) (define HW2 (* (/ H 2) (/ W 2)))
    (define oc 0) (define ic 0) (define ky 0) (define kx 0) (define y 0) (define x 0)
    (define y0 0) (define x0 0) (define x1 0)
    (define si 0) (define di 0)
    (define wv 0.0) (define wb 0) (define bv 0.0) (define i 0) (define end 0)
    (define acc 0.0)
    ;; 每片处理多少个输出通道（cin×9×HW 次乘加/通道），至多整层
    (define ch 1)
    (define per (* (* cin 9) HWv))
    {
      (set! ch (Math.floor (/ CHUNK_MACS per)))
      (if (< ch 1) (set! ch 1) #f)
      (set! oc 0)
      (while (< oc cout) {
        (set! bv (get_item bl oc))
        (set! i (* oc HW2))
        (set! end (+ i HW2))
        (while (< i end) { (set_item! out i bv) (set! i (+ i 1)) })
        (set! ic 0)
        (while (< ic cin) {
          (set! wb (* (+ (* oc cin) ic) 9))
          (set! ky 0)
          (while (< ky 3) {
            ;; iy = 2y + (ky-1) 必须落在 [0,H)：ky=0 → y 从 1 起（H 为偶数时上界都是 H2）
            (set! y0 (if (== ky 0) 1 0))
            (set! kx 0)
            (while (< kx 3) {
              (set! wv (get_item wl (+ wb (+ (* ky 3) kx))))
              (set! x0 (if (== kx 0) 1 0))
              (set! x1 W2)
              (set! y y0)
              (while (< y H2) {
                (set! si (+ (+ (* ic HWv) (* (+ (* 2 y) (- ky 1)) W)) (+ (* 2 x0) (- kx 1))))
                (set! di (+ (* oc HW2) (+ (* y W2) x0)))
                (set! x x0)
                (while (< x x1) {
                  (set_item! out di (+ (get_item out di) (* wv (get_item in si))))
                  (set! di (+ di 1))
                  (set! si (+ si 2))
                  (set! x (+ x 1))
                })
                (set! y (+ y 1))
              })
              (set! kx (+ kx 1))
            })
            (set! ky (+ ky 1))
          })
          (set! ic (+ ic 1))
        })
        (set! acc (+ acc per))
        (set! oc (+ oc 1))
        (if (or (== (mod oc ch) 0.0) (== oc cout)) {
          (set! w_done (+ w_done acc))
          (set! acc 0.0)
          (co_yield)
        } #f)
      })
      (set! w_done (+ w_done acc))
    }))

;; ---- 1×1 卷积 ---------------------------------------------------------------
(define conv1x1
  (lambda (in cin cout HWv wl bl out)
    (define oc 0) (define ic 0) (define di 0) (define si 0) (define end 0)
    (define wv 0.0) (define bv 0.0) (define acc 0.0)
    (define ch 1)
    {
      ;; 每片处理多少个输出通道（cin×HW 次乘加/通道）
      (set! ch (Math.floor (/ CHUNK_MACS (* cin HWv))))
      (if (< ch 1) (set! ch 1) #f)
      (set! oc 0)
      (while (< oc cout) {
        (set! bv (get_item bl oc))
        (set! di (* oc HWv))
        (set! end (+ di HWv))
        (while (< di end) { (set_item! out di bv) (set! di (+ di 1)) })
        (set! ic 0)
        (while (< ic cin) {
          (set! wv (get_item wl (+ (* oc cin) ic)))
          (set! si (* ic HWv))
          (set! di (* oc HWv))
          (set! end (+ di HWv))
          (while (< di end) {
            (set_item! out di (+ (get_item out di) (* wv (get_item in si))))
            (set! di (+ di 1))
            (set! si (+ si 1))
          })
          (set! ic (+ ic 1))
        })
        (set! acc (+ acc (* cin HWv)))
        (set! oc (+ oc 1))
        (if (or (== (mod oc ch) 0.0) (== oc cout)) {
          (set! w_done (+ w_done acc))
          (set! acc 0.0)
          (co_yield)
        } #f)
      })
      (set! w_done (+ w_done acc))
    }))

;; ---- GroupNorm（按 (C/groups, H, W) 分组）+ 逐通道仿射 ----------------------
(define groupnorm
  (lambda (x C HWv groups wl bl out)
    (define cg (/ C groups))
    (define n (* cg HWv))
    (define g 0) (define c 0) (define i 0) (define end 0) (define base 0)
    (define m 0.0) (define v 0.0) (define d 0.0) (define inv 0.0)
    (define s 0.0) (define t 0.0) (define off 0)
    {
      (set! g 0)
      (while (< g groups) {
        (set! base (* g n))
        (set! i base)
        (set! end (+ base n))
        (set! m 0.0)
        (while (< i end) { (set! m (+ m (get_item x i))) (set! i (+ i 1)) })
        (set! m (/ m n))
        (set! i base)
        (set! v 0.0)
        (while (< i end) {
          (set! d (- (get_item x i) m))
          (set! v (+ v (* d d)))
          (set! i (+ i 1))
        })
        (set! v (/ v n))
        (set! inv (/ 1.0 (Math.sqrt (+ v GN_EPS))))
        (set! c 0)
        (while (< c cg) {
          (set! s (get_item wl (+ (* g cg) c)))
          (set! t (get_item bl (+ (* g cg) c)))
          (set! i (* (+ (* g cg) c) HWv))
          (set! end (+ i HWv))
          (while (< i end) {
            (set_item! out i (+ (* (* (- (get_item x i) m) inv) s) t))
            (set! i (+ i 1))
          })
          (set! c (+ c 1))
        })
        (set! w_done (+ w_done n))
        (set! g (+ g 1))
      })
    }))

;; ---- SiLU ------------------------------------------------------------------
(define silu
  (lambda (x n)
    (define i 0) (define v 0.0)
    {
      (set! i 0)
      (while (< i n) {
        (set! v (get_item x i))
        (set_item! x i (/ v (+ 1.0 (Math.exp (- 0.0 v)))))
        (set! i (+ i 1))

      })
    }))

;; ---- 线性层 ----------------------------------------------------------------
(define linear
  (lambda (x nin nout wl bl out)
    (define o 0) (define i 0) (define s 0.0) (define wb 0)
    {
      (set! o 0)
      (while (< o nout) {
        (set! s (get_item bl o))
        (set! wb (* o nin))
        (set! i 0)
        (while (< i nin) {
          (set! s (+ s (* (get_item wl (+ wb i)) (get_item x i))))
          (set! i (+ i 1))
        })
        (set_item! out o s)
        (set! o (+ o 1))
      })
      (set! w_done (+ w_done (* nin nout)))
    }))

;; ---- FiLM：h[c] = h[c]*(1+s[c]) + t[c]，[s;t] = W·cond + b ------------------
(define film
  (lambda (h C HWv wl bl cnd cemb tmp)
    (define c 0) (define i 0) (define end 0) (define s 0.0) (define t 0.0) (define off 0)
    {
      ;; 形参不能叫 cond —— 那是句法关键字（本解释器会报 "lambda parameter must be var"）
      (linear cnd cemb (* 2 C) wl bl tmp)
      (set! c 0)
      (while (< c C) {
        (set! s (+ 1.0 (get_item tmp c)))
        (set! t (get_item tmp (+ C c)))
        (set! off (* c HWv))
        (set! i 0)
        (set! end HWv)
        (while (< i end) {
          (set_item! h (+ off i) (+ (* (get_item h (+ off i)) s) t))
          (set! i (+ i 1))
        })
        (set! c (+ c 1))
      })
    }))

;; ---- 最近邻 2× 上采样 ------------------------------------------------------
(define upsample2x
  (lambda (x C H W out)
    (define H2 (* H 2)) (define W2 (* W 2))
    (define c 0) (define y 0) (define xx 0)
    (define xi 0) (define oi 0) (define r0 0) (define r1 0) (define v 0.0)
    {
      (set! c 0)
      (while (< c C) {
        (set! xi (* (* c H) W))
        (set! oi (* (* c H2) W2))
        (set! y 0)
        (while (< y H) {
          (set! r0 (+ oi (* (* 2 y) W2)))
          (set! r1 (+ r0 W2))
          (set! xx 0)
          (while (< xx W) {
            (set! v (get_item x (+ xi (+ (* y W) xx))))
            (set_item! out (+ r0 (* 2 xx)) v)
            (set_item! out (+ r0 (+ (* 2 xx) 1)) v)
            (set_item! out (+ r1 (* 2 xx)) v)
            (set_item! out (+ r1 (+ (* 2 xx) 1)) v)
            (set! xx (+ xx 1))
          })
          (set! y (+ y 1))
        })
        (set! w_done (+ w_done (* H W)))
        (set! c (+ c 1))
      })
    }))

;; ===========================================================================
;; 四、网络块
;; ===========================================================================

;; ResBlock：GN → SiLU → FiLM → 3×3 → GN → SiLU → 3×3 → +skip
(define resblock
  (lambda (in out C H W pre)
    {
      (groupnorm in C (* H W) M_G (w (sp pre "norm1.w")) (w (sp pre "norm1.b")) R1)
      (silu R1 (* (* C H) W))
      (film R1 C (* H W) (w (sp pre "film.weight")) (w (sp pre "film.bias")) COND CEMB FTM)
      (conv3x3 R1 C C H W (w (sp pre "conv1.weight")) (w (sp pre "conv1.bias")) R3)
      (groupnorm R3 C (* H W) M_G (w (sp pre "norm2.w")) (w (sp pre "norm2.b")) R1)
      (silu R1 (* (* C H) W))
      (conv3x3 R1 C C H W (w (sp pre "conv2.weight")) (w (sp pre "conv2.bias")) out)
      (add_into out in (* (* C H) W))
    }))

;; 解码器一级：2× 上采样 → 与同层 skip 拼接 → 1×1 投影 → ResBlock
(define up
  (lambda (pre x cin skip cskip H W out)
    (define H2 (* H 2)) (define W2 (* W 2))
    (define nhw 0) (define shw 0)
    {
      (set! nhw (* (* cin H2) W2))
      (set! shw (* (* cskip H2) W2))
      (upsample2x x cin H W UP)
      (copy_into CAT 0 UP nhw)
      (copy_into CAT nhw skip shw)
      (conv1x1 CAT (+ cin cskip) cskip (* H2 W2)
               (w (sp pre "proj.weight")) (w (sp pre "proj.bias")) PROJ)
      (resblock PROJ out cskip H2 W2 (sp pre "block."))
    }))

;; 时间嵌入 + 类别嵌入 → 条件向量（128 维）
(define cond_embed
  (lambda (t cls)
    (define half (/ TEMB 2))
    (define lk 0.0) (define i 0) (define e0 0.0) (define fq 0.0) (define f 0.0)
    (define cw 0) (define base 0)
    {
      (set! lk (- 0.0 (Math.log 10000.0)))
      (set! half (/ TEMB 2))
      (set! i 0)
      (while (< i half) {
        (set! e0 (/ (* lk i) (- half 1)))
        (set! fq (Math.exp e0))
        (set! f (* (* t fq) 1000.0))
        (set_item! SE i (Math.cos f))
        (set_item! SE (+ half i) (Math.sin f))
        (set! i (+ i 1))
      })
      (linear SE TEMB CEMB (w "net.tmlp.0.weight") (w "net.tmlp.0.bias") H1)
      (silu H1 CEMB)
      (linear H1 CEMB CEMB (w "net.tmlp.2.weight") (w "net.tmlp.2.bias") COND)
      (set! cw (w "net.cls.weight"))
      (set! base (* cls CEMB))
      (set! i 0)
      (while (< i CEMB) {
        (set_item! COND i (+ (get_item COND i) (get_item cw (+ base i))))
        (set! i (+ i 1))
      })
    }))

;; ε → x̂₀：x̂₀ = clamp(x_t/√ᾱ − ε̂·√(1−ᾱ)/√ᾱ, −1, 1)
;;   不夹会在高噪声处放大 100+ 倍并让采样发散（README 的实测：top-1 93% → 70%）。
(define calc_x0
  (lambda (t)
    (define ab 0.0) (define c1 0.0) (define c2 0.0)
    (define i 0) (define v 0.0)
    {
      (set! ab (get_item AB t))
      (set! c1 (/ 1.0 (Math.sqrt ab)))
      (set! c2 (* (Math.sqrt (- 1.0 ab)) c1))
      (set! i 0)
      (while (< i HW) {
        (set! v (- (* (get_item XT i) c1) (* (get_item EPSB i) c2)))
        (if (< v -1.0) (set! v -1.0) #f)
        (if (> v 1.0) (set! v 1.0) #f)
        (set_item! X0B i v)
        (set! i (+ i 1))
      })
    }))

;; ---- 一次完整前向：XT（+ 时间/类别条件）→ EPSB, X0B ------------------------
;;   拓扑完全由权重文件头驱动（levels / mid）：编码器每级若干 ResBlock + stride2
;;   下采样；中间层若干 ResBlock；解码器每级 = 2× 上采样 + 与同层 skip 拼接 +
;;   1×1 投影 + 一个 ResBlock。换模型只要重新导出权重。
(define lvl_buf
  (lambda (l)
    (if (== l 0) S0 (if (== l 1) S1 (if (== l 2) S2 S3)))))

(define fw_l 0) (define fw_b 0) (define fw_x 0) (define fw_o 0) (define fw_c0 0)
(define fw_pl 0) (define fw_pb 0) (define fw_n 0)

(define forward
  (lambda (t cls)
    {
      (cond_embed t cls)
      (set! fw_c0 (get_item CH 0))

      ;; 输入卷积 1 → C0 @H×W
      (conv3x3 XT 1 fw_c0 M_H M_W (w "net.in_conv.weight") (w "net.in_conv.bias") S0)

      ;; 编码器
      (set! fw_l 0)
      (while (< fw_l M_LV) {
        (set! fw_b 0)
        (while (< fw_b (get_item BLK fw_l)) {
          (set! fw_x (sp (sp (sp "net.d" (ns fw_l)) ".") (sp (ns fw_b) ".")))
          (set! fw_n (* (get_item CH fw_l) (get_item HWL fw_l)))
          (resblock (lvl_buf fw_l) FA (get_item CH fw_l)
                    (get_item DIM fw_l) (get_item DIM fw_l) fw_x)
          (copy_into (lvl_buf fw_l) 0 FA fw_n)
          (set! fw_b (+ fw_b 1))
        })
        (if (< fw_l (- M_LV 1))
            (conv3s2 (lvl_buf fw_l) (get_item CH fw_l) (get_item CH (+ fw_l 1))
                     (get_item DIM fw_l) (get_item DIM fw_l)
                     (w (sp (sp "net.ds" (ns fw_l)) ".conv.weight"))
                     (w (sp (sp "net.ds" (ns fw_l)) ".conv.bias"))
                     (lvl_buf (+ fw_l 1)))
            #f)
        (set! fw_l (+ fw_l 1))
      })

      ;; 中间层
      (set! fw_l (- M_LV 1))
      (set! fw_n (* (get_item CH fw_l) (get_item HWL fw_l)))
      (set! fw_b 0)
      (while (< fw_b M_MID) {
        (set! fw_x (sp (sp "net.mid." (ns fw_b)) "."))
        (resblock (lvl_buf fw_l) FA (get_item CH fw_l)
                  (get_item DIM fw_l) (get_item DIM fw_l) fw_x)
        (copy_into (lvl_buf fw_l) 0 FA fw_n)
        (set! fw_b (+ fw_b 1))
      })

      ;; 解码器（自底向上，交替使用 FA / FB 两个电平缓冲）
      (set! fw_x (lvl_buf fw_l))
      (set! fw_o FA)
      (set! fw_l (- M_LV 2))
      (while (>= fw_l 0) {
        (up (sp (sp "net.u" (ns fw_l)) ".")
            fw_x
            (get_item CH (+ fw_l 1))
            (lvl_buf fw_l)
            (get_item CH fw_l)
            (get_item DIM (+ fw_l 1))
            (get_item DIM (+ fw_l 1))
            fw_o)
        (set! fw_x fw_o)
        (set! fw_o (if (== fw_o FA) FB FA))
        (set! fw_l (- fw_l 1))
      })

      ;; 输出：GN → SiLU → 3×3 → 1 通道（ε 预测）→ x̂₀
      (groupnorm fw_x fw_c0 HW M_G (w "net.out_norm.w") (w "net.out_norm.b") R1)
      (silu R1 (* fw_c0 HW))
      (conv3x3 R1 fw_c0 1 M_H M_W (w "net.out_conv.weight") (w "net.out_conv.bias") EPSB)
      (calc_x0 t)
    }))

;; ===========================================================================
;; 五、采样（DDIM，η=0）+ 协程调度
;; ===========================================================================

(define r_i 0) (define r_total 8) (define r_cls 0)
;; 采样参数（App 侧可改，改完用同一份噪声重跑即可对比）
;;   r_spacing：0 = 时间步按 log-SNR 等分（默认，质量最好）；1 = 按 t 均分（教学对照）
;;   r_eta    ：DDIM 的随机性 η（0 = 确定性；1 = 接近 DDPM 的随机采样）
(define r_spacing 0)
(define r_eta 0.0)
;; 噪声种子：>0 时用**位置散列**（sin 相位散列）代替 (Math.random)，
;; 于是"种子 + 类别 + 步数 + 参数"完全决定一张图（可复现、可对比）。
;;   为什么不是 LCG：wasm32 宿主的 am_float_t 是 **float32**（24 位尾数），
;;   而 a·16807 mod 2³¹ 的中间量要 45 位 —— 一乘就丢低位，序列会塌缩成常数
;;   （实测：浏览器里整张噪声变成同一个值，画面一片灰）。sin 相位散列只依赖
;;   sin/floor，在 float32 下同样稳定，且与序号一一对应（无内部状态可塌缩）。
(define r_seed 0)
(define r_busy #f) (define r_step #f) (define r_ms 0) (define r_ab 0.0) (define r_t 0)

;; 时间步：在 log-SNR 上等分
;;   cosine 调度下 ᾱ 在噪声端塌缩极快，按 t 均分会把一半步数浪费在 ᾱ≈1e-4 的区域；
;;   按 log-SNR 均分后 8~16 步就够（README 的对比实验：同样 12 步，按 t 均分只有 60%
;;   能被正确识别，按 log-SNR 均分 95%）。末步固定 t=0（其 x̂₀ 就是成品图）。
(define pick_ts
  (lambda (n)
    (define a0 0.0) (define a1 0.0) (define lo 0.0) (define hi 0.0)
    (define i 0) (define ls 0.0) (define tg 0.0)
    (define prev 0) (define t 0) (define bt 0) (define bd 0.0) (define d 0.0)
    {
      (if (== r_spacing 1)
          ;; 按 t 均分（engine.js 的 timesteps('uniform')）：教学对照用 —— cosine 调度下
          ;; ᾱ 在噪声端塌缩极快，按 t 均分会把一半步数浪费在 ᾱ≈1e-4 的区域（质量明显差）。
          {
            (set! TS (mklist n))
            (set! i 0)
            (while (< i n) {
              (set_item! TS i (Math.round (- (- M_T 1) (/ (* (- M_T 1) i) (- n 1)))))
              (set! i (+ i 1))
            })
            (set_item! TS 0 (- M_T 1))
            (set_item! TS (- n 1) 0)
          }
      {
      (set! a0 (get_item AB (- M_T 1)))
      (set! a1 (get_item AB 0))
      (set! lo (Math.log (/ a0 (- 1.0 a0))))
      (set! hi (Math.log (/ a1 (- 1.0 a1))))
      (set! TS (mklist n))
      (set! prev M_T)
      (set! i 0)
      (while (< i n) {
        (set! ls (+ lo (/ (* (- hi lo) i) (- n 1))))
        (set! tg (/ 1.0 (+ 1.0 (Math.exp (- 0.0 ls)))))
        (set! bt 0)
        (set! bd 1000000000000000000000000000000.0)
        (set! t 0)
        (while (< t prev) {
          (set! d (Math.abs (- (get_item AB t) tg)))
          (if (< d bd) { (set! bd d) (set! bt t) } #f)
          (set! t (+ t 1))
        })
        (set! prev bt)
        (set_item! TS i bt)
        (set! i (+ i 1))
      })
      (set_item! TS (- n 1) 0)
      })
    }))

;; 高斯噪声：Box-Muller + (Math.random)（宿主 RNG）。
;;   噪声存进 NOISE，供"重放"复用同一条轨迹（确定性 DDIM → 结果逐像素相同）。
(define gz_a 0.0) (define gz_b 0.0) (define gz_r 0.0) (define gz_t 0.0)
(define gz_n 0)      ; 位置散列的序号（每次生成噪声从 0 开始）
(define gz_v 0.0)

;; 下一个 [0,1) 均匀随机数：有种子就用（种子,序号）散列，否则用宿主 (Math.random)
(define rnd01
  (lambda ()
    {
      (if (> r_seed 0)
          {
            (set! gz_n (+ gz_n 1))
            (set! gz_v (* (Math.sin (+ (* gz_n 12.9898) (* r_seed 78.233))) 43758.5453))
            (- gz_v (Math.floor gz_v))
          }
          (Math.random))
    }))

(define gauss1
  (lambda ()
    {
      (set! gz_a (rnd01))
      (while (<= gz_a 0.000000000001) (set! gz_a (rnd01)))
      (set! gz_b (rnd01))
      (set! gz_r (Math.sqrt (* -2.0 (Math.log gz_a))))
      (set! gz_t (* (* 2.0 3.14159265358979) gz_b))
      (* gz_r (Math.cos gz_t))
    }))

(define gen_noise
  (lambda ()
    (define i 0)
    {
      (set! gz_n 0)                  ; 每次生成噪声都从种子重新开始 → 可复现
      (set! NOISE (mklist HW))
      (set! i 0)
      (while (< i HW) {
        (set_item! NOISE i (gauss1))
        (set! i (+ i 1))
      })
    }))

;; 一步的快照：本步的输入 x_t 与模型给出的 x̂₀
(define snapshot
  (lambda ()
    (define l1 (cdr '(0)))
    (define l2 (cdr '(0)))
    (define i 0)
    {
      (while (< i HW) {
        (push l1 (get_item XT i))
        (push l2 (get_item X0B i))
        (set! i (+ i 1))
      })
      (push HS_XT l1)
      (push HS_X0 l2)
    }))

;; DDIM 更新（η=0）：x_{t'} = √ᾱ'·x̂₀ + √(1−ᾱ')·ε̂；末步直接取 x̂₀
(define ddim_step
  (lambda (i n)
    (define at 0.0) (define an 0.0) (define sa 0.0) (define ce 0.0)
    (define sig 0.0) (define sg 0.0) (define tmp 0.0) (define k 0) (define z 0.0)
    {
      (if (== i (- n 1))
          (copy_into XT 0 X0B HW)
          {
            (set! at (get_item AB (get_item TS i)))
            (set! an (get_item AB (get_item TS (+ i 1))))
            (set! sa (Math.sqrt an))
            ;; σ² = η²·(1−ᾱ')/(1−ᾱ)·(1−ᾱ/ᾱ')；cEps² = 1−ᾱ'−σ²（engine.js 逐式相同）
            (set! sig 0.0)
            (if (> r_eta 0.0)
                {
                  (set! tmp (- 1.0 at))
                  (if (< tmp 0.000000000001) (set! tmp 0.000000000001) #f)
                  (set! sig (* (* r_eta (Math.sqrt (/ (- 1.0 an) tmp)))
                               (Math.sqrt (max2 0.0 (- 1.0 (/ at an))))))
                }
                #f)
            (set! sg (* sig sig))
            (set! ce (Math.sqrt (max2 0.0 (- (- 1.0 an) sg))))
            (set! k 0)
            (while (< k HW) {
              (set! z 0.0)
              (if (> sig 0.0) (set! z (* sig (gauss1))) #f)
              (set_item! XT k (+ (+ (* sa (get_item X0B k)) (* ce (get_item EPSB k))) z))
              (set! k (+ k 1))
            })
          })
    }))

;; 采样工作体（整条轨迹在一个协程里跑；每完成一步让出一次，让 GUI 刷新大图）
(define run_body
  (lambda ()
    (define i 0) (define n r_total) (define t0 0)
    {
      (set! i 0)
      (set! t0 (System.timestamp))
      (while (< i n) {
        (set! w_done 0.0)
        (forward (get_item TS i) r_cls)      ; 前向（内部按预算让出）
        (snapshot)                           ; 存本步输入 x_t 与 x̂₀
        (ddim_step i n)                      ; 推进 x_t（末步 = x̂₀）
        (set! r_t (get_item TS i))
        (set! r_ab (get_item AB r_t))
        (set! r_ms (- (System.timestamp) t0))
        (set! t0 (System.timestamp))
        (set! i (+ i 1))
        (set! r_i i)
        (set! r_step #t)                     ; 标记：宿主据此刷新（并清掉标记）
        (System.gc)                          ; 续体对象在堆里，一步一次回收
        (co_yield)
      })
      (set! r_busy #f)
      (co_yield)                             ; 工作体不返回：停在最后的让出点
    }))

;; ===========================================================================
;; 六、对外接口（(import DD "app/lib/dd.scm") → DD.xxx）
;; ===========================================================================

;; (DD.open path)：开始载入权重（分片推进；宿主每帧调 (DD.tick)）
(define open
  (lambda (path)
    {
      (set! ld_state 1)
      (set! ld_err "")
      (set! ld_ntensors 0)
      (set! ld_i 0)
      (set! TK_PATH path)
      (set! TK_BUF "")
      (set! TK_POS 0)
      (set! TK_NEXT 0)
      (set! TK_EOF #f)
      (set! TK_CARRY "")
      (co_start ld_body)
    }))

;; (DD.tick)：推进当前工作体一个时间片
(define tick (lambda () (co_tick)))

(define state (lambda () ld_state))       ; 0 未开始 / 1 载入中 / 2 就绪 / 3 失败
(define busy (lambda () co_active))       ; 还有工作体在跑
(define ready (lambda () (== ld_state 2)))
(define error (lambda () ld_err))
(define load_frac (lambda () (if (== ld_ntensors 0) 0.0 (/ ld_i ld_ntensors))))

(define info
  (lambda ()
    {
      (define l (cdr '(0)))
      (push l M_H) (push l M_W) (push l M_T) (push l M_G)
      (push l (get_item CH 0)) (push l WORK_TOTAL)
      l
    }))

;; 图像边长（16）：GUI 画图时按它算块大小
(define size (lambda () M_W))

;; 内部：用当前 NOISE 启动一条轨迹
(define launch
  (lambda (cls steps)
    {
      (set! r_cls cls)
      (set! r_total (max2 2 (min2 steps 16)))
      (pick_ts r_total)
      (copy_into XT 0 NOISE HW)
      (set! HS_XT (cdr '(0)))
      (set! HS_X0 (cdr '(0)))
      (set! r_i 0)
      (set! r_step #f)
      (set! r_ms 0)
      (set! r_ab 0.0)
      (set! r_t 0)
      (set! w_done 0.0)
      (set! r_busy #t)
      (co_start run_body)
      r_total
    }))

;; (DD.start cls steps)：开始一次生成（**新噪声**）。返回总步数。
;;   注意：不能叫 begin —— 那是句法关键字，`(define begin ...)` 会静默编译失败。
(define start
  (lambda (cls steps)
    {
      (gen_noise)
      (launch cls steps)
    }))

;; (DD.start_with cls steps noise)：用给定的噪声列表开始（数值校验 / 可复现演示用）
(define start_with
  (lambda (cls steps noise)
    {
      (set! NOISE noise)
      (launch cls steps)
    }))

;; (DD.replay steps)：用**同一份噪声**按给定步数重跑（η=0 时结果逐像素相同；
;;   改步数/取点法后这样重跑，才是"同噪声对比"）
(define replay (lambda (steps) (launch r_cls steps)))

;; 采样参数（App 侧在 (DD.start)/(DD.replay) 之前设置；见文件头 §五的说明）
(define set_spacing (lambda (m) (set! r_spacing m)))   ; 0=log-SNR 等分，1=按 t 均分
(define set_eta (lambda (v) (set! r_eta v)))           ; 0=确定性，1=最随机
(define set_seed (lambda (n) (set! r_seed n)))         ; >0 → 噪声由它决定（可复现）
(define seed (lambda () r_seed))
(define spacing (lambda () r_spacing))
(define eta (lambda () r_eta))

;; ---- 运行状态 -------------------------------------------------------------

(define i (lambda () r_i))                     ; 已完成步数
(define n (lambda () r_total))                 ; 总步数
(define running (lambda () r_busy))
(define t_of (lambda () r_t))                  ; 最近一步的时间步 t
(define ab_of (lambda () r_ab))                ; 最近一步的 ᾱ
(define ms_of (lambda () r_ms))                ; 最近一步耗时（毫秒）
(define step_frac (lambda () (min2 1.0 (/ w_done WORK_TOTAL)))) ; 本步进度 0..1

;; 刚完成一步？读一次即清（宿主据此重绘大图）
(define take_step
  (lambda ()
    (if r_step { (set! r_step #f) #t } #f)))

(define xt (lambda () XT))
(define x0 (lambda () X0B))
(define eps (lambda () EPSB))          ; 仅供参考/数值校验（GUI 不展示网络内部）
(define hcount (lambda () (length HS_X0)))
(define hx0 (lambda (k) (get_item HS_X0 k)))
(define hxt (lambda (k) (get_item HS_XT k)))
(define h_t (lambda (k) (get_item TS k)))
