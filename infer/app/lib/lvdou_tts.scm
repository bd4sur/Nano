;@id=lvdou_tts
;@title=绿豆TTS库
;@version=2027-01-01
;; ============================================================================
;; lvdou_tts.scm —— 绿豆 TTS（lvdou-tts 89KB 模型）纯 Scheme 推理引擎
;; 来源 / upstream: https://github.com/di404/lvdou-tts
;;
;; 对应 lvdou-tts/src/lvdou.cpp（LVD2 模型格式）：
;;   · 模型权重数据 app/lvdou/lvdou_sym_{a,b}.b64 + lvdou_rows.txt 由原项目
;;     models/lvdou-89kb.lvd 离线解包（每行一个缩放指数 + 量化整数流）；本模块
;;     负责装载、拼音解析、时长/基频/频谱包络推理与声码器合成。
;;   · 声学网络忠实移植：3 层音素编码器、时长预测、2 层基频网络、5 层解码器
;;     （深度可分离卷积 + 两层前馈 + RMSNorm + ReLU）。纯 Scheme 在 wasm32 解释器
;;     里跑 15.9 万权重需数秒，故按块/帧上报细粒度进度（(LV.set_progress fn)）。
;;   · 声码器：谐波部分按 64 带包络做 128 点波表叠加；噪声部分改为每 128 样本做一次
;;     256 点逆 FFT，直接把 24 带对数包络（梅尔→线性频率插值）乘到随机复谱上，再以
;;     sqrt-Hann 窗做 50% 重叠相加（与参考实现的 STFT 噪声整形等价），最后逐帧 RMS
;;     归一与 tanh 软限幅（mixdown 同原版）。
;;   · 支持原版声音预设参数（音高/起伏/声道粗细/语速/声带/气流/颤抖），由调用方
;;     传入 8 元列表 (#f 表示默认绿豆声)；不含多人齐说与地点混响。
;;
;; 对外接口（与 zhima_tts.scm 同形，便于 App 层后端解耦）：
;;   (LV.load_text sym_a sym_b rows_txt)  #t/#f
;;   (LV.ready)                           #t/#f
;;   (LV.set_progress fn)                 fn: (lambda (stage frac detail) ...)
;;   (LV.synth reading voice)             #f 或 (pcm n_samp peaks)
;;        voice = #f（默认）或 (speed pitch range tract cord air shake)
;;   (LV.voice_ids) / (LV.voice_names) / (LV.voice_params i)
;;
;; 解释器约束：算术/比较恒二参数；无 let/list/map/append；define 只写 lambda 体顶层；
;;   空表用 (cdr '(0)) 现造；cond 子句单个表达式；花括号/圆括号各自配对。
;; ============================================================================

(native Math)
(native String)

(define newl (lambda () (cdr '(0))))
(define mk2 (lambda (a b) (cons a (cons b (newl)))))
(define make_zeros
  (lambda (n x)
    (define out (newl))
    (define i 0)
    (while (< i n) { (push out x) (set! i (+ i 1)) })
    out))
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define clamp (lambda (x lo hi) (if (< x lo) lo (if (> x hi) hi x))))
(define mod2 (lambda (x m) (- x (* (Math.floor (/ x m)) m))))
(define rndint (lambda (x) (Math.floor (+ x 0.5))))

(define SR 24000)
(define HOP 256)
(define SR_F 24000.0)
(define INV_SR 0.000041666666666666664)
(define PI 3.141592653589793)
(define TWO_PI 6.283185307179586)
(define SEMI 0.057762265046662105)
(define F0_LO -1.3862943611198906)   ; log(55/220)
(define F0_HI 1.5107217625202354)    ; log(1000/220)
(define VOCAB 67)
(define NBRK 6)
(define NTONE 6)

(define SYMS '("b" "p" "m" "f" "d" "t" "n" "l" "g" "k" "h" "j" "q" "x"
               "zh" "ch" "sh" "r" "z" "c" "s"
               "a" "o" "e" "i" "u" "v" "er" "ix" "iy"
               "ai" "ei" "ao" "ou" "ia" "ie" "ua" "uo" "ve"
               "iao" "iou" "uai" "uei"
               "an" "en" "in" "vn" "ian" "uan" "van" "uen"
               "ang" "eng" "ing" "ong" "iang" "uang" "iong" "ueng"))

(define ZERO_MAP '(
  ("yi" "i") ("yin" "in") ("ying" "ing") ("ya" "ia") ("yo" "uo")
  ("ye" "ie") ("yai" "ai") ("yao" "iao") ("you" "iou") ("yan" "ian")
  ("yang" "iang") ("yong" "iong") ("wu" "u") ("wa" "ua") ("wo" "uo")
  ("wai" "uai") ("wei" "uei") ("wan" "uan") ("wen" "uen") ("wang" "uang")
  ("weng" "ueng") ("yu" "v") ("yue" "ve") ("yuan" "van") ("yun" "vn")
  ("ng" "eng") ("hng" "eng") ("m" "en") ("n" "en") ("hm" "en")))

(define NORM_MAP '(
  ("iu" "iou") ("ui" "uei") ("un" "uen") ("ue" "ve")
  ("io" "uo") ("ng" "eng") ("m" "en") ("n" "en")))

;; ---- 进度回调 --------------------------------------------------------------
(define PROG_CB #f)
(define set_progress
  (lambda (fn)
    (set! PROG_CB fn)
    #t))
(define report_progress
  (lambda (stage frac detail)
    (if PROG_CB (PROG_CB stage frac detail) #f)))

;; ---- 模型配置与权重 --------------------------------------------------------
(define LV_READY #f)
(define D 0) (define H 0) (define ENC 0) (define PIT 0) (define DEC 0)
(define DP 0) (define KH 0) (define KN 0) (define KP 0)
(define KE 0) (define KD 0) (define NB 0) (define KK 0)

(define e_ph (newl)) (define e_tone (newl)) (define e_brk (newl)) (define e_prev (newl))
(define dur_w (newl)) (define dur_b (newl))
(define p_in (newl)) (define p_pos (newl)) (define p_out (newl)) (define p_b (newl))
(define d_pos (newl)) (define out_w (newl)) (define out_b (newl))
(define blks (newl))
(define phase_w (newl)) (define nmod_w (newl))
(define LV_GP (newl))
(define LV_MEL_DEN 2.9931827)
(define N_DEPTH 0.0) (define N_OFF 0.0)

(define LV_SYM (newl))
(define LV_VALS (newl))
(define LV_SP 0)
(define LV_RP 12)

;; Base64 解码（把两段模型符号流追加进 out；跳过 # 注释行）
(define b64_val
  (lambda (c)
    (cond
      ((and (>= c 65) (<= c 90)) (- c 65))
      ((and (>= c 97) (<= c 122)) (+ (- c 97) 26))
      ((and (>= c 48) (<= c 57)) (+ (- c 48) 52))
      ((== c 43) 62)
      ((== c 47) 63)
      (else -1))))

(define decode_b64_into
  (lambda (txt out)
    (define n (String.length txt))
    (define i 0)
    (define c 0)
    (define v 0)
    (define cnt 0)
    (define v0 0) (define v1 0) (define v2 0) (define v3 0)
    (define a1 0) (define b2 0)
    (while (< i n)
      {
        (set! c (String.charCodeAt i txt))
        (cond
          ((== c 35)
           (while (and (< i n) (not (== (String.charCodeAt i txt) 10)))
             (set! i (+ i 1))))
          ((or (== c 10) (or (== c 13) (or (== c 32) (== c 9))))
           (set! i (+ i 1)))
          ((== c 61) (set! i (+ i 1)))
          (else
           (begin
             (set! v (b64_val c))
             (if (>= v 0)
                 (begin
                   (if (== cnt 0) (set! v0 v) #f)
                   (if (== cnt 1) (set! v1 v) #f)
                   (if (== cnt 2) (set! v2 v) #f)
                   (if (== cnt 3) (set! v3 v) #f)
                   (set! cnt (+ cnt 1))
                   (if (== cnt 4)
                       (begin
                         (set! a1 (- v1 (* 16 (Math.floor (/ v1 16)))))
                         (set! b2 (- v2 (* 4 (Math.floor (/ v2 4)))))
                         (push out (+ (* v0 4) (Math.floor (/ v1 16))))
                         (push out (+ (* a1 16) (Math.floor (/ v2 4))))
                         (push out (+ (* b2 64) v3))
                         (set! cnt 0))
                       #f))
                 #f)
             (set! i (+ i 1))))
          )
      })
    #t))

(define parse_ints
  (lambda (txt)
    (define out (newl))
    (define n (String.length txt))
    (define i 0)
    (define c 0)
    (define start 0)
    (define v 0.0)
    (while (< i n)
      {
        (set! c (String.charCodeAt i txt))
        (cond
          ((== c 35)
           (while (and (< i n) (not (== (String.charCodeAt i txt) 10)))
             (set! i (+ i 1))))
          ((<= c 32) (set! i (+ i 1)))
          (else
           (begin
             (set! start i)
             (while (and (< i n)
                         (> (String.charCodeAt i txt) 32)
                         (not (== (String.charCodeAt i txt) 35)))
               (set! i (+ i 1)))
             (set! v (String.parseNumber (String.slice txt start i)))
             (if (number? v) (push out v) #f))))
      })
    out))

(define take_tensor
  (lambda (rows cols)
    (define out (newl))
    (define r 0)
    (define c 0)
    (define e 0)
    (define st 0.0)
    (define sv 0)
    (while (< r rows)
      {
        (set! e (get_item LV_VALS LV_RP))
        (set! LV_RP (+ LV_RP 1))
        (set! st (Math.exp (* e 0.08664339756999316)))
        (set! c 0)
        (while (< c cols)
          {
            (set! sv (get_item LV_SYM LV_SP))
            (set! LV_SP (+ LV_SP 1))
            (if (>= sv 128) (set! sv (- sv 256)) #f)
            (push out (* sv st))
            (set! c (+ c 1))
          })
        (set! r (+ r 1))
      })
    out))

(define mk_block
  (lambda (dw0 w10 w20 g0 b0 b10)
    (cons dw0 (cons w10 (cons w20 (cons g0 (cons b0 (cons b10 (newl)))))))))

(define build_gp
  (lambda ()
    (define gp (newl))
    (define b 0)
    (define q 1)
    (define s 0.0)
    (define val 0.0)
    (while (<= b 512)
      {
        (set! s 0.0)
        (set! q 1)
        (while (<= q 16)
          {
            (set! s (+ s (* (get_item phase_w (- q 1))
                            (/ (Math.sin (* (* (* q PI) b) (/ 1.0 512.0)))
                               (+ 1.0 (* q 0.25))))))
            (set! q (+ q 1))
          })
        (push gp s)
        (set! b (+ b 1))
      })
    gp))

;; ---- 噪声合成（256 点随机谱逆变换 + 50% 重叠相加）--------------------------
;; 参考实现按 128 样本一帧做 1024 点 STFT：噪声经 24 带对数幅度谱（梅尔中心上线性
;; 频率插值）做最小相位整形。纯 Scheme 逐帧 1024 点 FFT 太慢，这里改为直接生成
;; 频域系数：每 128 样本用 256 点逆 FFT 得到一段具有同一幅度包络的随机噪声，乘
;; sqrt-Hann 窗做 50% 叠加（窗平方和恒为 1，功率不抖动）。只做一次 FFT/帧，且
;; 噪声谱与 24 带包络逐频点一致，不再有 4 路带通的宽带白噪声尾巴。
(define NZ_N 256)
(define NZ_HALF 128)
(define NZ_READY #f)
(define NZ_SEED 0)
(define NZ_RE (newl))
(define NZ_IM (newl))
(define NZ_TR (newl))
(define NZ_TI (newl))
(define NZ_BR (newl))
(define NZ_WIN (newl))
(define NZ_B0 (newl))
(define NZ_BW (newl))
(define NZ_GC (newl))
;; 随机谱系数缩放：使逆变换后的时域方差等于 exp(2L)（均匀分布方差 1/3），
;; 再乘 0.945 校准到参考声码器噪声的 RMS；NZ_GC 另对 9 kHz 以上做四阶滚降，
;; 补偿 256 点短窗相对参考 512/1024 点 STFT 的谱展宽（消除高频嘶声）。
(define NZ_SC 18.52)
(define NZ_S0 26.19)

(define nz_bitrev
  (lambda (v bits)
    (define r 0)
    (define i 0)
    (while (< i bits)
      {
        (set! r (* r 2))
        (if (== 0 (Math.bit_and v 1)) #f (set! r (+ r 1)))
        (set! v (Math.bit_ashr v 1))
        (set! i (+ i 1))
      })
    r))

(define nz_init
  (lambda ()
    (define i 0)
    (define a 0.0)
    (define f 0.0)
    (define j 0)
    (define lo 0.0)
    (define hi 0.0)
    (define ww 0.0)
    (define melmax 0.0)
    (define cents (newl))
    (define rr 0.0)
    (define rr2 0.0)
    (define corr 0.0)
    {
      (set! NZ_RE (make_zeros NZ_N 0.0))
      (set! NZ_IM (make_zeros NZ_N 0.0))
      (set! NZ_TR (make_zeros NZ_HALF 0.0))
      (set! NZ_TI (make_zeros NZ_HALF 0.0))
      (set! NZ_BR (newl))
      (set! NZ_WIN (newl))
      (set! i 0)
      (while (< i NZ_N)
        {
          (push NZ_BR (nz_bitrev i 8))
          (push NZ_WIN (Math.sqrt (* 0.5 (- 1.0 (Math.cos (* TWO_PI (/ (* 1.0 i) (* 1.0 NZ_N))))))))
          (set! i (+ i 1))
        })
      (set! i 0)
      (while (< i NZ_HALF)
        {
          (set! a (- 0.0 (* TWO_PI (/ (* 1.0 i) (* 1.0 NZ_N)))))
          (set_item! NZ_TR i (Math.cos a))
          (set_item! NZ_TI i (Math.sin a))
          (set! i (+ i 1))
        })
      ;; 24 个噪声梅尔带中心（0..12000 Hz）与 129 个线性频点的插值权重
      (set! melmax (Math.log (+ 1.0 (/ 12000.0 700.0))))
      (set! i 0)
      (while (< i KN)
        {
          (push cents (* 700.0 (- (Math.exp (* melmax (/ (* 1.0 i) (* 1.0 (- KN 1))))) 1.0)))
          (set! i (+ i 1))
        })
      (set! NZ_B0 (newl))
      (set! NZ_BW (newl))
      (set! NZ_GC (newl))
      (set! i 0)
      (while (<= i NZ_HALF)
        {
          (set! f (* (* 1.0 i) (/ SR_F (* 1.0 NZ_N))))
          (set! j 0)
          (while (and (< j (- KN 2)) (<= (get_item cents (+ j 1)) f))
            (set! j (+ j 1)))
          (set! lo (get_item cents j))
          (set! hi (get_item cents (+ j 1)))
          (set! ww (/ (- f lo) (- hi lo)))
          (if (< ww 0.0) (set! ww 0.0) #f)
          (if (> ww 1.0) (set! ww 1.0) #f)
          (push NZ_B0 j)
          (push NZ_BW ww)
          ;; 高频幅度修正：补偿 256 点窗相对参考 512/1024 STFT 的谱展宽，并抑制 10k 以上嘶声
          (set! rr (/ f 9000.0))
          (set! rr2 (* rr rr))
          (set! corr (/ 1.0 (+ 1.0 (* rr2 rr2))))
          (push NZ_GC corr)
          (set! i (+ i 1))
        })
      (set! NZ_READY #t)
      #t
    }))

;; 256 点基 2 迭代 FFT（DIT；对共轭对称的输入谱做正变换，实部/N 即逆变换的实序列）
(define nz_fft
  (lambda ()
    (define n NZ_N)
    (define re NZ_RE)
    (define im NZ_IM)
    (define tr NZ_TR)
    (define ti NZ_TI)
    (define br NZ_BR)
    (define i 0)
    (define j 0)
    (define tmp 0.0)
    (define len 2)
    (define half 1)
    (define step 1)
    (define blk 0)
    (define k 0)
    (define tw 0)
    (define wr 0.0)
    (define wi 0.0)
    (define p 0)
    (define q 0)
    (define ar 0.0) (define ai 0.0)
    (define brr 0.0) (define bii 0.0)
    (define t1 0.0) (define t2 0.0)
    {
      (set! i 0)
      (while (< i n)
        {
          (set! j (get_item br i))
          (if (> j i)
              {
                (set! tmp (get_item re i)) (set_item! re i (get_item re j)) (set_item! re j tmp)
                (set! tmp (get_item im i)) (set_item! im i (get_item im j)) (set_item! im j tmp)
              }
              #f)
          (set! i (+ i 1))
        })
      (set! len 2)
      (while (<= len n)
        {
          (set! half (Math.floor (/ len 2)))
          (set! step (Math.floor (/ n len)))
          (set! blk 0)
          (while (< blk n)
            {
              (set! k 0)
              (while (< k half)
                {
                  (set! tw (* k step))
                  (set! wr (get_item tr tw))
                  (set! wi (get_item ti tw))
                  (set! p (+ blk k))
                  (set! q (+ (+ blk k) half))
                  (set! brr (get_item re q))
                  (set! bii (get_item im q))
                  (set! t1 (- (* brr wr) (* bii wi)))
                  (set! t2 (+ (* brr wi) (* bii wr)))
                  (set! ar (get_item re p))
                  (set! ai (get_item im p))
                  (set_item! re q (- ar t1))
                  (set_item! im q (- ai t2))
                  (set_item! re p (+ ar t1))
                  (set_item! im p (+ ai t2))
                  (set! k (+ k 1))
                })
              (set! blk (+ blk len))
            })
          (set! len (* len 2))
        })
      #t
    }))

;; xorshift24 均匀随机数 [-1,1]（周期 2^23-1；位运算在 27 位 uint 语义下安全）
(define nz_rand
  (lambda ()
    (define val 0)
    {
      (set! NZ_SEED (Math.bit_xor NZ_SEED
        (Math.bit_and (Math.bit_shl NZ_SEED 5) 16777215)))
      (set! NZ_SEED (Math.bit_xor NZ_SEED (Math.bit_lshr NZ_SEED 7)))
      (set! NZ_SEED (Math.bit_xor NZ_SEED
        (Math.bit_and (Math.bit_shl NZ_SEED 6) 16777215)))
      (set! val (Math.bit_and NZ_SEED 65535))
      (- (/ (* 1.0 val) 32767.5) 1.0)
    }))

;; 按 24 带噪声包络合成 n_samp 个噪声样本（env 为 T*KK 的完整声学包络表）
(define nz_render
  (lambda (env T)
    (define n_samp (* T HOP))
    (define nbuf (newl))
    (define m 0)
    (define t 0)
    (define b 0)
    (define w2 0.0)
    (define k 0)
    (define i 0)
    (define ri 0)
    (define idx 0)
    (define off 0)
    (define basea 0)
    (define baseb 0)
    (define b0 0)
    (define bw 0.0)
    (define ea0 0.0)
    (define ea1 0.0)
    (define eb0 0.0)
    (define eb1 0.0)
    (define ll 0.0)
    (define mag 0.0)
    (define rv 0.0)
    (define av 0.0)
    (define bv 0.0)
    (define vv 0.0)
    {
      (set! nbuf (make_zeros n_samp 0.0))
      (set! m 0)
      (while (< m (* 2 T))
        {
          (set! t (Math.floor (/ m 2)))
          (if (== (mod2 m 2) 0) (set! w2 0.0) (set! w2 0.5))
          (set! b (min2 (+ t 1) (- T 1)))
          (set! basea (* t KK))
          (set! baseb (* b KK))
          (set! k 0)
          (while (<= k NZ_HALF)
            {
              (set! b0 (get_item NZ_B0 k))
              (set! bw (get_item NZ_BW k))
              (set! ea0 (get_item env (+ (+ basea KH) b0)))
              (set! ea1 (get_item env (+ (+ basea KH) (+ b0 1))))
              (set! eb0 (get_item env (+ (+ baseb KH) b0)))
              (set! eb1 (get_item env (+ (+ baseb KH) (+ b0 1))))
              (set! ll (+ (* (- 1.0 bw) (+ (* (- 1.0 w2) ea0) (* w2 eb0)))
                          (* bw (+ (* (- 1.0 w2) ea1) (* w2 eb1)))))
              (if (< ll -14.0) (set! ll -14.0) #f)
              (if (> ll 6.0) (set! ll 6.0) #f)
              (set! mag (* (Math.exp ll) (get_item NZ_GC k)))
              (cond
                ((or (== k 0) (== k NZ_HALF))
                 (begin
                   (set! rv (* (* mag NZ_S0) (nz_rand)))
                   (set_item! NZ_RE k rv)
                   (set_item! NZ_IM k 0.0)))
                (else
                 (begin
                   (set! av (* (* mag NZ_SC) (nz_rand)))
                   (set! bv (* (* mag NZ_SC) (nz_rand)))
                   (set_item! NZ_RE k av)
                   (set_item! NZ_IM k bv)
                   (set_item! NZ_RE (- NZ_N k) av)
                   (set_item! NZ_IM (- NZ_N k) (- 0.0 bv)))))
              (set! k (+ k 1))
            })
          (nz_fft)
          (set! off (* m 128))
          (set! i 0)
          (while (< i NZ_N)
            {
              (set! idx (+ off i))
              (if (< idx n_samp)
                  (begin
                    (if (== i 0) (set! ri 0) (set! ri (- NZ_N i)))
                    (set! vv (* (* (get_item NZ_RE ri) 0.00390625)
                                (get_item NZ_WIN i)))
                    (set_item! nbuf idx (+ (get_item nbuf idx) vv)))
                  #f)
              (set! i (+ i 1))
            })
          (if (== (mod2 m 16) 0)
              (report_progress "声码器合成"
                (+ 0.78 (* 0.06 (/ (* 1.0 m) (* 2.0 T))))
                "噪声谱合成")
              #f)
          (set! m (+ m 1))
        })
      nbuf
    }))

(define load_text
  (lambda (sym_a sym_b rows_txt)
    (define vals (newl))
    (define i 0)
    (define n 0)
    (define nb 0)
    (define p #f)
    (define bd 0) (define bh 0) (define bk 0)
    (define j 0)
    (define hz 0.0)
    (define md 1.0)
    {
      (set! LV_READY #f)
      (if (or (null? sym_a) (or (null? sym_b) (null? rows_txt)))
          #f
          (begin
            (set! LV_SYM (newl))
            (decode_b64_into sym_a LV_SYM)
            (decode_b64_into sym_b LV_SYM)
            (set! vals (parse_ints rows_txt))
            (if (< (length vals) 20)
                #f
                (begin
                  (set! LV_VALS vals)
                  (set! LV_SP 0)
                  (set! LV_RP 12)
                  (set! D (Math.floor (get_item vals 0)))
                  (set! H (Math.floor (get_item vals 1)))
                  (set! ENC (Math.floor (get_item vals 2)))
                  (set! PIT (Math.floor (get_item vals 3)))
                  (set! DEC (Math.floor (get_item vals 4)))
                  (set! DP (Math.floor (get_item vals 5)))
                  (set! KH (Math.floor (get_item vals 6)))
                  (set! KN (Math.floor (get_item vals 7)))
                  (set! KP (Math.floor (get_item vals 8)))
                  (set! KE (Math.floor (get_item vals 9)))
                  (set! KD (Math.floor (get_item vals 10)))
                  (set! NB (+ (+ ENC PIT) DEC))
                  (set! KK (+ (+ KH KN) KP))
                  (set! LV_MEL_DEN (Math.log (+ 1.0 (/ 12000.0 700.0))))
                  (set! e_ph (take_tensor VOCAB D))
                  (set! e_tone (take_tensor NTONE D))
                  (set! e_brk (take_tensor NBRK D))
                  (set! e_prev (take_tensor NBRK D))
                  (set! dur_w (take_tensor 1 D))
                  (set! dur_b (take_tensor 1 1))
                  (set! p_in (take_tensor DP D))
                  (set! p_pos (take_tensor DP 4))
                  (set! p_out (take_tensor 1 DP))
                  (set! p_b (take_tensor 1 1))
                  (set! d_pos (take_tensor D 5))
                  (set! out_w (take_tensor KK D))
                  (set! out_b (take_tensor 1 KK))
                  (set! blks (newl))
                  (set! i 0)
                  (while (< i NB)
                    (begin
                      (set! p (and (>= i ENC) (< i (+ ENC PIT))))
                      (if p
                          (begin (set! bd DP) (set! bh (* 2 DP)))
                          (begin (set! bd D) (set! bh H)))
                      (if (< i ENC) (set! bk KE) (set! bk KD))
                      (push blks (mk_block
                        (take_tensor bd bk)
                        (take_tensor bh bd)
                        (take_tensor bd bh)
                        (take_tensor 1 bd)
                        (take_tensor 1 bd)
                        (take_tensor 1 bh)))
                      (set! i (+ i 1))))
                  (set! phase_w (take_tensor 1 16))
                  (set! nmod_w (take_tensor 1 2))
                  (set! LV_GP (build_gp))
                  (set! N_DEPTH (/ 0.9 (+ 1.0 (Math.exp (- 0.0 (get_item nmod_w 0))))))
                  (set! N_OFF (get_item nmod_w 1))
                  (set! LV_SYM (newl))
                  (set! LV_VALS (newl))
                  (set! LV_READY #t)
                  #t
                ))
          ))
      }))

(define ready (lambda () LV_READY))

;; ---- 拼音解析（对应 lvdou.cpp parse/split）--------------------------------
(define lv_sym
  (lambda (s)
    (define n (length SYMS))
    (define i 0)
    (define r -1)
    (while (and (< i n) (< r 0))
      {
        (if (String.equals s (get_item SYMS i)) (set! r (+ i 8)) #f)
        (set! i (+ i 1))
      })
    r))

(define eqstr (lambda (a b) (String.equals a b)))

(define lv_split
  (lambda (raw)
    (define n (String.length raw))
    (define ini -1)
    (define fin -1)
    (define f raw)
    (define i 0)
    (define tmp "")
    (define pass 2)
    (define found #f)
    (define c0 0)
    (define jqx #f)
    (define h2 #f)
    (define cch "")
    {
      (set! i 0)
      (while (and (< i (length ZERO_MAP)) (not found))
        (begin
          (if (String.equals raw (get_item (get_item ZERO_MAP i) 0))
              (begin
                (set! fin (lv_sym (get_item (get_item ZERO_MAP i) 1)))
                (set! found #t))
              #f)
          (set! i (+ i 1))))
      (if found
          (if (>= fin 0) (mk2 -1 fin) #f)
          (begin
            (set! pass 2)
            (while (and (> pass 0) (< ini 0))
              (begin
                (set! i 8)
                (while (and (< i 29) (< ini 0))
                  (begin
                    (set! tmp (get_item SYMS (- i 8)))
                    (if (and (== (String.length tmp) pass)
                             (and (> n pass)
                                  (String.equals (String.slice raw 0 pass) tmp)))
                        (begin (set! ini i) (set! f (String.slice raw pass n)))
                        #f)
                    (set! i (+ i 1))))
                (set! pass (- pass 1))))
            (if (>= ini 0)
                (begin
                  (set! cch (String.charAt (get_item SYMS (- ini 8)) 0))
                  (set! c0 (String.charCodeAt 0 cch))
                  (set! h2 (> (String.length (get_item SYMS (- ini 8))) 1)))
                (begin (set! c0 0) (set! h2 #f)))
            (set! jqx (or (== c0 106) (or (== c0 113) (== c0 120))))
            (if (and jqx (> (String.length f) 0) (== (String.charCodeAt 0 f) 117))
                (cond
                  ((eqstr f "u") (set! f "v"))
                  ((eqstr f "ue") (set! f "ve"))
                  ((eqstr f "uan") (set! f "van"))
                  ((eqstr f "un") (set! f "vn"))
                  (else #f))
                #f)
            (cond
              ((and (eqstr f "i") (or h2 (== c0 114))) (set! f "iy"))
              ((and (eqstr f "i") (or (== c0 122) (or (== c0 99) (== c0 115)))) (set! f "ix"))
              (else
               (begin
                 (set! i 0)
                 (set! found #f)
                 (while (and (< i (length NORM_MAP)) (not found))
                   (begin
                     (if (eqstr f (get_item (get_item NORM_MAP i) 0))
                         (begin (set! f (get_item (get_item NORM_MAP i) 1)) (set! found #t))
                         #f)
                     (set! i (+ i 1)))))))
            (set! fin (lv_sym f))
            (if (and (>= fin 29) (< fin VOCAB)) (mk2 ini fin) #f)))}))


(define lv_parse
  (lambda (text)
    (define ids (newl))
    (define tones (newl))
    (define brks (newl))
    (define n (String.length text))
    (define i 0)
    (define start 0)
    (define endp 0)
    (define cp 0)
    (define b "")
    (define k 0)
    (define keep #f)
    (define tone 5)
    (define er #f)
    (define spr #f)
    (define ini -1)
    (define fin -1)
    (define last 0)
    (define j 0)
    (define np 0)
    {
      (push ids 1) (push tones 0) (push brks 5)
      (set! i 0)
      (set! start 0)
      (set! endp 0)
      (while (< i n)
        (begin
          (set! cp (String.charCodeAt i text))
          (if (or (== cp 95) (or (== cp 63) (or (== cp 33)
                 (or (== cp 44) (or (== cp 46) (== cp 59))))))
              (begin
                (if (== cp 63) (set! endp 6)
                    (if (== cp 33) (set! endp 7) (set! endp 0)))
                (set! i (+ i 1))
                (set! last (get_item ids (- (length ids) 1)))
                (if (and (not (== last 1)) (not (== last 5)))
                    (begin
                      (set! j start)
                      (while (< j (length ids))
                        { (set_item! brks j 3) (set! j (+ j 1)) })
                      (push ids 5) (push tones 0) (push brks 3))
                    #f))
              (begin
                (set! b "")
                (set! k 0)
                (set! keep #t)
                (while (and keep (< i n))
                  (begin
                    (set! cp (String.charCodeAt i text))
                    (if (and (>= cp 65) (<= cp 90)) (set! cp (+ cp 32)) #f)
                    (cond
                      ((or (== cp 252) (== cp 220))
                       (begin
                         (if (< k 11)
                             (begin (set! b (String.concat b "v")) (set! k (+ k 1)))
                             #f)
                         (set! i (+ i 1))))
                      ((and (== cp 58) (> k 0)
                            (== (String.charCodeAt (- (String.length b) 1) b) 117))
                       (begin
                         (set! b (String.concat (String.slice b 0 (- (String.length b) 1)) "v"))
                         (set! i (+ i 1))))
                      ((and (>= cp 97) (<= cp 122))
                       (begin
                         (if (< k 11)
                             (begin (set! b (String.concat b (String.fromCharCode cp))) (set! k (+ k 1)))
                             #f)
                         (set! i (+ i 1))))
                      (else (set! keep #f)))))
                (if (== k 0)
                    (set! i (+ i 1))
                    (begin
                      (set! tone 5)
                      (if (and (< i n)
                               (>= (String.charCodeAt i text) 49)
                               (<= (String.charCodeAt i text) 53))
                          (begin (set! tone (- (String.charCodeAt i text) 48)) (set! i (+ i 1)))
                          #f)
                      (set! er (and (> k 2)
                                    (== (String.charCodeAt (- (String.length b) 1) b) 114)))
                      (if er (set! b (String.slice b 0 (- (String.length b) 1))) #f)
                      (set! spr (lv_split b))
                      (if spr
                          (begin
                            (set! ini (get_item spr 0))
                            (set! fin (get_item spr 1))
                            (set! endp 0)
                            (set! start (length ids))
                            (if (>= ini 0)
                                (begin (push ids ini) (push tones tone) (push brks 5))
                                #f)
                            (push ids fin) (push tones tone) (push brks 5)
                            (if er
                                (begin (push ids 35) (push tones 5) (push brks 5))
                                #f))
                          #f)))))))

      (if (< (length ids) 2)
          #f
          (begin
            (if (== (get_item ids (- (length ids) 1)) 5)
                (begin (pop ids) (pop tones) (pop brks))
                #f)
            (set! np (length ids))
            (set! j start)
            (while (< j np)
              { (set_item! brks j 4) (set! j (+ j 1)) })
            (if (> endp 0)
                (begin (push ids endp) (push tones 0) (push brks 4))
                #f)
            (push ids 2) (push tones 0) (push brks 4)
            (cons ids (cons tones (cons brks (newl))))))}))


;; ---- 前向计算辅助 ----------------------------------------------------------
(define lv_step_detail
  (lambda (label phase t T)
    (String.concat label
      (String.concat " · "
        (String.concat phase
          (String.concat " "
            (String.concat (String.atom_to_string (+ t 1))
              (String.concat "/" (String.atom_to_string T)))))))))

(define lv_run_block
  (lambda (blk x T d h k dil tmp hid stage pbase pspan label)
    (define dw (get_item blk 0))
    (define w1 (get_item blk 1))
    (define w2 (get_item blk 2))
    (define gv (get_item blk 3))
    (define bv (get_item blk 4))
    (define b1v (get_item blk 5))
    (define hk 0)
    (define step_t 1)
    (define t 0)
    (define c 0)
    (define i 0)
    (define j 0)
    (define s 0)
    (define base 0)
    (define sb 0)
    (define wb 0)
    (define v 0.0)
    (define e 0.0)
    (define inv 0.0)
    (define acc 0.0)
    {
      (set! hk (Math.floor (/ k 2)))
      (set! step_t (max2 1 (Math.floor (/ (* 1.0 T) 12.0))))
      ;; 第一遍：全部帧的深度卷积 + RMS 归一 + 仿射（此时不写回 x）
      (set! t 0)
      (while (< t T)
        {
          (set! base (* t d))
          (set! c 0)
          (while (< c d)
            { (set_item! tmp (+ base c) 0.0) (set! c (+ c 1)) })
          (set! j 0)
          (while (< j k)
            {
              (set! s (+ t (* (- j hk) dil)))
              (if (and (>= s 0) (< s T))
                  (begin
                    (set! sb (* s d))
                    (set! c 0)
                    (while (< c d)
                      {
                        (set! v (+ (get_item tmp (+ base c))
                                   (* (get_item dw (+ (* c k) j))
                                      (get_item x (+ sb c)))))
                        (set_item! tmp (+ base c) v)
                        (set! c (+ c 1))
                      }))
                  #f)
              (set! j (+ j 1))
            })
          (set! e 0.0)
          (set! c 0)
          (while (< c d)
            {
              (set! v (get_item tmp (+ base c)))
              (set! e (+ e (* v v)))
              (set! c (+ c 1))
            })
          (set! inv (/ 1.0 (Math.sqrt (+ (/ e (* 1.0 d)) 1e-5))))
          (set! c 0)
          (while (< c d)
            {
              (set! v (get_item tmp (+ base c)))
              (set_item! tmp (+ base c)
                (+ (* (* v inv) (get_item gv c)) (get_item bv c)))
              (set! c (+ c 1))
            })
          (if (== (mod2 t step_t) 0)
              (report_progress stage
                (+ pbase (* pspan (* 0.25 (/ (* 1.0 t) (* 1.0 T)))))
                (lv_step_detail label "卷积" t T))
              #f)
          (set! t (+ t 1))
        })
      ;; 第二遍：两层前馈并累加到 x（此时才回写，避免污染后续帧的卷积窗口）
      (set! t 0)
      (while (< t T)
        {
          (set! base (* t d))
          (set! i 0)
          (while (< i h)
            {
              (set! acc (get_item b1v i))
              (set! wb (* i d))
              (set! c 0)
              (while (< c d)
                {
                  (set! acc (+ acc (* (get_item w1 (+ wb c))
                                      (get_item tmp (+ base c)))))
                  (set! c (+ c 1))
                })
              (set_item! hid i (if (> acc 0.0) acc 0.0))
              (set! i (+ i 1))
            })
          (set! c 0)
          (while (< c d)
            {
              (set! acc 0.0)
              (set! wb (* c h))
              (set! i 0)
              (while (< i h)
                {
                  (set! acc (+ acc (* (get_item w2 (+ wb i))
                                      (get_item hid i))))
                  (set! i (+ i 1))
                })
              (set_item! x (+ base c) (+ (get_item x (+ base c)) acc))
              (set! c (+ c 1))
            })
          (if (== (mod2 t step_t) 0)
              (report_progress stage
                (+ pbase (* pspan (+ 0.25 (* 0.75 (/ (* 1.0 t) (* 1.0 T))))))
                (lv_step_detail label "前馈" t T))
              #f)
          (set! t (+ t 1))
        })
      #t
    }))

(define dot_at
  (lambda (a ab b bb n)
    (define s 0.0)
    (define i 0)
    (define ia ab)
    (define ib bb)
    (while (< i n)
      {
        (set! s (+ s (* (get_item a ia) (get_item b ib))))
        (set! ia (+ ia 1))
        (set! ib (+ ib 1))
        (set! i (+ i 1))
      })
    s))

(define lv_tanh
  (lambda (x)
    (if (> x 3.0) 1.0
        (if (< x -3.0) -1.0
            (* x (/ (+ 27.0 (* x x)) (+ 27.0 (* 9.0 (* x x)))))))))

(define lv_voice_ids '("lvdou" "whisper" "robot" "child" "uncle" "elf" "drama" "sleepy" "cold"))
(define lv_voice_names '("绿豆" "悄悄话" "机器人" "小朋友" "大叔" "小精灵" "戏精" "没睡醒" "冻僵了"))
;; (speed pitch range tract cord air shake)
(define lv_voice_tab '(
  (1.0 0.0 1.0 1.0 1.0 1.0 0.0)
  (0.95 0.0 1.0 1.0 0.0 1.0 0.0)
  (1.0 0.0 0.0 1.0 1.0 1.0 0.0)
  (1.0 6.5 1.0 1.2 1.0 1.3 0.0)
  (1.0 -10.0 1.0 0.84 1.0 1.0 0.0)
  (1.2 12.0 1.0 1.38 0.95 1.0 0.0)
  (0.95 1.0 2.0 1.0 1.0 1.0 0.0)
  (0.65 -4.0 0.45 0.95 1.0 2.2 0.0)
  (0.9 2.0 1.0 1.0 1.0 1.6 1.6)))

(define voice_ids (lambda () lv_voice_ids))
(define voice_names (lambda () lv_voice_names))
(define voice_params (lambda (i) (get_item lv_voice_tab i)))

;; ---- 主合成 ---------------------------------------------------------------
(define synth
  (lambda (reading voice)
    (define speed 1.0) (define v_pitch 0.0) (define v_range 1.0)
    (define v_tract 1.0) (define v_cord 1.0) (define v_air 1.0) (define v_shake 0.0)
    (define pr #f)
    (define ids (newl)) (define tones (newl)) (define brks (newl))
    (define L 0) (define T 0)
    (define i 0) (define j 0) (define k 0) (define t 0) (define c 0)
    (define d 0) (define dp 0) (define kk 0) (define n 0)
    (define x (newl)) (define tmpL (newl)) (define hid (newl))
    (define px (newl)) (define u (newl)) (define tm (newl))
    (define dur (newl)) (define lenv (newl))
    (define ix (newl)) (define pos (newl))
    (define lf0 (newl)) (define net (newl)) (define tract (newl))
    (define yv (newl)) (define env (newl))
    (define pcm (newl)) (define peaks (newl)) (define nbuf (newl))
    (define n_samp 0)
    (define prev_brk 4)
    (define base 0) (define s 0.0) (define e 0.0) (define acc 0.0)
    (define blk #f) (define dil 1)
    (define acc2 0.0) (define last 0) (define di 0)
    (define rel 0.0) (define edge 0) (define logn 0.0)
    (define mean 0.0) (define wob 0.0) (define midi 0.0)
    (define hh 0.0) (define hn 0)
    (define wt_prev (make_zeros 128 0.0))
    (define wt_cur (make_zeros 128 0.0))
    (define gp 0.0) (define gpi 0) (define gpfr 0.0)
    (define f_cur 0.0) (define f_nxt 0.0) (define f 0.0) (define df 0.0)
    (define ph 0.0) (define hnyq 0.0) (define nharm 0) (define norm_h 0.0)
    (define m 0) (define fh 0.0) (define uu 0.0) (define ui 0) (define uf 0.0)
    (define eh 0.0) (define amp 0.0) (define p_harm 0.0)
    (define stepw 0.0) (define sw 0.0) (define cw 0.0) (define s0 0.0) (define c0 0.0)
    (define cr 0.0) (define sr 0.0) (define ncr 0.0) (define iv 0)
    (define jj 0) (define ot 0) (define ph_frac 0.0) (define i0 0) (define i1 0) (define fr 0.0)
    (define vp 0.0) (define vc 0.0) (define hv 0.0) (define nsum 0.0)
    (define maxe 0.0) (define sumsq 0.0) (define cnt 0) (define rms 0.0)
    (define quiet 1.0) (define gg 1.0) (define vv 0.0) (define pkt 0.0)
    (define n_bins 96) (define bin 0) (define ps 0) (define pe 0) (define pv 0.0)
    (define phmod 0.0)
    {
      ;; ---- 参数 ----
      (if voice
          (begin
            (set! speed (get_item voice 0))
            (set! v_pitch (get_item voice 1))
            (set! v_range (get_item voice 2))
            (set! v_tract (get_item voice 3))
            (set! v_cord (get_item voice 4))
            (set! v_air (get_item voice 5))
            (set! v_shake (get_item voice 6)))
          #f)
      (if (<= speed 0.0) (set! speed 1.0) #f)
      (report_progress "解析拼音" 0.00 "绿豆拼音解析")
      (set! pr (lv_parse reading))
      (if (not pr)
          #f
          (begin
            (set! ids (get_item pr 0))
            (set! tones (get_item pr 1))
            (set! brks (get_item pr 2))
            (set! L (length ids))
            (report_progress "解析拼音" 0.02
              (String.concat "音素 " (String.atom_to_string L)))
            (set! d D) (set! dp DP) (set! kk KK)
            ;; ---- 音素编码 ----
            (set! x (make_zeros (* L d) 0.0))
            (set! tmpL (make_zeros (* L d) 0.0))
            (set! hid (make_zeros (max2 (* 2 dp) H) 0.0))
            (report_progress "音素编码" 0.02 "嵌入读音/声调/边界")
            (set! i 0)
            (while (< i L)
              (begin
                (set! prev_brk (if (== i 0) 4 (get_item brks (- i 1))))
                (set! base (* i d))
                (set! c 0)
                (while (< c d)
                  (begin
                    (set! s (+ (+ (get_item e_ph (+ (* (get_item ids i) d) c))
                                  (get_item e_tone (+ (* (get_item tones i) d) c)))
                                (+ (get_item e_brk (+ (* (get_item brks i) d) c))
                                   (get_item e_prev (+ (* prev_brk d) c)))))
                    (set_item! x (+ base c) s)
                    (set! c (+ c 1))))
                (set! i (+ i 1))))
            (report_progress "音素编码" 0.04 "编码网络")
            (set! i 0)
            (while (< i ENC)
              (begin
                (set! blk (get_item blks i))
                (set! dil (+ 1 (mod2 i 3)))
                (lv_run_block blk x L d H KE dil tmpL hid "绿豆编码"
                  (+ 0.04 (* 0.06 (/ (* 1.0 i) (* 1.0 ENC))))
                  (/ 0.06 (* 1.0 ENC))
                  (String.concat "层 "
                    (String.concat (String.atom_to_string (+ i 1))
                      (String.concat "/" (String.atom_to_string ENC)))))
                (set! i (+ i 1))))
            (report_progress "音素编码" 0.10 "编码完成")
            ;; ---- 时长 ----
            (report_progress "时长预测" 0.10 "计算音素时长")
            (set! lenv (make_zeros L 0.0))
            (set! dur (make_zeros L 0.0))
            (set! i 0)
            (while (< i L)
              (begin
                (set! s (+ (dot_at dur_w 0 x (* i d) d) (get_item dur_b 0)))
                (set_item! lenv i (- (Math.exp s) 1.0))
                (set! i (+ i 1))))
            (set! s 0.0) (set! last 0)
            (set! i 0)
            (while (< i L)
              (begin
                (set! s (/ (get_item lenv i) speed))
                (if (< s 1.0) (set! s 1.0) #f)
                (set! acc (+ acc s))
                (set! di (- (rndint acc) last))
                (set! last (rndint acc))
                (set_item! dur i di)
                (set! i (+ i 1))))
            (set! T 0)
            (set! i 0)
            (while (< i L)
              (begin
                (if (< (get_item dur i) 1) (set_item! dur i 1) #f)
                (set! T (+ T (Math.floor (get_item dur i))))
                (set! i (+ i 1))))
            (report_progress "时长预测" 0.14
              (String.concat "总帧数 " (String.atom_to_string T)))
            ;; ---- 基频 ----
            (report_progress "基频预测" 0.14 "展开音素位置")
            (set! ix (make_zeros T 0))
            (set! pos (make_zeros (* T 5) 0.0))
            (set! t 0)
            (set! i 0)
            (while (< i L)
              (begin
                (set! n (Math.floor (get_item dur i)))
                (if (< n 1) (set! n 1) #f)
                (set! logn (* (Math.log (+ 1.0 n)) 0.25))
                (set! j 0)
                (while (< j n)
                  (begin
                    (set! edge (min2 j (- (- n 1) j)))
                    (if (> edge 8) (set! edge 8) #f)
                    (set! rel (/ (+ j 0.5) (* 1.0 n)))
                    (set_item! ix t i)
                    (set_item! pos (+ (* t 5) 0) rel)
                    (set_item! pos (+ (* t 5) 1) (- 1.0 rel))
                    (set_item! pos (+ (* t 5) 2) logn)
                    (set_item! pos (+ (* t 5) 3) (/ edge 8.0))
                    (set! j (+ j 1))
                    (set! t (+ t 1))))
                (set! i (+ i 1))))
            ;; p_in 投影按音素算一次，再按 ix 取用（等价于逐帧卷积）
            (set! px (make_zeros (* L dp) 0.0))
            (set! i 0)
            (while (< i L)
              (begin
                (set! k 0)
                (while (< k dp)
                  (begin
                    (set_item! px (+ (* i dp) k)
                      (dot_at p_in (* k d) x (* i d) d))
                    (set! k (+ k 1))))
                (set! i (+ i 1))))
            (set! u (make_zeros (* T dp) 0.0))
            (set! t 0)
            (while (< t T)
              (begin
                (set! k 0)
                (while (< k dp)
                  (begin
                    (set! s (+ (get_item px (+ (* (get_item ix t) dp) k))
                               (dot_at p_pos (* k 4) pos (* t 5) 4)))
                    (set_item! u (+ (* t dp) k) s)
                    (set! k (+ k 1))))
                (set! t (+ t 1))))
            (set! tm (make_zeros (* T dp) 0.0))
            (report_progress "基频预测" 0.18 "基频网络")
            (set! i 0)
            (while (< i PIT)
              (begin
                (set! blk (get_item blks (+ ENC i)))
                (set! dil (if (== (mod2 i 3) 0) 1 (if (== (mod2 i 3) 1) 2 4)))
                (lv_run_block blk u T dp (* 2 dp) KD dil tm hid "绿豆基频"
                  (+ 0.18 (* 0.10 (/ (* 1.0 i) (* 1.0 PIT))))
                  (/ 0.10 (* 1.0 PIT))
                  (String.concat "层 "
                    (String.concat (String.atom_to_string (+ i 1))
                      (String.concat "/" (String.atom_to_string PIT)))))
                (set! i (+ i 1))))
            (set! lf0 (make_zeros T 0.0))
            (set! net (make_zeros T 0.0))
            (set! tract (make_zeros T 0.0))
            (set! t 0)
            (while (< t T)
              (begin
                (set! s (+ (dot_at p_out 0 u (* t dp) dp) (get_item p_b 0)))
                (set_item! lf0 t s)
                (set_item! net t s)
                (set_item! tract t 1.0)
                (set! t (+ t 1))))
            ;; 变声调音（围绕均值调 pitch/range；net 保持原样给音色网络）
            (if (or (not (== v_pitch 0.0))
                    (or (not (== v_range 1.0))
                        (or (not (== v_tract 1.0)) (not (== v_shake 0.0)))))
                (begin
                  (set! mean 0.0)
                  (set! t 0)
                  (while (< t T) { (set! mean (+ mean (get_item lf0 t))) (set! t (+ t 1)) })
                  (set! mean (/ mean (* 1.0 T)))
                  (set! t 0)
                  (while (< t T)
                    (begin
                      (set! wob (* v_shake
                        (+ (Math.sin (* (* (* t (/ 1.0 93.75)) TWO_PI) 8.5))
                           (* 0.4 (Math.sin (* (* (* t (/ 1.0 93.75)) TWO_PI) 13.1))))))
                      (set! s (+ mean
                                 (+ (* (- (get_item lf0 t) mean) v_range)
                                    (* (+ v_pitch wob) SEMI))))
                      (set_item! lf0 t (clamp s F0_LO F0_HI))
                      (set_item! tract t v_tract)
                      (set! t (+ t 1))))))
            (report_progress "基频预测" 0.31 "基频轮廓完成")
            ;; ---- 解码 ----
            (report_progress "神经解码" 0.31 "输入层融合音高/位置")
            (set! yv (make_zeros (* T d) 0.0))
            (set! tm (make_zeros (* T d) 0.0))
            (set! t 0)
            (while (< t T)
              (begin
                (set_item! pos (+ (* t 5) 4) (* (get_item net t) 2.0))
                (set! base (* t d))
                (set! k 0)
                (while (< k d)
                  (begin
                    (set! s (+ (get_item x (+ (* (get_item ix t) d) k))
                               (dot_at d_pos (* k 5) pos (* t 5) 5)))
                    (set_item! yv (+ base k) s)
                    (set! k (+ k 1))))
                (set! t (+ t 1))))
            (set! i 0)
            (while (< i DEC)
              (begin
                (set! blk (get_item blks (+ (+ ENC PIT) i)))
                (set! dil (if (== (mod2 i 3) 0) 1 (if (== (mod2 i 3) 1) 2 4)))
                (lv_run_block blk yv T d H KD dil tm hid "绿豆解码"
                  (+ 0.35 (* 0.37 (/ (* 1.0 i) (* 1.0 DEC))))
                  (/ 0.37 (* 1.0 DEC))
                  (String.concat "层 "
                    (String.concat (String.atom_to_string (+ i 1))
                      (String.concat "/" (String.atom_to_string DEC)))))
                (set! i (+ i 1))))
            (report_progress "神经解码" 0.72 "解码完成")
            ;; ---- 频谱包络 ----
            (report_progress "频谱预测" 0.72 "输出 64 谐波 + 24 噪声带")
            (set! env (make_zeros (* T kk) 0.0))
            (set! t 0)
            (while (< t T)
              (begin
                (set! base (* t d))
                (set! k 0)
                (while (< k kk)
                  (begin
                    (set_item! env (+ (* t kk) k)
                      (+ (dot_at out_w (* k d) yv base d) (get_item out_b k)))
                    (set! k (+ k 1))))
                (set! t (+ t 1))))
            (report_progress "频谱预测" 0.78 "包络完成")
            ;; ---- 声码器（谐波波表 + 256 点随机谱噪声）----
            (report_progress "声码器合成" 0.78 "初始化")
            (if (not NZ_READY) (nz_init) #f)
            (set! NZ_SEED 1193046)
            (set! nbuf (nz_render env T))
            (set! n_samp (* T HOP))
            (set! pcm (newl))
            (set! k 0)
            (while (< k 128) { (set_item! wt_prev k 0.0) (set_item! wt_cur k 0.0) (set! k (+ k 1)) })
            (set! ph 0.0)
            (set! t 0)
            (while (< t T)
              (begin
                (report_progress "声码器合成"
                  (+ 0.84 (* 0.11 (/ (* 1.0 t) (* 1.0 T))))
                  (String.concat "帧 "
                    (String.concat (String.atom_to_string (+ t 1))
                      (String.concat "/" (String.atom_to_string T)))))
                (set! f_cur (* 220.0 (Math.exp (get_item lf0 t))))
                (set! f_nxt (if (< (+ t 1) T)
                                (* 220.0 (Math.exp (get_item lf0 (+ t 1))))
                                f_cur))
                (set! f_cur (clamp f_cur 50.0 1100.0))
                (set! f_nxt (clamp f_nxt 50.0 1100.0))
                (set! hnyq (* 0.48 (/ SR_F f_cur)))
                (if (< hnyq 1.0) (set! hnyq 1.0) #f)
                (set! nharm (Math.floor hnyq))
                (if (> nharm 48) (set! nharm 48) #f)
                (set! norm_h (Math.sqrt (* 2.0 (/ 1.0 hnyq))))
                (set! k 0)
                (while (< k 128) { (set_item! wt_cur k 0.0) (set! k (+ k 1)) })
                (set! base (* t kk))
                (set! m 1)
                (while (<= m nharm)
                  (begin
                    (set! fh (* f_cur m))
                    ;; 谐波包络插值（KH 带）
                    (set! uu (* (/ (Math.log (+ 1.0 (/ fh 700.0))) LV_MEL_DEN)
                                 (* 1.0 (- KH 1))))
                    (if (< uu 0.0) (set! uu 0.0) #f)
                    (if (> uu (* 1.0 (- KH 1))) (set! uu (* 1.0 (- KH 1))) #f)
                    (set! ui (Math.floor uu))
                    (if (>= ui (- KH 1)) (set! ui (- KH 2)) #f)
                    (set! uf (- uu ui))
                    (set! eh (+ (* (get_item env (+ base ui)) (- 1.0 uf))
                                (* (get_item env (+ base (+ ui 1))) uf)))
                    (set! eh (clamp eh -14.0 6.0))
                    (set! amp (* (* norm_h (Math.exp eh)) 1.0))
                    ;; 谐波相位（学习到的声门相位谱）
                    (set! gp (* fh (/ 1024.0 SR_F)))
                    (if (> gp 511.0) (set! gp 511.0) #f)
                    (set! gpi (Math.floor gp))
                    (set! gpfr (- gp gpi))
                    (set! gp (+ (* (get_item LV_GP gpi) (- 1.0 gpfr))
                                (* (get_item LV_GP (+ gpi 1)) gpfr)))
                    (set! stepw (* (/ TWO_PI 128.0) m))
                    (set! sw (Math.sin stepw))
                    (set! cw (Math.cos stepw))
                    (set! s0 (Math.sin gp))
                    (set! c0 (Math.cos gp))
                    (set! cr c0)
                    (set! sr s0)
                    (set! iv 0)
                    (while (< iv 128)
                      (begin
                        (set_item! wt_cur iv (+ (get_item wt_cur iv) (* amp cr)))
                        (set! ncr (- (* cr cw) (* sr sw)))
                        (set! sr (+ (* cr sw) (* sr cw)))
                        (set! cr ncr)
                        (set! iv (+ iv 1))))
                    (set! m (+ m 1))))
                (if (== t 0)
                    (begin
                      (set! k 0)
                      (while (< k 128) { (set_item! wt_prev k (get_item wt_cur k)) (set! k (+ k 1)) }))
                    #f)
                (set! f f_cur)
                (set! df (/ (- f_nxt f_cur) (* 1.0 HOP)))
                (set! ot (* t HOP))
                (set! j 0)
                (while (< j HOP)
                  (begin
                    (set! ph (+ ph (* f INV_SR)))
                    (if (>= ph 1.0) (set! ph (- ph 1.0)) #f)
                    (set! ph_frac (* ph 128.0))
                    (set! i0 (Math.floor ph_frac))
                    (set! i0 (mod2 i0 128))
                    (set! i1 (+ i0 1))
                    (if (>= i1 128) (set! i1 0) #f)
                    (set! fr (- ph_frac (Math.floor ph_frac)))
                    (set! vp (+ (get_item wt_prev i0)
                                (* (- (get_item wt_prev i1) (get_item wt_prev i0)) fr)))
                    (set! vc (+ (get_item wt_cur i0)
                                (* (- (get_item wt_cur i1) (get_item wt_cur i0)) fr)))
                    (set! hv (+ vp (* (- vc vp) (/ (* 1.0 j) (* 1.0 HOP)))))
                    (set! phmod (+ 1.0 (* N_DEPTH (Math.cos (+ (* TWO_PI ph) N_OFF)))))
                    (set! nsum (* (get_item nbuf (+ ot j)) phmod))
                    (push pcm (+ (* hv v_cord) (* nsum v_air)))
                    (set! f (+ f df))
                    (set! j (+ j 1))))
                (set! k 0)
                (while (< k 128) { (set_item! wt_prev k (get_item wt_cur k)) (set! k (+ k 1)) })
                (set! t (+ t 1))
              ))
            (report_progress "声码器合成" 0.95 "声码器完成")
            ;; ---- mixdown：按原版逐帧 RMS 归一 + tanh 限幅 ----
            (report_progress "响度归一" 0.95 "逐帧 RMS 归一")
            (set! maxe 0.0)
            (set! ot 0)
            (while (< ot n_samp)
              (begin
                (set! sumsq 0.0)
                (set! j 0)
                (while (< j HOP)
                  (begin
                    (set! vv (get_item pcm (+ ot j)))
                    (set! sumsq (+ sumsq (* vv vv)))
                    (set! j (+ j 1))))
                (set! sumsq (/ sumsq (* 1.0 HOP)))
                (if (> sumsq maxe) (set! maxe sumsq) #f)
                (set! ot (+ ot HOP))
              ))
            (set! cnt 0)
            (set! sumsq 0.0)
            (set! ot 0)
            (while (< ot n_samp)
              (begin
                (set! s 0.0)
                (set! j 0)
                (while (< j HOP)
                  (begin
                    (set! vv (get_item pcm (+ ot j)))
                    (set! s (+ s (* vv vv)))
                    (set! j (+ j 1))))
                (set! s (/ s (* 1.0 HOP)))
                (if (> s (* maxe 0.01))
                    (begin (set! sumsq (+ sumsq s)) (set! cnt (+ cnt 1)))
                    #f)
                (set! ot (+ ot HOP))
              ))
            (if (> cnt 0) (set! rms (Math.sqrt (/ sumsq (* 1.0 cnt)))) (set! rms 0.0))
            (set! quiet (+ 0.6 (* 0.4 (min2 1.0 v_cord))))
            (if (> rms 1e-5) (set! gg (/ (* 0.17 quiet) rms)) (set! gg 0.0))
            (set! j 0)
            (set! pkt 0.0)
            (while (< j n_samp)
              (begin
                (set! vv (lv_tanh (* (get_item pcm j) gg)))
                (set_item! pcm j vv)
                (set! pkt (max2 pkt (if (< vv 0.0) (- 0.0 vv) vv)))
                (set! j (+ j 1))))
            (report_progress "响度归一" 1.00 "生成波形包络")
            ;; ---- 波形峰值包络（96 桶，UI 用）----
            (set! bin 0)
            (while (< bin n_bins)
              (begin
                (set! ps (Math.floor (/ (* bin n_samp) (* 1.0 n_bins))))
                (set! pe (Math.floor (/ (* (+ bin 1) n_samp) (* 1.0 n_bins))))
                (if (< pe ps) (set! pe ps) #f)
                (set! pv 0.0)
                (set! j ps)
                (while (< j pe)
                  (begin
                    (set! hv (get_item pcm j))
                    (if (< hv 0.0) (set! hv (- 0.0 hv)) #f)
                    (if (> hv pv) (set! pv hv) #f)
                    (set! j (+ j 1))))
                (push peaks pv)
                (set! bin (+ bin 1))))
            (report_progress "完成" 1.00 "PCM 生成完毕")
            (cons pcm (cons n_samp (cons peaks (newl))))
          ))}))

