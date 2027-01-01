;; ============================================================================
;; zhima_g2p.scm —— 芝麻 TTS 的中文 G2P（汉字/数字/英文缩写 → 带调拼音）
;; 来源 / upstream: https://github.com/di404/lvdou-tts
;;
;; 纯 Scheme 实现，对应 zhima-tts 的 zhima_g2p.cpp（ZG2U 模型）与
;; zhima_tts.cpp 的 pinyin_to_ids_tones() 前端：
;;   · 数据表 app/zhima/g2p.txt 是 models/zhima-g2p-10kb.zg2u 离线解出的
;;     （3800 个汉字主读音 + 1100/300 条上下文多音字覆写 + 4882 条读音索引）；
;;     本模块负责查表、上下文哈希、数字/英文/标点归一化、变调等全部逻辑。
;;   · 接口：
;;       (ZG.load_text txt)   读入 g2p.txt 全文建索引表；返回 #t/#f
;;       (ZG.convert text)    文本 → 带调拼音串（失败返回 ""）
;;       (ZG.needs_g2p s)     是否含汉字 / '%' / 大写字母（#t/#f）
;;       (ZG.pinyin_text s)   带调拼音文本 → #f 或 (ids tones) 两元表
;;
;; 解释器约束（manual.md）：算术/比较恒二参数；没有 let/list/map/append；
;;   define 只写在 lambda 体顶层；'() 用 (cdr '(0)) 现造；0 是真值（布尔用 #t/#f）；
;;   cond 每个子句只接受一个表达式；花括号与圆括号各自配对。
;; ============================================================================

(native Math)
(native String)
(native Table)

(import PT "app/lib/zhima_pinyin_table.scm")

(define newl (lambda () (cdr '(0))))
(define mk2 (lambda (a b) (cons a (cons b (newl)))))
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define mod2 (lambda (x m) (- x (* (Math.floor (/ x m)) m))))

(define SYMS '("b" "p" "m" "f" "d" "t" "n" "l" "g" "k" "h" "j" "q" "x"
               "zh" "ch" "sh" "r" "z" "c" "s"
               "a" "o" "e" "i" "u" "v" "er" "ix" "iy"
               "ai" "ei" "ao" "ou" "ia" "ie" "ua" "uo" "ve"
               "iao" "iou" "uai" "uei"
               "an" "en" "in" "vn" "ian" "uan" "van" "uen"
               "ang" "eng" "ing" "ong" "iang" "uang" "iong" "ueng"))

(define ID_BOS 1)
(define ID_EOS 2)
(define ID_SP 3)
(define ID_PAU 5)
(define ID_Q 6)
(define ID_EX 7)

(define find_sym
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

(define is_final_id (lambda (id) (and (>= id 29) (< id 67))))

;; ---- 模型数据表 -----------------------------------------------------------
(define ready #f)
(define n_k 0)
(define n_ov2 0)
(define n_ov3 0)
(define n_ent 0)
(define cps (newl))
(define ov2_keys (newl))
(define ov3_keys (newl))
(define ov3_vals (newl))
(define k_nc (newl))
(define k_off (newl))
(define k_py (newl))
(define k_tone (newl))
(define cp_tbl #f)
(define ov2_tbl #f)
(define ov3_tbl #f)

(define parse_nums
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
           {
             (set! start i)
             (while (and (< i n)
                         (> (String.charCodeAt i txt) 32)
                         (not (== (String.charCodeAt i txt) 35)))
               (set! i (+ i 1)))
             (set! v (String.parseNumber (String.slice txt start i)))
             (if (number? v) (push out v) #f)
           }))
      })
    out))

(define take_n
  (lambda (v pos n)
    (define out (newl))
    (define i 0)
    (while (< i n)
      {
        (push out (get_item v (+ pos i)))
        (set! i (+ i 1))
      })
    out))

(define load_text
  (lambda (txt)
    (define v (newl))
    (define c 0)
    (define i 0)
    (define acc 0)
    {
      (set! ready #f)
      (if (or (null? txt) (undefined? txt))
          #f
          (begin
            (set! v (parse_nums txt))
            (if (< (length v) 6)
                #f
                (begin
                  (set! n_k (get_item v 0))
                  (set! n_ov2 (get_item v 1))
                  (set! n_ov3 (get_item v 2))
                  (set! n_ent (get_item v 3))
                  (set! c 6)
                  (set! cps (take_n v c n_k)) (set! c (+ c n_k))
                  (set! ov2_keys (take_n v c n_ov2)) (set! c (+ c n_ov2))
                  (set! ov3_keys (take_n v c n_ov3)) (set! c (+ c n_ov3))
                  (set! ov3_vals (take_n v c n_ov3)) (set! c (+ c n_ov3))
                  (set! k_nc (take_n v c n_k)) (set! c (+ c n_k))
                  (set! k_py (take_n v c n_ent)) (set! c (+ c n_ent))
                  (set! k_tone (take_n v c n_ent)) (set! c (+ c n_ent))
                  (set! cp_tbl (Table.make))
                  (set! i 0)
                  (while (< i n_k)
                    {
                      (Table.set cp_tbl (String.fromCharCode (get_item cps i)) i)
                      (set! i (+ i 1))
                    })
                  (set! ov2_tbl (Table.make))
                  (set! i 0)
                  (while (< i n_ov2)
                    {
                      (Table.set ov2_tbl (String.atom_to_string (get_item ov2_keys i)) 1)
                      (set! i (+ i 1))
                    })
                  (set! ov3_tbl (Table.make))
                  (set! i 0)
                  (while (< i n_ov3)
                    {
                      (Table.set ov3_tbl (String.atom_to_string (get_item ov3_keys i)) (get_item ov3_vals i))
                      (set! i (+ i 1))
                    })
                  (set! k_off (newl))
                  (set! acc 0)
                  (set! i 0)
                  (while (< i n_k)
                    {
                      (push k_off acc)
                      (set! acc (+ acc (get_item k_nc i)))
                      (set! i (+ i 1))
                    })
                  (set! ready #t)
                  #t
                ))
          ))
    }))

;; ---- 64 位上下文哈希（SplitMix64，用 8 个小字节 limb 模拟）----------------
(define C1 '(21 124 74 127 185 121 55 158))
(define C2 '(185 229 228 28 109 71 88 191))
(define C3 '(235 17 49 19 187 73 208 148))
(define C4 '(149 10 34 39 183 193 124 81))

(define u64_small
  (lambda (x)
    (define a (newl))
    (define i 0)
    (while (< i 8)
      {
        (push a (mod2 x 256))
        (set! x (Math.floor (/ x 256)))
        (set! i (+ i 1))
      })
    a))

(define u64_add
  (lambda (a b)
    (define r (newl))
    (define i 0)
    (define s 0)
    (define carry 0)
    (while (< i 8)
      {
        (set! s (+ (+ (get_item a i) (get_item b i)) carry))
        (if (>= s 256)
            { (set! s (- s 256)) (set! carry 1) }
            (set! carry 0))
        (push r s)
        (set! i (+ i 1))
      })
    r))

(define XT (quote (0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 1 0 3 2 5 4 7 6 9 8 11 10 13 12 15 14 2 3 0 1 6 7 4 5 10 11 8 9 14 15 12 13 3 2 1 0 7 6 5 4 11 10 9 8 15 14 13 12 4 5 6 7 0 1 2 3 12 13 14 15 8 9 10 11 5 4 7 6 1 0 3 2 13 12 15 14 9 8 11 10 6 7 4 5 2 3 0 1 14 15 12 13 10 11 8 9 7 6 5 4 3 2 1 0 15 14 13 12 11 10 9 8 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 9 8 11 10 13 12 15 14 1 0 3 2 5 4 7 6 10 11 8 9 14 15 12 13 2 3 0 1 6 7 4 5 11 10 9 8 15 14 13 12 3 2 1 0 7 6 5 4 12 13 14 15 8 9 10 11 4 5 6 7 0 1 2 3 13 12 15 14 9 8 11 10 5 4 7 6 1 0 3 2 14 15 12 13 10 11 8 9 6 7 4 5 2 3 0 1 15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0)))

(define nib_xor (lambda (a b) (get_item XT (+ (* 16 a) b))))

(define byte_xor
  (lambda (a b)
    (define ah (Math.floor (/ a 16)))
    (define al (- a (* 16 ah)))
    (define bh (Math.floor (/ b 16)))
    (define bl (- b (* 16 bh)))
    (+ (nib_xor al bl) (* 16 (nib_xor ah bh)))))

(define u64_xor
  (lambda (a b)
    (define r (newl))
    (define i 0)
    (while (< i 8)
      {
        (push r (byte_xor (get_item a i) (get_item b i)))
        (set! i (+ i 1))
      })
    r))

(define u64_mul
  (lambda (a b)
    (define t (newl))
    (define r (newl))
    (define i 0)
    (define j 0)
    (define k 0)
    (define v 0)
    (define carry 0)
    (while (< i 16) { (push t 0) (set! i (+ i 1)) })
    (set! i 0)
    (while (< i 8)
      {
        (set! carry 0)
        (set! j 0)
        (while (< j 8)
          {
            (set! k (+ i j))
            (set! v (+ (+ (get_item t k) (* (get_item a i) (get_item b j))) carry))
            (set_item! t k (mod2 v 256))
            (set! carry (Math.floor (/ v 256)))
            (set! j (+ j 1))
          })
        (set! k (+ i 8))
        (while (and (< k 16) (> carry 0))
          {
            (set! v (+ (get_item t k) carry))
            (set_item! t k (mod2 v 256))
            (set! carry (Math.floor (/ v 256)))
            (set! k (+ k 1))
          })
        (set! i (+ i 1))
      })
    (set! i 0)
    (while (< i 8)
      {
        (push r (get_item t i))
        (set! i (+ i 1))
      })
    r))

(define u64_shr
  (lambda (a s)
    (define r (newl))
    (define bs (Math.floor (/ s 8)))
    (define rb (- s (* bs 8)))
    (define i 0)
    (define idx 0)
    (define v 0)
    (define lo 0)
    (define hi 0)
    (define p 1)
    (define k 0)
    (while (< k rb) { (set! p (* p 2)) (set! k (+ k 1)) })
    (while (< i 8)
      {
        (set! idx (+ i bs))
        (if (< idx 8)
            (begin
              (set! v (get_item a idx))
              (if (> rb 0)
                  (begin
                    (set! lo (Math.floor (/ v p)))
                    (if (< (+ idx 1) 8)
                        (begin
                          (set! hi (mod2 (get_item a (+ idx 1)) p))
                          (set! lo (+ lo (* hi (/ 256.0 p)))))
                        #f)
                    (set! v lo))
                  #f))
            (set! v 0))
        (push r v)
        (set! i (+ i 1))
      })
    r))

(define ctx_hash16
  (lambda (tag cp_p cp_c cp_n)
    (define h (newl))
    (define t (newl))
    {
      (set! h (u64_small tag))
      (set! h (u64_mul h C1))
      (set! t (u64_mul (u64_small (+ cp_p 1)) C2))
      (set! h (u64_add h t))
      (set! t (u64_mul (u64_small (+ cp_c 1)) C3))
      (set! h (u64_add h t))
      (set! t (u64_mul (u64_small (+ cp_n 1)) C4))
      (set! h (u64_add h t))
      (set! h (u64_xor h (u64_shr h 30)))
      (set! h (u64_mul h C2))
      (set! h (u64_xor h (u64_shr h 27)))
      (set! h (u64_mul h C3))
      (set! h (u64_xor h (u64_shr h 31)))
      (+ (get_item h 0) (* (get_item h 1) 256))
    }))

;; ---- 文本工具 -------------------------------------------------------------
(define is_digit_cp (lambda (c) (and (>= c 48) (<= c 57))))
(define is_alpha_cp
  (lambda (c) (or (and (>= c 65) (<= c 90)) (and (>= c 97) (<= c 122)))))
(define is_upper_cp (lambda (c) (and (>= c 65) (<= c 90))))
(define is_hanzi_cp (lambda (c) (and (>= c 19968) (<= c 40959))))

;; ---- 拼音音节切分（对应 C++ split_pinyin_syl）------------------------------
(define ZMAPS '(
  ("yi" "i") ("yin" "in") ("ying" "ing")
  ("ya" "ia") ("yo" "uo") ("ye" "ie") ("yai" "ai")
  ("yao" "iao") ("you" "iou") ("yan" "ian") ("yang" "iang") ("yong" "iong")
  ("wu" "u") ("wa" "ua") ("wo" "uo") ("wai" "uai") ("wei" "uei")
  ("wan" "uan") ("wen" "uen") ("wang" "uang") ("weng" "ueng")
  ("yu" "v") ("yue" "ve") ("yuan" "van") ("yun" "vn")
  ("ng" "eng") ("hng" "eng") ("m" "en") ("n" "en") ("hm" "en")))

(define split_syl
  (lambda (raw)
    (define s "")
    (define n 0)
    (define i 0)
    (define c 0)
    (define k 0)
    (define init_id -1)
    (define fin_id -1)
    (define fin "")
    (define fb "")
    (define c0 0)
    (define I1 "bpmfdtnlgkhjqxrzcs")
    (define got #f)
    (define tmp "")
    (define fl 0)
    {
      (set! n (String.length raw))
      (set! i 0)
      (while (< i n)
        {
          (set! c (String.charCodeAt i raw))
          (if (and (>= c 65) (<= c 90)) (set! c (+ c 32)) #f)
          (if (and (== c 58) (> (String.length s) 0)
                   (== (String.charCodeAt (- (String.length s) 1) s) 117))
              (set! s (String.concat (String.slice s 0 (- (String.length s) 1)) "v"))
              (set! s (String.concat s (String.fromCharCode c))))
          (set! i (+ i 1))
        })
      (set! n (String.length s))
      (if (== n 0)
          #f
          (begin
            (set! k 0)
            (while (and (< k (length ZMAPS)) (not got))
              {
                (set! tmp (get_item (get_item ZMAPS k) 0))
                (if (String.equals s tmp)
                    { (set! fin_id (find_sym (get_item (get_item ZMAPS k) 1)))
                      (set! got #t) }
                    #f)
                (set! k (+ k 1))
              })
            (if got
                (if (>= fin_id 0) (mk2 -1 fin_id) #f)
                (begin
                  (set! fin s)
                  (set! c0 (String.charCodeAt 0 s))
                  (if (and (> n 2)
                           (== (String.charCodeAt 1 s) 104)
                           (or (== c0 122) (or (== c0 99) (== c0 115))))
                      { (set! init_id (if (== c0 122) 22 (if (== c0 99) 23 24)))
                        (set! fin (String.slice s 2 n)) }
                      (if (> n 1)
                          (begin
                            (set! k 0)
                            (set! got #f)
                            (while (and (< k (String.length I1)) (not got))
                              {
                                (if (== c0 (String.charCodeAt k I1))
                                    { (set! init_id (find_sym (String.fromCharCode c0)))
                                      (set! fin (String.slice s 1 n))
                                      (set! got #t) }
                                    #f)
                                (set! k (+ k 1))
                              }))
                          #f))
                  (set! fb fin)
                  (if (or (== init_id 19) (or (== init_id 20) (== init_id 21)))
                      (cond ((String.equals fb "u") (set! fb "v"))
                            ((String.equals fb "ue") (set! fb "ve"))
                            ((String.equals fb "uan") (set! fb "van"))
                            ((String.equals fb "un") (set! fb "vn"))
                            (else #f))
                      #f)
                  (cond
                    ((and (or (== init_id 26) (or (== init_id 27) (== init_id 28)))
                          (String.equals fb "i")) (set! fb "ix"))
                    ((and (or (== init_id 22) (or (== init_id 23) (or (== init_id 24) (== init_id 25))))
                          (String.equals fb "i")) (set! fb "iy"))
                    ((String.equals fb "iu") (set! fb "iou"))
                    ((String.equals fb "ui") (set! fb "uei"))
                    ((String.equals fb "un") (set! fb "uen"))
                    ((String.equals fb "ue") (set! fb "ve"))
                    ((String.equals fb "io") (set! fb "uo"))
                    ((String.equals fb "ng") (set! fb "eng"))
                    (else #f))
                  (set! fin_id (find_sym fb))
                  (if (and (>= fin_id 0) (is_final_id fin_id))
                      (mk2 init_id fin_id)
                      (begin
                        (set! fl (String.length fb))
                        (if (and (>= fl 2) (== (String.charCodeAt (- fl 1) fb) 114))
                            (begin
                              (set! fb (String.slice fb 0 (- fl 1)))
                              (cond
                                ((and (or (== init_id 26) (or (== init_id 27) (== init_id 28)))
                                      (String.equals fb "i")) (set! fb "ix"))
                                ((and (or (== init_id 22) (or (== init_id 23) (or (== init_id 24) (== init_id 25))))
                                      (String.equals fb "i")) (set! fb "iy"))
                                ((and (or (== init_id 19) (or (== init_id 20) (== init_id 21)))
                                      (String.equals fb "u")) (set! fb "v"))
                                ((String.equals fb "iu") (set! fb "iou"))
                                ((String.equals fb "ui") (set! fb "uei"))
                                ((String.equals fb "un") (set! fb "uen"))
                                (else #f))
                              (set! fin_id (find_sym fb))
                              (if (and (>= fin_id 0) (is_final_id fin_id))
                                  (mk2 init_id fin_id)
                                  #f))
                            #f)))))
          ))
    }))

;; ---- 拼音文本 → 音素 ids / tones（对应 pinyin_to_ids_tones）----------------
(define push_pau
  (lambda (ids tones)
    (if (> (length ids) 0)
        (begin
          (define last (get_item ids (- (length ids) 1)))
          (if (== last ID_SP)
              (set_item! ids (- (length ids) 1) ID_PAU)
              (if (and (not (== last ID_PAU)) (not (== last ID_BOS)))
                  { (push ids ID_PAU) (push tones 0) }
                  #f)))
        #f)))

(define push_sp
  (lambda (ids tones)
    (if (> (length ids) 0)
        (begin
          (define last (get_item ids (- (length ids) 1)))
          (if (and (not (== last ID_SP))
                   (and (not (== last ID_PAU)) (not (== last ID_BOS))))
              { (push ids ID_SP) (push tones 0) }
              #f))
        #f)))

(define flush_tok
  (lambda (tok ids tones)
    (define tl 0)
    (define tone 5)
    (define has_erhua #f)
    (define spr #f)
    (define iid -1)
    (define fid -1)
    (define f_full -1)
    (cond
      ((== (String.length tok) 0) #f)
      ((String.equals tok "/") (push_sp ids tones))
      ((String.equals tok "_") (push_pau ids tones))
      (else
       (begin
         (set! tl (String.length tok))
         (if (and (> tl 0)
                  (>= (String.charCodeAt (- tl 1) tok) 49)
                  (<= (String.charCodeAt (- tl 1) tok) 53))
             { (set! tone (- (String.charCodeAt (- tl 1) tok) 48))
               (set! tok (String.slice tok 0 (- tl 1)))
               (set! tl (- tl 1)) }
             #f)
         (set! spr (split_syl tok))
         (if spr
             (begin
               (set! iid (get_item spr 0))
               (set! fid (get_item spr 1))
               (if (and (>= tl 3)
                        (not (String.equals tok "er"))
                        (== (String.charCodeAt (- tl 1) tok) 114))
                   (begin
                     (set! f_full (find_sym tok))
                     (if (< f_full 0) (set! has_erhua #t) #f))
                   #f)
               (if (>= iid 0) { (push ids iid) (push tones tone) } #f)
               (push ids fid)
               (push tones tone)
               (if has_erhua { (push ids 35) (push tones 5) } #f))
             #f))))))

(define pinyin_text
  (lambda (input)
    (define ids (newl))
    (define tones (newl))
    (define fin_punct 0)
    (define len 0)
    (define i 0)
    (define c 0)
    (define tok "")
    (define n 0)
    (define done #f)
    (define nsp 0)
    (define npau 0)
    {
      (push ids ID_BOS)
      (push tones 0)
      (set! len (String.length input))
      (set! i (- len 1))
      (set! done #f)
      (while (and (>= i 0) (not done))
        {
          (set! c (String.charCodeAt i input))
          (cond
            ((or (== c 32) (or (== c 9) (or (== c 10) (== c 13)))) (set! i (- i 1)))
            ((== c 63) { (set! fin_punct ID_Q) (set! done #t) })
            ((== c 33) { (set! fin_punct ID_EX) (set! done #t) })
            ((== c 65311) { (set! fin_punct ID_Q) (set! done #t) })
            ((== c 65281) { (set! fin_punct ID_EX) (set! done #t) })
            (else (set! done #t)))
        })
      (set! n (String.length input))
      (set! i 0)
      (while (< i n)
        {
          (set! c (String.charCodeAt i input))
          (cond
            ((or (== c 252) (== c 220))
             (set! tok (String.concat tok "v")))
            ((< c 128)
             (cond
               ((or (== c 32) (or (== c 9) (or (== c 10) (or (== c 13) (or (== c 63) (== c 33))))))
                { (flush_tok tok ids tones) (set! tok "") })
               ((or (== c 44) (or (== c 46) (or (== c 59) (or (== c 58) (== c 95)))))
                { (flush_tok tok ids tones) (set! tok "") (push_pau ids tones) })
               ((== c 47)
                { (flush_tok tok ids tones) (set! tok "") (push_sp ids tones) })
               ((or (and (>= c 97) (<= c 122))
                    (or (and (>= c 65) (<= c 90))
                        (or (and (>= c 49) (<= c 53)) (== c 58))))
                (set! tok (String.concat tok (String.fromCharCode c))))
               (else #f)))
            (else
             (begin
               (flush_tok tok ids tones)
               (set! tok "")
               (if (or (== c 12289) (or (== c 65292) (or (== c 12290) (or (== c 65307) (== c 65306)))))
                   (push_pau ids tones)
                   #f))))
          (set! i (+ i 1))
        })
      (flush_tok tok ids tones)
      (set! nsp (length ids))
      (while (and (> (length ids) 1)
                  (or (== (get_item ids (- (length ids) 1)) ID_SP)
                      (== (get_item ids (- (length ids) 1)) ID_PAU)))
        { (pop ids) (pop tones) })
      (if (<= (length ids) 1)
          #f
          (begin
            (if (> fin_punct 0) { (push ids fin_punct) (push tones 0) } #f)
            (push ids ID_EOS)
            (push tones 0)
            (mk2 ids tones)))
      }))

;; ---- 音节表辅助 -----------------------------------------------------------
(define emit_syl
  (lambda (pys tons seps py tone)
    (push pys py)
    (push tons tone)
    (push seps 0)))

(define DIGIT_PY '("ling" "yi" "er" "san" "si" "wu" "liu" "qi" "ba" "jiu"))
(define DIGIT_T '(2 1 4 1 4 3 4 1 1 3))

(define emit_digit
  (lambda (d pys tons seps)
    (if (and (>= d 0) (<= d 9))
        (emit_syl pys tons seps (get_item DIGIT_PY d) (get_item DIGIT_T d))
        #f)))

(define emit_4
  (lambda (v lead_zero pys tons seps seg_start num_start)
    (define units '(1000 100 10 1))
    (define upy '("qian" "bai" "shi" ""))
    (define ut '(1 3 2 0))
    (define need_zero lead_zero)
    (define i 0)
    (define q 0)
    (define u 0)
    (while (< i 4)
      {
        (set! u (get_item units i))
        (set! q (Math.floor (/ v u)))
        (set! v (- v (* q u)))
        (if (> q 0)
            {
              (if need_zero { (emit_digit 0 pys tons seps) (set! need_zero #f) } #f)
              (if (and (== i 2) (== q 1) (not lead_zero) (== (length pys) num_start))
                  #f
                  (emit_digit q pys tons seps))
              (if (> (get_item ut i) 0)
                  (emit_syl pys tons seps (get_item upy i) (get_item ut i))
                  #f)
            }
            (set! need_zero (> (length pys) seg_start)))
        (set! i (+ i 1))
      })
    #t))

(define emit_int_mandarin
  (lambda (n pys tons seps)
    (define num_start (length pys))
    (define v n)
    (define seg_start 0)
    (if (== v 0)
        (emit_digit 0 pys tons seps)
        (begin
          (if (>= v 100000000)
              (begin
                (set! seg_start (length pys))
                (emit_4 (Math.floor (/ v 100000000)) #f pys tons seps seg_start num_start)
                (emit_syl pys tons seps "yi" 4)
                (set! v (mod2 v 100000000))
                (if (and (> v 0) (< v 10000000)) (emit_digit 0 pys tons seps) #f))
              #f)
          (if (>= v 10000)
              (begin
                (set! seg_start (length pys))
                (emit_4 (Math.floor (/ v 10000)) #f pys tons seps seg_start num_start)
                (emit_syl pys tons seps "wan" 4)
                (set! v (mod2 v 10000))
                (if (and (> v 0) (< v 1000)) (emit_digit 0 pys tons seps) #f))
              #f)
          (if (> v 0)
              (if (and (>= v 10) (<= v 19) (== (length pys) num_start))
                  {
                    (emit_syl pys tons seps "shi" 2)
                    (if (> v 10) (emit_digit (- v 10) pys tons seps) #f)
                  }
                  {
                    (set! seg_start (length pys))
                    (emit_4 v #f pys tons seps seg_start num_start)
                  })
              #f)))))

(define LMAPS '(
  ("A" "ei" 1 "" 0) ("B" "bi" 4 "" 0) ("C" "xi" 1 "" 0) ("D" "di" 4 "" 0)
  ("E" "yi" 4 "" 0) ("F" "ai" 4 "fu" 5) ("G" "ji" 4 "" 0) ("H" "ei" 1 "chi" 5)
  ("I" "ai" 4 "" 0) ("J" "zhei" 4 "" 0) ("K" "kei" 1 "" 0) ("L" "ai" 4 "er" 5)
  ("M" "ai" 4 "mu" 5) ("N" "en" 1 "" 0) ("O" "ou" 1 "" 0) ("P" "pi" 4 "" 0)
  ("Q" "qiu" 1 "" 0) ("R" "a" 4 "er" 5) ("S" "ai" 4 "si" 5) ("T" "ti" 4 "" 0)
  ("U" "you" 1 "" 0) ("V" "wei" 4 "" 0) ("W" "da" 4 "bu" 5) ("X" "ai" 4 "ke" 5)
  ("Y" "wai" 1 "" 0) ("Z" "zei" 4 "" 0)))

(define emit_letter
  (lambda (ch pys tons seps)
    (define c ch)
    (define idx 0)
    (define m #f)
    (if (and (>= c 97) (<= c 122)) (set! c (- c 32)) #f)
    (if (and (>= c 65) (<= c 90))
        (begin
          (set! idx (- c 65))
          (set! m (get_item LMAPS idx))
          (emit_syl pys tons seps (get_item m 1) (get_item m 2))
          (if (> (String.length (get_item m 3)) 0)
              (emit_syl pys tons seps (get_item m 3) (get_item m 4))
              #f))
        #f)))

(define ascii_match_ci
  (lambda (s i pat)
    (define k 0)
    (define ok #t)
    (define ln (length s))
    (define pl (String.length pat))
    (define c 0)
    (define p 0)
    (while (and ok (< k pl))
      {
        (if (>= (+ i k) ln)
            (set! ok #f)
            (begin
              (set! c (get_item s (+ i k)))
              (if (and (>= c 97) (<= c 122)) (set! c (- c 32)) #f)
              (set! p (String.charCodeAt k pat))
              (if (not (== c p)) (set! ok #f) #f)))
        (set! k (+ k 1))
      })
    (if ok
        (if (and (< (+ i k) ln) (is_alpha_cp (get_item s (+ i k))))
            #f
            #t)
        #f)))

(define emit_digit_cp
  (lambda (c pys tons seps) (emit_digit (- c 48) pys tons seps)))

(define emit_alpha_run
  (lambda (s i n pys tons seps)
    (define j i)
    (while (and (< j n) (is_alpha_cp (get_item s j)) (< (- j i) 8))
      {
        (emit_letter (get_item s j) pys tons seps)
        (set! j (+ j 1))
      })
    (while (and (< j n) (is_alpha_cp (get_item s j))) (set! j (+ j 1)))
    j))

(define emit_alpha_token
  (lambda (s i n pys tons seps)
    (cond
      ((ascii_match_ci s i "KB")
       { (emit_syl pys tons seps "kei" 1) (emit_syl pys tons seps "bi" 4) (+ i 2) })
      ((ascii_match_ci s i "MB")
       { (emit_syl pys tons seps "zhao" 4) (+ i 2) })
      ((ascii_match_ci s i "GB")
       { (emit_syl pys tons seps "ji" 4) (+ i 2) })
      ((ascii_match_ci s i "WASM")
       { (emit_syl pys tons seps "wa" 3) (emit_syl pys tons seps "sai" 4)
         (emit_syl pys tons seps "mu" 5) (+ i 4) })
      ((ascii_match_ci s i "TTS")
       { (emit_letter 84 pys tons seps) (emit_letter 84 pys tons seps)
         (emit_letter 83 pys tons seps) (+ i 3) })
      ((ascii_match_ci s i "AI")
       { (emit_letter 65 pys tons seps) (emit_letter 73 pys tons seps) (+ i 2) })
      ((ascii_match_ci s i "B")
       { (emit_syl pys tons seps "zi" 4) (emit_syl pys tons seps "jie" 2) (+ i 1) })
      ((ascii_match_ci s i "HZ")
       { (emit_syl pys tons seps "he" 4) (emit_syl pys tons seps "zi" 1) (+ i 2) })
      ((ascii_match_ci s i "ZHIMA")
       { (emit_syl pys tons seps "zhi" 1) (emit_syl pys tons seps "ma" 5) (+ i 5) })
      (else (emit_alpha_run s i n pys tons seps)))))

(define emit_number
  (lambda (s i n pys tons seps)
    (define j i)
    (define val 0.0)
    (define has_dot #f)
    (define is_year #f)
    (define pct #f)
    (define pct_pos 0)
    (define k 0)
    {
      (while (and (< j n) (is_digit_cp (get_item s j)))
        {
          (set! val (+ (* val 10) (- (get_item s j) 48)))
          (set! j (+ j 1))
        })
      (set! has_dot (and (< (+ j 1) n)
                         (== (get_item s j) 46)
                         (is_digit_cp (get_item s (+ j 1)))))
      (set! is_year (and (== (- j i) 4)
                         (not has_dot)
                         (< j n)
                         (== (get_item s j) 24180)))
      (if is_year
          {
            (set! k i)
            (while (< k j)
              { (emit_digit_cp (get_item s k) pys tons seps)
                (set! k (+ k 1)) })
          }
          {
            (set! pct_pos j)
            (if has_dot
                {
                  (set! pct_pos (+ j 1))
                  (while (and (< pct_pos n) (is_digit_cp (get_item s pct_pos)))
                    (set! pct_pos (+ pct_pos 1)))
                }
                #f)
            (set! pct (and (< pct_pos n) (== (get_item s pct_pos) 37)))
            (if pct
                {
                  (emit_syl pys tons seps "bai" 3)
                  (emit_syl pys tons seps "fen" 1)
                  (emit_syl pys tons seps "zhi" 1)
                }
                #f)
            (if (<= (- j i) 6)
                (emit_int_mandarin (Math.floor val) pys tons seps)
                {
                  (set! k i)
                  (while (< k j)
                    { (emit_digit_cp (get_item s k) pys tons seps)
                      (set! k (+ k 1)) })
                })
            (if has_dot
                {
                  (emit_syl pys tons seps "dian" 3)
                  (set! k (+ j 1))
                  (while (and (< k n) (is_digit_cp (get_item s k)))
                    { (emit_digit_cp (get_item s k) pys tons seps)
                      (set! k (+ k 1)) })
                  (set! j k)
                }
                #f)
            (if pct (set! j (+ pct_pos 1)) #f)
          })
      j
    }))

(define ov2_has
  (lambda (h)
    (not (undefined? (Table.get ov2_tbl (String.atom_to_string h))))))

(define lookup_ov2
  (lambda (h1 h2 h3)
    (cond
      ((ov2_has h1) 1)
      ((ov2_has h2) 1)
      ((ov2_has h3) 1)
      (else 0))))

(define ov3_get
  (lambda (h nc)
    (define v (Table.get ov3_tbl (String.atom_to_string h)))
    (if (and (not (undefined? v)) (< v nc)) v #f)))

(define lookup_ov3
  (lambda (h1 h2 h3 nc)
    (define v #f)
    {
      (set! v (ov3_get h1 nc))
      (if v v (set! v (ov3_get h2 nc)) #f)
      (if v v (set! v (ov3_get h3 nc)) #f)
      (if v v 0)
    }))

(define emit_hanzi
  (lambda (s i n c pys tons seps)
    (define ki (Table.get cp_tbl (String.fromCharCode c)))
    (define nc 0)
    (define chosen 0)
    (define cp_p 0)
    (define cp_n 0)
    (define h1 0)
    (define h2 0)
    (define h3 0)
    (define ent 0)
    (define py "")
    (define tone 0)
    (if (undefined? ki)
        #f
        (begin
          (set! nc (get_item k_nc ki))
          (set! chosen 0)
          (if (> nc 1)
              (begin
                (set! cp_p 0)
                (set! cp_n 0)
                (if (and (> i 0) (is_hanzi_cp (get_item s (- i 1))))
                    (set! cp_p (get_item s (- i 1)))
                    #f)
                (if (and (< (+ i 1) n) (is_hanzi_cp (get_item s (+ i 1))))
                    (set! cp_n (get_item s (+ i 1)))
                    #f)
                (set! h1 (ctx_hash16 3 cp_p c cp_n))
                (set! h2 (ctx_hash16 2 0 c cp_n))
                (set! h3 (ctx_hash16 1 cp_p c 0))
                (if (== nc 2)
                    (set! chosen (lookup_ov2 h1 h2 h3))
                    (set! chosen (lookup_ov3 h1 h2 h3 nc))))
              #f)
          (set! ent (+ (get_item k_off ki) chosen))
          (set! py (get_item PT.table (get_item k_py ent)))
          (set! tone (get_item k_tone ent))
          (emit_syl pys tons seps py tone)
          #t))))

(define run_model
  (lambda (text)
    (define s (newl))
    (define n 0)
    (define i 0)
    (define c 0)
    (define pys (newl))
    (define tons (newl))
    (define seps (newl))
    (define k 0)
    (define np 0)
    (define j 0)
    (define m 0)
    (define stop #f)
    (define py "")
    (define nt 0)
    (define sep0 0)
    (define out "")
    (define nexti 0)
    {
      (set! n (String.length text))
      (set! i 0)
      (while (< i n)
        {
          (set! c (String.charCodeAt i text))
          (cond
            ((and (>= c 65296) (<= c 65305)) (set! c (+ (- c 65296) 48)))
            ((and (>= c 65313) (<= c 65338)) (set! c (+ (- c 65313) 65)))
            ((and (>= c 65345) (<= c 65370)) (set! c (+ (- c 65345) 97)))
            (else #f))
          (push s c)
          (set! i (+ i 1))
        })
      (set! n (length s))
      (set! i 0)
      (while (< i n)
        {
          (set! c (get_item s i))
          (cond
            ((or (== c 12289) (or (== c 65292) (or (== c 44)
                 (or (== c 12290) (or (== c 46) (or (== c 65307)
                 (or (== c 59) (or (== c 65306) (== c 58)))))))))
             {
               (if (> (length pys) 0)
                   (if (== (get_item seps (- (length pys) 1)) 0)
                       (set_item! seps (- (length pys) 1) 1)
                       #f)
                   #f)
               (set! i (+ i 1))
             })
            ((or (== c 63) (== c 65311))
             {
               (if (> (length pys) 0) (set_item! seps (- (length pys) 1) 2) #f)
               (set! i (+ i 1))
             })
            ((or (== c 33) (== c 65281))
             {
               (if (> (length pys) 0) (set_item! seps (- (length pys) 1) 3) #f)
               (set! i (+ i 1))
             })
            ((or (== c 32) (or (== c 9) (or (== c 10) (or (== c 13) (== c 12288)))))
             (set! i (+ i 1)))
            ((is_digit_cp c)
             { (set! nexti (emit_number s i n pys tons seps))
               (set! i nexti) })
            ((is_alpha_cp c)
             { (set! nexti (emit_alpha_token s i n pys tons seps))
               (set! i nexti) })
            ((is_hanzi_cp c)
             { (emit_hanzi s i n c pys tons seps)
               (set! i (+ i 1)) })
            (else (set! i (+ i 1))))
        })
      (set! np (length pys))
      (if (== np 0)
          #f
          (begin
            ;; 一 / 不 / 芝麻 轻声变调
            (set! k 0)
            (while (< k np)
              {
                (set! sep0 (get_item seps k))
                (if (and (== sep0 0) (< (+ k 1) np))
                    (begin
                      (set! py (get_item pys k))
                      (set! nt (get_item tons (+ k 1)))
                      (cond
                        ((and (String.equals py "yi") (== (get_item tons k) 1))
                         (cond
                           ((and (> k 0) (String.equals (get_item pys (- k 1)) "di")) #f)
                           ((and (< (+ k 2) np)
                                 (String.equals (get_item pys (+ k 1)) "er")
                                 (String.equals (get_item pys (+ k 2)) "san")) #f)
                           ((and (> k 0)
                                 (String.equals (get_item pys (- k 1)) (get_item pys (+ k 1))))
                            (set_item! tons k 5))
                           ((== nt 4) (set_item! tons k 2))
                           ((and (>= nt 1) (<= nt 3)) (set_item! tons k 4))
                           (else #f)))
                        ((and (String.equals py "bu") (== (get_item tons k) 4))
                         (cond
                           ((and (> k 0)
                                 (String.equals (get_item pys (- k 1)) (get_item pys (+ k 1))))
                            (set_item! tons k 5))
                           ((== nt 4) (set_item! tons k 2))
                           (else #f)))
                        ((and (String.equals py "zhi")
                              (String.equals (get_item pys (+ k 1)) "ma"))
                         (set_item! tons (+ k 1) 5))
                        (else #f)))
                    #f)
                (set! k (+ k 1))
              })
            ;; 三声连读：连续 tone=3 变 2 2 ... 3
            (set! k 0)
            (while (< k np)
              {
                (set! j k)
                (set! stop #f)
                (while (and (< j np) (not stop))
                  {
                    (if (== (get_item tons j) 3)
                        {
                          (set! j (+ j 1))
                          (if (not (== (get_item seps (- j 1)) 0))
                              (set! stop #t)
                              #f)
                        }
                        (set! stop #t))
                  })
                (if (>= (- j k) 2)
                    {
                      (set! m k)
                      (while (< m (- j 1))
                        { (set_item! tons m 2) (set! m (+ m 1)) })
                    }
                    #f)
                (set! k (if (== j k) (+ k 1) j))
              })
            ;; 输出 "ni2 hao3 _ ... ?"
            (set! out "")
            (set! k 0)
            (while (< k np)
              {
                (if (> k 0) (set! out (String.concat out " ")) #f)
                (set! out (String.concat out (get_item pys k)))
                (set! out (String.concat out (String.atom_to_string (get_item tons k))))
                (set! sep0 (get_item seps k))
                (cond
                  ((== sep0 1) (set! out (String.concat out " _")))
                  ((== sep0 2) (set! out (String.concat out " ?")))
                  ((== sep0 3) (set! out (String.concat out " !")))
                  (else #f))
                (set! k (+ k 1))
              })
            out))}))

(define convert
  (lambda (text)
    (define r #f)
    (if ready
        {
          (set! r (run_model text))
          (if r r "")
        }
        "")))

(define needs_g2p
  (lambda (s)
    (define n (String.length s))
    (define i 0)
    (define r #f)
    (define c 0)
    (while (and (< i n) (not r))
      {
        (set! c (String.charCodeAt i s))
        (if (is_hanzi_cp c)
            (set! r #t)
            (if (and (< c 128) (or (== c 37) (is_upper_cp c)))
                (set! r #t)
                #f))
        (set! i (+ i 1))
      })
    r))
