;; ============================================================================
;; bird_data.scm —— 读「百鸟园」的鸟种参数文件（app/lib/bird.txt，单文件）
;;
;; 为什么把参数放在文件里（而不是编进 .scm）
;; -------------------------------------------
;; 100 种鸟 × 3~6 个音节 × 12 个参数是几千个数字：编进源码会变成几千个 AST 字面量
;; （编译期内存与 IL 缓存都被它拖长），而且想调一只鸟的音高得改源码再重新链接。
;; 放进数据文件后：启动时读、按鸟种逐步解析，改文件即改鸟，源码不动。
;; 全部鸟种合并在一个文件 app/lib/bird.txt 中（不再逐个列目录/读 100 个文件）；
;; 每个 `id` 行开始一条新鸟种记录。
;; 生成器见 infer/tools/gen_bird_data.py（文件格式的说明也在那里）。
;;
;; 文件格式（每行一条记录，`|` 是分隔符且两边留空格）
;; --------------------------------------------------
;;     # 注释
;;     id 001
;;     name 大山雀
;;     latin Parus major              ← 值是"整行剩余部分"（可含空格）
;;     mnemonic 叽叽—嘿
;;     s <dur> <level> <timbre> <hold> <two> <attack> <harmonic> <am> <amDepth> <vibRate> <vibDepth> | <t>:<hz> ...
;;     g <音节下标...> | <间隔秒...>
;;
;; 记录布局（列表）
;;   0 id 串 / 1 中文名 / 2 拉丁名 / 3 拟声词
;;   4 音节表（每项 12 元：11 个参数 + 轮廓 (t0 hz0 t1 hz1 ...) 扁平表）
;;   5 曲目表（每项 (音节下标表 间隔表)）
;;   6 数据文件路径（诊断用）
;;
;; 逐步加载（不阻塞界面）
;; ----------------------
;; 全部鸟种虽在一个文件里，但 100 条记录解析仍要几十万条指令，一口气做完会让首帧卡住。
;; 故 start 只读文件并定位各记录的起始行，之后按"每拍解析几个鸟种"推进，
;; 界面显示「载入鸟种 n/100」：
;;     (BD.start)            —— 读单文件，返回鸟种总数
;;     (BD.step k)           —— 最多再解析 k 个，返回累计已解析个数
;;     (BD.count) / (BD.species i) / (BD.field ...)
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数；没有一元取负 → (- 0 x)；
;;   没有 let/list/map/split；define 只写在模块顶层或 lambda 体顶部（循环体内不 define）；
;;   0 是真值；空表一律 (cdr '(0)) 现造；cond 每子句单个表达式。
;; ============================================================================

(native Fs)
(native String)
(native Math)

(define DATA_FILE "app/lib/bird.txt")

;; 记录字段
(define F_ID 0)
(define F_NAME 1)
(define F_LATIN 2)
(define F_MNEMONIC 3)
(define F_SYL 4)
(define F_SONGS 5)
(define F_PATH 6)

;; ============================================================================
;; 字符串工具（解释器没有 split / substring-after，自己写）
;; ============================================================================

;; 按字符码切分，跳过空段
(define split_code
  (lambda (s code)
    (define n (String.length s))
    (define i 0)
    (define start 0)
    (define out (cdr '(0)))
    (while (< i n)
      {
        (if (== (String.charCodeAt i s) code)
            {
              (if (> i start) (push out (String.slice s start i)) #f)
              (set! start (+ i 1))
            }
            #f)
        (set! i (+ i 1)) })
    (if (> i start) (push out (String.slice s start i)) #f)
    out))

(define split_ws (lambda (s) (split_code s 32)))

;; 第一个空格之后的部分（值为"整行剩余"，可含空格；无空格则返回 ""）
(define after_first_space
  (lambda (s)
    (define n (String.length s))
    (define i 0)
    (define done #f)
    (while (and (< i n) (== done #f))
      {
        (if (== (String.charCodeAt i s) 32) (set! done #t) #f)
        (set! i (+ i 1)) })
    (if done (String.slice s i n) "")))

;; 数字串 → 数（失败返回 0）
(define num_of
  (lambda (s)
    (define v (String.parseNumber s))
    (if (number? v) v 0.0)))

;; 去掉行首空白后的串（文件里用 4 空格缩进的情况也认）
(define ltrim
  (lambda (s)
    (define n (String.length s))
    (define i 0)
    (while (and (< i n) (== (String.charCodeAt i s) 32)) (set! i (+ i 1)))
    (String.slice s i n)))

(define starts_hash
  (lambda (s)
    (if (== (String.length s) 0) #t (== (String.charCodeAt 0 s) 35))))

;; 是否是记录起始行（"id ..."；忽略行首空白）
(define is_id_line
  (lambda (raw)
    (define s (ltrim raw))
    (define n (String.length s))
    (if (and (>= n 3)
             (== (String.charCodeAt 0 s) 105)
             (== (String.charCodeAt 1 s) 100)
             (or (== (String.charCodeAt 2 s) 32)
                 (== (String.charCodeAt 2 s) 9)))
        #t
        #f)))

;; ============================================================================
;; 一行 → 解析结果（把结果塞进模块变量，避免每行分配返回表）
;; ============================================================================

(define cur_key "")
(define cur_val "")
(define cur_toks (cdr '(0)))

(define parse_line
  (lambda (raw)
    (define s (ltrim raw))
    (define sp 0)
    (set! cur_key "")
    (set! cur_val "")
    (set! cur_toks (cdr '(0)))
    (if (starts_hash s)
        #f
        {
          (set! cur_toks (split_ws s))
          (if (> (length cur_toks) 0)
              { (set! cur_key (get_item cur_toks 0))
                (set! cur_val (after_first_space s)) }
              #f)
          #t
        })))

;; "t:hz" → 压入 flat 表 (t, hz)
(define parse_contour
  (lambda (toks k)
    (define n (length toks))
    (define flat (cdr '(0)))
    (define p (cdr '(0)))
    (define t 0.0)
    (define hz 0.0)
    (while (< k n)
      {
        (set! p (split_code (get_item toks k) 58))
        (if (>= (length p) 2)
            {
              (set! t (num_of (get_item p 0)))
              (set! hz (num_of (get_item p 1)))
              (push flat t)
              (push flat hz)
            }
            #f)
        (set! k (+ k 1)) })
    flat))

;; 一行 "s ..." → 音节（12 元：11 个参数 + 轮廓扁平表）
(define parse_syl
  (lambda ()
    (define toks cur_toks)
    (define out (cdr '(0)))
    (define i 1)
    (define bar -1)
    (define ntok (length toks))
    (while (< i ntok)
      { (if (String.equals (get_item toks i) "|") (set! bar i) #f)
        (set! i (+ i 1)) })
    (set! i 1)
    (while (< i 12)
      { (push out (if (< i ntok) (num_of (get_item toks i)) 0.0))
        (set! i (+ i 1)) })
    (push out (if (> bar 0) (parse_contour toks (+ bar 1)) (cdr '(0))))
    out))

;; 一行 "g ..." → 曲目 (下标表 间隔表)
(define parse_song
  (lambda ()
    (define toks cur_toks)
    (define idx (cdr '(0)))
    (define gaps (cdr '(0)))
    (define i 1)
    (define bar -1)
    (while (< i (length toks))
      { (if (String.equals (get_item toks i) "|") (set! bar i)
            (if (< bar 0) (push idx (num_of (get_item toks i))) #f))
        (set! i (+ i 1)) })
    (if (>= bar 0)
        {
          (set! i (+ bar 1))
          (while (< i (length toks))
            { (push gaps (num_of (get_item toks i))) (set! i (+ i 1)) })
        }
        #f)
    (cons idx (cons gaps (cdr '(0))))))

;; 一条记录（all_lines[a, b)）→ 记录（失败返回 #null）
(define load_record
  (lambda (k)
    (define a (get_item rec_starts k))
    (define b (get_item rec_starts (+ k 1)))
    (define rec (cdr '(0)))
    (define syls (cdr '(0)))
    (define songs (cdr '(0)))
    (define id "")
    (define nm "")
    (define lt "")
    (define mn "")
    (define i 0)
    (set! i a)
    (while (< i b)
      {
        (if (parse_line (get_item all_lines i))
            {
              (if (String.equals cur_key "id") (set! id cur_val) #f)
              (if (String.equals cur_key "name") (set! nm cur_val) #f)
              (if (String.equals cur_key "latin") (set! lt cur_val) #f)
              (if (String.equals cur_key "mnemonic") (set! mn cur_val) #f)
              (if (String.equals cur_key "s") (push syls (parse_syl)) #f)
              (if (String.equals cur_key "g") (push songs (parse_song)) #f)
            }
            #f)
        (set! i (+ i 1)) })
    (if (and (> (length syls) 0) (> (length songs) 0))
        {
          (push rec id)
          (push rec nm)
          (push rec lt)
          (push rec mn)
          (push rec syls)
          (push rec songs)
          (push rec DATA_FILE)
          rec
        }
        #null)))

;; ============================================================================
;; 逐步加载
;; ============================================================================

(define all_lines (cdr '(0)))   ; 单文件按换行切出的行表
(define rec_starts (cdr '(0)))  ; 每条记录起始行下标（末尾多一个哨兵 = 行数）
(define loaded (cdr '(0)))
(define n_files 0)
(define n_loaded 0)

;; 注意：不能叫 begin —— 它是句法关键字（manual §2.6），会被当成块开头的 begin 形式
(define start
  (lambda ()
    (define txt #null)
    (define i 0)
    (set! all_lines (cdr '(0)))
    (set! rec_starts (cdr '(0)))
    (set! loaded (cdr '(0)))
    (set! n_loaded 0)
    (set! n_files 0)
    (set! txt (Fs.read DATA_FILE))
    (if (null? txt)
        #f
        {
          (set! all_lines (split_code txt 10))
          (set! i 0)
          (while (< i (length all_lines))
            {
              (if (is_id_line (get_item all_lines i))
                  (push rec_starts i)
                  #f)
              (set! i (+ i 1)) })
          (if (> (length rec_starts) 0)
              {
                (push rec_starts (length all_lines))
                (set! n_files (- (length rec_starts) 1))
              }
              #f)
        })
    n_files))

;; 最多再解析 k 个；返回累计已解析（含解析失败而被跳过的）
(define step
  (lambda (k)
    (define n 0)
    (define rec (cdr '(0)))
    (while (and (< n k) (< n_loaded n_files))
      {
        (set! rec (load_record n_loaded))
        (if (null? rec) #f (push loaded rec))
        (set! n_loaded (+ n_loaded 1))
        (set! n (+ n 1)) })
    n_loaded))

(define total (lambda () n_files))
(define done (lambda () n_loaded))
(define count (lambda () (length loaded)))
(define species (lambda (i) (get_item loaded i)))
(define field (lambda (i f) (get_item (get_item loaded i) f)))
(define name_of (lambda (i) (get_item (get_item loaded i) F_NAME)))
(define latin_of (lambda (i) (get_item (get_item loaded i) F_LATIN)))
(define mnemonic_of (lambda (i) (get_item (get_item loaded i) F_MNEMONIC)))
(define syl_of (lambda (i) (get_item (get_item loaded i) F_SYL)))
(define songs_of (lambda (i) (get_item (get_item loaded i) F_SONGS)))

;; 该鸟种的音域（从所有轮廓端点取 min/max）；返回 (最低 最高)
(define range_of
  (lambda (i)
    (define syls (syl_of i))
    (define lo 1.0e9)
    (define hi 0.0)
    (define a 0)
    (define b 0)
    (define flat (cdr '(0)))
    (define j 0)
    (while (< a (length syls))
      {
        (set! flat (get_item (get_item syls a) 11))
        (set! j 1)
        (while (< j (length flat))
          {
            (if (< (get_item flat j) lo) (set! lo (get_item flat j)) #f)
            (if (> (get_item flat j) hi) (set! hi (get_item flat j)) #f)
            (set! j (+ j 2)) })
        (set! a (+ a 1)) })
    (if (> hi 0.0) (cons lo (cons hi (cdr '(0)))) (cons 400.0 (cons 4000.0 (cdr '(0)))))))

;; 音节/曲目数（界面显示用）
(define info_of
  (lambda (i)
    (define r (range_of i))
    (cons (length (syl_of i))
          (cons (length (songs_of i))
                (cons (get_item r 0) (cons (get_item r 1) (cdr '(0))))))))
