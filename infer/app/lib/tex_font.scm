;; ============================================================================
;; tex_font.scm —— TeX 数学字体的**纯 Scheme** 字形引擎（MathJax 矢量字库）
;;
;; 背景：改造前 tex_layout 的字形全部取自宿主全局字模（12/16/18/…px 位图字体），
;; 数学符号靠 tex_sym 用线段硬画补齐，字母的"斜体"是切变合成的。于是公式既不像
;; TeX，也会随宿主字体/字号跑形。本模块把 MathJax 的矢量字库（TeX 的
;; Computer Modern 系字体：Main / Math-Italic / AMS / Fraktur / Caligraphic /
;; Size1-4 …）作为**公式引擎自备字体**接进来——公式不再依赖项目全局字体。
;;
;; 三段式：
;;   ① 数据：`app/lib/texfonts.dat`（tools/gen_tex_fonts.py 从
;;      infer/web/jslib/mathjax/output/chtml/fonts/woff-v2/*.woff 离线提取的
;;      轮廓 + 度量，6bit VLQ + zigzag 编码的纯 ASCII）。**按需读取**：一个字形
;;      一次 (Fs.read_range)，堆里只留真正用到的字形。整库 400KB 全部读进堆不可行
;;      （灵机编译期内存 ≈ 源码体积 × 40~100，做成 .scm 字面量同样会炸池子）。
;;   ② 光栅化：轮廓（move/line/cubic）→ 折线 → 扫描线 + 8×纵向超采样 +
;;      水平解析覆盖率 → 覆盖率游程（run）。全在 Scheme 里，与字号/拉伸无关地
;;      任意缩放（em 就是像素字号，纵向拉伸只是一个系数）。
;;   ③ 绘制：图形层没有"贴 alpha 位图"的原语，但 (Gfx.rounded_rect … mode>=4)
;;      就是"逐像素定 alpha 混合的填充"——把每个覆盖率游程当 1px 高的矩形，
;;      一次 native 调用。实测（宿主 x86）每次 ≈0.3µs，一个字形 20~40 个游程，
;;      与 draw_glyph 同量级；游程缓存后每帧只重放。
;;
;; 坐标：字形数据是**字体单位**（upem=1000，y 向上为正，原点在基线左端）；
;; 光栅化与绘制用**像素、y 向下为正**（与 tex_base 的操作流一致）。
;;
;; 灵机约束：算术恒二元；无 let/apply/map；块内不 define；cond 每子句单表达式；
;; (and …)/(or …) 只返回布尔；(/ a b) 恒浮点、Math.floor/round 返回浮点——
;; 喂给 Math.bit_* 的量必须是整数。
;;
;; **32 位平台的浮点只有 19 位有效尾数（务必遵守）**：32 位宿主（wasm32 / ESP32）的
;; am_float_t 是 IEEE f32，而值的 TPV 打包会**吃掉低 5 位尾数**当类型标签
;; （animac_core.h 的 am_make_value_of_float：bits>>=5; bits<<=5）。于是 f32 的 24 位
;; 尾数只剩 19 位：**绝对值 > 2^19 (524288) 的浮点整数不再精确**。因此本文件里所有
;; Table 键/值都刻意做小（两级表 + 每个键 < 2^18）；数据文件的**总大小**也必须留在
;; 512KB 以内，否则记录偏移会开始取整（gen_tex_fonts.py 有断言）。
;; 反面教材（本文件曾踩过两次，宿主 x86 是 double，看不出来）：
;;   · 把「偏移+长度」打包成 off*131072+len（≈1e10）→ 长度被抹成 0 → 字形全部"不存在"；
;;   · 用 fid*131072+cp（≈1.7e6）当键 → `(`(40) 与 `)`(41) 塌进同一个量化桶 →
;;     **左括号被画成右括号**（索引 1615 条只剩 1176 条）。
;; ============================================================================

(native Fs)
(native String)
(native Math)
(native Table)
(native Gfx)

(import B "app/lib/tex_base.scm")

;; ---------------------------------------------------------------------------
;; 字体 id —— 顺序必须与 tools/gen_tex_fonts.py 的 FONTS 表一致
;; ---------------------------------------------------------------------------

(define F_MAIN  0)    ;; 正体：数字/运算符/大写希腊/定界符
(define F_IT    1)    ;; 数学斜体：拉丁字母、小写希腊（数学变量的默认字形）
(define F_BIT   2)    ;; 粗斜体
(define F_BF    3)    ;; 粗正体（\mathbf）
(define F_AMS   4)    ;; AMS 补充符号（⊨ ⊤ ♯ ♮ ℵ …）
(define F_CAL   5)    ;; \mathcal
(define F_SCR   6)    ;; \mathscr
(define F_FRAK  7)    ;; \mathfrak
(define F_SF    8)    ;; \mathsf
(define F_TT    9)    ;; \mathtt
(define F_S1   10)    ;; 定界符 1~4 级
(define F_S2   11)
(define F_S3   12)
(define F_S4   13)
(define F_MAINI 14)   ;; \mathit（斜体数字/大写希腊）

(define TF_PATH "app/lib/texfonts.dat")

;; ---------------------------------------------------------------------------
;; 6bit VLQ + zigzag 解码（模块级单例状态：解码前把源串与位置设好）
;;   字母表 "0-9A-Za-z+-"：低 5 位是数据，第 6 位（0x20）是续位标记。
;; ---------------------------------------------------------------------------

(define vs "")       ;; 当前源串
(define vp 0)        ;; 当前位置
(define vn 0)        ;; 源串长度

(define  chv (lambda (c)
  (if (== c 43) 62                          ;; '+'
    (if (== c 45) 63                        ;; '-'
      (if (< c 58) (- c 48)                 ;; '0'..'9'
        (if (< c 91) (- c 55) (- c 61))))))) ;; 'A'..'Z' / 'a'..'z'

(define  rd (lambda ()
  (define acc 0.0)
  (define p2 1.0)
  (define go #t)
  (define v 0.0)
  (while (and go (< vp vn))
    {
      (set! v (chv (String.charCodeAt vp vs)))
      (set! vp (+ vp 1))
      (set! acc (+ acc (* (mod v 32) p2)))
      (set! p2 (* p2 32.0))
      (if (< v 32) (set! go #f) #f)
    })
  (if (== (mod acc 2) 1)
      (- 0 (Math.floor (/ (+ acc 1) 2)))
      (Math.floor (/ acc 2)))))

;; 十进制整数（跳过空白），供文件头的文本部分用
(define  rdec (lambda ()
  (define v 0)
  (define c 0)
  (define go #t)
  (while (and go (< vp vn))
    {
      (set! c (String.charCodeAt vp vs))
      (if (or (== c 32) (== c 10) (== c 13) (== c 9))
          (set! vp (+ vp 1))
          (set! go #f))
    })
  (set! go #t)
  (while (and go (< vp vn))
    {
      (set! c (String.charCodeAt vp vs))
      (if (and (>= c 48) (<= c 57))
          { (set! v (+ (* v 10) (- c 48))) (set! vp (+ vp 1)) }
          (set! go #f))
    })
  v))

;; 跳过一个非空白 token（文件头的 "TEXFONTS" / 版本号），返回新位置
(define  tok_skip (lambda (p)
  (define c 0)
  (define go #t)
  (while (and go (< p vn))
    {
      (set! c (String.charCodeAt p vs))
      (if (<= c 32) (set! go #f) (set! p (+ p 1)))
    })
  p))

;; ---------------------------------------------------------------------------
;; 数据加载（索引一次读入 → Table；字形记录按需读）
;; ---------------------------------------------------------------------------

;; 0 = 未加载、1 = 就绪、2 = 不可用（文件缺失/损坏 → 调用方回落宿主字模）
(define lds 0)
;; 表结构一律**两级**（fid → cp），键都是小整数：fid ≤ 14、cp ≤ 65535、偏移 < 2^19。
(define itoff #f)         ;; Table: fid → Table: cp → 记录起点（字节）
(define itlen #f)         ;; Table: fid → Table: cp → 记录长度（字节）
(define gcache #f)        ;; Table: fid → Table: cp → 字形记录（扁平整数列表）
(define rcache #f)        ;; Table: fid → Table: cp → Table: kx → Table: ky → 游程行表

;; 索引条目总数（自检/回归用：32 位平台上键若过大，条目会因量化而丢，见文件头）
(define  index_count (lambda ()
  (define f 0)
  (define t #f)
  (define n 0)
  (ensure)
  (if (not (== lds 1))
      0
      {
        (while (< f 15)
          {
            (set! t (Table.get itoff (* f 1.0)))
            (if (undefined? t) #f (set! n (+ n (Table.length t))))
            (set! f (+ f 1))
          })
        n
      })))

;; 两级查询：t[fid][cp] → 值 或 #f
(define  idx2 (lambda (t fid cp)
  (define two #f)
  (define v #f)
  (set! two (Table.get t (* fid 1.0)))
  (if (undefined? two)
      #f
      {
        (set! v (Table.get two (* cp 1.0)))
        (if (undefined? v) #f v)
      })))

;; 取（或新建）二级表：t 的 key k 对应的子表（k 统一按浮点规格化）
(define  sub2 (lambda (t k)
  (define s #f)
  (define kk (* k 1.0))
  (set! s (Table.get t kk))
  (if (undefined? s)
      {
        (set! s (Table.make))
        (Table.set t kk s)
      }
      #f)
  s))

(define  ready (lambda () { (ensure) (== lds 1) }))

(define  ensure (lambda ()
  (define hdr #f)
  (define hstr "")
  (define idxoff 0)
  (define idxlen 0)
  (define part #f)
  (define txt "")
  (define cnt 0)
  (define i 0)
  (define fid 0)
  (define cp 0)
  (define ln 0)
  (define off 0)
  (if (not (== lds 0))
      lds
      {
        ;; 文件头 = "TEXFONTS 1\n# <i> <name>…\n<idxoff> <idxlen>\n\n"
        (set! hdr (Fs.read_range TF_PATH 0 512))
        (if (null? hdr)
            (set! lds 2)
            {
              (set! hstr (get_item hdr 0))
              (set! vs hstr)
              (set! vp 0)
              (set! vn (String.length hstr))
              (set! vp (tok_skip vp))
              (set! vp (tok_skip (+ vp 1)))
              (set! idxoff (rdec))
              (set! idxlen (rdec))
              (set! part (Fs.read_range TF_PATH idxoff (+ idxlen 1)))
              (if (null? part)
                  (set! lds 2)
                  {
                    ;; 记录区从「索引区之后那个换行」之后开始
                    (set! off (+ (+ idxoff idxlen) 1))
                    (set! txt (get_item part 0))
                    (set! vs txt)
                    (set! vp 0)
                    (set! vn (String.length txt))
                    (set! cnt (rd))
                    (set! itoff (Table.make))
                    (set! itlen (Table.make))
                    (set! gcache (Table.make))
                    (set! rcache (Table.make))
                    (set! i 0)
                    (while (< i cnt)
                      {
                        (set! fid (rd))
                        (set! cp (rd))
                        (set! ln (rd))
                        (Table.set (sub2 itoff fid) (* cp 1.0) off)
                        (Table.set (sub2 itlen fid) (* cp 1.0) ln)
                        (set! off (+ off ln))
                        (set! i (+ i 1))
                      })
                    (set! lds 1)
                  })
            })
        lds })))

;; 取字形记录：返回扁平整数列表
;;   (adv xmin ymin xmax ymax  后接段流：0 x y | 1 x y | 2 x1 y1 x2 y2 x y …) 或 #f
(define  grec (lambda (fid cp)
  (define off #f)
  (define ln #f)
  (define part #f)
  (define txt "")
  (define acc #f)
  (ensure)
  (if (not (== lds 1))
      #f
      {
        (set! off (idx2 itoff fid cp))
        (if (not off)
            #f
            {
              (set! acc (idx2 gcache fid cp))
              (if acc
                  #f
                  {
                    (set! ln (idx2 itlen fid cp))
                    (set! part (Fs.read_range TF_PATH off ln))
                    (if (null? part)
                        #f
                        {
                          (set! txt (get_item part 0))
                          (set! vs txt)
                          (set! vp 0)
                          (set! vn (String.length txt))
                          (set! acc (B.empty))
                          (while (< vp vn) { (push acc (rd)) })
                          (Table.set (sub2 gcache fid) (* cp 1.0) acc)
                        })
                  })
              acc
            })
      })))

;; ---------------------------------------------------------------------------
;; 度量（字体单位，upem=1000）：(adv asc desc w lsb) 或 #f
;;   asc = 墨迹上高（ymax）、desc = 墨迹下深（-ymin，整字位于基线上方时为负）
;;   w = 墨迹宽、lsb = 左侧留白（xmin）——够 tex_layout 直接算墨迹右边界
;; ---------------------------------------------------------------------------

(define  has (lambda (fid cp) (if (grec fid cp) #t #f)))

(define  metrics (lambda (fid cp)
  (define r (grec fid cp))
  (if r
      `(,(get_item r 0)
        ,(get_item r 4)
        ,(- 0 (get_item r 2))
        ,(- (get_item r 3) (get_item r 1))
        ,(get_item r 1))
      #f)))

;; 斜体修正（TeX 的 italic correction）：斜体字形右上角的过冲量
(define  icorr (lambda (fid cp)
  (define r (grec fid cp))
  (if r
      (B.mx 0 (- (get_item r 3) (get_item r 0)))
      0)))

;; ---------------------------------------------------------------------------
;; 字形选择：给定码点与当前样式，选一套字体的字形
;;   it：0 = 数学默认（字母斜、数字符号正）、1 = 强制正体、2 = 强制斜体
;;   bold：0/1（真粗体字形优先；缺字时缺的字由调用方伪粗体合成）
;; 返回 (fid faux)：fid<0 表示两套字库都没有 → 调用方回落宿主字模 / tex_sym
;; ---------------------------------------------------------------------------

(define  is_lat (lambda (cp)
  (or (and (>= cp 65) (<= cp 90)) (and (>= cp 97) (<= cp 122)))))

(define  is_greek_lc (lambda (cp)
  (or (and (>= cp 945) (<= cp 969))
      (== cp 977) (== cp 981) (== cp 1009) (== cp 1013) (== cp 1014)
      (== cp 8706) (== cp 8711))))

;; 数学默认要斜体排的字符（与 tex_layout 的 italic_ch 同口径）
(define  is_italic_ch (lambda (cp)
  (or (is_lat cp) (is_greek_lc cp) (== cp 305) (== cp 567) (== cp 1008))))

(define  pick (lambda (cp it bold)
  (define fid -1)
  (define italic 0)
  (if (== it 2)
      (set! italic 1)
      (if (== it 1)
          (set! italic 0)
          (if (is_italic_ch cp) (set! italic 1) (set! italic 0))))
  (cond
    ((and (== italic 1) (== bold 0))
      (if (has F_IT cp)
          (set! fid F_IT)
          (if (has F_MAINI cp) (set! fid F_MAINI) #f)))
    ((and (== italic 1) (== bold 1))
      (if (has F_BIT cp)
          (set! fid F_BIT)
          (if (has F_IT cp) (set! fid F_IT) #f)))
    ((== bold 1)
      (if (has F_BF cp) (set! fid F_BF) #f))
    (else (if (has F_MAIN cp) (set! fid F_MAIN) #f)))
  ;; 回退链：正体 → AMS → 斜体数字 → 粗体
  (if (== fid -1) (if (has F_MAIN cp) (set! fid F_MAIN) #f) #f)
  (if (== fid -1) (if (has F_AMS cp) (set! fid F_AMS) #f) #f)
  (if (== fid -1) (if (has F_MAINI cp) (set! fid F_MAINI) #f) #f)
  (if (== fid -1) (if (has F_BF cp) (set! fid F_BF) #f) #f)
  `(,fid ,(if (or (== fid F_BIT) (== fid F_BF)) 0 bold))))

;; 具名字体（\mathrm \mathit \mathbf \mathcal \mathscr \mathfrak \mathsf \mathtt）
(define  face (lambda (name)
  (cond
    ((equal? name "rm") F_MAIN)
    ((equal? name "it") F_IT)
    ((equal? name "mathit") F_MAINI)
    ((equal? name "bf") F_BF)
    ((equal? name "bb") F_BF)
    ((equal? name "cal") F_CAL)
    ((equal? name "scr") F_SCR)
    ((equal? name "frak") F_FRAK)
    ((equal? name "sf") F_SF)
    ((equal? name "tt") F_TT)
    (else F_MAIN))))

;; 定界符：按需要的高度（px）在 Size1~4 里挑一档，必要时纵向拉伸。
;; 返回 (fid sy) 或 #f（这套字库没有该定界符 → 调用方走 tex_sym 的矢量路径）
(define  delim (lambda (cp hr dr em)
  (define need (+ hr dr))
  (define cands '(10 11 12 13))
  (define i 0)
  (define fid -1)
  (define m #f)
  (define hh 0.0)
  (define last -1)
  (define last_h 0.0)
  (while (< i 4)
    {
      (set! m (metrics (get_item cands i) cp))
      (if m
          {
            (set! last (get_item cands i))
            (set! hh (* (/ (+ (get_item m 1) (get_item m 2)) 1000.0) em))
            (set! last_h hh)
            (if (and (== fid -1) (>= hh need)) (set! fid (get_item cands i)) #f)
          }
          #f)
      (set! i (+ i 1))
    })
  (cond
    ((not (== fid -1)) `(,fid 1.0))
    ((== last -1) #f)
    (else `(,last ,(B.mx 1.0 (/ need (B.mx last_h 0.01))))))))

;; ---------------------------------------------------------------------------
;; 光栅化：轮廓 → 折线 → 扫描线覆盖率 → 游程
;;
;; 游程 = 每个像素行的 (y 段数 x 宽 alpha …)。坐标为像素、y 向下为正、
;; 原点在笔位/基线。alpha 量化到 4 的倍数，<4 的丢弃（图形层把 mode 0..3
;; 当作置黑/置色/异或/加色，>=4 才是定值 alpha 混合）。
;; ---------------------------------------------------------------------------

;; 复用缓冲
(define cbuf #f)          ;; 覆盖率缓冲（长度 cbn）
(define cbn 0)
(define xbuf #f)          ;; 交点 x
(define dbuf #f)          ;; 交点方向 +1/-1
(define xbcap 0)

;; 边表（扁平：x0 y0 x1 y1 …，y0<y1）
(define edges #f)
(define en 0)

;; 当前字形的设备包围盒（像素，整数）
(define g_px0 0)
(define g_py0 0)
(define g_w 0)
(define g_h 0)

(define  cov_prep (lambda (w)
  (define i 0)
  (if (not cbuf) { (set! cbuf (B.empty)) (set! cbn 0) } #f)
  (if (< cbn w)
      {
        (set! i cbn)
        (while (< i w) { (push cbuf 0.0) (set! i (+ i 1)) })
        (set! cbn w)
      }
      #f)))

(define  xb_prep (lambda (n)
  (define i 0)
  (if (not xbuf) { (set! xbuf (B.empty)) (set! dbuf (B.empty)) (set! xbcap 0) } #f)
  (if (< xbcap n)
      {
        (set! i xbcap)
        (while (< i n) { (push xbuf 0.0) (push dbuf 0) (set! i (+ i 1)) })
        (set! xbcap n)
      }
      #f)))

(define  cov_clear (lambda (w)
  (define i 0)
  (while (< i w) { (set_item! cbuf i 0.0) (set! i (+ i 1)) })))

;; 边表是**扁平**的数字列表（每条边 5 个数：x0 y0 x1 y1 dir），归一化成 y0<y1；
;; dir 记住原始方向（非零环绕规则要用）。
(define  add_edge (lambda (x1 y1 x2 y2)
  (if (< y1 y2)
      {
        (push edges x1) (push edges y1) (push edges x2) (push edges y2) (push edges 1)
        (set! en (+ en 1))
      }
      (if (> y1 y2)
          {
            (push edges x2) (push edges y2) (push edges x1) (push edges y1) (push edges -1)
            (set! en (+ en 1))
          }
          #f))))

(define  dist (lambda (ax ay bx by)
  (define dx (- bx ax))
  (define dy (- by ay))
  (Math.sqrt (+ (* dx dx) (* dy dy)))))

;; 三次贝塞尔 → 折线（段数按控制多边形长度自适应）
(define  flat_cubic (lambda (x0 y0 x1 y1 x2 y2 x3 y3)
  (define len 0.0)
  (define n 0)
  (define i 0)
  (define t 0.0)
  (define u 0.0)
  (define ca 0.0)
  (define cb 0.0)
  (define cc 0.0)
  (define cd 0.0)
  (define px 0.0)
  (define py 0.0)
  (define nx 0.0)
  (define ny 0.0)
  (set! len (+ (dist x0 y0 x1 y1) (+ (dist x1 y1 x2 y2) (dist x2 y2 x3 y3))))
  (set! n (Math.round (* len 0.7)))
  (if (< n 2) (set! n 2) #f)
  (if (> n 14) (set! n 14) #f)
  (set! px x0)
  (set! py y0)
  (set! i 0)
  (while (< i n)
    {
      (set! t (/ (+ i 1) n))
      (set! u (- 1.0 t))
      (set! ca (* u (* u u)))
      (set! cb (* 3.0 (* (* u u) t)))
      (set! cc (* 3.0 (* u (* t t))))
      (set! cd (* t (* t t)))
      (set! nx (+ (* ca x0) (+ (* cb x1) (+ (* cc x2) (* cd x3)))))
      (set! ny (+ (* ca y0) (+ (* cb y1) (+ (* cc y2) (* cd y3)))))
      (add_edge px py nx ny)
      (set! px nx)
      (set! py ny)
      (set! i (+ i 1))
    })))

;; 由字形记录构建设备坐标边表，并算出像素包围盒（g_px0/g_py0/g_w/g_h）
;;   返回 #t / #f（#f = 没有墨迹，例如空格）
(define  build_edges (lambda (rec sk yk)
  (define n (length rec))
  (define i 5)
  (define op 0)
  ;; 记录里的坐标是**按轴差分**编码的：bax/bay 是累计出来的绝对坐标（字体单位）
  (define bax 0)
  (define bay 0)
  (define cx 0.0)      ;; 当前点（设备像素）
  (define cy 0.0)
  (define sx0 0.0)     ;; 当前轮廓的起点
  (define sy0 0.0)
  (define ax 0.0)
  (define ay 0.0)
  (define c1x 0.0)
  (define c1y 0.0)
  (define c2x 0.0)
  (define c2y 0.0)
  (define bx 0.0)
  (define by 0.0)
  (define open #f)
  (define x0f 0.0)
  (define x1f 0.0)
  (define y0f 0.0)
  (define y1f 0.0)
  (set! edges (B.empty))
  (set! en 0)
  (set! open #f)
  (while (< i n)
    {
      (set! op (get_item rec i))
      (cond
        ((== op 0)
          {
            (if open (add_edge cx cy sx0 sy0) #f)
            (set! bax (+ bax (get_item rec (+ i 1))))
            (set! bay (+ bay (get_item rec (+ i 2))))
            (set! ax (* bax sk))
            (set! ay (* (- 0 bay) yk))
            (set! cx ax)
            (set! cy ay)
            (set! sx0 ax)
            (set! sy0 ay)
            (set! open #t)
            (set! i (+ i 3))
          })
        ((== op 1)
          {
            (set! bax (+ bax (get_item rec (+ i 1))))
            (set! bay (+ bay (get_item rec (+ i 2))))
            (set! ax (* bax sk))
            (set! ay (* (- 0 bay) yk))
            (add_edge cx cy ax ay)
            (set! cx ax)
            (set! cy ay)
            (set! i (+ i 3))
          })
        ((== op 2)
          {
            (set! bax (+ bax (get_item rec (+ i 1))))
            (set! bay (+ bay (get_item rec (+ i 2))))
            (set! c1x (* bax sk))
            (set! c1y (* (- 0 bay) yk))
            (set! bax (+ bax (get_item rec (+ i 3))))
            (set! bay (+ bay (get_item rec (+ i 4))))
            (set! c2x (* bax sk))
            (set! c2y (* (- 0 bay) yk))
            (set! bax (+ bax (get_item rec (+ i 5))))
            (set! bay (+ bay (get_item rec (+ i 6))))
            (set! bx (* bax sk))
            (set! by (* (- 0 bay) yk))
            (flat_cubic cx cy c1x c1y c2x c2y bx by)
            (set! cx bx)
            (set! cy by)
            (set! i (+ i 7))
          })
        (else (set! i n)))
    })
  (if open (add_edge cx cy sx0 sy0) #f)
  (if (== en 0)
      #f
      {
        ;; 像素包围盒（放 1px 余量给抗锯齿）
        (set! x0f (Math.floor (- (* (get_item rec 1) sk) 1.0)))
        (set! x1f (Math.ceil (+ (* (get_item rec 3) sk) 1.0)))
        (set! y0f (Math.floor (- (- 0 (* (get_item rec 4) yk)) 1.0)))
        (set! y1f (Math.ceil (+ (* (- 0 (get_item rec 2)) yk) 1.0)))
        (set! g_px0 x0f)
        (set! g_py0 y0f)
        (set! g_w (- (+ x1f 1) x0f))
        (set! g_h (- (+ y1f 1) y0f))
        (if (< g_w 1) (set! g_w 1) #f)
        (if (< g_h 1) (set! g_h 1) #f)
        ;; 安全阀：极端拉伸（超大字号/离谱倍率）时限制规模，避免把池子吃光
        (if (> g_w 512) (set! g_w 512) #f)
        (if (> g_h 640) (set! g_h 640) #f)
        #t
      })))

;; 把一段 [xa,xb) 的覆盖率累加到当前行
(define  cov_add (lambda (xa xb)
  (define ia 0)
  (define ib 0)
  (define j 0)
  (if (< xb xa) #f
    {
      (set! ia (- (Math.floor xa) g_px0))
      (set! ib (- (Math.floor xb) g_px0))
      (if (< ia 0) (set! ia 0) #f)
      (if (> ia (- g_w 1)) (set! ia (- g_w 1)) #f)
      (if (< ib ia) (set! ib ia) #f)
      (if (> ib (- g_w 1)) (set! ib (- g_w 1)) #f)
      (if (== ia ib)
          (set_item! cbuf ia (+ (get_item cbuf ia) (- xb xa)))
          {
            (set_item! cbuf ia (+ (get_item cbuf ia) (- (+ (+ ia g_px0) 1) xa)))
            (set! j (+ ia 1))
            (while (< j ib)
              { (set_item! cbuf j (+ (get_item cbuf j) 1.0)) (set! j (+ j 1)) })
            (set_item! cbuf ib (+ (get_item cbuf ib) (- xb (+ ib g_px0))))
          })
    })))

;; 交点按 x 升序插入排序（连带方向）
(define  xsort (lambda (cnt)
  (define i 1)
  (define j 0)
  (define vx 0.0)
  (define vd 0)
  (while (< i cnt)
    {
      (set! vx (get_item xbuf i))
      (set! vd (get_item dbuf i))
      (set! j (- i 1))
      (while (and (>= j 0) (> (get_item xbuf j) vx))
        {
          (set_item! xbuf (+ j 1) (get_item xbuf j))
          (set_item! dbuf (+ j 1) (get_item dbuf j))
          (set! j (- j 1))
        })
      (set_item! xbuf (+ j 1) vx)
      (set_item! dbuf (+ j 1) vd)
      (set! i (+ i 1))
    })))

;; 一行（覆盖率已累加好）→ 游程列表 (y 段数 x 宽 alpha …)（无墨迹时返回 #f）
(define  emit_row (lambda (ry)
  (define i 0)
  (define a 0)
  (define aq 0)
  (define ra 0)
  (define rx 0)
  (define rw 0)
  (define out #f)
  (define cnt 0)
  (define state 0)      ;; 0 = 不在游程里
  (while (< i g_w)
    {
      (set! a (Math.round (* (/ (get_item cbuf i) nsub) 255.0)))
      (set! aq (* 4 (Math.round (/ a 4.0))))
      (if (> aq 252) (set! aq 252) #f)
      (if (< aq 4) (set! aq 0) #f)
      (cond
        ((== state 0)
          (if (> aq 0)
              {
                (if (not out) (set! out (B.empty)) #f)
                (set! rx (+ g_px0 i))
                (set! rw 1)
                (set! ra aq)
                (set! state 1)
              }
              #f))
        (else
          (if (== aq ra)
              (set! rw (+ rw 1))
              {
                (push out rx) (push out rw) (push out ra)
                (set! cnt (+ cnt 1))
                (if (> aq 0)
                    {
                      (set! rx (+ g_px0 i))
                      (set! rw 1)
                      (set! ra aq)
                    }
                    (set! state 0))
              })))
      (set! i (+ i 1))
    })
  (if (== state 1) { (push out rx) (push out rw) (push out ra) (set! cnt (+ cnt 1)) } #f)
  (if out `(,(+ g_py0 ry) ,cnt ,@out) #f)))

;; 扫描线：8 条子扫描线 / 像素行，非零环绕规则
;;   性能要点（实测：这两处优化把每个字形的光栅化从 3.6ms 降到 ~1.5ms）：
;;     ① 活跃边表按行**增量**维护（边先按 y0 排序，进/出各处理一次），
;;        而不是每行扫一遍全部边；
;;     ② 边表拍平成纯数字列表，热循环里只做下标算术（get_item 是 VM 指令，越少越好）。
(define rbuf #f)          ;; 当前行的活跃边索引
(define rbn 0)
(define rbcap 0)
(define esort #f)         ;; 边索引按 y0 升序
(define enext 0)          ;; 下一条待进入活跃表的（在 esort 中的位置）
;; 每个像素行的子扫描线数（纵向超采样档位）：大字 8、中等 6、小字 4。
;; 它同时是覆盖率的归一化分母（见 emit_row），必须与 sweep 用的一致。
(define nsub 8.0)

(define  rb_prep (lambda (n)
  (define i 0)
  (if (not rbuf) { (set! rbuf (B.empty)) (set! esort (B.empty)) (set! rbcap 0) } #f)
  (if (< rbcap n)
      {
        (set! i rbcap)
        (while (< i n) { (push rbuf 0) (push esort 0) (set! i (+ i 1)) })
        (set! rbcap n)
      }
      #f)))

;; 边索引按边的 y0 升序（插入排序；边数几十条，足够）
(define  esort_build (lambda ()
  (define i 1)
  (define j 0)
  (define v 0)
  (define y0 0.0)
  (set! i 0)
  (while (< i en) { (set_item! esort i i) (set! i (+ i 1)) })
  (set! i 1)
  (while (< i en)
    {
      (set! v (get_item esort i))
      (set! y0 (get_item edges (+ (* v 5) 1)))
      (set! j (- i 1))
      (while (and (>= j 0) (> (get_item edges (+ (* (get_item esort j) 5) 1)) y0))
        {
          (set_item! esort (+ j 1) (get_item esort j))
          (set! j (- j 1))
        })
      (set_item! esort (+ j 1) v)
      (set! i (+ i 1))
    })))

(define  sweep (lambda ()
  (define rows #f)
  (define row #f)
  (define ry 0)
  (define k 0)
  (define cnt 0)
  (define j 0)
  (define n 0)
  (define yq 0.0)
  (define ry0 0.0)
  (define ry1 0.0)
  (define b0 0)
  (define ex0 0.0)
  (define ey0 0.0)
  (define ex1 0.0)
  (define ey1 0.0)
  (define xx 0.0)
  (define wind 0)
  (define w0 0)
  (define xs 0.0)
  (set! rows (B.empty))
  (rb_prep (+ en 1))
  (esort_build)
  (set! enext 0)
  (set! rbn 0)
  (set! ry 0)
  (while (< ry g_h)
    {
      (set! ry0 (+ g_py0 ry))
      (set! ry1 (+ ry0 1.0))
      ;; ① 进入本行的边（esort 按 y0 升序，指针只前进）
      (while (and (< enext en)
                  (< (get_item edges (+ (* (get_item esort enext) 5) 1)) ry1))
        {
          (set_item! rbuf rbn (get_item esort enext))
          (set! rbn (+ rbn 1))
          (set! enext (+ enext 1))
        })
      ;; ② 已离开本行的边（y1 <= ry0），原地压实
      (set! j 0)
      (set! n 0)
      (while (< j rbn)
        {
          (if (> (get_item edges (+ (* (get_item rbuf j) 5) 3)) ry0)
              {
                (set_item! rbuf n (get_item rbuf j))
                (set! n (+ n 1))
              }
              #f)
          (set! j (+ j 1))
        })
      (set! rbn n)
      (cov_clear g_w)
      (set! k 0)
      (while (< k nsub)
        {
          (set! yq (+ g_py0 (+ ry (/ (+ k 0.5) nsub))))
          (set! cnt 0)
          (set! j 0)
          (while (< j rbn)
            {
              (set! b0 (get_item rbuf j))
              (set! ex0 (get_item edges (* b0 5)))
              (set! ey0 (get_item edges (+ (* b0 5) 1)))
              (set! ex1 (get_item edges (+ (* b0 5) 2)))
              (set! ey1 (get_item edges (+ (* b0 5) 3)))
              (if (and (<= ey0 yq) (< yq ey1))
                  {
                    (set! xx (+ ex0 (/ (* (- yq ey0) (- ex1 ex0)) (- ey1 ey0))))
                    (set_item! xbuf cnt xx)
                    (set_item! dbuf cnt (get_item edges (+ (* b0 5) 4)))
                    (set! cnt (+ cnt 1))
                  }
                  #f)
              (set! j (+ j 1))
            })
          (if (> cnt 1)
              {
                (xsort cnt)
                (set! wind 0)
                (set! xs 0.0)
                (set! j 0)
                (while (< j cnt)
                  {
                    (set! w0 wind)
                    (set! wind (+ wind (get_item dbuf j)))
                    (if (and (== w0 0) (not (== wind 0)))
                        (set! xs (get_item xbuf j))
                        #f)
                    (if (and (not (== w0 0)) (== wind 0))
                        (cov_add xs (get_item xbuf j))
                        #f)
                    (set! j (+ j 1))
                  })
              }
              #f)
          (set! k (+ k 1))
        })
      (set! row (emit_row ry))
      (if row (push rows row) #f)
      (set! ry (+ ry 1))
    })
  rows))

;; 尺寸键：横向/纵向**分开**量化到 0.25px（(round(em*sx*4), round(em*sy*4))）。
;; 分开是因为定界符只拉伸纵向、宽重音只拉伸横向；em 本身就是像素字号，
;; 所以任意字号都不需要"位图放大"。
(define  skey (lambda (em sx sy)
  `(,(Math.round (* (* em sx) 4)) ,(Math.round (* (* em sy) 4)))))

;; 取（或生成）一个字形的游程行表；#f = 无此字形 / 无墨迹
;;   缓存四级：fid → cp → kx（横向 px 键）→ ky（纵向 px 键）→ 行表。
;;   分级而不是打包成一个键，同样是为了 32 位平台的浮点精度（见文件头）。
(define  runs (lambda (fid cp em sx sy)
  (define t1 #f)
  (define t2 #f)
  (define t3 #f)
  (define sk #f)
  (define r #f)
  (define rec #f)
  (define kx 0)
  (define ky 0)
  (define skx 0.0)
  (define sky 0.0)
  (ensure)
  (if (not (== lds 1))
      #f
      {
        (set! rec (grec fid cp))
        (if (not rec)
            #f
            {
              (set! sk (skey em sx sy))
              (set! kx (get_item sk 0))
              (set! ky (get_item sk 1))
              (set! t1 (sub2 rcache fid))
              (set! t2 (sub2 t1 cp))
              (set! t3 (sub2 t2 kx))
              (set! r (Table.get t3 (* ky 1.0)))
              (if (undefined? r)
                  {
                    (set! skx (/ kx 4000.0))
                    (set! sky (/ ky 4000.0))
                    ;; 纵向超采样档位按字号挑（同时是覆盖率的归一化分母）
                    (if (> ky 72)
                        (set! nsub 8.0)
                        (if (> ky 28) (set! nsub 6.0) (set! nsub 4.0)))
                    (if (build_edges rec skx sky)
                        {
                          (xb_prep 256)
                          (cov_prep g_w)
                          (set! r (sweep))
                        }
                        (set! r #f))
                    (Table.set t3 (* ky 1.0) r)
                  }
                  #f)
              r
            })
      })))

;; ---------------------------------------------------------------------------
;; 绘制：把游程按 (x,y) 偏移上色
;;   x/y = 笔位/基线（像素，可含小数，内部取整）
;;   sx/sy = 横向/纵向拉伸（宽重音、定界符）
;;   bold ≠ 0 时右移 1px 再上一遍（伪粗体，与宿主字模的做法一致）
;; ---------------------------------------------------------------------------

(define  blit (lambda (rows bx by r g b)
  (define i 0)
  (define nrow 0)
  (define row #f)
  (define y 0)
  (define cnt 0)
  (define j 0)
  (define rx 0)
  (set! nrow (length rows))
  (while (< i nrow)
    {
      (set! row (get_item rows i))
      (set! y (+ by (get_item row 0)))
      (set! cnt (get_item row 1))
      (set! j 0)
      (while (< j cnt)
        {
          (set! rx (+ bx (get_item row (+ 2 (* j 3)))))
          (Gfx.rounded_rect rx y (get_item row (+ 3 (* j 3))) 1 0 0 0 0 r g b
                            (get_item row (+ 4 (* j 3))))
          (set! j (+ j 1))
        })
      (set! i (+ i 1))
    })))

(define  draw (lambda (fid cp x y em sx sy bold r g b)
  (define rows #f)
  (define bx 0)
  (define by 0)
  (if (< fid 0)
      #f
      {
        (set! rows (runs fid cp em sx sy))
        (if rows
            {
              (set! bx (Math.round x))
              (set! by (Math.round y))
              (blit rows bx by r g b)
              (if (not (== bold 0)) (blit rows (+ bx 1) by r g b) #f)
            }
            #f)
      })))

;; 统计用：清空全部缓存（字形记录/游程），供大文档切换时腾内存
(define  cache_reset (lambda ()
  (if itoff { (set! gcache (Table.make)) (set! rcache (Table.make)) } #f)
  #t))
