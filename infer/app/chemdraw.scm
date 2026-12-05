;@id=chemdraw
;@title=分子绘图
;@version=2026-12-05
;; ============================================================================
;; 分子绘图（ChemDraw）—— 灵机应用程序：化学结构式的绘制、编辑与三维可视化
;;
;; 运行环境：灵机（Animac）Scheme 解释器 + Nano Gfx / Math / String / System /
;;           Touch / Fs / Key 本地库 + app/lib/exit.scm（退出确认）
;;
;; 做什么（类似 BKChem / Avogadro 的掌上简化版）：
;;   1) 画面五分区——顶栏（标题 / 当前工具 / 原子数，右上角是统一的「退出」按钮）、
;;      底栏（第一行 4 枚按钮 + 第二行状态文本）、左栏（8 种常用原子 + 单/双/三键 +
;;      选择/删除）、右栏（8 个常用基团：苯环/羧基/羟基/甲基/醛基/硝基/氨基/乙基）、
;;      中间是绘制区（深底 + 淡点阵网格）。
;;   2) 触屏操作——
;;        · 左栏点一个原子 → 进入「放置」模式，之后点画布即在该处放一个该元素的原子；
;;        · 左栏点一个键级（单/双/三）→ 进入「成键」模式：
;;            按住画布上的原子 A 拖到原子 B 上松手 = A–B 成键（起止点都**吸附**到
;;            最近的原子，判定半径 SNAP_R=20px）；也可以「点 A 再点 B」两次点按；
;;            松手处附近没有原子 → 在松手处新建一个碳原子并成键（连续画链最快）；
;;            按在键线上（离两端原子都远）→ 把这条键的键级改成当前键级；
;;            同一对原子再次成键 → 键级替换为当前键级（点按含升级：单→双→三）；
;;        · 「选择」模式：点原子 = 选中（底栏显示元素与价态），按住原子拖动 = 移动；
;;        · 「删除」模式：点原子 = 删原子（连带它的全部键），点键线 = 删这条键；
;;        · 右栏点一个基团 → 立刻把该基团放在「最后一次点按画布的位置」（没点过画布
;;          时放画布中心）；落点附近有原子则自动隔出一根键接上去。
;;   3) **价态自动计算**：每个原子的实际价态 = 它所有键的键级之和，画在原子右上方
;;      （元素符号画在圆内）。符合该元素常见价（H1 C4 N3 O2 S2/4/6 P3/5 卤1）显示
;;      绿色，不符合显示琥珀色 —— 一眼就能看出「哪个碳只连了两根键」。
;;   4) **三维视图**（底栏「3D」按钮 / 键盘 v）：把二维结构式变成三维分子模型并渲染，
;;      球棍 / 比例 / 填充三种画法（底栏切换），手指在画面上拖动 = 变换观察视角。
;;        · 三维坐标由**化学规则**推出（详见下方「三维构型」一节）：
;;          ① 按成键环境定理想键角（三键 180° / 双键 120° / 全单键四面体 109.47°，
;;             醚氧 104.5°、硫醚 100°、胺氮 107°）；
;;          ② 理想键长 = 共价半径之和（C–H 1.07Å、C–O 1.42Å…），双键 ×0.87、三键 ×0.78；
;;          ③ BFS 逐个放置：新键方向 = 与已放置邻键成理想键角的**锥面求交**
;;             （3 个邻键时唯一解 = −(三向量之和)，即正四面体的第 4 个顶点）；
;;          ④ 能量最小化（键长/键角/非键排斥三条平方项 + 解析梯度下降），
;;             负责环闭合与全局张力分配。
;;          于是甲烷是正四面体、苯环是平面六边形、炔烃是直线——而不是"把二维坐标
;;          抬到 z=0 揉一揉"。结果缓存（m_valid），结构一变就重算。
;;        · 渲染：yaw/pitch 旋转 → 透视投影（cam/(cam+z)）→ 球体按深度排序（画家算法，
;;          远先近后），球由 4 层同心圆 + 高光画成「有光照的球」，键画成圆头粗线。
;;        · 三种画法的球半径分别取范德华半径的 0.32 / 0.62 / 1.0 倍（填充模型不画键）。
;;   5) **保存到文件系统**：(Fs.write "data/molecule.txt") 写纯文本结构式文件
;;        （桌面 = /home/bd4sur/linglong/data/molecule.txt；浏览器 MEMFS 同路径并同步进
;;         IndexedDB，刷新不丢；掌机 = SD 卡 /data/molecule.txt）。格式：
;;            NANOMOL 1
;;            A <id> <元素> <x> <y>          ; 原子：编号 / 元素符号 / 画布坐标
;;            B <id1> <id2> <键级>            ; 键：两端编号 + 键级 1/2/3
;;        下次进入本 App 时若该文件存在就自动载入。
;;
;; ---------------------------------------------------------------------------
;; 布局（按 320x240 设计；SW/SH 与右/下边界在 boot 里按 (Gfx.width)/(Gfx.height) 刷新，
;; 画布随屏幕伸缩）：
;;   顶栏 y 0..17 | 左栏 x 0..43 | 画布 x 44..275, y 18..195 | 右栏 x 276..319
;;   底栏 y 196..239（第一行按钮 197..215，第二行状态 220..232）
;;   3D 视图下画布扩到整宽（0..319），底栏按钮换成 球棍 / 比例 / 填充 / 返回。
;; 默认键长 30px、原子圆半径 8px、成键吸附半径 20px。
;;
;; ---------------------------------------------------------------------------
;; 解释器约束（manual.md，逐条遵守；本文件是"重写版"，踩过的坑都写在下面）：
;;   · **临时变量一律用 lambda 体内的局部 define**（编译为槽访问，快 40~170 倍），
;;     **绝不用模块级变量做临时量**：模块级变量在所有 lambda 之间共享，A 调 B 时
;;     B 会把 A 的循环计数冲掉（本 App 初版就因此在 `relax` 里死循环）。
;;     只有真正跨拍存活的**状态**放模块级。
;;   · 算术/比较固定二参数，多元必须嵌套；没有一元取负（写 (- 0.0 x)）；
;;     没有 let / list / append / map / for / case；define 无过程简写；
;;     cond 每个子句只接受单个表达式；and/or 结果恒为布尔；0 是真值（布尔一律 #t/#f）；
;;     / 与 mod 恒返回浮点 → 绘图坐标一律 Math.floor/round 收口；除零会终止进程；
;;     while 循环体不是独立词法区域；break/continue 必须写**裸符号**（写 (break) 会
;;     编译失败且不报错，只是 am_compile 返回 NULL）；
;;   · '() 字面量是模块级静态槽，空表一律 (cdr '(0)) 现场造（见 new_list）；
;;   · 表里的元素符号用**字符串字面量**（不能写符号：Gfx.draw_text 只收字符串）；
;;   · Gfx.draw_line 的坐标是 uint32（负值会被当成天文数字），故线段一律先夹到屏内。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Fs)
(native Key)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC + 右上角按钮 → 宿主全局退出确认框

;; ============================================================================
;; 布局常量
;; ============================================================================

(define SW 320)
(define SH 240)
(define TOP_H 18)          ; 顶栏高度
(define BOT_Y 196)         ; 底栏起始 y
(define LEFT_W 44)         ; 左栏宽度
(define RIGHT_X 276)       ; 右栏起始 x
(define CV_X0 44)          ; 画布区（编辑视图）
(define CV_Y0 18)
(define CV_X1 276)
(define CV_Y1 196)

(define BOND_LEN 30)       ; 默认键长（px）
(define ANG_GAIN 0.20)     ; 键角约束的松弛增益（大→快但易震荡）
(define ATOM_R 8)          ; 二维原子圆半径
(define SNAP_R 20)         ; 成键吸附半径
(define HIT_ATOM 13)       ; 点选原子的命中半径
(define HIT_BOND 7)        ; 点选键线的命中距离
(define GAP_LEN 30)        ; 基团接枝时的键长

;; 底栏按钮（第一行 4 枚）
(define BTN_Y 197)
(define BTN_H 18)
(define BTN_W 76)
(define BTN_X0 3)
(define BTN_DX 79)

;; 左栏原子按钮（2 列 x 4 行，阅读顺序：H C / N O / S P / Cl Br）
(define LA_X0 2)
(define LA_X1 21)
(define LA_Y0 22)
(define LA_W 20)
(define LA_H 18)
(define LA_DY 20)

;; 左栏工具按钮（1 列 5 个：单/双/三/选择/删除）
(define LT_X 2)
(define LT_W 40)
(define LT_H 16)
(define LT_Y0 104)
(define LT_DY 18)

;; 右栏基团按钮
(define RG_X 278)
(define RG_W 40)
(define RG_H 18)
(define RG_Y0 20)
(define RG_DY 21)

;; ============================================================================
;; 配色（深色主题，与仓库其它 App 同一色系）
;; ============================================================================

(define C_PAGE_R 16)   (define C_PAGE_G 18)   (define C_PAGE_B 24)
(define C_PANEL_R 26)  (define C_PANEL_G 30)  (define C_PANEL_B 40)
(define C_CANVAS_R 11) (define C_CANVAS_G 13) (define C_CANVAS_B 19)
(define C_GRID_R 30)   (define C_GRID_G 36)   (define C_GRID_B 48)
(define C_TOP_R 30)    (define C_TOP_G 36)    (define C_TOP_B 48)
(define C_BOT_R 24)    (define C_BOT_G 28)    (define C_BOT_B 38)
(define C_TXT_R 230)   (define C_TXT_G 236)   (define C_TXT_B 246)
(define C_DIM_R 140)   (define C_DIM_G 152)   (define C_DIM_B 172)
(define C_ACC_R 120)   (define C_ACC_G 200)   (define C_ACC_B 255)
(define C_BOND_R 196)  (define C_BOND_G 204)  (define C_BOND_B 220)
(define C_OK_R 110)    (define C_OK_G 212)    (define C_OK_B 140)
(define C_BAD_R 244)   (define C_BAD_G 176)   (define C_BAD_B 86)

;; ============================================================================
;; 元素表
;;
;;   (符号 共价半径Å 范德华半径Å R G B)
;;   共价半径用于三维松弛里的「非键最小间距」，范德华半径用于三种模型的球半径
;;   （按 1.54Å = 1 键长单位换算）。配色取 CPK 惯例的近似值。
;; ============================================================================

(define elems
  '(("H"  0.31 1.20 235 235 235)
    ("C"  0.76 1.70  92  98 112)
    ("N"  0.71 1.55  64 102 232)
    ("O"  0.66 1.52 228  64  58)
    ("S"  1.05 1.80 236 206  62)
    ("P"  1.07 1.80 246 148  52)
    ("Cl" 1.02 1.75  76 214 100)
    ("Br" 1.20 1.85 168  92  56)
    ("F"  0.57 1.47 132 236 132)))

(define E_H 0)
(define E_C 1)
(define E_N 2)
(define E_O 3)
(define E_S 4)
(define E_P 5)
(define E_CL 6)
(define E_BR 7)
(define E_F 8)

;; 常用基团：标签 / 原子（元素符号 + 相对锚点偏移）/ 内部键 (i j 键级)。
;; 锚点固定是第 0 个原子（接枝时它与母体成键）。
(define groups
  '(("苯环"
      (("C" 0 0) ("C" 15 -26) ("C" 45 -26) ("C" 60 0) ("C" 45 26) ("C" 15 26))
      ((0 1 2) (1 2 1) (2 3 2) (3 4 1) (4 5 2) (5 0 1)))
    ("羧基"
      (("C" 0 0) ("O" 0 -26) ("O" 23 13) ("H" 45 27))
      ((0 1 2) (0 2 1) (2 3 1)))
    ("羟基"
      (("O" 0 0) ("H" 26 0))
      ((0 1 1)))
    ("甲基"
      (("C" 0 0) ("H" 26 0) ("H" 13 22) ("H" 13 -22))
      ((0 1 1) (0 2 1) (0 3 1)))
    ("醛基"
      (("C" 0 0) ("O" 0 -26) ("H" 24 14))
      ((0 1 2) (0 2 1)))
    ("硝基"
      (("N" 0 0) ("O" 22 -14) ("O" 22 14))
      ((0 1 2) (0 2 1)))
    ("氨基"
      (("N" 0 0) ("H" 20 -16) ("H" 20 16))
      ((0 1 1) (0 2 1)))
    ("乙基"
      (("C" 0 0) ("C" 26 0) ("H" 13 -22) ("H" 52 -15) ("H" 52 15) ("H" 56 0))
      ((0 1 1) (0 2 1) (1 3 1) (1 4 1) (1 5 1)))))

;; ============================================================================
;; 小工具
;; ============================================================================

;; 空表（'() 是模块级静态槽，反复 push 会跨调用累积，故一律现造）
(define new_list (lambda () (cdr '(0))))

;; 两元素表（键记录 / 坐标对）
(define mk2 (lambda (a b) (cons a (cons b (new_list)))))

;; 四舍五入到整数（/ 与 mod 恒返回浮点，绘图坐标都要这样收口）
(define rnd (lambda (v) (Math.floor (+ v 0.5))))

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))

;; 夹到合法屏幕坐标（Gfx.draw_line 的坐标是 uint32，负值会被当成天文数字）
(define clx (lambda (v) (if (< v 1) 1 (if (> v (- SW 2)) (- SW 2) v))))
(define cly (lambda (v) (if (< v 1) 1 (if (> v (- SH 2)) (- SH 2) v))))

;; 线段（先夹坐标）
(define line
  (lambda (x1 y1 x2 y2 r g b)
    (Gfx.draw_line (clx (rnd x1)) (cly (rnd y1)) (clx (rnd x2)) (cly (rnd y2)) r g b)))

;; 字符串像素宽度：CJK/全角 12px、ASCII 7px（12px 字模的实测步进）
(define tw
  (lambda (s)
    (define i 0)
    (define n (String.length s))
    (define w 0)
    (begin
      (while (< i n)
        (begin
          (if (< (String.charCodeAt i s) 11904)
              (set! w (+ w 7))
              (set! w (+ w 12)))
          (set! i (+ i 1))))
      w)))

;; 12px 文本（左上角锚点）
(define dt (lambda (s x y r g b) (Gfx.draw_text s (rnd x) (rnd y) r g b)))

;; 12px 文本（居中锚点）
(define dtc
  (lambda (s cx cy r g b)
    (Gfx.draw_text_centered 1 s (rnd cx) (rnd cy) r g b 1)))

;; 右对齐文本
(define dtr
  (lambda (s xr y r g b)
    (Gfx.draw_text s (rnd (- xr (tw s))) (rnd y) r g b)))

;; 一枚按钮（底板 + 描边 + 居中标签；on = 当前工具高亮）
(define draw_btn
  (lambda (x y w h label on)
    (begin
      (if on
          (Gfx.fill_rect x y w h 46 82 126)
          (Gfx.fill_rect x y w h 34 40 54))
      (if on
          (Gfx.draw_rect x y w h 116 178 232)
          (Gfx.draw_rect x y w h 62 72 90))
      (dtc label (+ x (/ w 2.0)) (+ y (/ h 2.0)) 226 232 244))))

;; ============================================================================
;; 状态（跨拍存活的东西才放这里；临时量一律在 lambda 体内 define）
;; ============================================================================

(define atoms (new_list))     ; 原子表：每条 = (id 元素下标 x y 键表)
(define next_id 1)            ; 下一个原子 id
(define mode 0)               ; 0=选择 1=放置原子 2=成键 3=删除
(define cur_ei E_C)           ; 放置模式下的元素下标
(define cur_order 1)          ; 成键模式下的键级（1/2/3）
(define sel_id -1)            ; 选中的原子 id（-1 = 无）
(define drag_id -1)           ; 正在拖动的原子 id
(define arm_id -1)            ; 成键模式已按下的起点原子 id（-1 = 无）
(define view 0)               ; 0=编辑视图 1=三维视图
(define style 0)              ; 三维画法：0=球棍 1=比例 2=填充
(define yaw 0.6)              ; 三维视角：偏航（弧度）
(define pitch 0.32)           ; 三维视角：俯仰（弧度）
(define rot_on 0)             ; 三维视图里是否正在拖动视角
(define rot_x 0)              ; 视角拖动参考点
(define rot_y 0)
(define press_x 0)            ; 本次按下点（点按 vs 拖动判据）
(define press_y 0)
(define status "就绪")        ; 底栏状态文本
(define ttx 0)                ; 本拍触点
(define tty 0)
(define last_cx 160)          ; 最后一次点按画布的位置（基团落点）
(define last_cy 107)
(define touch_dn 0)           ; 手指是否在被跟踪（1/0）
(define hist (new_list))      ; 撤销栈（每项是整个结构的一份深拷贝）
(define m_valid 0)            ; 三维模型是否与当前二维结构一致
(define m_scale 30.0)         ; 三维模型：每键长单位折合的像素数
(define ts 0)                 ; 定时器编号

;; 三维模型（跨函数共享的真实状态）
(define coords (new_list))    ; 松弛中的坐标：每项 (x y z)
(define bonds3 (new_list))    ; 三维键表：每项 (i j 键级)
(define nbrs (new_list))      ; 每个原子的邻接表：每项 ((邻居下标 键级) ...)
(define gang (new_list))      ; 每个原子的理想键角（弧度）
(define excl (new_list))      ; n*n 排除矩阵（1 = 1-2 / 1-3 对，不参与非键排斥）
(define comps (new_list))     ; 每个原子所属连通分量编号（碎片并排摆放用）
(define flat2 (new_list))     ; 每个原子的二维坐标（放置时的方位角偏好）
(define gplaced (new_list))   ; 放置过程中的"已定位"标记
(define ringl (new_list))     ; 每个原子所在最小环的大小（99 = 无环）
(define arom (new_list))      ; 每个原子是否"芳香环上"（环内一单一双 + 六元环）
(define m_nodes (new_list))   ; 模型节点：每项 (元素下标 x y z 范德华半径因子)
(define proj (new_list))      ; 本帧投影结果：每项 (px py z 半径)
(define packs (new_list))     ; 深度排序用：每项 (z 节点下标)

;; ============================================================================
;; 元素表访问
;; ============================================================================

(define e_sym (lambda (ei) (get_item (get_item elems ei) 0)))
(define e_cr (lambda (ei) (get_item (get_item elems ei) 1)))    ; 共价半径（Å）
(define e_vdw (lambda (ei) (get_item (get_item elems ei) 2)))   ; 范德华半径（Å）
(define e_rr (lambda (ei) (get_item (get_item elems ei) 3)))
(define e_rg (lambda (ei) (get_item (get_item elems ei) 4)))
(define e_rb (lambda (ei) (get_item (get_item elems ei) 5)))

;; 符号 → 元素下标（载入文件用；不到 10 项，线性扫描即可；找不到给碳）
(define elem_index
  (lambda (sym)
    (define i 0)
    (define n (length elems))
    (define r E_C)
    (begin
      (while (< i n)
        (begin
          (if (String.equals (get_item (get_item elems i) 0) sym)
              (begin (set! r i) break)
              #f)
          (set! i (+ i 1))))
      r)))

;; ============================================================================
;; 原子 / 键的数据模型
;;
;;   原子记录 = (id 元素下标 x y 键表)；键记录 = (对方id 键级)。
;;   键在两端各存一条（互为镜像）：遍历时只画「对方 id 更大」的那一端。
;; ============================================================================

(define a_id (lambda (a) (get_item a 0)))
(define a_ei (lambda (a) (get_item a 1)))
(define a_x (lambda (a) (get_item a 2)))
(define a_y (lambda (a) (get_item a 3)))
(define a_bl (lambda (a) (get_item a 4)))

(define mk_atom
  (lambda (id ei x y)
    (cons id (cons ei (cons x (cons y (cons (new_list) (new_list))))))))

;; 原子下标（找不到返回 -1）
(define atom_index
  (lambda (id)
    (define i 0)
    (define n (length atoms))
    (define r -1)
    (begin
      (while (< i n)
        (begin
          (if (== (a_id (get_item atoms i)) id)
              (begin (set! r i) break)
              #f)
          (set! i (+ i 1))))
      r)))

;; 最近的原子 id（maxd 像素内没有则 -1）
(define nearest_atom
  (lambda (x y maxd)
    (define i 0)
    (define n (length atoms))
    (define best -1)
    (define bd 0.0)
    (define d 0.0)
    (define a #f)
    (begin
      (while (< i n)
        (begin
          (set! a (get_item atoms i))
          (set! d (Math.sqrt (+ (* (- x (a_x a)) (- x (a_x a)))
                                (* (- y (a_y a)) (- y (a_y a))))))
          (if (and (< d maxd) (or (== best -1) (< d bd)))
              (begin (set! best (a_id a)) (set! bd d))
              #f)
          (set! i (+ i 1))))
      best)))

;; 新原子（坐标夹在画布内），返回其 id
(define add_atom
  (lambda (ei x y)
    (define px (min2 (max2 x (+ CV_X0 ATOM_R)) (- CV_X1 ATOM_R)))
    (define py (min2 (max2 y (+ CV_Y0 ATOM_R)) (- CV_Y1 ATOM_R)))
    (define id next_id)
    (begin
      (push atoms (mk_atom id ei px py))
      (set! next_id (+ next_id 1))
      (set! m_valid 0)
      id)))

;; 在某个键表里把 other 的键级改成 order
(define set_order_in
  (lambda (bl other order)
    (define i 0)
    (define n (length bl))
    (begin
      (while (< i n)
        (begin
          (if (== (get_item (get_item bl i) 0) other)
              (begin (set_item! (get_item bl i) 1 order) break)
              #f)
          (set! i (+ i 1)))))))

;; 返回去掉 other 之后的键表（新表）
(define remove_bond_in
  (lambda (bl other)
    (define out (new_list))
    (define i 0)
    (define n (length bl))
    (begin
      (while (< i n)
        (begin
          (if (not (== (get_item (get_item bl i) 0) other))
              (push out (get_item bl i))
              #f)
          (set! i (+ i 1))))
      out)))

;; 两原子之间的键级（0 = 没有键）
(define bond_order
  (lambda (x y)
    (define idx (atom_index x))
    (define r 0)
    (define bl #f)
    (define i 0)
    (define n 0)
    (begin
      (if (>= idx 0)
          (begin
            (set! bl (a_bl (get_item atoms idx)))
            (set! n (length bl))
            (while (< i n)
              (begin
                (if (== (get_item (get_item bl i) 0) y)
                    (begin (set! r (get_item (get_item bl i) 1)) break)
                    #f)
                (set! i (+ i 1)))))
          #f)
      r)))

;; 成键 / 改键级（已存在则改写键级）
(define add_bond
  (lambda (x y order)
    (define ia (atom_index x))
    (define ib (atom_index y))
    (define ra #f)
    (define rb #f)
    (begin
      (if (or (< ia 0) (< ib 0))
          #f
          (begin
            (set! ra (get_item atoms ia))
            (set! rb (get_item atoms ib))
            (if (> (bond_order x y) 0)
                (begin
                  (set_order_in (a_bl ra) y order)
                  (set_order_in (a_bl rb) x order))
                (begin
                  (set_item! ra 4 (cons (mk2 y order) (a_bl ra)))
                  (set_item! rb 4 (cons (mk2 x order) (a_bl rb)))))
            (set! m_valid 0)))
      #t)))

;; 删键
(define del_bond
  (lambda (x y)
    (define ia (atom_index x))
    (define ib (atom_index y))
    (define ra #f)
    (define rb #f)
    (begin
      (if (and (>= ia 0) (>= ib 0))
          (begin
            (set! ra (get_item atoms ia))
            (set! rb (get_item atoms ib))
            (set_item! ra 4 (remove_bond_in (a_bl ra) y))
            (set_item! rb 4 (remove_bond_in (a_bl rb) x))
            (set! m_valid 0))
          #f)
      #t)))

;; 删原子（连带删掉所有指向它的键）
(define del_atom
  (lambda (id)
    (define out (new_list))
    (define i 0)
    (define n (length atoms))
    (define a #f)
    (begin
      (while (< i n)
        (begin
          (set! a (get_item atoms i))
          (if (== (a_id a) id) #f (push out a))
          (set! i (+ i 1))))
      (set! atoms out)
      (set! i 0)
      (set! n (length atoms))
      (while (< i n)
        (begin
          (set! a (get_item atoms i))
          (set_item! a 4 (remove_bond_in (a_bl a) id))
          (set! i (+ i 1))))
      (if (== sel_id id) (set! sel_id -1) #f)
      (set! m_valid 0)
      #t)))

;; 第 i 个原子的实际价态（= 全部键的键级之和）
(define valence_idx
  (lambda (i)
    (define bl (a_bl (get_item atoms i)))
    (define n (length bl))
    (define k 0)
    (define v 0)
    (begin
      (while (< k n)
        (begin
          (set! v (+ v (get_item (get_item bl k) 1)))
          (set! k (+ k 1))))
      v)))

;; 价态是否符合该元素的常见价
(define valence_ok
  (lambda (ei v)
    (cond ((== ei E_H) (== v 1))
          ((== ei E_C) (== v 4))
          ((== ei E_N) (or (== v 3) (== v 5)))
          ((== ei E_O) (== v 2))
          ((== ei E_S) (or (== v 2) (or (== v 4) (== v 6))))
          ((== ei E_P) (or (== v 3) (== v 5)))
          ((== ei E_F) (== v 1))
          (else (or (== v 1) (== v 3))))))   ; Cl/Br/I 与其它默认

;; 全结构键数（镜像存储，故除以 2）
(define bond_count
  (lambda ()
    (define i 0)
    (define n (length atoms))
    (define v 0)
    (begin
      (while (< i n)
        (begin
          (set! v (+ v (length (a_bl (get_item atoms i)))))
          (set! i (+ i 1))))
      (Math.floor (/ v 2)))))

;; 清空画布
(define clear_all
  (lambda ()
    (begin
      (set! atoms (new_list))
      (set! next_id 1)
      (set! sel_id -1)
      (set! drag_id -1)
      (set! arm_id -1)
      (set! m_valid 0)
      (set! status "已清空")
      #t)))

;; ---- 撤销（结构深拷贝）---------------------------------------------------

(define copy_struct
  (lambda ()
    (define out (new_list))
    (define i 0)
    (define n (length atoms))
    (define a #f)
    (define b #f)
    (define bl #f)
    (define j 0)
    (define m 0)
    (begin
      (while (< i n)
        (begin
          (set! a (get_item atoms i))
          (set! b (mk_atom (a_id a) (a_ei a) (a_x a) (a_y a)))
          (set! bl (a_bl a))
          (set! j 0)
          (set! m (length bl))
          (while (< j m)
            (begin
              (push (a_bl b) (mk2 (get_item (get_item bl j) 0)
                                  (get_item (get_item bl j) 1)))
              (set! j (+ j 1))))
          (push out b)
          (set! i (+ i 1))))
      out)))

(define push_undo
  (lambda ()
    (begin
      (push hist (copy_struct))
      (while (> (length hist) 24)
        (pop hist))
      #t)))

(define do_undo
  (lambda ()
    (begin
      (if (== (length hist) 0)
          (set! status "没有可撤销的操作")
          (begin
            (set! atoms (pop hist))
            (set! sel_id -1)
            (set! drag_id -1)
            (set! arm_id -1)
            (set! m_valid 0)
            (set! status "已撤销")))
      #t)))

;; ============================================================================
;; 保存 / 载入（纯文本 NANOMOL 格式，见文件头）
;; ============================================================================

(define MOL_PATH "data/molecule.txt")

(define save_body
  (lambda ()
    (define out "NANOMOL 1\n")
    (define i 0)
    (define n (length atoms))
    (define a #f)
    (define bl #f)
    (define j 0)
    (define m 0)
    (define bn #f)
    (begin
      (while (< i n)
        (begin
          (set! a (get_item atoms i))
          (set! out (String.concat out
                       (String.concat "A "
                         (String.concat (String.atom_to_string (a_id a))
                           (String.concat " "
                             (String.concat (a_sym (a_ei a))
                               (String.concat " "
                                 (String.concat (String.atom_to_string (rnd (a_x a)))
                                   (String.concat " "
                                     (String.concat (String.atom_to_string (rnd (a_y a)))
                                       "\n"))))))))))
          (set! i (+ i 1))))
      (set! i 0)
      (while (< i n)
        (begin
          (set! a (get_item atoms i))
          (set! bl (a_bl a))
          (set! j 0)
          (set! m (length bl))
          (while (< j m)
            (begin
              (set! bn (get_item bl j))
              (if (> (get_item bn 0) (a_id a))
                  (set! out (String.concat out
                               (String.concat "B "
                                 (String.concat (String.atom_to_string (a_id a))
                                   (String.concat " "
                                     (String.concat (String.atom_to_string (get_item bn 0))
                                       (String.concat " "
                                         (String.concat (String.atom_to_string (get_item bn 1))
                                           "\n"))))))))
                  #f)
              (set! j (+ j 1))))
          (set! i (+ i 1))))
      out)))

(define a_sym (lambda (ei) (e_sym ei)))

;; 按单字符分隔切分
(define split_on
  (lambda (s sep)
    (define out (new_list))
    (define cur "")
    (define i 0)
    (define n (String.length s))
    (begin
      (while (< i n)
        (begin
          (if (String.equals (String.charAt s i) sep)
              (begin (push out cur) (set! cur ""))
              (set! cur (String.concat cur (String.charAt s i))))
          (set! i (+ i 1))))
      (push out cur)
      out)))

;; 去掉行尾 \r（手改过换行的文件）
(define strip_cr
  (lambda (s)
    (define n (String.length s))
    (if (and (> n 0) (== (String.charCodeAt (- n 1) s) 13))
        (String.slice s 0 (- n 1))
        s)))

;; 幂等追加一步（只用于状态文本，失败不影响功能）
(define load_file
  (lambda ()
    (define txt #f)
    (define lines (new_list))
    (define i 0)
    (define n 0)
    (define ln "")
    (define tk (new_list))
    (define m 0)
    (define newid 0)
    (define ok #f)
    (begin
      (set! m_valid 0)
      (if (Fs.exists MOL_PATH)
          (begin
            (set! txt (Fs.read MOL_PATH))
            (if (null? txt)
                (set! status "存档读取失败")
                (begin
                  (set! atoms (new_list))
                  (set! next_id 1)
                  (set! lines (split_on txt "\n"))
                  (set! n (length lines))
                  (while (< i n)
                    (begin
                      (set! ln (strip_cr (get_item lines i)))
                      (set! tk (split_on ln " "))
                      (set! m (length tk))
                      (if (and (== m 5) (String.equals (get_item tk 0) "A"))
                          (begin
                            (set! newid (String.parseNumber (get_item tk 1)))
                            (push atoms (mk_atom newid
                                                 (elem_index (get_item tk 2))
                                                 (String.parseNumber (get_item tk 3))
                                                 (String.parseNumber (get_item tk 4))))
                            (if (>= newid next_id) (set! next_id (+ newid 1)) #f)
                            (set! ok #t))
                          #f)
                      (if (and (== m 4) (String.equals (get_item tk 0) "B"))
                          (add_bond (String.parseNumber (get_item tk 1))
                                    (String.parseNumber (get_item tk 2))
                                    (String.parseNumber (get_item tk 3)))
                          #f)
                      (set! i (+ i 1))))
                  (if ok
                      (set! status (String.concat "已载入 "
                                     (String.concat (String.atom_to_string (length atoms))
                                       (String.concat " 个原子 / "
                                         (String.concat (String.atom_to_string (bond_count)) " 根键")))))
                      (set! status "存档为空")))))
          (set! status "点左侧原子开始画分子"))
      #t)))

(define do_save
  (lambda ()
    (define txt "")
    (begin
      (if (== (length atoms) 0)
          (set! status "画布是空的，没什么可存")
          (begin
            (set! txt (save_body))
            (if (Fs.write MOL_PATH txt)
                (begin
                  (set! status (String.concat "已存 "
                                 (String.concat (String.atom_to_string (Fs.size MOL_PATH)) " 字节")))
                  (display "[chem] saved atoms=")
                  (display (length atoms))
                  (display " bonds=")
                  (display (bond_count))
                  (newline))
                (set! status "保存失败（写盘错误）"))))
      #t)))

;; ============================================================================
;; 基团放置
;;
;;   落点若在某个现有原子的 26px 内：沿「旧原子 → 落点」方向外推 GAP_LEN 作为锚点，
;;   再把锚点与旧原子连一根单键（= 取代基接上去）；否则锚点就在落点本身。
;; ============================================================================

(define place_group
  (lambda (gi x y)
    (define attach -1)
    (define a #f)
    (define dx 0.0)
    (define dy 0.0)
    (define d 0.0)
    (define ox 0.0)
    (define oy 0.0)
    (define q 0)
    (define ids (new_list))
    (define bl #f)
    (define i 0)
    (define n 0)
    (define bn #f)
    (begin
      (push_undo)
      (set! attach (nearest_atom x y 26))
      (if (< attach 0)
          (begin (set! ox (* 1.0 x)) (set! oy (* 1.0 y)))
          (begin
            (set! a (get_item atoms (atom_index attach)))
            (set! dx (- x (a_x a)))
            (set! dy (- y (a_y a)))
            (set! d (Math.sqrt (+ (* dx dx) (* dy dy))))
            (if (< d 1.0)
                (begin (set! dx 1.0) (set! dy 0.0) (set! d 1.0))
                #f)
            (set! ox (+ (a_x a) (* (/ dx d) GAP_LEN)))
            (set! oy (+ (a_y a) (* (/ dy d) GAP_LEN)))
            ;; 落点已有原子（在同一个位置连放两个基团）→ 沿同方向再退一格，
            ;; 免得两套基团叠在一起（叠在一起三维里会互相顶着，几何全乱）
            (set! q 0)
            (while (and (< q 4) (>= (nearest_atom ox oy 20) 0))
              (begin
                (set! ox (+ ox (* (/ dx d) GAP_LEN)))
                (set! oy (+ oy (* (/ dy d) GAP_LEN)))
                (set! q (+ q 1))))))
      ;; 建原子
      (set! bl (get_item (get_item groups gi) 1))
      (set! n (length bl))
      (while (< i n)
        (begin
          (set! bn (get_item bl i))
          (push ids (add_atom (elem_index (get_item bn 0))
                              (+ ox (get_item bn 1))
                              (+ oy (get_item bn 2))))
          (set! i (+ i 1))))
      ;; 建内部键
      (set! bl (get_item (get_item groups gi) 2))
      (set! n (length bl))
      (set! i 0)
      (while (< i n)
        (begin
          (set! bn (get_item bl i))
          (add_bond (get_item ids (get_item bn 0))
                    (get_item ids (get_item bn 1))
                    (get_item bn 2))
          (set! i (+ i 1))))
      ;; 接枝
      (if (>= attach 0)
          (add_bond (get_item ids 0) attach 1)
          #f)
      (set! mode 0)
      (set! status (String.concat "已放基团 " (get_item (get_item groups gi) 0)))
      (display "[chem] group=")
      (display (get_item (get_item groups gi) 0))
      (display " atoms=")
      (display (length atoms))
      (newline)
      #t)))

;; ============================================================================
;; 二维绘制（编辑视图）
;; ============================================================================

;; 画布底：深色 + 淡点阵网格
(define draw_canvas_bg
  (lambda ()
    (define i 0)
    (define j 0)
    (begin
      (Gfx.fill_rect CV_X0 CV_Y0 (- CV_X1 CV_X0) (- CV_Y1 CV_Y0)
                     C_CANVAS_R C_CANVAS_G C_CANVAS_B)
      (set! i (+ CV_X0 12))
      (while (< i CV_X1)
        (begin
          (set! j (+ CV_Y0 12))
          (while (< j CV_Y1)
            (begin
              (Gfx.set_pixel i j C_GRID_R C_GRID_G C_GRID_B)
              (set! j (+ j 23)))
          (set! i (+ i 23))))))))

;; 一根键（按键级画 1~3 条平行线，两端按原子半径留空）
(define draw_bond2d
  (lambda (x1 y1 x2 y2 order)
    (define dx (- x2 x1))
    (define dy (- y2 y1))
    (define d (Math.sqrt (+ (* dx dx) (* dy dy))))
    (define ux 0.0)
    (define uy 0.0)
    (define nx 0.0)
    (define ny 0.0)
    (define ax 0.0)
    (define ay 0.0)
    (define bx 0.0)
    (define by 0.0)
    (begin
      (if (< d 1.0)
          #f
          (begin
            (set! ux (/ dx d))
            (set! uy (/ dy d))
            (set! nx (- 0.0 uy))          ; 法线（垂直方向）
            (set! ny ux)
            (set! ax (+ x1 (* ux 9.0)))   ; 起点（留出原子半径）
            (set! ay (+ y1 (* uy 9.0)))
            (set! bx (- x2 (* ux 9.0)))   ; 终点
            (set! by (- y2 (* uy 9.0)))
            (if (== order 2)
                (begin
                  (line (+ ax (* nx -2.5)) (+ ay (* ny -2.5))
                        (+ bx (* nx -2.5)) (+ by (* ny -2.5))
                        C_BOND_R C_BOND_G C_BOND_B)
                  (line (+ ax (* nx 2.5)) (+ ay (* ny 2.5))
                        (+ bx (* nx 2.5)) (+ by (* ny 2.5))
                        C_BOND_R C_BOND_G C_BOND_B))
                (if (== order 3)
                    (begin
                      (line ax ay bx by C_BOND_R C_BOND_G C_BOND_B)
                      (line (+ ax (* nx -3.5)) (+ ay (* ny -3.5))
                            (+ bx (* nx -3.5)) (+ by (* ny -3.5))
                            C_BOND_R C_BOND_G C_BOND_B)
                      (line (+ ax (* nx 3.5)) (+ ay (* ny 3.5))
                            (+ bx (* nx 3.5)) (+ by (* ny 3.5))
                            C_BOND_R C_BOND_G C_BOND_B))
                    (line ax ay bx by C_BOND_R C_BOND_G C_BOND_B))))
            #t))))

;; 全部键（只画「对方 id 更大」的那一端，避免重复）
(define draw_bonds2d
  (lambda ()
    (define i 0)
    (define n (length atoms))
    (define a #f)
    (define b #f)
    (define bl #f)
    (define j 0)
    (define m 0)
    (define bn #f)
    (begin
      (while (< i n)
        (begin
          (set! a (get_item atoms i))
          (set! bl (a_bl a))
          (set! m (length bl))
          (set! j 0)
          (while (< j m)
            (begin
              (set! bn (get_item bl j))
              (if (> (get_item bn 0) (a_id a))
                  (begin
                    (set! b (get_item atoms (atom_index (get_item bn 0))))
                    (draw_bond2d (a_x a) (a_y a) (a_x b) (a_y b) (get_item bn 1)))
                  #f)
              (set! j (+ j 1))))
          (set! i (+ i 1)))))))

;; 一个原子：选中环 + 球体 + 元素符号 + 价态数字
(define draw_atom2d
  (lambda (i)
    (define a (get_item atoms i))
    (define ei (a_ei a))
    (define px (rnd (a_x a)))
    (define py (rnd (a_y a)))
    (define cr (e_rr ei))
    (define cg (e_rg ei))
    (define cb (e_rb ei))
    (define v 0)
    (define lum 0)
    (begin
      (if (== (a_id a) sel_id)
          (Gfx.draw_circle px py (+ ATOM_R 2) C_ACC_R C_ACC_G C_ACC_B)
          #f)
      ;; 球体（两层同心圆，模拟一点明暗）
      (Gfx.fill_circle_aa px py ATOM_R
                          (rnd (* cr 0.55)) (rnd (* cg 0.55)) (rnd (* cb 0.55)) 1)
      (Gfx.fill_circle_aa (- px 1) (- py 2) (- ATOM_R 2) cr cg cb 1)
      ;; 元素符号（深色原子用亮字，浅色原子用深字）
      (set! lum (rnd (+ (* cr 0.3) (+ (* cg 0.59) (* cb 0.11)))))
      (if (> lum 150)
          (dtc (e_sym ei) px (+ py 1) 24 28 36)
          (dtc (e_sym ei) px (+ py 1) 238 242 250))
      ;; 实际价态（右上方小牌；绿 = 符合常见价，琥珀 = 不符合）
      (set! v (valence_idx i))
      (Gfx.fill_rect (+ px 7) (- py 20) (+ 7 (* 7 (String.length (get_item dstr v)))) 14
                     C_CANVAS_R C_CANVAS_G C_CANVAS_B)
      (if (valence_ok ei v)
          (dt (get_item dstr v) (+ px 9) (- py 20) C_OK_R C_OK_G C_OK_B)
          (dt (get_item dstr v) (+ px 9) (- py 20) C_BAD_R C_BAD_G C_BAD_B)))))

;; 价态数字用字符串（预置，避免每帧 String.atom_to_string 制造垃圾）
(define dstr
  '("0" "1" "2" "3" "4" "5" "6" "7" "8" "9" "10" "11" "12" "13" "14"))

(define draw_atoms2d
  (lambda ()
    (define i 0)
    (define n (length atoms))
    (begin
      (while (< i n)
        (begin
          (draw_atom2d i)
          (set! i (+ i 1)))))))

;; 顶栏：标题 + 工具徽标 + 原子数（右侧 46x16 归退出按钮，故计数止于 x=264）
(define draw_top
  (lambda ()
    (define badge "选择")
    (begin
      (Gfx.fill_rect 0 0 SW TOP_H C_TOP_R C_TOP_G C_TOP_B)
      (dt "分子绘图" 4 3 C_TXT_R C_TXT_G C_TXT_B)
      (if (== view 1)
          (begin
            (if (== style 0) (set! badge "球棍模型") #f)
            (if (== style 1) (set! badge "比例模型") #f)
            (if (== style 2) (set! badge "填充模型") #f))
          (begin
            (if (== mode 0) (set! badge "选择") #f)
            (if (== mode 1) (set! badge (String.concat "原子 " (e_sym cur_ei))) #f)
            (if (== mode 2) (set! badge (String.concat "键 " (get_item dstr cur_order))) #f)
            (if (== mode 3) (set! badge "删除") #f)))
      (Gfx.fill_rect 56 2 (+ (tw badge) 8) 14 44 56 76)
      (dt badge 60 3 C_ACC_R C_ACC_G C_ACC_B)
      (dtr (String.concat (String.atom_to_string (length atoms)) "原子")
           264 3 C_DIM_R C_DIM_G C_DIM_B))))

;; 左栏：8 个原子按钮 + 单/双/三 + 选择/删除
(define draw_left
  (lambda ()
    (define i 0)
    (define col 0)
    (define row 0)
    (define x 0)
    (define y 0)
    (begin
      (Gfx.fill_rect 0 TOP_H LEFT_W (- BOT_Y TOP_H) C_PANEL_R C_PANEL_G C_PANEL_B)
      (Gfx.fill_rect LEFT_W TOP_H 1 (- BOT_Y TOP_H) 44 52 68)
      (while (< i 8)
        (begin
          (set! col (Math.floor (/ i 2.0)))
          (set! row (- i (* 2 col)))
          (set! x (+ LA_X0 (* LA_X1 row)))
          (set! y (+ LA_Y0 (* LA_DY col)))
          (draw_btn x y LA_W LA_H (e_sym i) (and (== mode 1) (== cur_ei i)))
          (set! i (+ i 1))))
      (draw_btn LT_X LT_Y0 LT_W LT_H "单" (and (== mode 2) (== cur_order 1)))
      (draw_btn LT_X (+ LT_Y0 LT_DY) LT_W LT_H "双" (and (== mode 2) (== cur_order 2)))
      (draw_btn LT_X (+ LT_Y0 (* 2 LT_DY)) LT_W LT_H "三"
                (and (== mode 2) (== cur_order 3)))
      (draw_btn LT_X (+ LT_Y0 (* 3 LT_DY)) LT_W LT_H "选择" (== mode 0))
      (draw_btn LT_X (+ LT_Y0 (* 4 LT_DY)) LT_W LT_H "删除" (== mode 3)))))

;; 右栏：常用基团
(define draw_right
  (lambda ()
    (define i 0)
    (define n (length groups))
    (begin
      (Gfx.fill_rect RIGHT_X TOP_H (- SW RIGHT_X) (- BOT_Y TOP_H)
                     C_PANEL_R C_PANEL_G C_PANEL_B)
      (Gfx.fill_rect (- RIGHT_X 1) TOP_H 1 (- BOT_Y TOP_H) 44 52 68)
      (while (< i n)
        (begin
          (draw_btn RG_X (+ RG_Y0 (* RG_DY i)) RG_W RG_H
                    (get_item (get_item groups i) 0) #f)
          (set! i (+ i 1)))))))

;; 底栏：第一行按钮 + 第二行状态
(define draw_bottom
  (lambda ()
    (define s status)
    (begin
      (Gfx.fill_rect 0 BOT_Y SW (- SH BOT_Y) C_BOT_R C_BOT_G C_BOT_B)
      (if (== view 0)
          (begin
            (draw_btn BTN_X0 BTN_Y BTN_W BTN_H "清空" #f)
            (draw_btn (+ BTN_X0 BTN_DX) BTN_Y BTN_W BTN_H "撤销" #f)
            (draw_btn (+ BTN_X0 (* 2 BTN_DX)) BTN_Y BTN_W BTN_H "保存" #f)
            (draw_btn (+ BTN_X0 (* 3 BTN_DX)) BTN_Y BTN_W BTN_H "3D" #f))
          (begin
            (draw_btn BTN_X0 BTN_Y BTN_W BTN_H "球棍" (== style 0))
            (draw_btn (+ BTN_X0 BTN_DX) BTN_Y BTN_W BTN_H "比例" (== style 1))
            (draw_btn (+ BTN_X0 (* 2 BTN_DX)) BTN_Y BTN_W BTN_H "填充" (== style 2))
            (draw_btn (+ BTN_X0 (* 3 BTN_DX)) BTN_Y BTN_W BTN_H "返回" #f)))
      (if (> (tw s) (- SW 8))
          (set! s (String.concat (String.slice s 0 24) "…"))
          #f)
      (dt s 4 (+ BOT_Y 24) C_DIM_R C_DIM_G C_DIM_B))))

;; 编辑视图整屏
(define draw_editor
  (lambda ()
    (define i 0)
    (define a #f)
    (begin
      (Gfx.fill_rect 0 0 SW SH C_PAGE_R C_PAGE_G C_PAGE_B)
      (draw_canvas_bg)
      (draw_bonds2d)
      (draw_atoms2d)
      ;; 成键模式下已按下起点：从起点到手指画一条预览线
      (if (and (== mode 2) (>= arm_id 0))
          (begin
            (set! i (atom_index arm_id))
            (if (>= i 0)
                (begin
                  (set! a (get_item atoms i))
                  (line (a_x a) (a_y a) ttx tty 90 150 200))
                #f))
          #f)
      (if (== (length atoms) 0)
          (begin
            (dtc "点左侧原子，再点这里放置" 160 92 C_DIM_R C_DIM_G C_DIM_B)
            (dtc "选键级后可拖拽成键" 160 110 C_DIM_R C_DIM_G C_DIM_B))
          #f)
      (draw_top)
      (draw_left)
      (draw_right)
      (draw_bottom)
      (EX.draw_button)
      (Gfx.refresh))))

;; ============================================================================
;; 三维构型：化学规则驱动的分子几何
;;
;;   为什么不能"把二维坐标抬起来揉一揉"：甲烷的四个氢在正四面体顶点上，而"平面上
;;   四条 109.47° 的键"是个**无键角应变**的鞍点——只做键长/排斥松弛会安稳地停在
;;   平面构型上，得到化学上错误的结构。因此三维几何必须由**成键环境**推出来：
;;
;;   ① **价键几何（理想键角）**——按每个原子的成键环境定：
;;        含三键（sp）        → 直线 180°
;;        含双键（sp2）       → 三角平面 120°
;;        全单键、配位数 ≥3   → 四面体 109.47°
;;        醚氧 / 硫醚 / 胺氮  → 104.5° / 100° / 107°（孤对电子压角）
;;      三角平面与四面体不是"偏好"而是**由键角方程定死**的：三个两两 120° 的键必然
;;      共面（Gram 矩阵秩 2），四个两两 109.47° 的键必然构成正四面体（秩 3）。
;;   ② **理想键长**——共价半径之和（C–H 1.07、C–O 1.42、C–N 1.47、C–C 1.52Å…），
;;      双键 ×0.87、三键 ×0.78；内部单位 1.0 = C–C 单键 1.54Å，与球半径同一标尺。
;;   ③ **构型放置（BFS 锥面求交）**——从第一个原子起逐个放置：新键方向要与该原子
;;      已放置的邻键成理想键角，即单位球上若干"圆锥"的交：
;;          已有 1 个邻键 → 圆锥上取一解（方位角取贴近二维画法方向的解）；
;;          已有 2 个邻键 → 两解（关于两邻键张成的平面镜像），取贴近二维方向者；
;;          已有 3 个邻键 → 唯一解 = −（三个单位向量之和），正四面体的第 4 个顶点。
;;      这样甲烷一次就落在正四面体上，苯环一次就落在平面六边形上，炔烃是直线。
;;      圆锥上/镜像两解的自由度用"离已放置原子最远"来挑，避免二维画法叠在一起时
;;      三维一上来就挤成一团。
;;   ④ **能量最小化**——三条平方项的力场：键长 (d−L)²、键角 KA·(cosφ−cosθ)²
;;      （用 cos 而非角度：梯度无 1/sin 奇点）、非键排斥 KR·max(0,dm−d)²
;;      （1-2、1-3 对排除）。每轮累加解析梯度→按步长更新并限幅，先跑一段"只键长+
;;      排斥"把环的闭合键拉开到位，再加键角项一起收敛。初始构型已是化学正确的，
;;      这一步只做微调（并负责把环闭合、把张力摊到整圈）。
;;   ⑤ 多个互不相连的碎片：各自独立放置，最后按包围半径并排摆开，避免叠在一起。
;;
;;   已知限制：不识别手性中心与顺反异构（同一张图给出确定性的一种构型）；
;;   键级按用户所画，不自动判定共轭/共振（画成单键就是单键几何）。
;; ============================================================================

;; ---- 三维向量（三元列表 (x y z)）------------------------------------------

(define v3 (lambda (x y z) (cons x (cons y (cons z (new_list))))))
(define vx (lambda (v) (get_item v 0)))
(define vy (lambda (v) (get_item v 1)))
(define vz (lambda (v) (get_item v 2)))
(define v_dot
  (lambda (a b) (+ (* (vx a) (vx b)) (+ (* (vy a) (vy b)) (* (vz a) (vz b))))))
(define v_cross
  (lambda (a b)
    (v3 (- (* (vy a) (vz b)) (* (vz a) (vy b)))
        (- (* (vz a) (vx b)) (* (vx a) (vz b)))
        (- (* (vx a) (vy b)) (* (vy a) (vx b))))))
(define v_len
  (lambda (a) (Math.sqrt (+ (* (vx a) (vx a)) (+ (* (vy a) (vy a)) (* (vz a) (vz a)))))))
(define v_unit
  (lambda (a)
    (define l (v_len a))
    (if (< l 0.000001)
        (v3 1.0 0.0 0.0)
        (v3 (/ (vx a) l) (/ (vy a) l) (/ (vz a) l)))))
(define v_add (lambda (a b) (v3 (+ (vx a) (vx b)) (+ (vy a) (vy b)) (+ (vz a) (vz b)))))
(define v_sub (lambda (a b) (v3 (- (vx a) (vx b)) (- (vy a) (vy b)) (- (vz a) (vz b)))))
(define v_mul (lambda (a s) (v3 (* (vx a) s) (* (vy a) s) (* (vz a) s))))
(define v_cl1 (lambda (c) (if (< c -1.0) -1.0 (if (> c 1.0) 1.0 c))))

;; 原子 i 的位置（三维列表，就地可改）
(define apos (lambda (i) (get_item coords i)))

;; 把 3 元列表 p 平移 d 倍 s（就地）
(define v_shift!
  (lambda (p d s)
    (begin
      (set_item! p 0 (+ (get_item p 0) (* (vx d) s)))
      (set_item! p 1 (+ (get_item p 1) (* (vy d) s)))
      (set_item! p 2 (+ (get_item p 2) (* (vz d) s))))))

;; ---- 建拓扑：键表 + 邻接表（原子下标）------------------------------------

(define build_topo
  (lambda ()
    (define n (length atoms))
    (define i 0)
    (define k 0)
    (define j 0)
    (define a #f)
    (define bl #f)
    (define m 0)
    (define bn #f)
    (begin
      (set! bonds3 (new_list))
      (set! nbrs (new_list))
      (while (< i n)
        (begin (push nbrs (new_list)) (set! i (+ i 1))))
      (set! i 0)
      (while (< i n)
        (begin
          (set! a (get_item atoms i))
          (set! bl (a_bl a))
          (set! m (length bl))
          (set! k 0)
          (while (< k m)
            (begin
              (set! bn (get_item bl k))
              (if (> (get_item bn 0) (a_id a))
                  (begin
                    (set! j (atom_index (get_item bn 0)))
                    (push bonds3 (cons i (cons j (cons (get_item bn 1) (new_list)))))
                    (push (get_item nbrs i) (mk2 j (get_item bn 1)))
                    (push (get_item nbrs j) (mk2 i (get_item bn 1))))
                  #f)
              (set! k (+ k 1))))
          (set! i (+ i 1))))
      #t)))

;; ---- 环检测：每个原子经过的最小环大小（BFS 走"绕开这条边"的最短路）--------
(define bfs_len
  (lambda (from to ban1 ban2)
    (define n (length atoms))
    (define dist (new_list))
    (define q (new_list))
    (define i 0)
    (define cur 0)
    (define p 0)
    (define nb #f)
    (define m 0)
    (define k 0)
    (define j 0)
    (define res 999)
    (define blocked #f)
    (begin
      (while (< i n)
        (begin (push dist -1) (set! i (+ i 1))))
      (set_item! dist from 0)
      (push q from)
      (set! cur 0)
      (while (< cur (length q))
        (begin
          (set! p (get_item q cur))
          (if (== p to)
              (begin
                (set! res (get_item dist p))
                (set! cur (length q)))
              (begin
                (set! nb (get_item nbrs p))
                (set! m (length nb))
                (set! k 0)
                (while (< k m)
                  (begin
                    (set! j (get_item (get_item nb k) 0))
                    (set! blocked (or (and (== p ban1) (== j ban2))
                                      (and (== p ban2) (== j ban1))))
                    (if (and (not blocked) (== (get_item dist j) -1))
                        (begin
                          (set_item! dist j (+ (get_item dist p) 1))
                          (push q j))
                        #f)
                    (set! k (+ k 1))))
                (set! cur (+ cur 1))))))
      res)))

;; 原子 i 所在的最小环大小（无环返回 99）
(define ring_size
  (lambda (i)
    (define nb (get_item nbrs i))
    (define m (length nb))
    (define k 0)
    (define best 999)
    (define d 0)
    (define j 0)
    (begin
      (while (< k m)
        (begin
          (set! j (get_item (get_item nb k) 0))
          (set! d (bfs_len j i i j))
          (if (< (+ d 1) best) (set! best (+ d 1)) #f)
          (set! k (+ k 1))))
      best)))

(define build_ringl
  (lambda ()
    (define n (length atoms))
    (define i 0)
    (begin
      (set! ringl (new_list))
      (while (< i n)
        (begin (push ringl (ring_size i)) (set! i (+ i 1))))
      #t)))

;; 两原子是否成键（按下标）
(define bonded_idx
  (lambda (a b)
    (define nb (get_item nbrs a))
    (define m (length nb))
    (define k 0)
    (define r #f)
    (begin
      (while (< k m)
        (begin
          (if (== (get_item (get_item nb k) 0) b) (begin (set! r #t) break) #f)
          (set! k (+ k 1))))
      r)))

;; 中心 i 上的一对邻键 (a,b) 的目标键角：
;;   · 三元环的两个环内键 → 60°（小环的内角就是这样，硬要 109° 只会把环撑爆）
;;   · 四元环的环内键对 → 90° 上限
;;   · 其余 → 该原子的价键几何理想角（sp 180 / sp2 120 / sp3 109.47 / 醚氧 104.5 …）
(define pair_angle
  (lambda (i a b)
    (define th (get_item gang i))
    (define rs (get_item ringl i))
    (begin
      (if (== rs 3)
          (if (bonded_idx a b) (set! th 1.04719755119660) #f)
          #f)
      (if (== rs 4)
          (if (and (< (get_item ringl a) 5) (< (get_item ringl b) 5))
              (if (> th 1.57079632679490) (set! th 1.57079632679490) #f)
              #f)
          #f)
      th)))

;; ---- 每个原子的理想键角（弧度）--------------------------------------------
;;   端基（只有 1 根键）没有键角约束，给 109.47° 占位（不会被用到）
(define build_gang
  (lambda ()
    (define n (length atoms))
    (define i 0)
    (define k 0)
    (define m 0)
    (define mo 0)
    (define nd 0)
    (define ei 0)
    (define th 1.9106)
    (define nb #f)
    (begin
      (set! gang (new_list))
      (while (< i n)
        (begin
          (set! nb (get_item nbrs i))
          (set! m (length nb))
          (set! mo 0)
          (set! nd 0)
          (set! k 0)
          (while (< k m)
            (begin
              (if (> (get_item (get_item nb k) 1) mo)
                  (set! mo (get_item (get_item nb k) 1))
                  #f)
              (if (>= (get_item (get_item nb k) 1) 2)
                  (set! nd (+ nd 1))
                  #f)
              (set! k (+ k 1))))
          (set! ei (a_ei (get_item atoms i)))
          (set! th (cond ((<= m 1) 1.9106)                               ; 端基
                         ((and (== m 2) (== nd 2)) 3.14159265358979)     ; O=C=O / 丙二烯中心：180°
                         ((>= mo 3) 3.14159265358979)                    ; sp：180°
                         ((>= mo 2) 2.09439510239320)                    ; sp2：120°
                         ((== ei E_O) (if (== m 2) 1.8235 1.9106))       ; 醚/水 ~104.5°
                         ((== ei E_S) (if (== m 2) 1.7453 1.9106))       ; 硫醚 ~100°
                         ((== ei E_N) 1.8675)                            ; 胺氮 ~107°
                         (else 1.9106)))                                 ; 四面体 109.47°
          ;; 配位数 > 4（超价，只可能是画错了）：取球面均分的键角 acos(-1/(m-1))，
          ;; 免得 5 个以上方向硬挤 109.47° 把整个结构拉变形（价态牌此时是琥珀色）
          (if (> m 4)
              (set! th (Math.atan2 (Math.sqrt (- 1.0 (* (/ -1.0 (- m 1.0))
                                                        (/ -1.0 (- m 1.0)))))
                                   (/ -1.0 (- m 1.0))))
              #f)
          (push gang th)
          (set! i (+ i 1))))
      #t)))

;; ---- 排除矩阵（1-2、1-3 对不进非键排斥）----------------------------------

(define build_excl
  (lambda ()
    (define n (length atoms))
    (define i 0)
    (define k 0)
    (define q 0)
    (define j 0)
    (define l 0)
    (define m 0)
    (define mq 0)
    (define nb #f)
    (define nk #f)
    (begin
      (set! excl (new_list))
      (while (< i (* n n))
        (begin (push excl 0) (set! i (+ i 1))))
      (set! i 0)
      (while (< i n)
        (begin
          (set! nb (get_item nbrs i))
          (set! m (length nb))
          (set! k 0)
          (while (< k m)
            (begin
              (set! j (get_item (get_item nb k) 0))
              (set_item! excl (+ (* i n) j) 1)
              (set_item! excl (+ (* j n) i) 1)
              ;; j 的邻居（1-3）
              (set! nk (get_item nbrs j))
              (set! mq (length nk))
              (set! q 0)
              (while (< q mq)
                (begin
                  (set! l (get_item (get_item nk q) 0))
                  (set_item! excl (+ (* i n) l) 1)
                  (set_item! excl (+ (* l n) i) 1)
                  (set! q (+ q 1))))
              (set! k (+ k 1))))
          (set! i (+ i 1))))
      #t)))

;; ---- 芳香环判定：六元环上"一单一双"的原子（Kekulé 结构）-------------------
;;   真实的苯环六个键等长（1.39~1.40Å，介于单双之间），而按 Kekulé 画法单双交替会
;;   得到 1.32/1.52 的梅花形。这里把这类环上的键按 1.5 级处理（×0.935），苯环就是
;;   正六边形；环己烷（全单键，环内键级和 = 2）不受影响。
(define build_arom
  (lambda ()
    (define n (length atoms))
    (define i 0)
    (define k 0)
    (define m 0)
    (define j 0)
    (define o 0)
    (define sum 0)
    (define inr 0)
    (define rs 0)
    (define nb #f)
    (begin
      (set! arom (new_list))
      (while (< i n)
        (begin
          (set! rs (get_item ringl i))
          (set! nb (get_item nbrs i))
          (set! m (length nb))
          (set! sum 0)
          (set! inr 0)
          (set! k 0)
          (while (< k m)
            (begin
              (set! j (get_item (get_item nb k) 0))
              (set! o (get_item (get_item nb k) 1))
              (if (and (== rs 6) (== (get_item ringl j) 6))
                  (begin
                    (set! inr (+ inr 1))
                    (set! sum (+ sum o)))
                  #f)
              (set! k (+ k 1))))
          (push arom (if (and (== inr 2) (== sum 3)) 1 0))
          (set! i (+ i 1))))
      #t)))

;; ---- 理想键长（内部单位：1.0 = C–C 单键 1.54Å）---------------------------

(define bond_len
  (lambda (i j order)
    (define li (/ (+ (e_cr (a_ei (get_item atoms i))) (e_cr (a_ei (get_item atoms j))))
                  1.54))
    (begin
      (if (== order 2) (set! li (* li 0.87)) #f)
      (if (== order 3) (set! li (* li 0.78)) #f)
      ;; 芳香环上的键按 1.5 级处理（等长），与按哪种 Kekulé 画法无关
      (if (and (<= order 2)
               (== (get_item arom i) 1)
               (== (get_item arom j) 1))
          (set! li (* (/ (+ (e_cr (a_ei (get_item atoms i)))
                            (e_cr (a_ei (get_item atoms j))))
                         1.54)
                      0.935))
          #f)
      li)))

;; ---- 二维画法方向（放置时的方位角偏好；单位化，z=0）--------------------

(define pref_dir
  (lambda (i j)
    (define dx (- (vx (get_item flat2 j)) (vx (get_item flat2 i))))
    (define dy (- (vy (get_item flat2 j)) (vy (get_item flat2 i))))
    (define l (Math.sqrt (+ (* dx dx) (* dy dy))))
    (if (< l 0.001)
        (v3 0.0 0.0 0.0)
        (v3 (/ dx l) (/ dy l) 0.0))))

;; 候选位置 (px py pz) 到所有已放置原子的最小距离（越小越挤；skip 为跳过自身）
(define far_score
  (lambda (px py pz skip)
    (define n (length atoms))
    (define i 0)
    (define best 999.0)
    (define p #f)
    (define d 0.0)
    (begin
      (while (< i n)
        (begin
          (if (and (== (get_item gplaced i) 1) (not (== i skip)))
              (begin
                (set! p (apos i))
                (set! d (Math.sqrt (+ (* (- px (vx p)) (- px (vx p)))
                                      (+ (* (- py (vy p)) (- py (vy p)))
                                         (* (- pz (vz p)) (- pz (vz p)))))))
                (if (< d best) (set! best d) #f))
              #f)
          (set! i (+ i 1))))
      best)))

;; ---- 新键方向：与已放置邻键成理想键角 ------------------------------------
;;   原理：单位球上"与 u 成角 θ"的点构成一个圆锥；k 个邻键 → k 个圆锥求交。
(define dir_new
  (lambda (i j ord)
    (define th (get_item gang i))
    (define L (bond_len i j ord))
    (define pi #f)
    (define cand #f)
    (define best #f)
    (define bestsc -1.0)
    (define sc 0.0)
    (define ci 0)
    (define pi2 #f)
    (define nb (get_item nbrs i))
    (define m (length nb))
    (define us (new_list))
    (define k 0)
    (define idx 0)
    (define u #f)
    (define u1 #f)
    (define u2 #f)
    (define t #f)
    (define e1 #f)
    (define e2 #f)
    (define pref #f)
    (define phi 0.0)
    (define s #f)
    (define c1 0.0)
    (define al 0.0)
    (define be 0.0)
    (define nn #f)
    (define d1 #f)
    (define d2 #f)
    (define d #f)
    (begin
      (while (< k m)
        (begin
          (set! idx (get_item (get_item nb k) 0))
          (if (and (== (get_item gplaced idx) 1) (not (== idx j)))
              (push us (v_unit (v_sub (apos idx) (apos i))))
              #f)
          (set! k (+ k 1))))
      (set! k (length us))
      (set! pref (pref_dir i j))
      (cond
        ;; 还没有已放置的邻键：取二维方向，退化则取 +x
        ((== k 0)
         (set! d (if (< (v_len pref) 0.5) (v3 1.0 0.0 0.0) pref)))
        ;; 1 个邻键：圆锥上取一解，方位角尽量贴近二维方向
        ((== k 1)
         (begin
           (set! u1 (get_item us 0))
           (set! pi (apos i))
           (set! t (v3 0.0 0.0 1.0))
           (if (> (Math.abs (v_dot t u1)) 0.9) (set! t (v3 0.0 1.0 0.0)) #f)
           (set! e1 (v_unit (v_sub t (v_mul u1 (v_dot t u1)))))
           (set! e2 (v_cross u1 e1))
           (if (> (v_len pref) 0.5)
               (set! phi (Math.atan2 (v_dot pref e2) (v_dot pref e1)))
               (set! phi 0.0))
           ;; 圆锥上的方位角有自由度：取 8 个候选（每 45°），挑**离已放置原子最远**的那个
           ;; （二维方向只用来给 0 号候选定位）。这样即使二维画法把原子叠在一起，
           ;; 三维里也不会一上来就挤成一团。
           (set! best #f) (set! bestsc -1.0) (set! ci 0)
           (while (< ci 8)
             (begin
               (set! cand (v_add (v_mul u1 (Math.cos th))
                                 (v_mul (v_add (v_mul e1 (Math.cos (+ phi (* 0.785398 ci))))
                                               (v_mul e2 (Math.sin (+ phi (* 0.785398 ci)))))
                                        (Math.sin th))))
               (set! pi2 (v_add pi (v_mul cand L)))
               (set! sc (far_score (vx pi2) (vy pi2) (vz pi2) i))
               (if (> sc bestsc)
                   (begin (set! bestsc sc) (set! best cand))
                   #f)
               (set! ci (+ ci 1))))
           (set! d best)))
        ;; ≥3 个邻键：唯一解 = −（单位向量之和）—— 正四面体的第 4 个顶点
        ((>= k 3)
         (begin
           (set! s (v3 0.0 0.0 0.0))
           (set! m 0)
           (while (< m k)
             (begin (set! s (v_add s (get_item us m))) (set! m (+ m 1))))
           (set! d (v_unit (v_mul s -1.0)))
           (if (< (v_len s) 0.05) (set! d (v3 0.0 1.0 0.0)) #f)))
        ;; 2 个邻键：两解（关于两邻键张成平面镜像），取贴近二维方向者
        (else
         (begin
           (set! u1 (get_item us 0))
           (set! u2 (get_item us 1))
           (set! s (v_unit (v_add u1 u2)))
           (set! c1 (v_dot u1 s))
           (set! nn (v_unit (v_cross u1 u2)))
           (if (or (< c1 0.05) (< (v_len (v_cross u1 u2)) 0.01))
               (begin
                 ;; 退化（两邻键近共线）：退回到垂直方向
                 (set! t (v3 0.0 0.0 1.0))
                 (if (> (Math.abs (v_dot t u1)) 0.9) (set! t (v3 0.0 1.0 0.0)) #f)
                 (set! e1 (v_unit (v_sub t (v_mul u1 (v_dot t u1)))))
                 (set! d (v_add (v_mul u1 (Math.cos th))
                                (v_mul e1 (Math.sin th)))))
               (begin
                 (set! al (v_cl1 (/ (Math.cos th) c1)))
                 (set! be (Math.sqrt (max2 0.0 (- 1.0 (* al al)))))
                 (set! d1 (v_add (v_mul s al) (v_mul nn be)))
                 (set! d2 (v_sub (v_mul s al) (v_mul nn be)))
                 ;; 两解：先比"离其它原子更远"，再比二维方向
                 (set! pi2 (v_add (apos i) (v_mul d1 L)))
                 (set! sc (far_score (vx pi2) (vy pi2) (vz pi2) i))
                 (set! pi2 (v_add (apos i) (v_mul d2 L)))
                 (set! sc (- sc (far_score (vx pi2) (vy pi2) (vz pi2) i)))
                 (if (< (Math.abs sc) 0.05)
                     (if (> (v_dot d1 pref) (v_dot d2 pref))
                         (set! d d1)
                         (set! d d2))
                     (if (> sc 0.0) (set! d d1) (set! d d2))))))))
      (v_unit d))))

;; ---- 放置：BFS + 锥面求交 -------------------------------------------------

(define place_atoms
  (lambda ()
    (define n (length atoms))
    (define i 0)
    (define cur 0)
    (define p 0)
    (define k 0)
    (define m 0)
    (define j 0)
    (define ord 1)
    (define compid 0)
    (define q (new_list))
    (define nb #f)
    (define d #f)
    (begin
      (set! coords (new_list))
      (set! gplaced (new_list))
      (set! comps (new_list))
      (set! i 0)
      (while (< i n)
        (begin
          (push coords (v3 0.0 0.0 0.0))
          (push gplaced 0)
          (push comps -1)
          (set! i (+ i 1))))
      (set! i 0)
      (while (< i n)
        (begin
          (if (== (get_item gplaced i) 0)
              (begin
                (set! compid (+ compid 1))
                (set! q (new_list))
                (push q i)
                (set_item! gplaced i 1)
                (set_item! comps i compid)
                (set! cur 0)
                (while (< cur (length q))
                  (begin
                    (set! p (get_item q cur))
                    (set! nb (get_item nbrs p))
                    (set! m (length nb))
                    (set! k 0)
                    (while (< k m)
                      (begin
                        (set! j (get_item (get_item nb k) 0))
                        (set! ord (get_item (get_item nb k) 1))
                        (if (== (get_item gplaced j) 0)
                            (begin
                              (set! d (dir_new p j ord))
                              (set_item! coords j
                                         (v_add (apos p) (v_mul d (bond_len p j ord))))
                              (set_item! gplaced j 1)
                              (set_item! comps j compid)
                              (push q j))
                            #f)
                        (set! k (+ k 1))))
                    (set! cur (+ cur 1))))
                #f)
              #f)
          (set! i (+ i 1))))
      #t)))

;; ---- 多个碎片并排摆开（各自居中，沿 x 依次排布）-------------------------

(define layout_comps
  (lambda ()
    (define n (length atoms))
    (define nc 0)
    (define i 0)
    (define c 1)
    (define cnt 0)
    (define sx 0.0)
    (define sy 0.0)
    (define sz 0.0)
    (define ext 0.0)
    (define e 0.0)
    (define dx 0.0)
    (define off 0.0)
    (define p #f)
    (begin
      (set! i 0)
      (while (< i n)
        (begin
          (if (> (get_item comps i) nc) (set! nc (get_item comps i)) #f)
          (set! i (+ i 1))))
      (set! off 0.0)
      (while (<= c nc)
        ;; 质心
        (set! sx 0.0) (set! sy 0.0) (set! sz 0.0) (set! cnt 0)
        (set! i 0)
        (while (< i n)
          (begin
            (if (== (get_item comps i) c)
                (begin
                  (set! p (apos i))
                  (set! sx (+ sx (vx p))) (set! sy (+ sy (vy p))) (set! sz (+ sz (vz p)))
                  (set! cnt (+ cnt 1)))
                #f)
            (set! i (+ i 1))))
        (if (> cnt 0)
            (begin
              (set! sx (/ sx (* 1.0 cnt)))
              (set! sy (/ sy (* 1.0 cnt)))
              (set! sz (/ sz (* 1.0 cnt))))
            (begin (set! sx 0.0) (set! sy 0.0) (set! sz 0.0)))
        ;; 半径（含范德华半径，避免两块球壳贴着）
        (set! ext 0.5)
        (set! i 0)
        (while (< i n)
          (begin
            (if (== (get_item comps i) c)
                (begin
                  (set! p (apos i))
                  (set! e (+ (v_len (v_sub p (v3 sx sy sz)))
                             (/ (e_vdw (a_ei (get_item atoms i))) 1.54)))
                  (if (> e ext) (set! ext e) #f))
                #f)
            (set! i (+ i 1))))
        ;; 平移到 (off, 0, 0)
        (set! i 0)
        (while (< i n)
          (begin
            (if (== (get_item comps i) c)
                (begin
                  (set! p (apos i))
                  (set_item! p 0 (+ (- (vx p) sx) off))
                  (set_item! p 1 (- (vy p) sy))
                  (set_item! p 2 (- (vz p) sz)))
                #f)
            (set! i (+ i 1))))
        (set! off (+ off (* 1.45 ext)))
        (set! c (+ c 1)))
      #t)))

;; ---- 约束松弛：能量梯度下降 ----------------------------------------------
;;
;;   三条平滑能量项（都是平方项，梯度解析可写，不需要 acos）：
;;     键长  E = Σ (d − L)²
;;     键角  E = Σ KA·(cos φ − cos θ)²    ← 用 cos 而不是角度：梯度不带 1/sin 奇点
;;     排斥  E = Σ KR·max(0, dm − d)²     ← 只对 1-4 及更远、且比范德华和还近的对
;;   每轮累加各原子的力（= −∇E），再按步长更新位置并限幅。相比"逐条约束投影"，
;;   梯度下降在多个约束互不相让时不会来回震荡（初版用约束投影，大分子会被甩散）。
;;   先跑一段只含键长+排斥的（把环的闭合键拉到正确长度、把叠在一起的原子分开），
;;   再加上键角项一起优化。

(define KA 0.42)          ; 键角项权重
(define KR 0.60)          ; 非键排斥权重
(define ETA 0.075)        ; 步长
(define DMAX 0.09)        ; 每原子每轮最大位移（防大变形时一步迈过劲）

(define fxv (new_list))   ; 力的三张表（长度 = 原子数）
(define fyv (new_list))
(define fzv (new_list))

(define con_angs (new_list))   ; 键角约束：(中心 邻1 邻2)
(define con_reps (new_list))   ; 排斥对：(i j)

(define force_init
  (lambda ()
    (define n (length atoms))
    (define i 0)
    (begin
      (set! fxv (new_list))
      (set! fyv (new_list))
      (set! fzv (new_list))
      (while (< i n)
        (begin (push fxv 0.0) (push fyv 0.0) (push fzv 0.0) (set! i (+ i 1))))
      #t)))

(define force_clear
  (lambda ()
    (define n (length atoms))
    (define i 0)
    (begin
      (while (< i n)
        (begin
          (set_item! fxv i 0.0)
          (set_item! fyv i 0.0)
          (set_item! fzv i 0.0)
          (set! i (+ i 1))))
      #t)))

;; 预计算约束表（拓扑不变，建模时建一次）
(define build_constraints
  (lambda ()
    (define n (length atoms))
    (define i 0)
    (define j 0)
    (define p 0)
    (define q 0)
    (define m 0)
    (define nb #f)
    (begin
      (set! con_angs (new_list))
      (while (< i n)
        (begin
          (set! nb (get_item nbrs i))
          (set! m (length nb))
          (set! p 0)
          (while (< p m)
            (begin
              (set! q (+ p 1))
              (while (< q m)
                (begin
                  (push con_angs
                        (cons i (cons (get_item (get_item nb p) 0)
                                 (cons (get_item (get_item nb q) 0) (new_list)))))
                  (set! q (+ q 1))))
              (set! p (+ p 1))))
          (set! i (+ i 1))))
      (set! con_reps (new_list))
      (set! i 0)
      (while (< i n)
        (begin
          (set! j 0)
          (while (< j i)
            (begin
              (if (== (get_item excl (+ (* i n) j)) 1)
                  #f
                  (push con_reps (mk2 i j)))
              (set! j (+ j 1))))
          (set! i (+ i 1))))
      #t)))

;; 一根键的力（E=(d−L)²）
(define bond_force
  (lambda (a b ord)
    (define pa #f)
    (define pb #f)
    (define dx 0.0)
    (define dy 0.0)
    (define dz 0.0)
    (define d 0.0)
    (define g 0.0)
    (begin
      (set! pa (get_item coords a))
      (set! pb (get_item coords b))
      (set! dx (- (get_item pb 0) (get_item pa 0)))
      (set! dy (- (get_item pb 1) (get_item pa 1)))
      (set! dz (- (get_item pb 2) (get_item pa 2)))
      (set! d (Math.sqrt (+ (* dx dx) (+ (* dy dy) (* dz dz)))))
      (if (< d 0.0001) (set! d 0.0001) #f)
      (set! g (/ (* 2.0 (- d (bond_len a b ord))) d))
      (set! dx (* dx g))
      (set! dy (* dy g))
      (set! dz (* dz g))
      (set_item! fxv a (+ (get_item fxv a) dx))
      (set_item! fyv a (+ (get_item fyv a) dy))
      (set_item! fzv a (+ (get_item fzv a) dz))
      (set_item! fxv b (- (get_item fxv b) dx))
      (set_item! fyv b (- (get_item fyv b) dy))
      (set_item! fzv b (- (get_item fzv b) dz))
      #t)))

;; 一个键角约束的力（E=KA·(cosφ−cosθ)²）
(define ang_force
  (lambda (i a b)
    (define pa #f)
    (define ua #f)
    (define ub #f)
    (define uax 0.0)
    (define uay 0.0)
    (define uaz 0.0)
    (define ubx 0.0)
    (define uby 0.0)
    (define ubz 0.0)
    (define lu 1.0)
    (define lb 1.0)
    (define cc 0.0)
    (define c0 0.0)
    (define ea 0.0)
    (define gax 0.0)
    (define gay 0.0)
    (define gaz 0.0)
    (define gbx 0.0)
    (define gby 0.0)
    (define gbz 0.0)
    (begin
      (set! pa (get_item coords i))
      (set! ua (get_item coords a))
      (set! ub (get_item coords b))
      (set! uax (- (get_item ua 0) (get_item pa 0)))
      (set! uay (- (get_item ua 1) (get_item pa 1)))
      (set! uaz (- (get_item ua 2) (get_item pa 2)))
      (set! ubx (- (get_item ub 0) (get_item pa 0)))
      (set! uby (- (get_item ub 1) (get_item pa 1)))
      (set! ubz (- (get_item ub 2) (get_item pa 2)))
      (set! lu (Math.sqrt (+ (* uax uax) (+ (* uay uay) (* uaz uaz)))))
      (set! lb (Math.sqrt (+ (* ubx ubx) (+ (* uby uby) (* ubz ubz)))))
      (if (and (> lu 0.0001) (> lb 0.0001))
          (begin
            (set! cc (/ (+ (* uax ubx) (+ (* uay uby) (* uaz ubz))) (* lu lb)))
            (if (< cc -1.0) (set! cc -1.0) #f)
            (if (> cc 1.0) (set! cc 1.0) #f)
            (set! c0 (Math.cos (pair_angle i a b)))
            (set! ea (* -2.0 (* KA (- cc c0))))
            ;; 对 a：ea·(ub/(lu·lb) − cc·ua/lu²)；对 b 对称；中心受反作用
            (set! gax (* ea (- (/ ubx (* lu lb)) (/ (* cc uax) (* lu lu)))))
            (set! gay (* ea (- (/ uby (* lu lb)) (/ (* cc uay) (* lu lu)))))
            (set! gaz (* ea (- (/ ubz (* lu lb)) (/ (* cc uaz) (* lu lu)))))
            (set! gbx (* ea (- (/ uax (* lu lb)) (/ (* cc ubx) (* lb lb)))))
            (set! gby (* ea (- (/ uay (* lu lb)) (/ (* cc uby) (* lb lb)))))
            (set! gbz (* ea (- (/ uaz (* lu lb)) (/ (* cc ubz) (* lb lb)))))
            (set_item! fxv a (+ (get_item fxv a) gax))
            (set_item! fyv a (+ (get_item fyv a) gay))
            (set_item! fzv a (+ (get_item fzv a) gaz))
            (set_item! fxv b (+ (get_item fxv b) gbx))
            (set_item! fyv b (+ (get_item fyv b) gby))
            (set_item! fzv b (+ (get_item fzv b) gbz))
            (set_item! fxv i (- (get_item fxv i) (+ gax gbx)))
            (set_item! fyv i (- (get_item fyv i) (+ gay gby)))
            (set_item! fzv i (- (get_item fzv i) (+ gaz gbz))))
          #f)
      #t)))

;; 一个非键对（1-4 及更远）的排斥力
(define rep_force
  (lambda (a b)
    (define pa #f)
    (define pb #f)
    (define dx 0.0)
    (define dy 0.0)
    (define dz 0.0)
    (define d 0.0)
    (define d2 0.0)
    (define dm 0.0)
    (define dd 0.0)
    (begin
      (set! pa (get_item coords a))
      (set! pb (get_item coords b))
      (set! dx (- (get_item pb 0) (get_item pa 0)))
      (set! dy (- (get_item pb 1) (get_item pa 1)))
      (set! dz (- (get_item pb 2) (get_item pa 2)))
      (set! d2 (+ (* dx dx) (+ (* dy dy) (* dz dz))))
      (set! dm (* 0.55
                 (/ (+ (get_item (get_item elems (a_ei (get_item atoms a))) 2)
                       (get_item (get_item elems (a_ei (get_item atoms b))) 2))
                    1.54)))
      ;; 先比平方：绝大多数对都离得够远，省掉开方
      (if (and (< d2 (* dm dm)) (> d2 0.00000001))
          (begin
            (set! d (Math.sqrt d2))
            (set! dd (/ (* -2.0 (* KR (- dm d))) d))
            (set! dx (* dx dd))
            (set! dy (* dy dd))
            (set! dz (* dz dd))
            (set_item! fxv a (+ (get_item fxv a) dx))
            (set_item! fyv a (+ (get_item fyv a) dy))
            (set_item! fzv a (+ (get_item fzv a) dz))
            (set_item! fxv b (- (get_item fxv b) dx))
            (set_item! fyv b (- (get_item fyv b) dy))
            (set_item! fzv b (- (get_item fzv b) dz)))
          #f)
      #t)))

;; 一步：清零力 → 三类约束累加 → 更新位置（限幅），返回本轮最大位移
(define opt_step
  (lambda (use_ang)
    (define n (length atoms))
    (define k 0)
    (define bn #f)
    (define pa #f)
    (define mx 0.0)
    (define my 0.0)
    (define mz 0.0)
    (define mv 0.0)
    (define dd 0.0)
    (begin
      (force_clear)
      (set! k 0)
      (while (< k (length bonds3))
        (begin
          (set! bn (get_item bonds3 k))
          (bond_force (get_item bn 0) (get_item bn 1) (get_item bn 2))
          (set! k (+ k 1))))
      (if (== use_ang 1)
          (begin
            (set! k 0)
            (while (< k (length con_angs))
              (begin
                (set! bn (get_item con_angs k))
                (ang_force (get_item bn 0) (get_item bn 1) (get_item bn 2))
                (set! k (+ k 1)))))
          #f)
      (set! k 0)
      (while (< k (length con_reps))
        (begin
          (set! bn (get_item con_reps k))
          (rep_force (get_item bn 0) (get_item bn 1))
          (set! k (+ k 1))))
      ;; 应用：位移 = ETA·F，限幅 DMAX
      (set! mv 0.0)
      (set! k 0)
      (while (< k n)
        (begin
          (set! mx (* ETA (get_item fxv k)))
          (set! my (* ETA (get_item fyv k)))
          (set! mz (* ETA (get_item fzv k)))
          (set! dd (Math.sqrt (+ (* mx mx) (+ (* my my) (* mz mz)))))
          (if (> dd DMAX) (begin (set! mx (* (/ DMAX dd) mx)) (set! my (* (/ DMAX dd) my)) (set! mz (* (/ DMAX dd) mz)) (set! dd DMAX)) #f)
          (if (> dd mv) (set! mv dd) #f)
          (set! pa (apos k))
          (v_shift! pa (v3 mx my mz) 1.0)
          (set! k (+ k 1))))
      mv)))

;; 优化主循环：先 80 轮（键长+排斥，负责关环/分开挤在一起的原子），
;; 再最多 220 轮全约束；每轮最大位移小于 0.0008 就提前收工
(define relax_geom
  (lambda ()
    (define k 0)
    (define mv 1.0)
    (define n1 50)
    (define n2 160)
    (begin
      ;; 原子多的分子把轮数压下来（时间预算），精度略降但仍在几度量级
      (if (> (length atoms) 16)
          (begin (set! n1 40) (set! n2 120))
          #f)
      (while (< k n1)
        (begin
          (set! mv (opt_step 0))
          (set! k (+ k 1))))
      ;; 注意：关环阶段收敛后 mv 会很小，这里必须把 mv 复位，否则角度阶段一步都不跑
      (set! mv 1.0)
      (set! k 0)
      (while (< k n2)
        (begin
          (if (> mv 0.0008)
              (begin (set! mv (opt_step 1)) (set! k (+ k 1)))
              (set! k n2))
          #f))
      #t)))

;; ---- 二维坐标（放置时的方位角偏好）--------------------------------------

(define build_flat2
  (lambda ()
    (define cx (/ (+ CV_X0 CV_X1) 2.0))
    (define cy (/ (+ CV_Y0 CV_Y1) 2.0))
    (define i 0)
    (define n (length atoms))
    (define a #f)
    (begin
      (set! flat2 (new_list))
      (while (< i n)
        (begin
          (set! a (get_item atoms i))
          (push flat2 (v3 (/ (- (a_x a) cx) 1.54)
                          (- 0.0 (/ (- (a_y a) cy) 1.54))
                          0.0))
          (set! i (+ i 1))))
      #t)))

;; ---- 建模收尾：平移到质心 → 节点表 → 自适应缩放 -------------------------

(define fit_model
  (lambda ()
    (define n (length atoms))
    (define i 0)
    (define a #f)
    (define b #f)
    (define sx 0.0)
    (define sy 0.0)
    (define sz 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define dz 0.0)
    (define rf 0.0)
    (define rmax 0.0)
    (begin
      (set! sx 0.0) (set! sy 0.0) (set! sz 0.0)
      (set! i 0)
      (while (< i n)
        (begin
          (set! a (apos i))
          (set! sx (+ sx (vx a))) (set! sy (+ sy (vy a))) (set! sz (+ sz (vz a)))
          (set! i (+ i 1))))
      (if (> n 0)
          (begin
            (set! sx (/ sx (* 1.0 n)))
            (set! sy (/ sy (* 1.0 n)))
            (set! sz (/ sz (* 1.0 n))))
          (begin (set! sx 0.0) (set! sy 0.0) (set! sz 0.0)))
      (set! m_nodes (new_list))
      (set! rmax 0.5)
      (set! i 0)
      (while (< i n)
        (begin
          (set! a (get_item atoms i))
          (set! b (apos i))
          (set! dx (- (vx b) sx))
          (set! dy (- (vy b) sy))
          (set! dz (- (vz b) sz))
          (set! rf (/ (e_vdw (a_ei a)) 1.54))
          (push m_nodes (cons (a_ei a)
                          (cons dx (cons dy (cons dz (cons rf (new_list)))))))
          (set! rmax (max2 rmax
                       (+ (Math.sqrt (+ (* dx dx) (+ (* dy dy) (* dz dz)))) rf)))
          (set! i (+ i 1))))
      (set! m_scale (min2 (/ (- (/ SW 2.0) 14.0) rmax)
                          (/ (- (/ (- BOT_Y TOP_H) 2.0) 12.0) rmax)))
      (set! m_valid 1)
      #t)))

;; 几何自检：返回 (最大键角偏差° 最大键长相对误差%)，用于诊断行与回归断言
(define geom_err
  (lambda ()
    (define n (length atoms))
    (define i 0)
    (define p 0)
    (define q 0)
    (define m 0)
    (define nb #f)
    (define pi #f)
    (define ua #f)
    (define ub #f)
    (define lu 1.0)
    (define lb 1.0)
    (define cc 0.0)
    (define phi 0.0)
    (define dev 0.0)
    (define eang 0.0)
    (define elen 0.0)
    (define bn #f)
    (define a 0)
    (define b 0)
    (define L 1.0)
    (define d 0.0)
    (define k 0)
    (begin
      (while (< i n)
        (begin
          (set! nb (get_item nbrs i))
          (set! m (length nb))
          (set! pi (apos i))
          (if (>= m 2)
              (begin
                (set! p 0)
                (while (< p m)
                  (begin
                    (set! q (+ p 1))
                    (while (< q m)
                      (begin
                        (set! ua (v_sub (apos (get_item (get_item nb p) 0)) pi))
                        (set! ub (v_sub (apos (get_item (get_item nb q) 0)) pi))
                        (set! lu (v_len ua))
                        (set! lb (v_len ub))
                        (if (and (> lu 0.0001) (> lb 0.0001))
                            (begin
                              (set! cc (v_cl1 (/ (v_dot ua ub) (* lu lb))))
                              (set! phi (Math.atan2 (Math.sqrt (max2 0.0 (- 1.0 (* cc cc)))) cc))
                              (set! dev (Math.abs (- phi (pair_angle i
                                                                    (get_item (get_item nb p) 0)
                                                                    (get_item (get_item nb q) 0)))))
                              (if (> dev eang) (set! eang dev) #f))
                            #f)
                        (set! q (+ q 1))))
                    (set! p (+ p 1)))))
              #f)
          (set! i (+ i 1))))
      (set! k 0)
      (while (< k (length bonds3))
        (begin
          (set! bn (get_item bonds3 k))
          (set! a (get_item bn 0))
          (set! b (get_item bn 1))
          (set! L (bond_len a b (get_item bn 2)))
          (set! d (v_len (v_sub (apos a) (apos b))))
          (if (> (* 100.0 (Math.abs (- (/ d L) 1.0))) elen)
              (set! elen (* 100.0 (Math.abs (- (/ d L) 1.0))))
              #f)
          (set! k (+ k 1))))
      (mk2 (rnd (* 57.29578 eang)) (rnd elen)))))

;; 构建整个三维构型
(define build3d
  (lambda ()
    (define t0 0)
    (define ge #f)
    (begin
      (set! t0 (System.timestamp))
      (build_flat2)
      (build_topo)
      (build_gang)
      (build_ringl)
      (build_arom)
      (build_excl)
      (place_atoms)
      (layout_comps)
      (build_constraints)
      (force_init)
      (relax_geom)
      (fit_model)
      (display "[chem] 3d atoms=")
      (display (length atoms))
      (display " bonds=")
      (display (length bonds3))
      (display " scale=")
      (display (rnd m_scale))
      (display " ms=")
      (display (- (System.timestamp) t0))
      (set! ge (geom_err))
      (display " ang=")
      (display (get_item ge 0))
      (display " len=")
      (display (get_item ge 1))
      (newline)
      #t)))

;; ============================================================================
;; 三维渲染
;; ============================================================================

;; 一个球：4 层同心圆（暗→亮的偏移叠画）+ 高光
(define draw_sphere
  (lambda (px py rad ei)
    (define cr (e_rr ei))
    (define cg (e_rg ei))
    (define cb (e_rb ei))
    (define k 0)
    (define f 0.0)
    (define rr 0.0)
    (define r 0.0)
    (begin
      (set! r (max2 rad 1.0))
      (while (< k 4)
        (begin
          (set! f (+ 0.46 (* 0.19 k)))
          (set! rr (* r (- 1.0 (* 0.13 k))))
          (Gfx.fill_circle_aa (rnd (- px (* r (* 0.05 k))))
                              (rnd (- py (* r (* 0.05 k))))
                              (rnd rr)
                              (rnd (* cr f)) (rnd (* cg f)) (rnd (* cb f)) 1)
          (set! k (+ k 1))))
      (if (> r 4.0)
          (Gfx.fill_circle_aa (rnd (- px (* r 0.34))) (rnd (- py (* r 0.34)))
                              (rnd (* r 0.22))
                              (rnd (+ 150.0 (* cr 0.35)))
                              (rnd (+ 150.0 (* cg 0.35)))
                              (rnd (+ 150.0 (* cb 0.35))) 1)
          #f))))

;; 三维键的一段（沿屏幕法线偏移 off 像素的粗线）
(define thick
  (lambda (x1 y1 x2 y2 nx ny off)
    (begin
      (Gfx.draw_line_aa_mode
        (clx (rnd (+ x1 (* nx off)))) (cly (rnd (+ y1 (* ny off))))
        (clx (rnd (+ x2 (* nx off)))) (cly (rnd (+ y2 (* ny off))))
        2.0 150 158 176 1)
      (Gfx.draw_line_aa_mode
        (clx (rnd (+ x1 (* nx off)))) (cly (rnd (+ y1 (* ny off))))
        (clx (rnd (+ x2 (* nx off)))) (cly (rnd (+ y2 (* ny off))))
        1.0 150 158 176 1))))

;; 三维构型计算前的一帧提示（计算是阻塞的：先推屏，用户才看得到"正在计算"）
(define draw_busy3d
  (lambda ()
    (begin
      (Gfx.fill_rect 0 0 SW SH C_PAGE_R C_PAGE_G C_PAGE_B)
      (Gfx.fill_rect 0 TOP_H SW (- BOT_Y TOP_H) 10 12 18)
      (dtc "正在计算分子构型…" (/ SW 2.0) (/ (+ TOP_H BOT_Y) 2.0) C_ACC_R C_ACC_G C_ACC_B)
      (dtc "键长 / 键角 / 立体构型" (/ SW 2.0) (+ (/ (+ TOP_H BOT_Y) 2.0) 18)
           C_DIM_R C_DIM_G C_DIM_B)
      (draw_top)
      (Gfx.refresh)
      #t)))

;; 进入三维视图（必要时先画一帧计算提示）
(define enter3d
  (lambda ()
    (begin
      (if (== m_valid 0) (draw_busy3d) #f)
      (set! view 1)
      (set! status "拖动画面变换视角；底栏换画法")
      #t)))

;; 三维视图整屏
(define draw_3d
  (lambda ()
    (define n 0)
    (define i 0)
    (define j 0)
    (define k 0)
    (define a #f)
    (define b #f)
    (define bn #f)
    (define p #f)
    (define q #f)
    (define pk #f)
    (define c1 0.0)
    (define s1 0.0)
    (define c2 0.0)
    (define s2 0.0)
    (define x 0.0)
    (define y 0.0)
    (define z 0.0)
    (define x1 0.0)
    (define y2 0.0)
    (define z2 0.0)
    (define sc 1.0)
    (define ord 1)
    (define ex 0.0)
    (define ey 0.0)
    (define el 1.0)
    (define nux 0.0)
    (define nuy 0.0)
    (define cx (/ SW 2.0))
    (define cy (/ (+ TOP_H BOT_Y) 2.0))
    (begin
      (if (== m_valid 0) (build3d) #f)
      (Gfx.fill_rect 0 0 SW SH C_PAGE_R C_PAGE_G C_PAGE_B)
      (Gfx.fill_rect 0 TOP_H SW (- BOT_Y TOP_H) 10 12 18)
      (set! c1 (Math.cos yaw))
      (set! s1 (Math.sin yaw))
      (set! c2 (Math.cos pitch))
      (set! s2 (Math.sin pitch))
      ;; 投影：(px py z 半径)
      (set! n (length m_nodes))
      (set! proj (new_list))
      (while (< i n)
        (begin
          (set! a (get_item m_nodes i))
          (set! x (get_item a 1))
          (set! y (get_item a 2))
          (set! z (get_item a 3))
          (set! x1 (+ (* x c1) (* z s1)))
          (set! z2 (- (* z c1) (* x s1)))
          (set! y2 (- (* y c2) (* z2 s2)))
          (set! z2 (+ (* y s2) (* z2 c2)))
          (set! sc (/ 9.0 (+ 9.0 z2)))
          (push proj (cons (+ cx (* (* x1 sc) m_scale))
                       (cons (- cy (* (* y2 sc) m_scale))
                         (cons z2 (cons (* (* (get_item a 4) sc) m_scale) (new_list))))))
          (set! i (+ i 1))))
      ;; 键（填充模型不画；先画键，球再覆盖上去）
      (if (== style 2)
          #f
          (begin
            (set! i 0)
            (set! k (length bonds3))
            (while (< i k)
              (begin
                (set! bn (get_item bonds3 i))
                (set! p (get_item proj (get_item bn 0)))
                (set! q (get_item proj (get_item bn 1)))
                (set! ord (get_item bn 2))
                (set! ex (- (get_item q 0) (get_item p 0)))
                (set! ey (- (get_item q 1) (get_item p 1)))
                (set! el (Math.sqrt (+ (* ex ex) (* ey ey))))
                (if (< el 1.0)
                    (set! el 1.0)
                    #f)
                (set! nux (- 0.0 (/ ey el)))
                (set! nuy (/ ex el))
                (if (== ord 2)
                    (begin
                      (thick (get_item p 0) (get_item p 1) (get_item q 0) (get_item q 1) nux nuy -2.0)
                      (thick (get_item p 0) (get_item p 1) (get_item q 0) (get_item q 1) nux nuy 2.0))
                    (if (== ord 3)
                        (begin
                          (thick (get_item p 0) (get_item p 1) (get_item q 0) (get_item q 1) nux nuy 0.0)
                          (thick (get_item p 0) (get_item p 1) (get_item q 0) (get_item q 1) nux nuy -3.0)
                          (thick (get_item p 0) (get_item p 1) (get_item q 0) (get_item q 1) nux nuy 3.0))
                        (thick (get_item p 0) (get_item p 1) (get_item q 0) (get_item q 1) nux nuy 0.0)))
                (set! i (+ i 1))))))
      ;; 深度排序（插入排序，远先近后：z2 大者先画）
      (set! packs (new_list))
      (set! i 0)
      (while (< i n)
        (begin
          (push packs (mk2 (get_item (get_item proj i) 2) i))
          (set! i (+ i 1))))
      (set! i 1)
      (while (< i n)
        (begin
          (set! pk (get_item packs i))
          (set! j (- i 1))
          (while (and (>= j 0)
                      (< (get_item (get_item packs j) 0) (get_item pk 0)))
            (begin
              (set_item! packs (+ j 1) (get_item packs j))
              (set! j (- j 1))))
          (set_item! packs (+ j 1) pk)
          (set! i (+ i 1))))
      ;; 画球
      (set! i 0)
      (while (< i n)
        (begin
          (set! j (get_item (get_item packs i) 1))
          (set! p (get_item proj j))
          (set! b (get_item m_nodes j))
          (set! sc (get_item p 3))
          (if (== style 0) (set! sc (* sc 0.32)) #f)
          (if (== style 1) (set! sc (* sc 0.62)) #f)
          (draw_sphere (get_item p 0) (get_item p 1) sc (get_item b 0))
          (set! i (+ i 1))))
      (draw_top)
      (draw_bottom)
      (EX.draw_button)
      (Gfx.refresh))))

;; ============================================================================
;; 二维交互
;; ============================================================================

;; 点 (px,py) 到线段 (ax,ay)-(bx,by) 的距离
(define pt_seg_dist
  (lambda (px py ax ay bx by)
    (define dx (- bx ax))
    (define dy (- by ay))
    (define l2 (+ (* dx dx) (* dy dy)))
    (define t 0.0)
    (define qx ax)
    (define qy ay)
    (begin
      (if (> l2 0.001)
          (begin
            (set! t (/ (+ (* (- px ax) dx) (* (- py ay) dy)) l2))
            (if (< t 0.0) (set! t 0.0) #f)
            (if (> t 1.0) (set! t 1.0) #f)
            (set! qx (+ ax (* t dx)))
            (set! qy (+ ay (* t dy))))
          #f)
      (Math.sqrt (+ (* (- px qx) (- px qx)) (* (- py qy) (- py qy)))))))

;; 最近的键：返回 (id1 id2)，没有则空表
(define nearest_bond
  (lambda (x y maxd)
    (define out (new_list))
    (define bd maxd)
    (define i 0)
    (define n (length atoms))
    (define a #f)
    (define b #f)
    (define bl #f)
    (define j 0)
    (define m 0)
    (define bn #f)
    (define d 0.0)
    (begin
      (while (< i n)
        (begin
          (set! a (get_item atoms i))
          (set! bl (a_bl a))
          (set! m (length bl))
          (set! j 0)
          (while (< j m)
            (begin
              (set! bn (get_item bl j))
              (if (> (get_item bn 0) (a_id a))
                  (begin
                    (set! b (get_item atoms (atom_index (get_item bn 0))))
                    (set! d (pt_seg_dist x y (a_x a) (a_y a) (a_x b) (a_y b)))
                    (if (< d bd)
                        (begin
                          (set! bd d)
                          (set! out (mk2 (a_id a) (get_item bn 0))))
                        #f))
                  #f)
              (set! j (+ j 1))))
          (set! i (+ i 1))))
      out)))

;; 左栏命中（原子 / 键级 / 工具）
(define on_left
  (lambda (x y)
    (define i 0)
    (define col 0)
    (define row 0)
    (define bx 0)
    (define by 0)
    (define hit #f)
    (begin
      (while (< i 8)
        (begin
          (set! col (Math.floor (/ i 2.0)))
          (set! row (- i (* 2 col)))
          (set! bx (+ LA_X0 (* LA_X1 row)))
          (set! by (+ LA_Y0 (* LA_DY col)))
          (if (and (>= x bx) (< x (+ bx LA_W)) (>= y by) (< y (+ by LA_H)))
              (begin
                (set! cur_ei i)
                (set! mode 1)
                (set! arm_id -1)
                (set! hit #t)
                (set! status (String.concat "放置原子 " (e_sym i))))
              #f)
          (set! i (+ i 1))))
      (if hit
          #f
          (if (and (>= x LT_X) (< x (+ LT_X LT_W)) (>= y LT_Y0) (< y (+ LT_Y0 LT_H)))
              (begin (set! mode 2) (set! cur_order 1) (set! arm_id -1)
                     (set! status "成键：按住原子拖到另一个原子上"))
              (if (and (>= x LT_X) (< x (+ LT_X LT_W))
                       (>= y (+ LT_Y0 LT_DY)) (< y (+ LT_Y0 (+ LT_DY LT_H))))
                  (begin (set! mode 2) (set! cur_order 2) (set! arm_id -1)
                         (set! status "成键：双键"))
                  (if (and (>= x LT_X) (< x (+ LT_X LT_W))
                           (>= y (+ LT_Y0 (* 2 LT_DY)))
                           (< y (+ LT_Y0 (+ (* 2 LT_DY) LT_H))))
                      (begin (set! mode 2) (set! cur_order 3) (set! arm_id -1)
                             (set! status "成键：三键"))
                      (if (and (>= x LT_X) (< x (+ LT_X LT_W))
                               (>= y (+ LT_Y0 (* 3 LT_DY)))
                               (< y (+ LT_Y0 (+ (* 3 LT_DY) LT_H))))
                          (begin (set! mode 0) (set! arm_id -1)
                                 (set! status "选择：点原子选中，按住可拖动"))
                          (if (and (>= x LT_X) (< x (+ LT_X LT_W))
                                   (>= y (+ LT_Y0 (* 4 LT_DY)))
                                   (< y (+ LT_Y0 (+ (* 4 LT_DY) LT_H))))
                              (begin (set! mode 3) (set! arm_id -1)
                                     (set! status "删除：点原子或键线"))
                              #f))))))
      #t)))

;; 右栏命中（放基团）
(define on_right
  (lambda (x y)
    (define i 0)
    (define n (length groups))
    (define by 0)
    (define hit #f)
    (begin
      (while (< i n)
        (begin
          (set! by (+ RG_Y0 (* RG_DY i)))
          (if (and (not hit) (>= y by) (< y (+ by RG_H)))
              (begin
                (place_group i last_cx last_cy)
                (set! hit #t))
              #f)
          (set! i (+ i 1))))
      #t)))

;; 画布命中（按当前模式分派）
(define on_canvas
  (lambda (x y)
    (define hit 0)
    (define nb (new_list))
    (begin
      (set! hit (nearest_atom x y HIT_ATOM))
      ;; 放置原子
      (if (== mode 1)
          (begin
            (push_undo)
            (set! sel_id (add_atom cur_ei x y))
            (set! status (String.concat "已放 " (e_sym cur_ei)))
            (display "[chem] atom=")
            (display (e_sym cur_ei))
            (display " n=")
            (display (length atoms))
            (newline))
          #f)
      ;; 选择 / 拖动
      (if (== mode 0)
          (begin
            (if (>= hit 0)
                (begin (set! sel_id hit) (set! drag_id hit))
                (begin (set! sel_id -1) (set! drag_id -1)))
            #f)
          #f)
      ;; 成键
      (if (== mode 2)
          (if (>= hit 0)
              (if (and (>= arm_id 0) (not (== arm_id hit)))
                  (begin
                    (push_undo)
                    (add_bond arm_id hit cur_order)
                    (set! arm_id -1)
                    (set! status "已成键"))
                  (begin
                    (set! arm_id hit)
                    (set! status "起点已选：点另一个原子完成成键")))
              (begin
                (set! nb (nearest_bond x y HIT_BOND))
                (if (> (length nb) 0)
                    (begin
                      (push_undo)
                      (add_bond (get_item nb 0) (get_item nb 1) cur_order)
                      (set! arm_id -1)
                      (set! status "已改键级"))
                    (begin
                      ;; 空白处：新建碳原子，并与已选起点连起来
                      (push_undo)
                      (set! hit (add_atom E_C x y))
                      (if (>= arm_id 0)
                          (begin (add_bond arm_id hit cur_order) (set! arm_id hit))
                          (set! arm_id hit))
                      (set! status "已新建碳原子")))))
          #f)
      ;; 删除
      (if (== mode 3)
          (if (>= hit 0)
              (begin
                (push_undo)
                (del_atom hit)
                (set! sel_id -1)
                (set! status "已删原子"))
              (begin
                (set! nb (nearest_bond x y HIT_BOND))
                (if (> (length nb) 0)
                    (begin
                      (push_undo)
                      (del_bond (get_item nb 0) (get_item nb 1))
                      (set! status "已删键"))
                    #f)))
          #f)
      #t)))

;; 按下
(define on_press
  (lambda (x y)
    (begin
      (set! press_x x)
      (set! press_y y)
      (if (== view 1)
          (begin
            ;; 顶栏（y < TOP_H）不参与视角拖动
            (if (>= y TOP_H)
                (begin
                  (set! rot_on 1)
                  (set! rot_x x)
                  (set! rot_y y))
                #f))
          (if (< x LEFT_W)
              (on_left x y)
              (if (>= x RIGHT_X)
                  (on_right x y)
                  (if (and (>= y CV_Y0) (< y CV_Y1))
                      (begin
                        (set! last_cx x)
                        (set! last_cy y)
                        (on_canvas x y))
                      #f))))
      #t)))

;; 移动
(define on_move
  (lambda (x y)
    (define i 0)
    (define a #f)
    (begin
      (if (== view 1)
          (if (== rot_on 1)
              (begin
                (set! yaw (+ yaw (* (- x rot_x) 0.012)))
                (set! pitch (+ pitch (* (- y rot_y) 0.012)))
                (if (< pitch -1.35) (set! pitch -1.35) #f)
                (if (> pitch 1.35) (set! pitch 1.35) #f)
                (set! rot_x x)
                (set! rot_y y))
              #f)
          (if (and (== mode 0) (>= drag_id 0))
              (begin
                (set! i (atom_index drag_id))
                (if (>= i 0)
                    (begin
                      (set! a (get_item atoms i))
                      (set_item! a 2 (min2 (max2 x (+ CV_X0 ATOM_R)) (- CV_X1 ATOM_R)))
                      (set_item! a 3 (min2 (max2 y (+ CV_Y0 ATOM_R)) (- CV_Y1 ATOM_R)))
                      (set! m_valid 0))
                    #f))
              #f))
      #t)))

;; 松手（成键模式的关键一步：拖到别处松手即吸附成键）
(define on_release
  (lambda (x y)
    (define d 0.0)
    (define hit -1)
    (begin
      (if (== view 1)
          (set! rot_on 0)
          (begin
            (if (and (== mode 2) (>= arm_id 0))
                (begin
                  (set! d (Math.sqrt (+ (* (- x press_x) (- x press_x))
                                        (* (- y press_y) (- y press_y)))))
                  (if (> d 10.0)
                      (begin
                        (set! hit (nearest_atom x y SNAP_R))
                        (if (>= hit 0)
                            (begin
                              (if (not (== hit arm_id))
                                  (begin
                                    (push_undo)
                                    (add_bond arm_id hit cur_order)
                                    (set! status "已成键"))
                                  #f)
                              (set! arm_id -1))
                            (begin
                              (push_undo)
                              (set! hit (add_atom E_C x y))
                              (add_bond arm_id hit cur_order)
                              (set! arm_id -1)
                              (set! status "已新建碳并成键"))))
                      #f))
                #f)
            (set! drag_id -1)))
      #t)))

;; ============================================================================
;; 键盘（实体键 / 浏览器物理键；触屏是主通道，键盘只是便利）
;; ============================================================================

(define key_action
  (lambda (k)
    (begin
      (if (== k 49) (begin (set! mode 2) (set! cur_order 1) (set! arm_id -1)) #f)
      (if (== k 50) (begin (set! mode 2) (set! cur_order 2) (set! arm_id -1)) #f)
      (if (== k 51) (begin (set! mode 2) (set! cur_order 3) (set! arm_id -1)) #f)
      (if (== k 104) (begin (set! cur_ei E_H) (set! mode 1)) #f)
      (if (== k 99) (begin (set! cur_ei E_C) (set! mode 1)) #f)
      (if (== k 110) (begin (set! cur_ei E_N) (set! mode 1)) #f)
      (if (== k 111) (begin (set! cur_ei E_O) (set! mode 1)) #f)
      (if (== k 112) (begin (set! cur_ei E_P) (set! mode 1)) #f)
      (if (== k 108) (begin (set! cur_ei E_CL) (set! mode 1)) #f)
      (if (== k 48) (begin (set! mode 0) (set! arm_id -1)) #f)
      (if (== k 100) (begin (set! mode 3) (set! arm_id -1)) #f)
      (if (== k 115) (do_save) #f)
      (if (== k 117) (do_undo) #f)
      (if (== k 120) (begin (push_undo) (clear_all)) #f)
      (if (== k 118)
          (begin
            (if (== view 0)
                (enter3d)
                (begin
                  (set! view 0)
                  (set! status "回到结构式")))
            #f)
          #f)
      (if (== view 1)
          (begin
            (if (== k 3) (set! yaw (+ yaw 0.15)) #f)
            (if (== k 4) (set! yaw (- yaw 0.15)) #f)
            (if (== k 1) (set! pitch (+ pitch 0.15)) #f)
            (if (== k 2) (set! pitch (- pitch 0.15)) #f)
            (if (< pitch -1.35) (set! pitch -1.35) #f)
            (if (> pitch 1.35) (set! pitch 1.35) #f))
          #f)
      #t)))

(define key_scan
  (lambda ()
    (define k (Key.take_press))
    (begin
      (while (> k 0)
        (begin
          (key_action k)
          (set! k (Key.take_press))))
      #t)))

;; ============================================================================
;; 底栏按钮命中
;; ============================================================================

(define in_btn
  (lambda (x y idx)
    (define bx (+ BTN_X0 (* BTN_DX idx)))
    (and (>= x bx) (< x (+ bx BTN_W)) (>= y BTN_Y) (< y (+ BTN_Y BTN_H)))))

(define on_bottom
  (lambda (x y)
    (begin
      (if (== view 0)
          (begin
            (if (in_btn x y 0) (begin (push_undo) (clear_all)) #f)
            (if (in_btn x y 1) (do_undo) #f)
            (if (in_btn x y 2) (do_save) #f)
            (if (in_btn x y 3) (enter3d) #f))
          (begin
            (if (in_btn x y 0) (begin (set! style 0) (set! status "球棍模型")) #f)
            (if (in_btn x y 1) (begin (set! style 1) (set! status "比例模型")) #f)
            (if (in_btn x y 2) (begin (set! style 2) (set! status "填充模型")) #f)
            (if (in_btn x y 3)
                (begin (set! view 0) (set! status "回到结构式"))
                #f)))
      #t)))

;; ============================================================================
;; 每拍：退出检查 → 键盘 → 触屏 → 绘制
;; ============================================================================

(define on_tick
  (lambda ()
    (define down 0)
    (define ep 0)
    (define er 0)
    (begin
      (EX.check)
      (key_scan)
      (set! ttx (rnd (Touch.x)))
      (set! tty (rnd (Touch.y)))
      (set! down (if (Touch.is_pressed) 1 0))
      (set! ep (if (Touch.take_press) 1 0))
      (set! er (if (Touch.take_release) 1 0))
      ;; 按下：锁存的按下沿（亚帧点按不漏）或电平 0→1 的边沿
      (if (or (== ep 1) (and (== down 1) (== touch_dn 0)))
          (begin
            (set! touch_dn 1)
            (if (>= tty BOT_Y)
                (on_bottom ttx tty)     ; 底栏按钮优先
                (on_press ttx tty)))
          (if (and (== down 1) (== touch_dn 1))
              (on_move ttx tty)
              #f))
      ;; 松开：锁存的松开沿或电平 1→0 的边沿
      (if (or (== er 1) (and (== down 0) (== touch_dn 1)))
          (begin
            (set! touch_dn 0)
            (on_release ttx tty))
          #f)
      (if (== view 0) (draw_editor) (draw_3d))
      #t)))

;; ============================================================================
;; 启动
;; ============================================================================

(define boot
  (lambda ()
    (begin
      (set! SW (rnd (Gfx.width)))
      (set! SH (rnd (Gfx.height)))
      (set! BOT_Y (- SH 44))
      (set! CV_Y1 BOT_Y)
      (set! RIGHT_X (- SW 44))
      (set! CV_X1 RIGHT_X)
      (set! last_cx (rnd (/ (+ CV_X0 CV_X1) 2.0)))
      (set! last_cy (rnd (/ (+ CV_Y0 CV_Y1) 2.0)))
      (load_file)
      (display "[chem] boot atoms=")
      (display (length atoms))
      (newline)
      (draw_editor)
      (set! ts (System.set_interval 40 on_tick))
      #t)))

(boot)

;; 退出：硬 A/ESC / 右上角按钮 → 宿主全局确认框（确认后本帧末销毁实例）。
;; 「留下」之后调 draw_editor 擦掉对话框残影。
(EX.install_with draw_editor)
