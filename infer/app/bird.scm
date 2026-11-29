;@id=bird
;@title=百鸟园
;@version=2026-11-28
;; ============================================================================
;; 百鸟园（Bird）—— 灵机应用程序：**先合成、再播放**的鸟鸣模拟器
;;
;; 与上一版（C 侧实时合成）的区别：合成搬到了 Scheme 侧（app/lib/bird_synth.scm
;; + bird_render.scm），**播放**仍交给宿主本地库 —— (native Music) 的 PCM 源模式
;; （见 infer/am_native_Music.h）。于是：
;;   · 鸟种参数是**数据文件**（app/lib/bird/*.txt，100 种）；启动时逐个读入，
;;     界面显示「载入鸟种 n/100」；
;;   · 选中鸟种后**先合成**（每拍一小块，界面显示「正在合成 xx%」），
;;     合成完把样本写进 Music 的 PCM 缓冲，再整段播放；
;;   · 播放/暂停/进度/音量全部复用音乐盒那套 API（(Music.pump) 每拍喂设备）。
;;
;; 界面（320x240，全部触屏）：
;;   · 顶栏：标题 + 鸟名 + 序号 n/100 + 右上角「退出」；
;;   · 舞台：左侧一只栖枝小鸟（随电平张嘴/发光）+ 右侧**音高星图**——整首歌的
;;     音高轨迹（按个体着色）按对数音高铺开，一条发光游标随播放前进；
;;     载入/合成阶段，舞台中央显示进度条与进度文字；
;;   · 信息条：拟声词 + 拉丁学名 + 六段电平表 + 音量读数；
;;   · 控件：< ／ 目录 ／ 播放·暂停 ／ > ／ 音量− ／ 音量+ ／ 音高± ／ 速度±；
;;     「目录」打开鸟种列表（12 种一页，共 9 页，点名字即选）；
;;   · 点按舞台空白 = 重头播放（合成完的话直接播，没合成则先合成）。
;;   实体键盘兜底：←/→ 换鸟，空格播放/暂停，M 换模式，↑/↓ 音量，P/O 音高，
;;   T/R 速度，L 打开目录。
;;
;; 与参考实现的取舍（详见 app/lib/bird_synth.scm 的文件头）：参数结构与
;; esp32-perch / Lyrebird 一致（轮廓/包络/颤音/调幅/音色/个体），声源换成
;; 相位累加 + 三次谐波（加法合成）——本解释器带不动逐采样 ODE，
;; 而加法合成内核实测 24 万采样/秒，一首歌 30~150ms 就合成完。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数；没有一元取负 → (- 0 x)；
;;   没有 let/list/map；define 只写在模块顶层或 lambda 体顶部（循环体内/块内不 define）；
;;   0 是真值（布尔一律 #t/#f）；空表一律 (cdr '(0)) 现造；
;;   **cons 是"往列表头部加一个元素"**，第二参数必须是列表（别用它拼点对）。
;; ============================================================================

(native Gfx)
(native Touch)
(native Key)
(native Music)
(native System)
(native String)
(native Math)
(native App)

(import BTN "app/lib/button.scm")      ; 通用按钮控件
(import EX "app/lib/exit.scm")         ; 硬 A/ESC 与右上角「退出」
(import BD "app/lib/bird_data.scm")    ; 鸟种参数文件（100 种）
(import BS "app/lib/bird_synth.scm")   ; 计划：音节/曲目 → 事件时间轴
(import BR "app/lib/bird_render.scm")  ; 渲染：合成 PCM 样本

;; ============================================================================
;; 版面
;; ============================================================================

(define SW (Gfx.width))
(define SH (Gfx.height))

(define TICK_MS 33)
(define DIAG_EVERY 30)
(define SYNTH_MS 22)          ; 每拍最多花多少毫秒合成（留出绘制时间）
(define CHUNK 256)            ; 每次合成多少采样（≈11.6ms 音频）
(define LOAD_PER_TICK 6)      ; 每拍读几个鸟种文件

(define TOP_H 22)
(define STAGE_TOP TOP_H)
(define STAGE_H 150)
(define STAGE_BOT (+ STAGE_TOP STAGE_H))     ; 172
(define INFO_Y STAGE_BOT)
(define INFO_H 26)
(define ROW_A_Y (- SH 42))
(define ROW_A_H 20)
(define ROW_B_Y (- SH 20))
(define ROW_B_H 18)

;; 星图区域（舞台右侧）与小鸟（左侧）
(define MAP_X0 96)
(define MAP_X1 (- SW 8))
(define MAP_TOP (+ STAGE_TOP 8))
(define MAP_BOT (- STAGE_BOT 16))

;; 音高轴：250Hz..9kHz（对数）
(define F_MIN 250.0)
(define F_MAX 9000.0)
(define LOG_F_MIN (Math.log F_MIN))
(define LOG_SPAN (- (Math.log F_MAX) LOG_F_MIN))

;; 目录（列表）页：2 列 × 6 行
(define LIST_COLS 2)
(define LIST_ROWS 6)
(define LIST_PER (+ (* LIST_COLS LIST_ROWS) 0) 0)

;; 调色板
(define C_SKY_TOP '(10 16 30))
(define C_SKY_BOT '(24 44 56))
(define C_TITLE '(232 242 250))
(define C_DIM '(136 156 178))
(define C_DIM2 '(96 116 138))
(define C_ACCENT '(150 235 190))
(define C_WARM '(255 206 130))
(define TAG_COLORS (cons '(120 240 180)
                    (cons '(120 200 255)
                     (cons '(255 200 120)
                      (cons '(230 150 255) (cdr '(0)))))))
(define MODE_NAMES (cons "独唱" (cons "应答" (cons "齐鸣" (cdr '(0))))))

;; ============================================================================
;; 状态
;; ============================================================================

(define phase 0)              ; 0 载入中 / 1 合成中 / 2 就绪（可播放）
(define n_species 0)          ; 已载入的鸟种数
(define total_files 0)
(define species 0)
(define mode 0)
(define playing #f)
(define volume 96)
(define pitch_pct 0)
(define tempo_pct 0)
(define name_str "")
(define latin_str "")
(define mnemonic_str "")
(define range_lo 400.0)
(define range_hi 4000.0)
(define vol_str "音量96")
(define tune_str "音高+0  速度+0")

(define pl (cdr '(0)))        ; 当前计划
(define song_total 0)         ; 总采样数
(define synth_pos 0)          ; 已合成采样数
(define levels (cdr '(0)))    ; 每 CHUNK 采样的峰值（电平表/小鸟用）
(define played 0)             ; 播放头（采样）
(define level_now 0.0)        ; 当前电平 0~1（按播放头从 levels 取）
(define level_sum 0.0)
(define level_n 0)
(define play_count 0)         ; 播放次数（用来轮换曲目）

(define list_open #f)         ; 目录是否打开
(define list_page 0)

(define ntick 0)
(define last_diag 0)
(define dirty #t)
(define synth_ms 0)           ; 上次合成耗时（诊断）
(define last_synth_ms 0)

;; 按钮
(define b_prev (BTN.new))
(define b_next (BTN.new))
(define b_list (BTN.new))
(define b_mode (BTN.new))
(define b_play (BTN.new))
(define b_voldn (BTN.new))
(define b_volup (BTN.new))
(define b_pdn (BTN.new))
(define b_pup (BTN.new))
(define b_tdn (BTN.new))
(define b_tup (BTN.new))
(define b_up (BTN.new))
(define b_dn (BTN.new))

(define timer_id 0)
(define hold_idx -1)
(define hold_next 0)
(define HOLD_DELAY 350)
(define HOLD_REPEAT 90)

;; ============================================================================
;; 小工具
;; ============================================================================

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define clampv (lambda (v lo hi) (max2 lo (min2 hi v))))
(define wrapn (lambda (i n) (mod (+ (mod i n) n) n)))
(define color_of
  (lambda (tag)
    (if (or (< tag 0) (> tag 3)) (get_item TAG_COLORS 0) (get_item TAG_COLORS tag))))

;; 音高（Hz）→ 星图纵坐标
(define pitch_y
  (lambda (f)
    (define v 0.5)
    (if (> f 0.0) (set! v (/ (- (Math.log f) LOG_F_MIN) LOG_SPAN)) #f)
    (set! v (clampv v 0.0 1.0))
    (Math.floor (+ MAP_TOP (* (- 1.0 v) (- MAP_BOT MAP_TOP))))))

;; 数值 → 人读文本（只在值变化时重建）
(define sign_of (lambda (v) (if (< v 0) "" "+")))
(define rebuild_text
  (lambda ()
    {
      (set! vol_str (String.concat "音量" (String.atom_to_string volume)))
      (set! tune_str
            (String.concat "音高" (String.concat (sign_of pitch_pct)
              (String.concat (String.atom_to_string pitch_pct)
                (String.concat "  速度" (String.concat (sign_of tempo_pct)
                  (String.concat (String.atom_to_string tempo_pct) "%")))))))
    }))

;; ============================================================================
;; 鸟种信息
;; ============================================================================

(define refresh_info
  (lambda ()
    (define info (cdr '(0)))
    (define r (cdr '(0)))
    (set! name_str (BD.name_of species))
    (set! latin_str (BD.latin_of species))
    (set! mnemonic_str (BD.mnemonic_of species))
    (if (null? name_str) (set! name_str "?") #f)
    (if (null? latin_str) (set! latin_str "") #f)
    (if (null? mnemonic_str) (set! mnemonic_str "") #f)
    (set! r (BD.range_of species))
    (set! range_lo (get_item r 0))
    (set! range_hi (get_item r 1))))

;; ============================================================================
;; 合成：plan → 逐块渲染 → (Music.pcm_write)
;; ============================================================================

(define start_synth
  (lambda ()
    (define songs (cdr '(0)))
    (define syls (cdr '(0)))
    (define sk 0)
    (set! syls (BD.syl_of species))
    (set! songs (BD.songs_of species))
    (set! sk (mod play_count (max2 1 (length songs))))
    (set! pl (BS.plan syls songs mode pitch_pct tempo_pct sk))
    (set! song_total (BS.total pl))
    (set! synth_pos 0)
    (set! levels (cdr '(0)))
    (set! level_sum 0.0)
    (set! level_n 0)
    (set! playing #f)
    (if (Music.pcm_open song_total 22050)
        {
          (set! phase 1)
          (set! dirty #t)
        }
        {
          ;; 缓冲区开不出来（内存不足/无设备）：退化到"只显示不播"
          (set! phase 3)
          (set! dirty #t)
        })))

;; 合成一步（每拍一次）：按时间预算推进
(define synth_step
  (lambda ()
    (define t0 0)
    (define r (cdr '(0)))
    (define ch (cdr '(0)))
    (define pk 0.0)
    (set! t0 (System.timestamp))
    (while (and (< synth_pos song_total) (< (- (System.timestamp) t0) SYNTH_MS))
      {
        (set! r (BR.chunk pl synth_pos CHUNK))
        (set! ch (get_item r 0))
        (set! pk (get_item r 1))
        (if (null? ch)
            #f
            {
              (Music.pcm_write synth_pos ch)
              (push levels pk)
              (set! level_sum (+ level_sum pk))
              (set! level_n (+ level_n 1))
            })
        (set! synth_pos (+ synth_pos CHUNK))
      })
    (set! last_synth_ms (- (System.timestamp) t0))
    (if (>= synth_pos song_total)
        {
          (Music.pcm_play)
          (set! playing #t)
          (set! play_count (+ play_count 1))
          (set! phase 2)
          (set! dirty #t)
        }
        #f)))

;; 从头播放（已合成则直接播）
(define play_now
  (lambda ()
    (if (== phase 2)
        {
          ;; 重新合成（play_count 已递增 → 换到下一首曲子）
          (set! play_count (+ play_count 1))
          (start_synth)
        }
        (if (== phase 3) #f (start_synth)))))

(define toggle_play
  (lambda ()
    (if playing
        {
          (Music.pause)
          (set! playing #f)
          (set! dirty #t)
        }
        (play_now))))

;; 换鸟 / 换模式 / 调旋钮 → 重新合成（合成很快，30~150ms）
(define resynth
  (lambda ()
    {
      (Music.pcm_stop)
      (if (> n_species 0) (start_synth) #f)
      (set! dirty #t)
    }))

(define select_species
  (lambda (idx)
    {
      (set! species (wrapn idx (max2 1 n_species)))
      (refresh_info)
      (set! list_open #f)
      (resynth)
    }))

(define step_species
  (lambda (d)
    (select_species (+ species d))))

(define cycle_mode
  (lambda ()
    {
      (set! mode (wrapn (+ mode 1) 3))
      (rebuild_text)
      (resynth)
    }))

(define set_volume_to
  (lambda (v)
    {
      (set! volume (clampv v 0 128))
      (Music.set_volume volume)
      (rebuild_text)
      (set! dirty #t)
    }))

(define set_pitch_to
  (lambda (v)
    {
      (set! pitch_pct (clampv v (- 0 50) 50))
      (rebuild_text)
      (resynth)
    }))

(define set_tempo_to
  (lambda (v)
    {
      (set! tempo_pct (clampv v (- 0 50) 50))
      (rebuild_text)
      (resynth)
    }))

;; ============================================================================
;; 绘制：舞台
;; ============================================================================

(define draw_sky
  (lambda ()
    (define i 0)
    (define t 0.0)
    (define r 0)
    (define g 0)
    (define b 0)
    (while (< i 12)
      {
        (set! t (/ i 11.0))
        (set! r (Math.floor (+ (get_item C_SKY_TOP 0)
                              (* t (- (get_item C_SKY_BOT 0) (get_item C_SKY_TOP 0))))))
        (set! g (Math.floor (+ (get_item C_SKY_TOP 1)
                              (* t (- (get_item C_SKY_BOT 1) (get_item C_SKY_TOP 1))))))
        (set! b (Math.floor (+ (get_item C_SKY_TOP 2)
                              (* t (- (get_item C_SKY_BOT 2) (get_item C_SKY_TOP 2))))))
        (Gfx.fill_rect 0 (+ STAGE_TOP (* i 13)) SW 13 r g b)
        (set! i (+ i 1)) })
    (Gfx.fill_dot_aa 22.0 34.0 1.0 210 230 255)
    (Gfx.fill_dot_aa 268.0 42.0 0.9 200 220 255)
    (Gfx.fill_dot_aa 302.0 30.0 1.1 210 235 255)))

;; 音高网格（1k/2k/4k/8k）
(define draw_grid
  (lambda ()
    (define i 0)
    (define f 0.0)
    (define y 0)
    (while (< i 4)
      {
        (set! f (* 1000.0 (Math.pow 2.0 i)))
        (set! y (pitch_y f))
        (if (and (> y MAP_TOP) (< y MAP_BOT))
            (Gfx.draw_line_aa_mode MAP_X0 y MAP_X1 y 1 46 74 88 3)
            #f)
        (if (and (== i 0) (> y MAP_TOP)) (Gfx.draw_text "1k" (- MAP_X0 22) (- y 6) 70 100 118) #f)
        (if (and (== i 1) (> y MAP_TOP)) (Gfx.draw_text "2k" (- MAP_X0 22) (- y 6) 70 100 118) #f)
        (if (and (== i 2) (> y MAP_TOP)) (Gfx.draw_text "4k" (- MAP_X0 22) (- y 6) 70 100 118) #f)
        (if (and (== i 3) (> y MAP_TOP)) (Gfx.draw_text "8k" (- MAP_X0 22) (- y 6) 70 100 118) #f)
        (set! i (+ i 1)) })))

;; 一只栖枝小鸟：随电平张嘴、发光
(define draw_bird
  (lambda ()
    (define lv (Math.sqrt level_now))
    (define open 0)
    (define cx 44)
    (define cy 104)
    (set! open (Math.floor (* 6.0 lv)))
    (Gfx.draw_line_aa_mode 6 146 92 138 3 74 62 52 1)
    (Gfx.draw_line_aa_mode 66 141 74 128 2 74 62 52 1)
    (Gfx.fill_dot_aa 77.0 125.0 5.0 38 84 70)
    (Gfx.fill_dot_aa 60.0 131.0 4.0 38 84 70)
    (Gfx.draw_line_aa_mode 40 118 38 137 2 138 98 58 1)
    (Gfx.draw_line_aa_mode 50 120 52 136 2 138 98 58 1)
    (Gfx.draw_triangle 18 126 34 114 24 100 1 138 98 58 1)
    (Gfx.fill_circle_aa cx cy 17 186 138 78 1)
    (Gfx.fill_circle_aa 62 92 10 186 138 78 1)
    (Gfx.fill_circle_aa 48 (+ cy 7) 10 226 190 132 1)
    (Gfx.draw_triangle (- cx 12) (+ cy 4) (+ cx 6) (- (- cy 8) (Math.floor (* 9.0 lv))) (+ cx 11) (+ cy 14) 1 138 98 58 1)
    (Gfx.fill_dot_aa 66.0 89.0 2.0 24 28 36)
    (Gfx.fill_dot_aa 66.6 88.4 0.8 240 248 255)
    (Gfx.draw_triangle 69 89 86 (- 89 open) 69 92 1 246 196 96 1)
    (Gfx.draw_triangle 69 93 84 (+ 93 open) 69 96 1 220 164 70 1)
    (if (> lv 0.03)
        {
          (Gfx.fill_glow_aa_add 74.0 96.0 (+ 14.0 (* 16.0 lv)) 150 235 190 (* 0.30 lv))
          (Gfx.fill_glow_aa 74.0 96.0 26.0 150 235 190 (* 0.12 lv))
        }
        #f)))

;; 星图：整首歌的音高轨迹 + 播放游标
(define draw_trace
  (lambda ()
    (define tr (cdr '(0)))
    (define n 0)
    (define i 0)
    (define e (cdr '(0)))
    (define s0 0)
    (define durs 0)
    (define hz 0.0)
    (define tag 0)
    (define x0 0)
    (define x1 0)
    (define y 0)
    (define col (cdr '(0)))
    (define pos 0)
    (define frac 0.0)
    (define px 0)
    (define done 0)
    (set! tr (BS.trace pl))
    (set! n (length tr))
    (set! pos 0)
    (set! pos played)
    (while (< i n)
      {
        (set! e (get_item tr i))
        (set! s0 (get_item e 0))
        (set! durs (get_item e 1))
        (set! hz (get_item e 2))
        (set! tag (get_item e 3))
        (set! col (color_of tag))
        (if (> song_total 0)
            (set! frac (/ (* 1.0 s0) song_total))
            (set! frac 0.0))
        (set! x0 (Math.floor (+ MAP_X0 (* frac (- MAP_X1 MAP_X0)))))
        (set! x1 (Math.floor (+ x0 (max2 3.0 (* (/ (* 1.0 durs) (max2 1 song_total)) (- MAP_X1 MAP_X0))))))
        (set! y (pitch_y hz))
        ;; 已播过的部分亮，未播的暗
        (set! done (if (<= (+ s0 durs) pos) #t #f))
        (if done
            {
              (Gfx.draw_line_aa_mode x0 y x1 y 2 (get_item col 0) (get_item col 1) (get_item col 2) 3)
            }
            {
              (Gfx.draw_line_aa_mode x0 y x1 y 2
                                     (Math.floor (* 0.35 (get_item col 0)))
                                     (Math.floor (* 0.35 (get_item col 1)))
                                     (Math.floor (* 0.35 (get_item col 2))) 3)
            })
        (set! i (+ i 1)) })
    ;; 播放游标
    (if (> song_total 0)
        {
          (set! px (Math.floor (+ MAP_X0 (* (/ (* 1.0 (min2 pos song_total)) song_total) (- MAP_X1 MAP_X0)))))
          (Gfx.draw_line_aa_mode px MAP_TOP px MAP_BOT 1 150 235 190 3)
          (Gfx.fill_glow_aa_add px (+ MAP_TOP 4) 9.0 150 235 190 0.28)
        }
        #f)))

;; 进度条（载入/合成阶段）
(define draw_progress
  (lambda (title frac)
    (define w 200)
    (define x0 60)
    (define y0 (+ STAGE_TOP 56))
    (define fw 0)
    (Gfx.fill_rect x0 y0 w 26 18 26 38)
    (Gfx.fill_rect (+ x0 8) (+ y0 15) (- w 16) 6 40 52 66)
    (set! fw (Math.floor (* (clampv frac 0.0 1.0) (- w 16))))
    (Gfx.fill_rect (+ x0 8) (+ y0 15) fw 6 150 235 190)
    (Gfx.draw_text title (+ x0 8) (+ y0 2) 226 236 248)
    (Gfx.draw_text (String.concat (String.atom_to_string (Math.floor (* 100.0 (clampv frac 0.0 1.0)))) "%")
                   (+ x0 (- w 26)) (+ y0 2) 150 235 190)))

(define draw_stage
  (lambda ()
    {
      (draw_sky)
      (draw_grid)
      (if (== phase 0)
          (draw_progress "正在载入鸟种…" (/ (* 1.0 n_species) (max2 1 total_files)))
          (if (== phase 1)
              (draw_progress "正在合成鸟鸣…" (/ (* 1.0 synth_pos) (max2 1 song_total)))
              (draw_trace)))
      (draw_bird)
      (Gfx.draw_text tune_str 6 (- STAGE_BOT 14) 96 116 138)
    }))

;; ============================================================================
;; 绘制：静态件
;; ============================================================================

(define draw_top
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW TOP_H 26 34 50)
      (Gfx.fill_rect 0 (- TOP_H 1) SW 1 44 60 82)
      (Gfx.set_font 2)
      (Gfx.draw_text "百鸟园" 6 3 232 242 250)
      (Gfx.set_font 1)
      (Gfx.draw_text name_str 62 5 150 235 190)
      (Gfx.draw_text (String.concat (String.atom_to_string (+ species 1))
                                    (String.concat "/" (String.atom_to_string n_species)))
                     232 5 136 156 178)
    }))

(define draw_info
  (lambda ()
    (define lv (Math.floor (* 255.0 level_now)))
    (define seg 0)
    (define i 0)
    (define r 0)
    (define g 0)
    (define b 0)
    (set! seg (Math.floor (+ 0.4 (* (Math.sqrt (/ lv 255.0)) 6.0))))
    (Gfx.fill_rect 0 INFO_Y SW INFO_H 20 28 42)
    (Gfx.draw_text mnemonic_str 6 (+ INFO_Y 1) 255 206 130)
    (Gfx.draw_text latin_str 6 (+ INFO_Y 12) 96 116 138)
    (Gfx.draw_text vol_str 252 (+ INFO_Y 13) 136 156 178)
    (while (< i 6)
      {
        (if (< i seg)
            {
              (set! r 150) (set! g 235) (set! b 190)
              (if (>= i 4) { (set! r 255) (set! g 206) (set! b 130) } #f)
            }
            {
              (set! r 44) (set! g 56) (set! b 72)
            })
        (Gfx.fill_rect (+ 236 (* i 13)) (+ INFO_Y 2) 11 9 r g b)
        (set! i (+ i 1)) })))

(define paint_button
  (lambda (bt)
    {
      (BTN.set_bg bt 34 46 62)
      (BTN.set_active_bg bt 116 172 226)
      (BTN.set_text_color bt 226 236 248)
      (BTN.set_border bt 66 84 104)
      (BTN.set_radius bt 5)
      (BTN.set_font bt 1)
    }))

(define style_buttons
  (lambda ()
    {
      (paint_button b_prev) (paint_button b_next) (paint_button b_list)
      (paint_button b_mode) (paint_button b_play)
      (paint_button b_voldn) (paint_button b_volup)
      (paint_button b_pdn) (paint_button b_pup) (paint_button b_tdn) (paint_button b_tup)
      (paint_button b_up) (paint_button b_dn)
      (BTN.set_rect b_prev 4 ROW_A_Y 24 ROW_A_H)
      (BTN.set_rect b_list 32 ROW_A_Y 40 ROW_A_H)
      (BTN.set_rect b_play 76 ROW_A_Y 56 ROW_A_H)
      (BTN.set_rect b_next 136 ROW_A_Y 24 ROW_A_H)
      (BTN.set_rect b_voldn 164 ROW_A_Y 40 ROW_A_H)
      (BTN.set_rect b_volup 208 ROW_A_Y 40 ROW_A_H)
      (BTN.set_rect b_mode 252 ROW_A_Y 64 ROW_A_H)
      (BTN.set_rect b_pdn 4 ROW_B_Y 42 ROW_B_H)
      (BTN.set_rect b_pup 50 ROW_B_Y 42 ROW_B_H)
      (BTN.set_rect b_tdn 96 ROW_B_Y 42 ROW_B_H)
      (BTN.set_rect b_tup 142 ROW_B_Y 42 ROW_B_H)
      ;; 目录页的翻页按钮（打开时才可见/可点）
      (BTN.set_rect b_up 4 ROW_A_Y 40 ROW_A_H)
      (BTN.set_rect b_dn 52 ROW_A_Y 40 ROW_A_H)
    }))

(define sync_labels
  (lambda ()
    {
      (BTN.set_label b_prev "<")
      (BTN.set_label b_next ">")
      (BTN.set_label b_list "目录")
      (BTN.set_label b_mode (get_item MODE_NAMES mode))
      (BTN.set_label b_play (if playing "暂停" "播放"))
      (BTN.set_label b_voldn "音量-")
      (BTN.set_label b_volup "音量+")
      (BTN.set_label b_pdn "音高-")
      (BTN.set_label b_pup "音高+")
      (BTN.set_label b_tdn "速度-")
      (BTN.set_label b_tup "速度+")
      (BTN.set_label b_up "上页")
      (BTN.set_label b_dn "下页")
    }))

(define draw_row_bg
  (lambda ()
    (Gfx.fill_rect 0 ROW_A_Y SW (- SH ROW_A_Y) 22 30 44)))

(define draw_buttons
  (lambda ()
    {
      (BTN.draw_state b_prev (BTN.armed b_prev))
      (BTN.draw_state b_list (BTN.armed b_list))
      (BTN.draw_state b_play (BTN.armed b_play))
      (BTN.draw_state b_next (BTN.armed b_next))
      (BTN.draw_state b_voldn (BTN.armed b_voldn))
      (BTN.draw_state b_volup (BTN.armed b_volup))
      (BTN.draw_state b_mode (BTN.armed b_mode))
      (BTN.draw_state b_pdn (BTN.armed b_pdn))
      (BTN.draw_state b_pup (BTN.armed b_pup))
      (BTN.draw_state b_tdn (BTN.armed b_tdn))
      (BTN.draw_state b_tup (BTN.armed b_tup))
      (Gfx.fill_rect 190 ROW_B_Y 130 ROW_B_H 22 30 44)
      (Gfx.draw_text "点按画面重播" 192 (+ ROW_B_Y 4) 96 116 138)
    }))

;; ---- 目录（鸟种列表）：2 列 × 6 行 × 9 页，覆盖整屏 ----
(define list_pages
  (lambda () (max2 1 (Math.floor (/ (+ n_species 11.0) 12.0)))))

(define draw_list
  (lambda ()
    (define i 0)
    (define idx 0)
    (define cx 0)
    (define cy 0)
    (define nm "")
    (Gfx.fill_rect 0 TOP_H SW (- SH TOP_H) 18 24 36)
    (Gfx.draw_text (String.concat "鸟种目录  "
                    (String.concat (String.atom_to_string (+ (* list_page 12) 1))
                      (String.concat "-"
                        (String.concat (String.atom_to_string (min2 n_species (+ (* list_page 12) 12)))
                          (String.concat " / " (String.atom_to_string n_species))))))
                   6 (+ TOP_H 4) 226 236 248)
    (while (< i 12)
      {
        (set! idx (+ (* list_page 12) i))
        (if (< idx n_species)
            {
              (set! cx (+ 8 (* (mod i 2) 152)))
              (set! cy (+ (+ TOP_H 26) (* (Math.floor (/ (* 1.0 i) 2)) 26)))
              (set! nm (BD.name_of idx))
              (Gfx.fill_rect cx cy 144 22 30 42 56)
              (if (== idx species)
                  (Gfx.fill_rect cx cy 3 22 150 235 190)
                  #f)
              (Gfx.draw_text nm (+ cx 8) (+ cy 4) 226 236 248)
            }
            #f)
        (set! i (+ i 1)) })
    (Gfx.fill_rect 0 ROW_A_Y SW (- SH ROW_A_Y) 22 30 44)
    (BTN.draw_state b_up (BTN.armed b_up))
    (BTN.draw_state b_dn (BTN.armed b_dn))
    (Gfx.draw_text (String.concat "第 " (String.concat (String.atom_to_string (+ list_page 1))
                    (String.concat " / " (String.concat (String.atom_to_string (list_pages)) " 页"))))
                   110 (+ ROW_A_Y 4) 136 156 178)))

(define draw_all
  (lambda ()
    {
      (draw_top)
      (if list_open
          {
            (draw_list)
            (EX.draw_button)
            (Gfx.refresh)
          }
          {
            (draw_stage)
            (draw_info)
            (draw_row_bg)
            (draw_buttons)
            (EX.draw_button)
            (Gfx.refresh)
          })
      (set! dirty #f)
    }))

(define draw_frame
  (lambda ()
    {
      (draw_stage)
      (draw_info)
      (draw_buttons)
      (Gfx.refresh)
    }))

;; ============================================================================
;; 交互
;; ============================================================================

(define handle_keys
  (lambda ()
    (define k 0)
    (set! k (Key.take_press))
    (while (> k 0)
      {
        (if (== k 3) (step_species -1) #f)
        (if (== k 4) (step_species 1) #f)
        (if (or (== k 32) (== k 13)) (toggle_play) #f)
        (if (or (== k 109) (== k 77)) (cycle_mode) #f)
        (if (== k 1) (set_volume_to (+ volume 8)) #f)
        (if (== k 2) (set_volume_to (- volume 8)) #f)
        (if (or (== k 112) (== k 80)) (set_pitch_to (+ pitch_pct 5)) #f)
        (if (or (== k 111) (== k 79)) (set_pitch_to (- pitch_pct 5)) #f)
        (if (or (== k 116) (== k 84)) (set_tempo_to (+ tempo_pct 5)) #f)
        (if (or (== k 114) (== k 82)) (set_tempo_to (- tempo_pct 5)) #f)
        (if (or (== k 108) (== k 76))
            { (set! list_open (if list_open #f #t)) (set! dirty #t) }
            #f)
        (set! k (Key.take_press)) })))

(define handle_buttons
  (lambda ()
    {
      (if list_open
          {
            (if (BTN.track b_up)
                { (set! list_page (wrapn (- list_page 1) (list_pages))) (set! dirty #t) }
                #f)
            (if (BTN.track b_dn)
                { (set! list_page (wrapn (+ list_page 1) (list_pages))) (set! dirty #t) }
                #f)
          }
          {
            (if (BTN.track b_prev) (step_species -1) #f)
            (if (BTN.track b_next) (step_species 1) #f)
            (if (BTN.track b_list)
                { (set! list_open #t) (set! list_page (Math.floor (/ (* 1.0 species) 12.0))) (set! dirty #t) }
                #f)
            (if (BTN.track b_mode) (cycle_mode) #f)
            (if (BTN.track b_play) (toggle_play) #f)
            (BTN.track b_voldn)
            (BTN.track b_volup)
            (BTN.track b_pdn)
            (BTN.track b_pup)
            (BTN.track b_tdn)
            (BTN.track b_tup)
          })
    }))

;; 目录页：点名字选鸟
(define handle_list_tap
  (lambda ()
    (define x 0)
    (define y 0)
    (define col 0)
    (define row 0)
    (define idx 0)
    ;; 先看位置再吃边沿：落在列表区域内的按下才归目录（其余留给按钮/舞台）
    (if (and (Touch.is_pressed) (> (Touch.y) (+ TOP_H 24))
             (< (Touch.y) (+ (+ TOP_H 24) (* 6 26))))
        {
          (set! x (Touch.x))
          (set! y (Touch.y))
          (if (Touch.take_press)
              {
                (set! col (if (< x 152) 0 1))
                (set! row (Math.floor (/ (- y (+ TOP_H 26)) 26.0)))
                (set! idx (+ (* list_page 12) (+ (* row 2) col)))
                (if (< idx n_species) (select_species idx) #f)
              }
              #f)
        }
        #f)))

;; 舞台空白处按下 = 重播
(define handle_tap
  (lambda ()
    (define y 0)
    (if (Touch.take_press)
        {
          (set! y (Touch.y))
          (if (and (> y STAGE_TOP) (< y STAGE_BOT))
              (play_now)
              #f)
        }
        #f)))

(define armed_idx
  (lambda ()
    (define idx -1)
    (if (BTN.armed b_voldn) (set! idx 4) #f)
    (if (BTN.armed b_volup) (set! idx 5) #f)
    (if (BTN.armed b_pdn) (set! idx 6) #f)
    (if (BTN.armed b_pup) (set! idx 7) #f)
    (if (BTN.armed b_tdn) (set! idx 8) #f)
    (if (BTN.armed b_tup) (set! idx 9) #f)
    idx))

(define step_of (lambda (small big first) (if first big small)))

(define act_knob
  (lambda (idx first)
    (if (== idx 4) (set_volume_to (- volume (step_of 4 8 first))) #f)
    (if (== idx 5) (set_volume_to (+ volume (step_of 4 8 first))) #f)
    (if (== idx 6) (set_pitch_to (- pitch_pct (step_of 1 5 first))) #f)
    (if (== idx 7) (set_pitch_to (+ pitch_pct (step_of 1 5 first))) #f)
    (if (== idx 8) (set_tempo_to (- tempo_pct (step_of 1 5 first))) #f)
    (if (== idx 9) (set_tempo_to (+ tempo_pct (step_of 1 5 first))) #f)))

(define any_armed
  (lambda ()
    (if (or (BTN.armed b_play) (BTN.armed b_mode) (BTN.armed b_prev) (BTN.armed b_next)
            (>= (armed_idx) 0)) #t #f)))

;; ============================================================================
;; 载入 / 诊断
;; ============================================================================

(define load_step
  (lambda ()
    (set! n_species (BD.step LOAD_PER_TICK))
    (if (>= n_species total_files)
        {
          (set! n_species (BD.count))
          (set! phase 2)
          (set! dirty #t)
          (if (> n_species 0)
              {
                (refresh_info)
                (start_synth)
              }
              #f)
        }
        (set! dirty #t))))

;; 播放头 → 当前电平（levels 每项覆盖 CHUNK 个采样）
(define update_played
  (lambda ()
    (define ms 0)
    (define i 0)
    (if (== phase 2)
        {
          (set! ms (Music.elapsed_ms))
          (set! played (Math.floor (* (/ ms 1000.0) 22050.0)))
          (if (> played song_total) (set! played song_total) #f)
          (set! i (Math.floor (/ (* 1.0 played) CHUNK)))
          (if (and (>= i 0) (< i (length levels)))
              (set! level_now (get_item levels i))
              (set! level_now 0.0))
          ;; 播完判定：Music 的 is_playing 在 PCM 播完之后仍为真（与文件模式一致），
          ;; 所以用"播放头到头"认结尾；到结尾就**立刻从头再唱**——像真鸟那样反复鸣唱
          ;; （曲子里末尾本来就留了 0.1~0.22s 空白，听感上是一个自然的停顿）。
          (if (and (>= played (- song_total CHUNK)) (Music.is_playing))
              {
                (Music.pcm_play)
                (set! played 0)
                (set! playing #t)
                (set! play_count (+ play_count 1))
              }
              (set! playing (Music.is_playing)))
        }
        (set! level_now 0.0))))

(define diag
  (lambda ()
    (if (>= (- ntick last_diag) DIAG_EVERY)
        {
          (set! last_diag ntick)
          (display "[bird] phase=") (display phase)
          (display " sp=") (display species)
          (display " name=") (display name_str)
          (display " mode=") (display mode)
          (display " playing=") (display playing)
          (display " samples=") (display song_total)
          (display " synth_pos=") (display synth_pos)
          (display " synth_ms=") (display last_synth_ms)
          (display " vol=") (display volume)
          (display " pitch=") (display pitch_pct)
          (display " tempo=") (display tempo_pct)
          (display " plays=") (display play_count)
          (display " loaded=") (display n_species)
          (newline)
        }
        #f)))

;; ============================================================================
;; 主循环
;; ============================================================================

(define tick
  (lambda ()
    (define idx -1)
    {
      (if (App.resumed) (set! dirty #t) #f)
      (EX.check)
      (set! ntick (+ ntick 1))
      ;; 载入 → 合成 → 播放
      (if (== phase 0)
          (load_step)
          (if (== phase 1)
              (synth_step)
              (if (== phase 2)
                  {
                    (Music.pump)
                  }
                  #f)))
      (update_played)
      (handle_keys)
      ;; 顺序要紧：先让按钮控件吃掉"落在自己身上"的按下/松开沿，
      ;; 剩下的按下沿才是"点舞台 / 点列表内容"（两边都 take_press 会互相抢）
      (handle_buttons)
      (if list_open (handle_list_tap) (handle_tap))
      ;; 按住连发
      (set! idx (armed_idx))
      (if (< idx 0) (set! hold_idx -1)
          (if (not (== idx hold_idx))
              { (set! hold_idx idx) (act_knob idx #t) (set! hold_next (+ (System.timestamp) HOLD_DELAY)) }
              (if (>= (System.timestamp) hold_next)
                  { (act_knob idx #f) (set! hold_next (+ (System.timestamp) HOLD_REPEAT)) }
                  #f)))
      (if dirty
          {
            (sync_labels)
            (draw_all)
          }
          (if (or list_open (== phase 0) (== phase 1) playing (any_armed))
              (if list_open #f (draw_frame))
              #f))
      (diag)
    }))

;; ============================================================================
;; 启动 / 退出
;; ============================================================================

(define on_exit
  (lambda ()
    {
      (Music.pcm_stop)
      (Music.close)
      (display "[bird] bye") (newline)
      (System.clear_interval timer_id)
    }))

(style_buttons)
(Music.set_volume volume)
(rebuild_text)
(set! total_files (BD.start))
(set! n_species 0)
(set! phase (if (> total_files 0) 0 3))
(sync_labels)
(EX.install_with draw_all)
(EX.on_exit on_exit)
(draw_all)
(set! timer_id (System.set_interval TICK_MS tick))
(display "[bird] start files=") (display total_files) (newline)
