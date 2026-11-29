;@id=bird
;@title=百鸟园
;@version=2026-11-29
;; ============================================================================
;; 百鸟园（Bird）—— 灵机应用程序：**鸣管物理模型合成 + 星图乐队**
;;
;; 两件事都是参考实现（https://github.com/emwstudio/esp32-perch）的忠实复现：
;;
;;   1) 合成 —— app/lib/syrinx.scm 逐函数复现 src/syrinx.cpp：
;;        Mindlin–Laje 鸣管振荡器（ODE，半隐式欧拉，逐侧 180Hz 高通）
;;        × 压力/f0 标定表反解 β × 压力/β 峰峰振幅表（响度与音高解耦）
;;        × 四条 RBJ 带通（声道 f0/2f0、失谐第二声门 f0·1.0040348/2f0·1.0040348）
;;        × 包络（起振/保持/指数衰减/收尾淡出）× 调幅（只调制气压）
;;        × 颤音（对数域）× 音高轮廓（拐点块内逐采样精确）× tanh 软限幅
;;      标定表由 tools/gen_syrinx_tables.py 用**与运行时同一个积分器**自测生成
;;      （不搬运参考项目的 CC BY-NC-SA 数据）。
;;
;;   2) 星图 —— app/lib/galaxy.scm 逐函数复现 src/galaxy.cpp：
;;        相机在语料库内部跟着正在唱的鸟（平移 + 进退 + 偏航拉向"侧看臂"）
;;        × 每条臂随音节生长（音高 → 沿半径外推/内收、麻花、逐点包络决定粗细）
;;        × 头部发光珠 + 三圈光晕 × 新歌在起点敲出沿世界轴的三条虚线十字
;;        画面里**只画正在发生的事**（不唱的鸟不画），停唱后归黑。
;;      语料库坐标按黄金角螺旋铺（本仓 100 种鸟，参考实现的 GALAXY[] 是 2423 种
;;      鸟的降维结果；同构、不同数据）。
;;
;; 播放：合成好的 PCM 交给 (native Music) 的 PCM 源模式（见 am_native_Music.h），
;;   复用宿主的背压/静音走带/音量/进度；本 App 每拍 (Music.pump) + 用
;;   (SYN.snapshot) 取当前发声的 (个体 基频 包络) 喂给星图。
;;
;; 动态范围（破音）：与参考实现同一增益链——
;;   声源按 ampPP 归一（响度跟包络、不跟音高）→ 各声部相加 → tanh(1.28·x)·0.95
;;   （天花板 0.95 FS）→ 用户音量 → int16。实测：单鸟峰值 ≈0.19 FS、4 鸟齐鸣 ≈0.23 FS，
;;   任何音量下都不削顶（int16 转换处还有一层钳位兜底）。
;;
;; 数值精度：本解释器在 wasm32 上只有约 6 位有效数字（manual §6.2.1 说双精度，
;;   但宿主 am_float_t 是 float32 且尾数让出 5 位类型标签：实测 (+ 0.1 0.2) = 0.299999）。
;;   所以 ODE 在**无量纲时间**里积分（u = y/γ、τ = γt），所有量 O(1)，
;;   γ 从积分里消失——方程与参考实现逐项相同，见 syrinx.scm 文件头。
;;
;; 界面（320x240，全部触屏）：
;;   顶栏：标题 + 鸟名（大）+ 音量% + 「序号/100 模式 个体数」+「n/8 声 DSP x%」+ 退出
;;   中间：星图乐队（y 22..172）
;;   信息条：拟声词 + 拉丁学名 + 六段电平
;;   控件：< 目录 播放/暂停 模式 > ／ 音量− 音量+ ／ 音高− 音高+ ／ 速度− 速度+
;;   载入/合成阶段在星图区域显示进度条与百分比。
;;
;; 解释器约束（manual.md）：算术/比较恒二参数；没有一元取负 → (- 0 x)；没有 let/list/map；
;;   define 只写在模块顶层或 lambda 体顶部；0 是真值（布尔用 #t/#f）；空表用 (cdr '(0)) 现造；
;;   **cons 是"往列表头加元素"，第二参数必须是列表**（打包两个值要 (cons a (cons b '()))）。
;; ============================================================================

(native Gfx)
(native Touch)
(native Key)
(native Music)
(native System)
(native String)
(native Math)
(native App)
(native Diag)
(native Fs)

(import BTN "app/lib/button.scm")
(import EX "app/lib/exit.scm")
(import BD "app/lib/bird_data.scm")
(import SYN "app/lib/syrinx.scm")
(import GX "app/lib/galaxy.scm")

;; ============================================================================
;; 版面
;; ============================================================================

(define SW (Gfx.width))
(define SH (Gfx.height))
(define TICK_MS 33)
(define DIAG_EVERY 30)
(define SYNTH_MS 20)          ; 每拍合成预算（毫秒）
;; ---- 合成缓存 ----
;;   合成一首歌要几秒（忠实复现的鸣管模型本就贵），同一只鸟 + 同一个模式/旋钮/曲目
;;   听过一次就把 WAV 存下来，下次直接播这个文件。算法/表一改就换 CACHE_VER，
;;   旧缓存自然失效（文件名不同）。
(define CACHE_DIR "data/birdcache")
(define CACHE_VER "v1")
(define CACHE_MAX 24)         ; 缓存目录里最多留几个文件（≈24×~150KB≈3.5MB）
(define cached 0)             ; 1 = 本次播放来自缓存（文件模式）
(define cache_file "")
(define CHUNK 256)            ; 每次合成 256 采样
(define LOAD_PER_TICK 8)      ; 每拍读几个鸟种文件

(define TOP_H 30)
(define BAND_TOP TOP_H)
(define BAND_H 138)
(define BAND_BOT (+ BAND_TOP BAND_H))     ; 168
(define INFO_Y BAND_BOT)                  ; 168
(define INFO_H 28)                        ; 168..196
(define ROW_A_Y (- SH 42))                ; 198
(define ROW_A_H 20)
(define ROW_B_Y (- SH 20))                ; 220
(define ROW_B_H 18)

(define C_HEAD '(30 38 52))
(define C_TEXT '(232 242 250))
(define C_DIM '(136 156 178))
(define C_DIM2 '(96 116 138))
(define C_ACCENT '(150 235 190))
(define C_BAND '(0 0 0))
(define MODE_NAMES (cons "独唱" (cons "应答" (cons "齐鸣" (cdr '(0))))))

;; 星图色相（参考实现单鸟种模式：hue = 0.06 + 0.21·(tag&3)，个体四色）
(define TAG_HUES (cons 0.06 (cons 0.27 (cons 0.48 (cons 0.69 (cdr '(0)))))))

;; ============================================================================
;; 状态
;; ============================================================================

(define phase 0)              ; 0 载入 / 1 合成 / 2 就绪（播放）/ 3 失败
(define n_species 0)
(define total_files 0)
(define species 0)
(define mode 0)
(define playing #f)
(define volume 112)           ; 0~128（Music 域）；参考实现把音量乘在 int16 前
(define pitch_pct 0)
(define tempo_pct 0)
(define name_str "")
(define latin_str "")
(define mnemonic_str "")
(define vol_str "音量 88%")

(define pl (cdr '(0)))
(define song_total 0)
(define synth_pos 0)
(define played 0)
(define play_count 0)
(define last_synth_ms 0)
(define synth_ms_ema 0.0)
(define snap (cdr '(0)))
(define levels (cdr '(0)))   ; 每 CHUNK 的峰值（电平表用；播到头就按播放头取）
(define level_now 0.0)
(define voices_now 0)

(define ntick 0)
(define last_diag 0)
(define dirty #t)
(define now_ms 0)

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
(define cache_count
  (lambda ()
    (define l (Fs.list CACHE_DIR))
    (if (null? l) 0 (length l))))
(define parts_of (lambda (m) (if (== m 0) 1 (if (== m 1) 2 4))))

(define rebuild_text
  (lambda ()
    (set! vol_str (String.concat "音量 "
                    (String.concat (String.atom_to_string (Math.floor (+ 0.5 (* (/ volume 128.0) 100.0))))
                      "%")))))

;; ============================================================================
;; 鸟种信息
;; ============================================================================

(define refresh_info
  (lambda ()
    (set! name_str (BD.name_of species))
    (set! latin_str (BD.latin_of species))
    (set! mnemonic_str (BD.mnemonic_of species))
    (if (null? name_str) (set! name_str "?") #f)
    (if (null? latin_str) (set! latin_str "") #f)
    (if (null? mnemonic_str) (set! mnemonic_str "") #f)))

;; ============================================================================
;; 合成（每拍一小块，界面显示进度）
;; ============================================================================

(define cache_path
  (lambda (sp md pi te sk)
    (define name "")
    (set! name (String.concat "b" (String.concat (String.atom_to_string sp)
                 (String.concat "-m" (String.concat (String.atom_to_string md)
                  (String.concat "-p" (String.concat (String.atom_to_string pi)
                   (String.concat "-t" (String.concat (String.atom_to_string te)
                    (String.concat "-s" (String.concat (String.atom_to_string sk)
                     (String.concat "-" (String.concat CACHE_VER ".wav")))))))))))))
    (String.concat CACHE_DIR (String.concat "/" name))))

;; 排时间轴（很快：只是逐音节算参数，不做合成），并算出这一遍的缓存路径
(define plan_for
  (lambda (sk)
    (set! pl (SYN.plan (BD.syl_of species) (BD.songs_of species) mode pitch_pct tempo_pct sk))
    (set! song_total (SYN.total pl))
    (set! cache_file (cache_path species mode pitch_pct tempo_pct sk))
    #t))

;; 缓存目录只留 CACHE_MAX 个文件（按名字序删，跳过刚写的那个）
(define prune_cache
  (lambda ()
    (define names (Fs.list CACHE_DIR))
    (define n 0)
    (define i 0)
    (define p "")
    (if (null? names)
        #f
        {
          (set! n (length names))
          (set! i 0)
          (while (and (> n CACHE_MAX) (< i (length names)))
            {
              (set! p (String.concat CACHE_DIR (String.concat "/" (get_item names i))))
              (if (String.equals p cache_file)
                  #f
                  (if (Fs.remove p) (set! n (- n 1)) #f))
              (set! i (+ i 1))
            })
        })))

(define songs_of_species
  (lambda () (max2 1 (length (BD.songs_of species)))))

(define cache_ok
  (lambda ()
    (define sz (Fs.size cache_file))
    (and (number? sz) (>= sz (+ (* song_total 2) 44)))))

;; 先查缓存：这一遍该唱的曲目优先；没命中就把**同一鸟种的其它曲目**也试一遍
;; （都听过就直接播缓存，旋转曲目与"秒开"两个目标都保住）。返回 1 = 已开播。
(define try_cache
  (lambda ()
    (define ns (songs_of_species))
    (define base (mod play_count ns))
    (define i 0)
    (define hit 0)
    (while (and (== hit 0) (< i ns))
      {
        (plan_for (mod (+ base i) ns))
        (if (and (cache_ok) (Music.open cache_file))
            (set! hit 1)
            #f)
        (set! i (+ i 1))
      })
    hit))

;; 开始播放：**先查缓存**，没有才合成（合成完成后顺手落盘成缓存）
(define start_play
  (lambda ()
    (set! synth_pos 0)
    (set! played 0)
    (set! playing #f)
    (set! levels (cdr '(0)))
    (set! level_now 0.0)
    (set! cached 0)
    (GX.reset)
    (if (> n_species 0)
        (if (== (try_cache) 1)
            {
              (set! cached 1)
              (set! phase 2)
              (set! playing #t)
              (set! play_count (+ play_count 1))
              (set! dirty #t)
            }
            {
              (plan_for (mod play_count (songs_of_species)))
              (start_synth_now)
            })
        #f)))

;; 没有缓存 → 开 PCM 缓冲，进入合成阶段（phase 1）
(define start_synth_now
  (lambda ()
    (if (Music.pcm_open song_total (SYN.rate pl))
        { (set! phase 1) (set! dirty #t) }
        { (set! phase 3) (set! dirty #t) })))

(define synth_step
  (lambda ()
    (define t0 0)
    (define r (cdr '(0)))
    (define ch (cdr '(0)))
    (set! t0 (Diag.ms))
    (while (and (< synth_pos song_total) (< (- (Diag.ms) t0) SYNTH_MS))
      {
        (set! r (SYN.render_chunk pl synth_pos CHUNK))
        (set! ch (get_item r 0))
        (if (null? ch) #f
            {
              (Music.pcm_write synth_pos ch)
              (push levels (get_item r 1))
            })
        (set! synth_pos (+ synth_pos CHUNK))
      })
    (set! last_synth_ms (- (Diag.ms) t0))
    (set! synth_ms_ema (+ (* synth_ms_ema 0.9) (* (* 1.0 last_synth_ms) 0.1)))
    (if (>= synth_pos song_total)
        {
          ;; 合成完 → 落盘缓存（失败不影响这次播放），再起播
          (Music.pcm_save cache_file)
          (prune_cache)
          (Music.pcm_play)
          (set! playing #t)
          (set! play_count (+ play_count 1))
          (set! phase 2)
          (set! synth_ms_ema 0.0)
          (set! dirty #t)
        }
        #f)))

;; 换鸟/换模式/拧旋钮 → 停掉当前播放，重新走"查缓存 → 需要才合成"
(define resynth
  (lambda ()
    {
      (Music.pcm_stop)
      (Music.close)
      (set! cached 0)
      (if (> n_species 0) (start_play) #f)
      (set! dirty #t)
    }))

;; 暂停/继续：PCM 模式用 pcm_play（从头）、缓存（文件）模式用 play/seek
(define toggle_playback
  (lambda ()
    (if playing
        (Music.pause)
        (if (> cached 0)
            (Music.play)
            (Music.pcm_play)))
    (set! playing (Music.is_playing))
    (set! dirty #t)))

(define select_species
  (lambda (idx)
    {
      (set! species (wrapn idx (max2 1 n_species)))
      (refresh_info)
      (set! list_open #f)
      (resynth)
    }))

(define step_species (lambda (d) (select_species (+ species d))))
(define cycle_mode
  (lambda ()
    {
      (set! mode (wrapn (+ mode 1) 3))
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
      (resynth)
    }))

(define set_tempo_to
  (lambda (v)
    {
      (set! tempo_pct (clampv v (- 0 50) 50))
      (resynth)
    }))

;; 播放头（采样）与"唱完就接着唱"（参考实现 chorus 一直在排歌）
(define update_playhead
  (lambda ()
    (define ms 0)
    (define k 0)
    (if (== phase 2)
        {
          (set! ms (Music.elapsed_ms))
          (set! played (Math.floor (* (/ ms 1000.0) 22050.0)))
          (if (> played song_total) (set! played song_total) #f)
          (set! k (Math.floor (/ (* 1.0 played) CHUNK)))
          (if (and (>= k 0) (< k (length levels)))
              (set! level_now (get_item levels k))
              (set! level_now 0.0))
          (if (and (>= played (- song_total CHUNK)) (Music.is_playing))
              {
                (if (> cached 0) { (Music.seek 0.0) (Music.play) } (Music.pcm_play))
                (set! played 0)
                (set! playing #t)
                (set! play_count (+ play_count 1))
              }
              (set! playing (Music.is_playing)))
        }
        #f)))

;; ============================================================================
;; 绘制
;; ============================================================================

(define draw_top
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW TOP_H (get_item C_HEAD 0) (get_item C_HEAD 1) (get_item C_HEAD 2))
      (Gfx.set_font 2)
      (Gfx.draw_text "百鸟园" 6 3 232 242 250)
      (Gfx.set_font 1)
      (Gfx.draw_text name_str 66 5 150 235 190)
      ;; 右上：音量（参考实现顶部右列显示 音量%）
      (Gfx.draw_text vol_str 200 5 136 156 178)
      ;; 第二行：序号/总数 + 模式 + 个体数（左）；活动声部 + DSP 负载（右）
      (Gfx.draw_text (String.concat (String.atom_to_string (+ species 1))
                      (String.concat "/" (String.atom_to_string n_species)))
                     6 17 150 235 190)
      (Gfx.draw_text (get_item MODE_NAMES mode) 60 17 136 156 178)
      (Gfx.draw_text (String.concat (String.atom_to_string (parts_of mode)) " 只")
                     88 17 96 116 138)
      (if (> cached 0) (Gfx.draw_text "缓存" 132 17 150 235 190) #f)
      (Gfx.draw_text (String.concat (String.atom_to_string voices_now)
                      (String.concat "/" (String.concat (String.atom_to_string (SYN.voices pl))
                        (String.concat " 声  DSP "
                          (String.concat (String.atom_to_string (dsp_pct))
                            "%")))))
                     150 17 96 116 138)
      (Gfx.fill_rect 0 (- TOP_H 1) SW 1 44 60 82)
    }))

;; 载入/合成进度（覆盖星图区）
(define draw_progress
  (lambda (title frac)
    (define w 200)
    (define x0 60)
    (define y0 (+ BAND_TOP 52))
    (define fw 0)
    (define pct 0)
    (set! frac (clampv frac 0.0 1.0))
    (set! pct (Math.floor (+ 0.5 (* 100.0 frac))))
    (Gfx.fill_rect x0 y0 w 28 18 26 38)
    (Gfx.fill_rect (+ x0 8) (+ y0 16) (- w 16) 6 40 52 66)
    (set! fw (Math.floor (* frac (- w 16))))
    (Gfx.fill_rect (+ x0 8) (+ y0 16) fw 6 150 235 190)
    (Gfx.draw_text title (+ x0 8) (+ y0 3) 226 236 248)
    (Gfx.draw_text (String.concat (String.atom_to_string pct) "%") (+ x0 (- w 28)) (+ y0 3) 150 235 190)))

(define draw_band
  (lambda ()
    (Gfx.fill_rect 0 BAND_TOP SW BAND_H (get_item C_BAND 0) (get_item C_BAND 1) (get_item C_BAND 2))
    (if (== phase 2)
        {
          (set! snap (SYN.snapshot pl played))
          (set! voices_now (length snap))
          (if (> cached 0)
              { (define i 0)
                (define lv 0.0)
                (while (< i voices_now)
                  { (if (> (get_item (get_item snap i) 2) lv)
                        (set! lv (get_item (get_item snap i) 2))
                        #f)
                    (set! i (+ i 1)) })
                (set! level_now lv) }
              #f)
          (Gfx.set_clip 0 BAND_TOP SW BAND_H)
          (GX.frame snap n_species now_ms 0 0)
          (Gfx.reset_clip)
        }
        (if (== phase 0)
            (draw_progress "正在载入鸟种…" (/ (* 1.0 n_species) (max2 1 total_files)))
            (if (== phase 1)
                (draw_progress "正在合成鸟鸣…" (/ (* 1.0 synth_pos) (max2 1 song_total)))
                (draw_progress "合成缓冲分配失败" 1.0))))))

(define draw_info
  (lambda ()
    (define lv (Math.floor (* 255.0 level_now)))
    (define seg 0)
    (define i 0)
    (define r 0)
    (define g 0)
    (define b 0)
    (set! seg (if (== phase 2) (Math.floor (+ 0.4 (* (Math.sqrt (/ lv 255.0)) 6.0))) 0))
    (Gfx.fill_rect 0 INFO_Y SW INFO_H 20 28 42)
    (Gfx.draw_text mnemonic_str 6 (+ INFO_Y 2) 255 206 130)
    (Gfx.draw_text latin_str 6 (+ INFO_Y 14) 96 116 138)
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
        (Gfx.fill_rect (+ 236 (* i 13)) (+ INFO_Y 3) 11 9 r g b)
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
      (BTN.set_rect b_mode 164 ROW_A_Y 44 ROW_A_H)
      (BTN.set_rect b_voldn 212 ROW_A_Y 44 ROW_A_H)
      (BTN.set_rect b_pdn 4 ROW_B_Y 42 ROW_B_H)
      (BTN.set_rect b_pup 50 ROW_B_Y 42 ROW_B_H)
      (BTN.set_rect b_tdn 96 ROW_B_Y 42 ROW_B_H)
      (BTN.set_rect b_tup 142 ROW_B_Y 42 ROW_B_H)
      (BTN.set_rect b_volup 260 ROW_A_Y 44 ROW_A_H)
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

(define draw_buttons
  (lambda ()
    {
      (Gfx.fill_rect 0 ROW_A_Y SW (- SH ROW_A_Y) 22 30 44)
      (Gfx.fill_rect 190 ROW_B_Y 130 ROW_B_H 22 30 44)
      (BTN.draw_state b_prev (BTN.armed b_prev))
      (BTN.draw_state b_list (BTN.armed b_list))
      (BTN.draw_state b_play (BTN.armed b_play))
      (BTN.draw_state b_next (BTN.armed b_next))
      (BTN.draw_state b_mode (BTN.armed b_mode))
      (BTN.draw_state b_voldn (BTN.armed b_voldn))
      (BTN.draw_state b_volup (BTN.armed b_volup))
      (BTN.draw_state b_pdn (BTN.armed b_pdn))
      (BTN.draw_state b_pup (BTN.armed b_pup))
      (BTN.draw_state b_tdn (BTN.armed b_tdn))
      (BTN.draw_state b_tup (BTN.armed b_tup))
      (Gfx.draw_text "点按星图换一首" 194 (+ ROW_B_Y 4) 96 116 138)
    }))

;; 目录（2×6 页）
(define list_open #f)
(define list_page 0)
(define list_pages (lambda () (max2 1 (Math.floor (/ (+ n_species 11.0) 12.0)))))

(define draw_list
  (lambda ()
    (define i 0)
    (define idx 0)
    (define cx 0)
    (define cy 0)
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
              (Gfx.fill_rect cx cy 144 22 30 42 56)
              (if (== idx species) (Gfx.fill_rect cx cy 3 22 150 235 190) #f)
              (Gfx.draw_text (BD.name_of idx) (+ cx 8) (+ cy 4) 226 236 248)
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
            (draw_band)
            (draw_info)
            (draw_buttons)
            (EX.draw_button)
            (Gfx.refresh)
          })
      (set! dirty #f)
    }))

(define draw_frame
  (lambda ()
    {
      (draw_band)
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
        (if (== k 32) (toggle_playback) #f)
        (if (or (== k 109) (== k 77)) (cycle_mode) #f)
        (if (== k 1) (set_volume_to (+ volume 8)) #f)
        (if (== k 2) (set_volume_to (- volume 8)) #f)
        (if (or (== k 112) (== k 80)) (set_pitch_to (+ pitch_pct 5)) #f)
        (if (or (== k 111) (== k 79)) (set_pitch_to (- pitch_pct 5)) #f)
        (if (or (== k 116) (== k 84)) (set_tempo_to (+ tempo_pct 5)) #f)
        (if (or (== k 114) (== k 82)) (set_tempo_to (- tempo_pct 5)) #f)
        (if (or (== k 108) (== k 76))
            { (set! list_open (if list_open #f #t)) (set! dirty #t) } #f)
        (set! k (Key.take_press)) })))

(define handle_buttons
  (lambda ()
    {
      (if list_open
          {
            (if (BTN.track b_up)
                { (set! list_page (wrapn (- list_page 1) (list_pages))) (set! dirty #t) } #f)
            (if (BTN.track b_dn)
                { (set! list_page (wrapn (+ list_page 1) (list_pages))) (set! dirty #t) } #f)
          }
          {
            (if (BTN.track b_prev) (step_species -1) #f)
            (if (BTN.track b_next) (step_species 1) #f)
            (if (BTN.track b_list)
                { (set! list_open #t)
                  (set! list_page (Math.floor (/ (* 1.0 species) 12.0)))
                  (set! dirty #t) } #f)
            (if (BTN.track b_mode) (cycle_mode) #f)
            (if (BTN.track b_play) (toggle_playback) #f)
            (BTN.track b_voldn)
            (BTN.track b_volup)
            (BTN.track b_pdn)
            (BTN.track b_pup)
            (BTN.track b_tdn)
            (BTN.track b_tup)
          })
    }))

(define handle_list_tap
  (lambda ()
    (define x 0)
    (define y 0)
    (define col 0)
    (define row 0)
    (define idx 0)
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

;; 点星图 = 换一首（重新合成下一首曲子）
(define handle_tap
  (lambda ()
    (if (Touch.take_press)
        (if (and (> (Touch.y) BAND_TOP) (< (Touch.y) BAND_BOT))
            { (set! play_count (+ play_count 1)) (resynth) }
            #f)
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
;; 载入与诊断
;; ============================================================================

(define load_step
  (lambda ()
    (set! n_species (BD.step LOAD_PER_TICK))
    (if (>= n_species total_files)
        {
          (set! n_species (BD.count))
          (set! dirty #t)
          (if (> n_species 0)
              { (refresh_info) (start_play) }
              (set! phase 3))
        }
        (set! dirty #t))))

(define dsp_pct
  (lambda ()
    (Math.floor (+ 0.5 (* 100.0 (/ synth_ms_ema TICK_MS))))))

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
          (display " dsp=") (display (dsp_pct))
          (display " voices=") (display voices_now)
          (display " vol=") (display volume)
          (display " pitch=") (display pitch_pct)
          (display " tempo=") (display tempo_pct)
          (display " plays=") (display play_count)
          (display " played=") (display played)
          (display " cache=") (display cached)
          (display " caches=") (display (cache_count))
          (display " loaded=") (display n_species)
          (display " gx=") (display (GX.stats))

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
      (set! now_ms (System.timestamp))
      (if (== phase 0)
          (load_step)
          (if (== phase 1)
              (synth_step)
              (if (== phase 2)
                  {
                    (Music.pump)
                    (update_playhead)
                  }
                  #f)))
      (handle_keys)
      (handle_buttons)
      (if list_open (handle_list_tap) (handle_tap))
      (set! idx (armed_idx))
      (if (< idx 0) (set! hold_idx -1)
          (if (not (== idx hold_idx))
              { (set! hold_idx idx) (act_knob idx #t) (set! hold_next (+ now_ms HOLD_DELAY)) }
              (if (>= now_ms hold_next)
                  { (act_knob idx #f) (set! hold_next (+ now_ms HOLD_REPEAT)) }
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

(define on_exit
  (lambda ()
    {
      (Music.pcm_stop)
      (Music.close)
      (display "[bird] bye") (newline)
      (System.clear_interval timer_id)
    }))

(style_buttons)
(GX.bind 0 BAND_TOP SW BAND_H)
(GX.reset)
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
(display "[bird] start files=") (display total_files)
(display " rate=") (display 22050)
(newline)
