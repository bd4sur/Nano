;@id=tts
;@title=语音合成
;@version=2027-01-01
;; ============================================================================
;; 语音合成（tts）—— 灵机应用程序：芝麻 TTS + 绿豆 TTS 纯 Scheme 实现
;; 来源 / upstream: https://github.com/di404/zhima-tts
;;                   https://github.com/di404/lvdou-tts
;;
;; 功能：
;;   · 输入汉字或带调拼音（如 "zao3 shang4 hao3"），离线合成 24kHz 单声道语音并播放；
;;   · 双引擎：芝麻 TTS 四档极小模型（芝麻2kB / 芝麻765B / 芝麻500B / 芝麻248B，
;;     app/lib/zhima_tts.scm）与绿豆 TTS 89kB 模型（app/lib/lvdou_tts.scm，支持 9 种音色/语速/音高/声道变声）；
;;     中文 G2P 共用 app/lib/zhima_g2p.scm（绿豆项目同样使用芝麻 G2P 模型）；
;;   · 引擎解耦：两个引擎模块各自封装装载/推理/进度回调，对外提供同形
;;     load_text / ready / set_progress / synth 接口；本文件只做模型表分发、
;;     进度展示与 UI 交互，不包含任何声学/声码器算法；
;;   · 模型权重数据在 app/zhima/*.txt 与 app/lvdou/*（由原项目模型离线解包）；
;;   · 播放走宿主既有 (native Music) 的 PCM 源模式（音量、静音走带、进度均由宿主管）。
;;
;; 界面（320x240 + 中号 12px / 大号 16px 为设计基准，按现测屏尺寸与宿主字号适配）：
;;   · 顶栏：大号标题「语音合成」+ 右上角标准「退出」按钮（app/lib/exit.scm）；
;;   · 文本卡：「输入文本（点按修改）」+ 当前文本，点卡或底栏「输入」调 (Ui.input_with)；
;;   · 模型条：五枚并排芯片 芝麻2kB / 芝麻765B / 芝麻500B / 芝麻248B / 绿豆89kB，选中高亮；
;;   · 波形卡：顶部一行带调拼音（合成后的读音），中间 96 桶波形（已播进度金色），
;;     底部状态行（就绪/合成中/播放中/错误提示）；合成中显示阶段/百分比/进度条/帧明细；
;;   · 底栏：输入 / 示例 / 存WAV / 参数（绿豆：打开合成参数模态框；芝麻：提示）/ 合成播放。
;;     示例键轮换 6 句官方示例；存WAV 写入 music/zhima-<模型>.wav（音乐盒可见）。
;;   · 绿豆参数模态框：音高 / 语调起伏 / 嗓门粗细 / 语速 / 声带 / 气流 / 发抖 / 一起说，
;;     以及说话地方（身边/电话里/山洞里/大喇叭）与音色预设、重置、完成按钮。
;;     参数定义、取值范围与默认值参照 lvdou-tts/web/js/try.js 的 KNOBS 与 engine.js。
;;
;; 诊断行（供自动化回归）：
;;   [zhima] layout screen=WxH k=... pm=... bars...   （每次 layout 一条）
;;   [zhima] synth model=... samples=... dur_ms=... reading=...
;;   [zhima] play model=... progress=...   （开始播放/完成时各一条）
;;   [zhima] lv_modal open=0/1
;;   [zhima] lv_param key=value   /   [zhima] lv_place=...
;;
;; 解释器约束（manual.md）：算术/比较恒二参数；无 let/list/map/append；define 只写
;;   在 lambda 体顶层（循环体内不 define）；cond 每子句单个表达式；/ 与 mod 恒浮点；
;;   0 是真值（布尔一律 #t/#f）；空表用 (cdr '(0)) 现造；花括号/圆括号各自配对。
;; ============================================================================

(native Gfx)
(native Touch)
(native Key)
(native String)
(native Math)
(native System)
(native App)
(native Music)
(native Fs)
(native Ui)

(import BTN "app/lib/button.scm")
(import EX "app/lib/exit.scm")
(import ZG "app/lib/zhima_g2p.scm")
(import ZT "app/lib/zhima_tts.scm")
(import LV "app/lib/lvdou_tts.scm")

;; ============================================================================
;; 常量与状态
;; ============================================================================

(define newl (lambda () (cdr '(0))))
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampg (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
(define modi (lambda (x m) (- x (* (Math.floor (/ x m)) m))))

(define TICK_MS 33)
(define MAX_TEXT 80)

(define TEXTS '(
  "早上好，今天天气真不错。"
  "银行行长说，这件事很重要，一定要做好。"
  "芝麻TTS是一个只有2KB的中文语音合成模型。"
  "2026年，我在浏览器里用252字节合成了中文语音！"
  "一二三四五，上山打老虎，你好吗？"
  "99.5%的人觉得音乐让人快乐。"
  "绿豆TTS是一个只有89KB的中文语音合成模型。"))

(define M_KEYS '("2kb" "754b" "500b" "252b" "lvdou"))
(define M_LABS '("芝麻2kB" "芝麻765B" "芝麻500B" "芝麻248B" "绿豆89kB"))
(define M_NAMES '("2,044字节" "765字节" "500字节" "248字节" "89kB"))
(define M_KINDS '("zt" "zt" "zt" "zt" "lv"))
(define M_PATHS '("app/zhima/voice_2kb.txt" "app/zhima/voice_754b.txt"
                  "app/zhima/voice_500b.txt" "app/zhima/voice_252b.txt"
                  "app/lvdou/lvdou_rows.txt"))
(define N_MODELS 5)
(define LV_WHISPER 0)

;; ---- 绿豆合成参数描述（参照 lvdou-tts/web/js/try.js 的 KNOBS）---------------
;; 滑块顺序 = 参考界面顺序；P_VIDX 映射到 LV.synth 参数表 (speed pitch range tract cord air shake crowd place)
(define P_NAMES '("音高" "语调起伏" "嗓门粗细" "语速" "声带" "气流" "发抖" "一起说"))
(define P_KEYS '("pitch" "range" "tract" "speed" "cord" "air" "shake" "crowd"))
(define P_MIN '(-18.0 0.0 0.65 0.5 0.0 0.0 0.0 1.0))
(define P_MAX '(18.0 2.5 1.5 2.0 1.5 4.0 4.0 30.0))
(define P_STEP '(0.5 0.05 0.01 0.05 0.05 0.1 0.1 1.0))
(define P_REV '(0 0 1 0 0 0 0 0))
(define P_VIDX '(1 2 3 0 4 5 6 7))
(define PL_IDS '("none" "phone" "cave" "horn"))
(define PL_NAMES '("身边" "电话里" "山洞里" "大喇叭"))

(define text "早上好，今天天气真不错。")
(define text_idx 0)
(define model_sel 0)
(define lv_voice_sel 0)
(define lv_place "none")
(define lv_custom #f)
(define lv_p (newl))
(define lv_modal_open 0)
(define lv_drag_idx -1)
(define lv_btn_armed 0)
(define lv_esc_guard 0)
(define cur_mkey "")
(define g2p_ok #f)

(define status "点按「合成播放」")
(define reading "")
(define res_ready #f)
(define res_peaks (newl))
(define res_nsamp 0)
(define res_dur 0.0)
(define res_text "")
(define res_model "")
(define playing #f)
(define progress 0.0)
(define last_tenth -1)
(define pending #f)
(define synth_active #f)
(define synth_stage "")
(define synth_detail "")
(define synth_frac 0.0)
(define last_prog_pct -1)
(define last_prog_stage "")
(define dirty #t)
(define timer_id 0)

;; ---- 版面（320x240 设计基准，运行时 layout_init 现算成屏幕 px）-------------
(define DW 320.0)
(define DH 240.0)
(define SW 320)
(define SH 240)
(define SX 1.0)
(define SY 1.0)
(define SC 1.0)
(define KS 1.0)
(define K 1.0)
(define PMW 12)
(define PM 12)
(define PL 16)
(define LH 15)
(define IH 11)
(define LHL 18)
(define IHL 16)
(define PAD 4)
(define MARGIN 10)
(define TOP_H 24)
(define BOT_H 24)
(define BOT_Y 216)
(define TITLE_X 8)
(define TITLE_Y 6)
(define TXT_X 10)
(define TXT_Y 28)
(define TXT_W 300)
(define TXT_H 44)
(define MODEL_Y 76)
(define MODEL_H 22)
(define CHIP_W 56)
(define CHIP_GAP 4)
(define WAVE_X 10)
(define WAVE_Y 102)
(define WAVE_W 300)
(define WAVE_H 110)
(define RD_Y 106)
(define WV_X 16)
(define WV_Y 121)
(define WV_W 288)
(define WV_H 72)
(define ST_Y 197)
(define BTN_X0 6)
(define BTN_Y 218)
(define BTN_H 20)
(define BT_GAP 4)
(define BT_W 48)
(define BT_MAIN_W 100)

;; ---- 绿豆参数模态框版面（layout_modal 现算）--------------------------------
(define MD_X 8) (define MD_Y 24) (define MD_W 304) (define MD_H 212)
(define MD_INX 16) (define MD_INW 288) (define MD_TITLE_Y 28)
(define MD_ROW_Y 46) (define MD_ROW_H 18)
(define MD_LAB_W 58) (define MD_VAL_W 68)
(define MD_TRK_X 78) (define MD_TRK_W 154)
(define MD_BTN_Y 218) (define MD_BTN_H 17)
(define MD_PRESET_W 130) (define MD_BTN_W2 70)

;; ---- 配色（深色主题；强调青蓝 + 播放金色）----------------------------------
(define C_BG_R 12) (define C_BG_G 16) (define C_BG_B 22)
(define C_PAN_R 22) (define C_PAN_G 28) (define C_PAN_B 38)
(define C_EDG_R 48) (define C_EDG_G 58) (define C_EDG_B 74)
(define C_TXT_R 237) (define C_TXT_G 242) (define C_TXT_B 249)
(define C_DIM_R 140) (define C_DIM_G 152) (define C_DIM_B 168)
(define C_ACC_R 56) (define C_ACC_G 189) (define C_ACC_B 248)
(define C_GLD_R 232) (define C_GLD_G 130) (define C_GLD_B 12)
(define C_TRK_R 52) (define C_TRK_G 63) (define C_TRK_B 79)

;; ---- 控件（BTN 描述表，geometry 在 place_buttons 里按版面设置）--------------
(define chip0 (BTN.new))
(define chip1 (BTN.new))
(define chip2 (BTN.new))
(define chip3 (BTN.new))
(define chip4 (BTN.new))
(define btn_in (BTN.new))
(define btn_sample (BTN.new))
(define btn_save (BTN.new))
(define btn_voice (BTN.new))
(define btn_main (BTN.new))
(define mbtn_preset (BTN.new))
(define mbtn_reset (BTN.new))
(define mbtn_done (BTN.new))
(define pbtn0 (BTN.new))
(define pbtn1 (BTN.new))
(define pbtn2 (BTN.new))
(define pbtn3 (BTN.new))

;; ============================================================================
;; 通用小工具
;; ============================================================================

(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))
(define tw (lambda (s) (Gfx.text_width_px PM s)))
(define twl (lambda (s) (Gfx.text_width_px PL s)))
(define dt (lambda (s x y r g b) (Gfx.draw_text_px PM s x y r g b)))
(define dtl (lambda (s x y r g b) (Gfx.draw_text_px PL s x y r g b)))
(define vcen (lambda (y h) (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))
(define vcenl (lambda (y h) (+ y (max2 0 (Math.floor (/ (- h IHL) 2.0))))))

(define line_h_of
  (lambda (px fb)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (rnd (get_item fi 2))) fb)))
(define ink_h_of
  (lambda (px fb)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
    (if (list? gm) (max2 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) fb)))

(define clip_px
  (lambda (s maxw)
    (define n (String.length s))
    (define i 0)
    (define acc "")
    (define ell "")
    (define w 0.0)
    (define cw 0.0)
    (define done 0)
    (if (<= maxw 0)
        ""
        (if (<= (tw s) maxw)
            s
            (begin
              (set! ell (tw "…"))
              (while (and (< i n) (== done 0))
                (begin
                  (set! cw (tw (String.charAt s i)))
                  (if (> (+ (+ w cw) ell) maxw)
                      (set! done 1)
                      (begin
                        (set! acc (String.concat acc (String.charAt s i)))
                        (set! w (+ w cw))
                        (set! i (+ i 1))))))
              (String.concat acc "…"))))))

(define in_rect
  (lambda (px py x y w h)
    (and (and (>= px x) (< px (+ x w)))
         (and (>= py y) (< py (+ y h))))))

(define fmt_sec
  (lambda (ms)
    (define n 0)
    (define w 0)
    (define f 0)
    {
      (set! n (Math.floor (+ (/ (* ms 10.0) 1000.0) 0.5)))
      (if (< n 0) (set! n 0) #f)
      (set! w (Math.floor (/ n 10.0)))
      (set! f (- n (* w 10)))
      (String.concat (String.atom_to_string w)
        (String.concat "." (String.concat (String.atom_to_string f) " 秒")))
    }))

;; ---- 参数格式化与取值（避开 wasm32 浮点 %g 的长尾脏数字）-------------------
(define fmt_fix
  (lambda (v places)
    (define neg #f)
    (define a 0.0)
    (define sc 1)
    (define n 0)
    (define w 0)
    (define f 0)
    (define ws "")
    (define fs "")
    {
      (if (< v 0.0) (set! neg #t) #f)
      (set! a (if neg (- 0.0 v) v))
      (cond
        ((== places 1) (set! sc 10))
        ((== places 2) (set! sc 100))
        (else (set! sc 1)))
      (set! n (Math.round (* a (* 1.0 sc))))
      (set! w (Math.floor (/ n (* 1.0 sc))))
      (set! f (- n (* w sc)))
      (set! ws (String.atom_to_string (+ 0.0 w)))
      (if (== places 0)
          (set! fs "")
          (begin
            (set! fs (String.atom_to_string (+ 0.0 f)))
            (if (== places 2)
                (if (< f 10) (set! fs (String.concat "0" fs)) #f)
                #f)
            (set! fs (String.concat "." fs))))
      (set! ws (String.concat ws fs))
      (if neg (set! ws (String.concat "-" ws)) #f)
      ws
    }))

(define p_get
  (lambda (i)
    (get_item lv_p (get_item P_VIDX i))))

(define p_set_raw
  (lambda (i v)
    (set_item! lv_p (get_item P_VIDX i) v)
    #t))

(define p_format
  (lambda (i v)
    (cond
      ((== i 0)
       (if (< (Math.abs v) 0.01)
           "原样"
           (if (> v 0.0)
               (String.concat "+" (String.concat (fmt_fix v 1) "半音"))
               (String.concat (fmt_fix v 1) "半音"))))
      ((== i 1)
       (if (== v 0.0) "直线" (String.concat (fmt_fix v 2) "×")))
      ((== i 2)
       (if (< (Math.abs (- v 1.0)) 0.005)
           "原样"
           (if (> v 1.0)
               (String.concat "细 " (String.concat (fmt_fix v 2) "×"))
               (String.concat "粗 " (String.concat (fmt_fix (/ 1.0 v) 2) "×")))))
      ((== i 3) (String.concat (fmt_fix v 2) "×"))
      ((== i 4) (if (== v 0.0) "关掉" (String.concat (fmt_fix v 2) "×")))
      ((== i 5) (if (== v 0.0) "关掉" (String.concat (fmt_fix v 2) "×")))
      ((== i 6) (if (== v 0.0) "不抖" (String.concat (fmt_fix v 1) "半音")))
      (else (String.concat (String.atom_to_string (Math.floor (+ v 0.5))) " 颗")))))

(define p_frac
  (lambda (i v)
    (define lo (get_item P_MIN i))
    (define hi (get_item P_MAX i))
    (define f 0.0)
    {
      (set! f (/ (- v lo) (- hi lo)))
      (if (== (get_item P_REV i) 1) (set! f (- 1.0 f)) #f)
      (clampg f 0.0 1.0)
    }))

(define lv_params_from_preset
  (lambda (i)
    (define base (LV.voice_params i))
    (define p (newl))
    (define j 0)
    {
      (set! lv_voice_sel i)
      (set! j 0)
      (while (< j 7)
        { (push p (get_item base j)) (set! j (+ j 1)) })
      (push p 1.0)
      (push p lv_place)
      (set! lv_p p)
      (set! lv_custom #f)
      #t
    }))

(define lv_param_changed
  (lambda ()
    {
      (set! lv_custom #t)
      (stop_and_free)
      (invalidate_result)
      (set! status "参数已调整 · 点按「合成播放」")
      (set! dirty #t)
      #t
    }))

(define lv_param_apply
  (lambda (i v)
    (define old 0.0)
    {
      (set! old (p_get i))
      (if (< (Math.abs (- v old)) 0.0001)
          #f
          (begin
            (p_set_raw i v)
            (lv_param_changed)
            (display "[zhima] lv_param ") (display (get_item P_KEYS i))
            (display "=") (display (p_format i v)) (newline)))
      #t
    }))

(define modal_slider_set
  (lambda (i px)
    (define lo (get_item P_MIN i))
    (define hi (get_item P_MAX i))
    (define st (get_item P_STEP i))
    (define f 0.0)
    (define v 0.0)
    {
      (set! f (/ (- px MD_TRK_X) (* 1.0 (max2 1 MD_TRK_W))))
      (set! f (clampg f 0.0 1.0))
      (if (== (get_item P_REV i) 1) (set! f (- 1.0 f)) #f)
      (set! v (+ lo (* f (- hi lo))))
      (set! v (+ lo (* (Math.round (/ (- v lo) st)) st)))
      (if (< v lo) (set! v lo) #f)
      (if (> v hi) (set! v hi) #f)
      (if (== i 7) (set! v (Math.floor (+ v 0.5))) #f)
      (lv_param_apply i v)
      #t
    }))

(define place_index_of
  (lambda (id)
    (define i 0)
    (define r 0)
    (define n (length PL_IDS))
    {
      (set! i 0)
      (while (< i n)
        {
          (if (String.equals id (get_item PL_IDS i)) (set! r i) #f)
          (set! i (+ i 1))
        })
      r
    }))

(define do_lv_preset_next
  (lambda ()
    (define n (length (LV.voice_ids)))
    (define ni 0)
    {
      (set! ni (modi (+ lv_voice_sel 1) n))
      (lv_params_from_preset ni)
      (stop_and_free)
      (invalidate_result)
      (set! status (String.concat "绿豆音色："
                      (String.concat (get_item (LV.voice_names) ni)
                        " · 点按合成播放")))
      (set! dirty #t)
      (display "[zhima] lv_voice=")
      (display (get_item (LV.voice_ids) ni))
      (newline)
      #t
    }))

(define do_lv_reset
  (lambda ()
    {
      (set! lv_place "none")
      (lv_params_from_preset 0)
      (stop_and_free)
      (invalidate_result)
      (set! status "参数已重置 · 点按「合成播放」")
      (set! dirty #t)
      (display "[zhima] lv_reset") (newline)
      #t
    }))

(define do_lv_place
  (lambda (idx)
    (define id (get_item PL_IDS idx))
    {
      (set! lv_place id)
      (set_item! lv_p 8 id)
      (stop_and_free)
      (invalidate_result)
      (set! status (String.concat "说话地方："
                      (String.concat (get_item PL_NAMES idx)
                        " · 点按合成播放")))
      (set! dirty #t)
      (display "[zhima] lv_place=") (display id) (newline)
      #t
    }))

(define do_lv_modal_close
  (lambda ()
    {
      (set! lv_modal_open 0)
      (set! lv_drag_idx -1)
      (set! lv_btn_armed 0)
      (set! dirty #t)
      (display "[zhima] lv_modal open=0") (newline)
      #t
    }))

(define modal_hit_btn
  (lambda (px py)
    (cond
      ((in_rect px py (BTN.x_of mbtn_preset) (BTN.y_of mbtn_preset)
                (BTN.w_of mbtn_preset) (BTN.h_of mbtn_preset)) 1)
      ((in_rect px py (BTN.x_of mbtn_reset) (BTN.y_of mbtn_reset)
                (BTN.w_of mbtn_reset) (BTN.h_of mbtn_reset)) 2)
      ((in_rect px py (BTN.x_of mbtn_done) (BTN.y_of mbtn_done)
                (BTN.w_of mbtn_done) (BTN.h_of mbtn_done)) 3)
      ((in_rect px py (BTN.x_of pbtn0) (BTN.y_of pbtn0)
                (BTN.w_of pbtn0) (BTN.h_of pbtn0)) 10)
      ((in_rect px py (BTN.x_of pbtn1) (BTN.y_of pbtn1)
                (BTN.w_of pbtn1) (BTN.h_of pbtn1)) 11)
      ((in_rect px py (BTN.x_of pbtn2) (BTN.y_of pbtn2)
                (BTN.w_of pbtn2) (BTN.h_of pbtn2)) 12)
      ((in_rect px py (BTN.x_of pbtn3) (BTN.y_of pbtn3)
                (BTN.w_of pbtn3) (BTN.h_of pbtn3)) 13)
      (else 0))))

(define modal_slider_hit
  (lambda (px py)
    (define i 0)
    (define r -1)
    (define ry 0)
    {
      (set! i 0)
      (while (and (< i 8) (< r 0))
        {
          (set! ry (+ MD_ROW_Y (* i MD_ROW_H)))
          (if (and (>= py ry) (< py (+ ry MD_ROW_H)))
              (if (and (>= px (- MD_TRK_X (u 8)))
                       (<= px (+ (+ MD_TRK_X MD_TRK_W) (u 8))))
                  (set! r i)
                  #f)
              #f)
          (set! i (+ i 1))
        })
      r
    }))

(define handle_modal_touch
  (lambda ()
    (define down (Touch.take_press))
    (define up (Touch.take_release))
    (define px 0)
    (define py 0)
    (define si -1)
    (define b 0)
    (define rel 0)
    {
      (set! px (Touch.x))
      (set! py (Touch.y))
      (if down
          {
            (set! lv_btn_armed 0)
            (set! lv_drag_idx -1)
            (if (in_rect px py MD_X MD_Y MD_W MD_H)
                (begin
                  (set! si (modal_slider_hit px py))
                  (if (>= si 0)
                      {
                        (set! lv_drag_idx si)
                        (modal_slider_set si px)
                        (set! dirty #t)
                      }
                      (begin
                        (set! b (modal_hit_btn px py))
                        (if (> b 0)
                            { (set! lv_btn_armed b) (set! dirty #t) }
                            #f))))
                (if (> py TOP_H)
                    (do_lv_modal_close)
                    #f))
          }
          #f)
      (if (and (>= lv_drag_idx 0) (Touch.is_pressed))
          (modal_slider_set lv_drag_idx (Touch.x))
          #f)
      (if up
          {
            (set! px (Touch.x))
            (set! py (Touch.y))
            (if (>= lv_drag_idx 0) (set! lv_drag_idx -1) #f)
            (if (> lv_btn_armed 0)
                (begin
                  (set! rel (modal_hit_btn px py))
                  (if (== rel lv_btn_armed)
                      (cond
                        ((== rel 1) (do_lv_preset_next))
                        ((== rel 2) (do_lv_reset))
                        ((== rel 3) (do_lv_modal_close))
                        ((>= rel 10) (do_lv_place (- rel 10))))
                      #f)
                  (set! lv_btn_armed 0)
                  (set! dirty #t))
                #f)
          }
          #f)
      #t
    }))

;; ============================================================================
;; 版面计算与控件摆放
;; ============================================================================

(define layout_calc
  (lambda ()
    (define ok 1)
    (define usable 0)
    {
      (set! KS (/ (+ PM 0.0) 12.0))
      (set! K (min2 (max2 SC KS) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (set! LH (line_h_of PM 15))
      (set! IH (ink_h_of PM 11))
      (set! LHL (line_h_of PL 18))
      (set! IHL (ink_h_of PL 16))
      (set! PAD (u 4))
      (set! MARGIN (u 10))
      (set! TITLE_X (u 8))

      ;; 顶栏 / 底栏：高 = max(1.6 × 行高, 墨高 + 2×内边距, 退出按钮高)
      (set! TOP_H (max2 (rnd (* 1.6 LH))
                        (max2 (+ IH (* 2 (u 2)))
                              (max2 (rnd (+ EX.btn_h 0.0)) 1))))
      (set! BOT_H (max2 (rnd (* 1.6 LH)) (max2 (+ IH (* 2 (u 2))) 1)))
      (if (> (+ TOP_H BOT_H) (- SH 20)) (set! ok 0) #f)
      (set! BOT_Y (- SH BOT_H))
      (set! TITLE_Y (vcenl 0 TOP_H))

      ;; 文本卡
      (set! TXT_X MARGIN)
      (set! TXT_W (max2 1 (- SW (* 2 MARGIN))))
      (set! TXT_Y (+ TOP_H (u 4)))
      (set! TXT_H (max2 (rnd (* 3.0 LH)) (rnd (* 44.0 K))))
      (set! MODEL_Y (+ (+ TXT_Y TXT_H) (u 4)))
      (set! MODEL_H (max2 (rnd (* 1.45 LH)) (rnd (* 22.0 K))))
      (set! CHIP_GAP (u 4))
      (set! CHIP_W (Math.floor (/ (- (- SW (* 2 MARGIN)) (* 4 CHIP_GAP)) 5.0)))
      (if (< CHIP_W 1) (set! CHIP_W 1) #f)

      ;; 波形卡
      (set! WAVE_X MARGIN)
      (set! WAVE_Y (+ (+ MODEL_Y MODEL_H) (u 4)))
      (set! WAVE_W TXT_W)
      (set! WAVE_H (max2 10 (- (- BOT_Y (u 4)) WAVE_Y)))
      (set! RD_Y (+ WAVE_Y (u 4)))
      (set! WV_X (+ WAVE_X (u 6)))
      (set! WV_W (max2 1 (- WAVE_W (* 2 (u 6)))))
      (set! WV_Y (+ (+ RD_Y IH) (u 4)))
      (set! ST_Y (- (- (+ WAVE_Y WAVE_H) (u 4)) IH))
      (set! WV_H (max2 8 (- (- ST_Y (u 4)) WV_Y)))

      ;; 底栏按钮
      (set! BTN_X0 (u 6))
      (set! BT_GAP (u 4))
      (set! BTN_Y (+ BOT_Y (u 2)))
      (set! BTN_H (max2 1 (- BOT_H (* 2 (u 2)))))
      (set! usable (- (- SW (* 2 BTN_X0)) (* 4 BT_GAP)))
      (set! BT_MAIN_W (min2 (max2 (rnd (* 100.0 K)) 1) (max2 1 (- usable 4))))
      (set! BT_W (max2 1 (Math.floor (/ (- usable BT_MAIN_W) 4.0))))

      ;; 放得下吗（放不下由 layout_init 逐 px 收小 PM）
      (if (> (+ TITLE_X (+ (rnd (twl "语音合成")) (u 4))) (- (rnd (EX.bx)) (u 2))) (set! ok 0) #f)
      (if (< (- (- BOT_Y (u 4)) WAVE_Y) 16) (set! ok 0) #f)
      (if (< WV_H 10) (set! ok 0) #f)
      (if (> (+ TXT_Y TXT_H) MODEL_Y) (set! ok 0) #f)
      (if (> (tw "芝麻2kB") (- CHIP_W (u 8))) (set! ok 0) #f)
      (if (> (tw "芝麻765B") (- CHIP_W (u 8))) (set! ok 0) #f)
      (if (> (tw "芝麻500B") (- CHIP_W (u 8))) (set! ok 0) #f)
      (if (> (tw "芝麻248B") (- CHIP_W (u 8))) (set! ok 0) #f)
      (if (> (tw "绿豆89kB") (- CHIP_W (u 8))) (set! ok 0) #f)
      (if (> (tw "输入") (- BT_W (u 8))) (set! ok 0) #f)
      (if (> (tw "示例") (- BT_W (u 8))) (set! ok 0) #f)
      (if (> (tw "存WAV") (- BT_W (u 8))) (set! ok 0) #f)
      (if (> (tw "悄悄话") (- BT_W (u 8))) (set! ok 0) #f)
      (if (> (tw "合成播放") (- BT_MAIN_W (u 8))) (set! ok 0) #f)
      (if (> (tw "停止") (- BT_MAIN_W (u 8))) (set! ok 0) #f)
      ok
    }))

(define place_buttons
  (lambda ()
    (define rad (max2 1 (u 6)))
    (define x0 0)
    (define x1 0)
    (define x2 0)
    (define x3 0)
    (define x4 0)
    {
      (set! x0 TXT_X)
      (set! x1 (+ (+ x0 CHIP_W) CHIP_GAP))
      (set! x2 (+ (+ x1 CHIP_W) CHIP_GAP))
      (set! x3 (+ (+ x2 CHIP_W) CHIP_GAP))
      (set! x4 (+ (+ x3 CHIP_W) CHIP_GAP))
      (BTN.set_rect chip0 x0 MODEL_Y CHIP_W MODEL_H)
      (BTN.set_rect chip1 x1 MODEL_Y CHIP_W MODEL_H)
      (BTN.set_rect chip2 x2 MODEL_Y CHIP_W MODEL_H)
      (BTN.set_rect chip3 x3 MODEL_Y CHIP_W MODEL_H)
      (BTN.set_rect chip4 x4 MODEL_Y CHIP_W MODEL_H)
      (BTN.set_radius chip0 rad) (BTN.set_radius chip1 rad)
      (BTN.set_radius chip2 rad) (BTN.set_radius chip3 rad)
      (BTN.set_radius chip4 rad)

      (set! x0 BTN_X0)
      (set! x1 (+ (+ x0 BT_W) BT_GAP))
      (set! x2 (+ (+ x1 BT_W) BT_GAP))
      (set! x3 (+ (+ x2 BT_W) BT_GAP))
      (set! x4 (+ (+ x3 BT_W) BT_GAP))
      (BTN.set_rect btn_in x0 BTN_Y BT_W BTN_H)
      (BTN.set_rect btn_sample x1 BTN_Y BT_W BTN_H)
      (BTN.set_rect btn_save x2 BTN_Y BT_W BTN_H)
      (BTN.set_rect btn_voice x3 BTN_Y BT_W BTN_H)
      (BTN.set_rect btn_main x4 BTN_Y BT_MAIN_W BTN_H)
      (BTN.set_radius btn_in rad) (BTN.set_radius btn_sample rad)
      (BTN.set_radius btn_save rad) (BTN.set_radius btn_voice rad)
      (BTN.set_radius btn_main rad)
      #t
    }))

(define layout_modal
  (lambda ()
    (define pad 0)
    (define btn_h 0)
    (define gap 0)
    (define avail 0)
    (define rowh 0)
    (define bx 0)
    (define py 0)
    (define ph 0)
    (define plabw 0)
    (define chipw 0)
    (define chipgap 0)
    {
      (set! pad (u 4))
      (set! MD_X (u 8))
      (set! MD_W (- SW (* 2 (u 8))))
      (set! MD_Y (+ TOP_H (u 2)))
      (set! MD_H (- (- SH MD_Y) (u 4)))
      (set! MD_INX (+ MD_X (u 8)))
      (set! MD_INW (- MD_W (* 2 (u 8))))
      (set! MD_TITLE_Y (+ MD_Y (u 4)))
      (set! btn_h (max2 BTN_H (max2 (u 16) (+ IH (u 4)))))
      (set! MD_BTN_H btn_h)
      (set! MD_ROW_Y (+ (+ MD_Y (u 4)) LHL))
      (set! MD_ROW_Y (+ MD_ROW_Y (u 2)))
      (set! MD_BTN_Y (- (- (+ MD_Y MD_H) (u 4)) btn_h))
      (set! avail (- (- MD_BTN_Y (u 4)) MD_ROW_Y))
      (set! rowh (max2 12 (Math.floor (/ avail 9.0))))
      (set! MD_ROW_H rowh)
      (set! MD_LAB_W (u 58))
      (set! MD_VAL_W (u 68))
      (set! MD_TRK_X (+ (+ MD_INX MD_LAB_W) (u 4)))
      (set! MD_TRK_W (- (- (- (+ MD_INX MD_INW) MD_VAL_W) (u 4)) MD_TRK_X))
      (if (< MD_TRK_W 24) (set! MD_TRK_W 24) #f)

      ;; 底栏按钮：预设 / 重置 / 完成
      (set! gap (u 4))
      (set! MD_PRESET_W (max2 1 (Math.floor (* (* 1.0 MD_INW) 0.45))))
      (set! MD_BTN_W2 (max2 1 (Math.floor (/ (- (- MD_INW MD_PRESET_W) (* 2 gap)) 2.0))))
      (set! bx MD_INX)
      (BTN.set_rect mbtn_preset bx MD_BTN_Y MD_PRESET_W btn_h)
      (set! bx (+ (+ bx MD_PRESET_W) gap))
      (BTN.set_rect mbtn_reset bx MD_BTN_Y MD_BTN_W2 btn_h)
      (set! bx (+ (+ bx MD_BTN_W2) gap))
      (BTN.set_rect mbtn_done bx MD_BTN_Y MD_BTN_W2 btn_h)

      ;; 说话地方 4 枚芯片
      (set! py (+ MD_ROW_Y (* 8 MD_ROW_H)))
      (set! ph (max2 12 (- MD_ROW_H (u 2))))
      (set! py (+ py (Math.floor (/ (- MD_ROW_H ph) 2.0))))
      (set! plabw MD_LAB_W)
      (set! chipgap (max2 2 (u 2)))
      (set! chipw (Math.floor (/ (- (- (+ MD_INX MD_INW) (+ (+ MD_INX plabw) (u 4)))
                                    (* 3 chipgap))
                                 4.0)))
      (if (< chipw 1) (set! chipw 1) #f)
      (set! bx (+ (+ MD_INX plabw) (u 4)))
      (BTN.set_rect pbtn0 bx py chipw ph)
      (set! bx (+ (+ bx chipw) chipgap))
      (BTN.set_rect pbtn1 bx py chipw ph)
      (set! bx (+ (+ bx chipw) chipgap))
      (BTN.set_rect pbtn2 bx py chipw ph)
      (set! bx (+ (+ bx chipw) chipgap))
      (BTN.set_rect pbtn3 bx py chipw ph)
      #t
    }))

(define diag_layout
  (lambda ()
    {
      (display "[zhima] layout screen=") (display SW) (display "x") (display SH)
      (display " k=") (display (Math.to_fixed K 3))
      (display " pm=") (display PM) (display " lh=") (display LH)
      (display " ih=") (display IH)
      (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
      (display " txt=") (display TXT_X) (display ",") (display TXT_Y)
      (display ",") (display TXT_W) (display ",") (display TXT_H)
      (display " model=") (display MODEL_Y) (display ",") (display MODEL_H)
      (display " wave=") (display WAVE_X) (display ",") (display WAVE_Y)
      (display ",") (display WAVE_W) (display ",") (display WAVE_H)
      (display " btn=") (display BT_W) (display ",") (display BT_MAIN_W)
      (newline)
      #t
    }))

(define layout_init
  (lambda ()
    (define done 0)
    {
      (set! SW (max2 1 (rnd (Gfx.width))))
      (set! SH (max2 1 (rnd (Gfx.height))))
      (set! SX (/ (+ SW 0.0) DW))
      (set! SY (/ (+ SH 0.0) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! PMW (clampg (rnd (Gfx.font_role_px 1)) 8 48))
      (set! PL (clampg (rnd (Gfx.font_role_px 2)) 8 64))
      (set! PM PMW)
      (set! done 0)
      (while (== done 0)
        {
          (EX.set_bar_h 0)
          (set! done (layout_calc))
          (if (== done 1)
              #f
              (if (> PM 8)
                  (set! PM (- PM 1))
                  (set! done 1)))
        })
      (EX.set_bar_h TOP_H)
      (place_buttons)
      (layout_modal)
      (diag_layout)
      #t
    }))

;; ============================================================================
;; 控件样式与初始化
;; ============================================================================

(define style_chip
  (lambda (b label)
    (BTN.set_font b 1)
    (BTN.set_label b label)
    (BTN.set_bg b 34 44 58)
    (BTN.set_active_bg b 40 108 158)
    (BTN.set_text_color b 225 232 242)
    (BTN.set_border b 64 78 98)
    (BTN.set_radius b 6)
    #t))

(define style_btn
  (lambda (b label)
    (BTN.set_font b 1)
    (BTN.set_label b label)
    (BTN.set_bg b 34 44 58)
    (BTN.set_active_bg b 78 112 154)
    (BTN.set_text_color b 232 237 246)
    (BTN.set_border b 64 78 98)
    (BTN.set_radius b 6)
    #t))

(define setup_buttons
  (lambda ()
    {
      (style_chip chip0 (get_item M_LABS 0))
      (style_chip chip1 (get_item M_LABS 1))
      (style_chip chip2 (get_item M_LABS 2))
      (style_chip chip3 (get_item M_LABS 3))
      (style_chip chip4 (get_item M_LABS 4))
      (style_btn btn_in "输入")
      (style_btn btn_sample "示例")
      (style_btn btn_save "存WAV")
      (style_btn btn_voice "变声")
      (style_btn btn_main "合成播放")
      (BTN.set_bg btn_main 36 104 148)
      (BTN.set_active_bg btn_main 56 189 248)
      (BTN.set_border btn_main 76 150 200)
      (style_btn mbtn_preset "预设:绿豆")
      (style_btn mbtn_reset "重置")
      (style_btn mbtn_done "完成")
      (style_chip pbtn0 "身边")
      (style_chip pbtn1 "电话里")
      (style_chip pbtn2 "山洞里")
      (style_chip pbtn3 "大喇叭")
      #t
    }))

;; ============================================================================
;; 业务动作
;; ============================================================================

(define invalidate_result
  (lambda ()
    {
      (set! res_ready #f)
      (set! res_peaks (newl))
      (set! res_nsamp 0)
      (set! res_dur 0.0)
      (set! res_text "")
      (set! res_model "")
      (set! reading "")
      (set! progress 0.0)
      (set! last_tenth -1)
      #t
    }))

(define halt_audio
  (lambda ()
    {
      (if playing (Music.pause) #f)
      (set! playing #f)
      #t
    }))

(define stop_and_free
  (lambda ()
    {
      (halt_audio)
      (Music.pcm_stop)
      #t
    }))

(define load_g2p
  (lambda ()
    (define txt #null)
    {
      (set! txt (Fs.read "app/zhima/g2p.txt"))
      (if (or (null? txt) (undefined? txt))
          { (set! g2p_ok #f)
            (display "[zhima] g2p missing") (newline)
            #f }
          (begin
            (set! g2p_ok (ZG.load_text txt))
            (display "[zhima] g2p loaded=") (display g2p_ok) (newline)
            g2p_ok))
    }))

(define ensure_model
  (lambda ()
    (define key "")
    (define txt #null)
    (define a #null)
    (define b #null)
    (define rows #null)
    {
      (set! key (get_item M_KEYS model_sel))
      (cond
        ((== model_sel 4)
         (if (and (LV.ready) (String.equals cur_mkey key))
             #t
             (begin
               (set! a (Fs.read "app/lvdou/lvdou_sym_a.b64"))
               (set! b (Fs.read "app/lvdou/lvdou_sym_b.b64"))
               (set! rows (Fs.read "app/lvdou/lvdou_rows.txt"))
               (if (or (null? a) (or (null? b) (or (null? rows) (or (undefined? a) (or (undefined? b) (undefined? rows))))))
                   #f
                   (if (LV.load_text a b rows)
                       { (set! cur_mkey key) #t }
                       #f)))))
        (else
         (if (and (ZT.ready) (String.equals cur_mkey key))
             #t
             (begin
               (set! txt (Fs.read (get_item M_PATHS model_sel)))
               (if (or (null? txt) (undefined? txt))
                   #f
                   (if (ZT.load_text txt)
                       { (set! cur_mkey key) #t }
                       #f))))))
    }))

(define model_label
  (lambda ()
    (if (== model_sel 4)
        (if lv_custom
            "绿豆·自定义"
            (if (== lv_voice_sel 0)
                (if (String.equals lv_place "none")
                    "绿豆89kB"
                    (String.concat "绿豆·" (get_item PL_NAMES (place_index_of lv_place))))
                (String.concat "绿豆·" (get_item (LV.voice_names) lv_voice_sel))))
        (get_item M_LABS model_sel))))

(define synth_progress
  (lambda (stage frac detail)
    (define pct 0)
    {
      (set! synth_frac (clampg frac 0.0 1.0))
      (set! synth_stage stage)
      (set! synth_detail detail)
      (set! pct (Math.floor (* synth_frac 100.0)))
      (if (or (not (String.equals stage last_prog_stage))
              (not (== pct last_prog_pct)))
          (begin
            (set! last_prog_stage stage)
            (set! last_prog_pct pct)
            (set! status (String.concat "合成中 "
                            (String.concat (String.atom_to_string pct)
                              (String.concat "% · " stage))))
            (set! dirty #t)
            (if synth_active
                {
                  (draw_all)
                  (EX.draw_button)
                  (Gfx.refresh)
                  (set! dirty #f)
                }
                #f)
            (display "[zhima] progress pct=") (display pct)
            (display " stage=") (display stage)
            (display " detail=") (display detail)
            (newline))
          #f)
      #t
    }))

(define on_engine_progress
  (lambda (stage frac detail)
    (synth_progress stage (+ 0.06 (* frac 0.87)) detail)))

(define synth_fail
  (lambda (msg)
    {
      (set! synth_active #f)
      (set! synth_stage "")
      (set! synth_detail "")
      (set! status msg)
      (set! dirty #t)
      (display "[zhima] synth fail ") (display msg) (newline)
      #f
    }))

(define write_pcm_to_music
  (lambda (pcm n)
    (define ok #f)
    (define off 0)
    (define cnt 0)
    (define chunk (newl))
    (define i 0)
    (define v 0.0)
    {
      (synth_progress "写入音频" 0.93 "分配音频缓冲")
      (if (Music.pcm_open n 24000)
          (begin
            (Music.set_volume 100)
            (set! off 0)
            (while (< off n)
              {
                (set! cnt (min2 512 (- n off)))
                (set! chunk (newl))
                (set! i 0)
                (while (< i cnt)
                  {
                    (set! v (get_item pcm (+ off i)))
                    (push chunk (* v 32767.0))
                    (set! i (+ i 1))
                  })
                (Music.pcm_write off chunk)
                (set! off (+ off cnt))
                (synth_progress "写入音频"
                  (+ 0.93 (* 0.06 (/ (* 1.0 off) (* 1.0 n))))
                  (String.concat "采样 "
                    (String.concat (String.atom_to_string off)
                      (String.concat "/" (String.atom_to_string n)))))
              })
            (synth_progress "写入音频" 0.99 "音频缓冲就绪")
            (set! ok #t))
          (set! ok #f))
      ok
    }))

(define do_synth
  (lambda ()
    (define txt "")
    (define reading0 "")
    (define r #f)
    (define pcm #null)
    (define n 0)
    (define peaks #null)
    (define key "")
    (define dur 0.0)
    (define t0 0)
    (define t1 0)
    (define t2 0)
    {
      (stop_and_free)
      (invalidate_result)
      (set! synth_active #t)
      (set! last_prog_pct -1)
      (set! last_prog_stage "")
      (synth_progress "准备合成" 0.00 "清理音频缓冲")
      (set! txt text)
      (cond
        ((== (String.length txt) 0)
         (synth_fail "文本为空 · 点按「输入」"))
        ((> (String.length txt) MAX_TEXT)
         (synth_fail "文本过长（最多 80 字）"))
        (else
         (begin
           (synth_progress "载入模型" 0.01 (get_item M_LABS model_sel))
           (if (not (ensure_model))
               (synth_fail "模型文件加载失败")
               (begin
                 (synth_progress "载入模型" 0.03 "模型就绪")
                 (synth_progress "文本转拼音" 0.03 "分析文本")
                 (if (ZG.needs_g2p txt)
                     (set! reading0 (ZG.convert txt))
                     (set! reading0 txt))
                 (if (== (String.length reading0) 0)
                     (synth_fail "无法识别文字（请检查输入）")
                     (begin
                       (set! reading reading0)
                       (synth_progress "文本转拼音" 0.06 "转换完成")
                       (set! t0 (Math.floor (System.timestamp)))
                       (if (== model_sel 4)
                           (set! r (LV.synth reading0 lv_p))
                           (set! r (ZT.synth reading0)))
                       (set! t1 (Math.floor (System.timestamp)))
                       (if (not r)
                           (synth_fail "合成失败（请检查拼音格式）")
                           (begin
                             (set! pcm (get_item r 0))
                             (set! n (get_item r 1))
                             (set! peaks (get_item r 2))
                             (if (not (write_pcm_to_music pcm n))
                                 (synth_fail "音频设备初始化失败")
                                 (begin
                                   (set! t2 (Math.floor (System.timestamp)))
                                   (set! key (get_item M_KEYS model_sel))
                                   (set! dur (/ (* n 1000.0) 24000.0))
                                   (Music.pcm_play)
                                   (synth_progress "完成" 1.00 "开始播放")
                                   (set! synth_active #f)
                                   (set! res_ready #t)
                                   (set! res_peaks peaks)
                                   (set! res_nsamp n)
                                   (set! res_text text)
                                   (set! res_model key)
                                   (set! res_dur dur)
                                   (set! playing #t)
                                   (set! progress 0.0)
                                   (set! last_tenth -1)
                                   (set! status (String.concat "就绪 · "
                                                   (String.concat (fmt_sec dur)
                                                     (String.concat " · "
                                                       (String.concat (model_label)
                                                         " 模型")))))
                                   (set! dirty #t)
                                   (display "[zhima] synth model=") (display key)
                                   (display " samples=") (display n)
                                   (display " dur_ms=") (display (Math.floor dur))
                                   (display " gen_ms=") (display (- t1 t0))
                                   (display " pcm_ms=") (display (- t2 t1))
                                   (display " reading=") (display reading0)
                                   (newline)
                                   (display "[zhima] play model=") (display key)
                                   (display " progress=0")
                                   (newline))))))))))))
      #t
    }))

(define handle_main
  (lambda ()
    (define key "")
    {
      (set! key (get_item M_KEYS model_sel))
      (cond
        (playing
         { (Music.pause)
           (set! playing #f)
           (set! status "已暂停 · 点按可重播")
           (set! dirty #t)
           (display "[zhima] play paused") (newline) })
        (pending
         #f)
        ((and res_ready
              (and (String.equals res_text text)
                   (String.equals res_model key)))
         { (Music.pcm_play)
           (set! playing #t)
           (set! progress 0.0)
           (set! last_tenth -1)
           (set! status "播放中")
           (set! dirty #t)
           (display "[zhima] play model=") (display key)
           (display " progress=0") (newline) })
        (else
         { (set! pending #t)
           (set! status "正在合成…")
           (set! dirty #t) }))
    }))

(define do_input
  (lambda ()
    (define s #null)
    (define was #f)
    {
      (set! was playing)
      (halt_audio)
      (set! s (Ui.input_with "输入文本" text))
      (cond
        ((null? s)
         { (if was (set! status "已暂停 · 点按可重播") #f)
           (set! dirty #t) })
        ((== (String.length s) 0)
         { (set! dirty #t) })
        (else
         (begin
           (stop_and_free)
           (set! text s)
           (invalidate_result)
           (set! status "文本已修改 · 点按「合成播放」")
           (set! dirty #t)
           (display "[zhima] input len=") (display (String.length s)) (newline))))
      #t
    }))

(define do_sample
  (lambda ()
    {
      (stop_and_free)
      (set! text_idx (modi (+ text_idx 1) (length TEXTS)))
      (set! text (get_item TEXTS text_idx))
      (invalidate_result)
      (set! status "示例已切换 · 点按「合成播放」")
      (set! dirty #t)
      (display "[zhima] sample idx=") (display text_idx) (newline)
      #t
    }))

(define do_model_click
  (lambda (i)
    {
      (if (== i model_sel)
          #f
          (begin
            (stop_and_free)
            (set! model_sel i)
            (invalidate_result)
            (set! status (String.concat "模型已切换为 "
                            (String.concat (model_label) " · 点按合成播放")))
            (set! dirty #t)
            (display "[zhima] model sel=") (display (get_item M_KEYS i)) (newline)))
      #t
    }))


(define do_voice_click
  (lambda ()
    {
      (if (== model_sel 4)
          (begin
            (set! lv_modal_open 1)
            (set! lv_drag_idx -1)
            (set! lv_btn_armed 0)
            (set! dirty #t)
            (display "[zhima] lv_modal open=1") (newline))
          (begin
            (set! status "先选「绿豆」模型，再点「参数」调节")
            (set! dirty #t)))
      #t
    }))

(define do_save
  (lambda ()
    (define key "")
    (define path "")
    {
      (set! key (get_item M_KEYS model_sel))
      (if (and res_ready
               (and (String.equals res_text text)
                    (String.equals res_model key)))
          (begin
            (set! path (String.concat "music/zhima-"
                          (String.concat key ".wav")))
            (if (Music.pcm_save path)
                (begin
                  (set! status (String.concat "已保存 " path))
                  (display "[zhima] saved ") (display path) (newline))
                (set! status "保存失败（需要先合成语音）"))
            (set! dirty #t))
          (begin
            (set! status "先合成再保存")
            (set! dirty #t)))
      #t
    }))

(define update_main_label
  (lambda ()
    (define key "")
    (define lbl "")
    {
      (set! key (get_item M_KEYS model_sel))
      (cond
        (playing (set! lbl "停止"))
        (pending (set! lbl "合成中"))
        ((and res_ready
              (and (String.equals res_text text)
                   (String.equals res_model key)))
         (set! lbl "播放"))
        (else (set! lbl "合成播放")))
      (BTN.set_label btn_main lbl)
      (if (== model_sel 4)
          (BTN.set_label btn_voice "参数")
          (BTN.set_label btn_voice "变声"))
      #t
    }))

;; ============================================================================
;; 绘制
;; ============================================================================

(define panel
  (lambda (x y w h rad)
    {
      (Gfx.rounded_rect x y w h rad rad rad rad C_EDG_R C_EDG_G C_EDG_B 1)
      (if (and (> w 2) (> h 2))
          (Gfx.rounded_rect (+ x 1) (+ y 1) (- w 2) (- h 2)
                            (max2 0 (- rad 1)) (max2 0 (- rad 1))
                            (max2 0 (- rad 1)) (max2 0 (- rad 1))
                            C_PAN_R C_PAN_G C_PAN_B 1)
          #f)
      #t
    }))

(define draw_synth_progress
  (lambda ()
    (define pct 0)
    (define s "")
    (define by 0)
    (define bh 0)
    (define bw 0)
    (define br 0)
    {
      (set! pct (Math.floor (* synth_frac 100.0)))
      (if (<= pct 0) (set! pct 0) #f)
      (if (> pct 100) (set! pct 100) #f)
      (set! s (String.concat (String.atom_to_string pct) "%"))
      (dt (clip_px synth_stage (- (- WV_W (tw s)) (u 6))) WV_X WV_Y
          C_ACC_R C_ACC_G C_ACC_B)
      (dt s (- (+ WV_X WV_W) (tw s)) WV_Y
          C_GLD_R C_GLD_G C_GLD_B)
      (set! by (+ (+ WV_Y IH) (u 4)))
      (set! bh (max2 4 (u 8)))
      (set! br (max2 1 (Math.floor (/ bh 2.0))))
      (Gfx.rounded_rect WV_X by WV_W bh br br br br
                        C_TRK_R C_TRK_G C_TRK_B 1)
      (if (> synth_frac 0.0)
          (begin
            (set! bw (Math.floor (* synth_frac WV_W)))
            (if (< bw 1) (set! bw 1) #f)
            (if (> bw WV_W) (set! bw WV_W) #f)
            (Gfx.rounded_rect WV_X by bw bh br br br br
                              C_ACC_R C_ACC_G C_ACC_B 1))
          #f)
      (set! s (clip_px (if (== (String.length synth_detail) 0)
                           "正在合成语音…"
                           synth_detail)
                       WV_W))
      (dt s WV_X (+ (+ by bh) (u 4)) C_TXT_R C_TXT_G C_TXT_B)
      #t
    }))

(define draw_wave
  (lambda ()
    (define n 0)
    (define i 0)
    (define step 0.0)
    (define x 0)
    (define x2 0)
    (define bw 1)
    (define pk 0.0)
    (define hh 0)
    (define mid 0)
    (define pfrac 0.0)
    (define cr 0) (define cg 0) (define cb 0)
    (define done 0)
    (define msg "")
    {
      (if (and (not res_ready) synth_active)
          (draw_synth_progress)
          (begin
            (set! mid (+ WV_Y (Math.floor (/ WV_H 2.0))))
            (Gfx.fill_rect WV_X mid WV_W 1 C_TRK_R C_TRK_G C_TRK_B)
            (if res_ready
                (begin
                  (set! n (length res_peaks))
                  (if (<= n 0)
                      (set! n 1)
                      #f)
                  (set! step (/ (* WV_W 1.0) (* n 1.0)))
                  (set! i 0)
                  (while (< i n)
                    {
                      (set! pk (get_item res_peaks i))
                      (if (< pk 0.0) (set! pk (- 0.0 pk)) #f)
                      (set! hh (Math.floor (* (* (Math.sqrt pk) WV_H) 0.46)))
                      (if (< hh 1) (set! hh 1) #f)
                      (set! x (+ WV_X (Math.floor (* i step))))
                      (set! x2 (+ WV_X (Math.floor (* (+ i 1) step))))
                      (set! bw (max2 1 (- (- x2 x) 1)))
                      (set! pfrac (/ (+ i 0.5) (* 1.0 n)))
                      (if (and (> progress 0.0) (<= pfrac progress))
                          { (set! cr C_GLD_R) (set! cg C_GLD_G) (set! cb C_GLD_B) }
                          { (set! cr C_ACC_R) (set! cg C_ACC_G) (set! cb C_ACC_B) })
                      (Gfx.fill_rect x (- mid hh) bw (* hh 2) cr cg cb)
                      (set! i (+ i 1))
                    })
                  (if (> progress 0.0)
                      (begin
                        (set! x (+ WV_X (Math.floor (* progress WV_W))))
                        (Gfx.fill_rect x WV_Y 1 WV_H C_TXT_R C_TXT_G C_TXT_B))
                      #f))
                (begin
                  (set! msg (if pending "正在合成…" "等待合成语音"))
                  (set! x (+ WV_X (Math.floor (/ (- WV_W (tw msg)) 2.0))))
                  (dt msg x (+ WV_Y (Math.floor (/ (- WV_H IH) 2.0)))
                      C_DIM_R C_DIM_G C_DIM_B)))))
      #t
    }))

(define draw_modal
  (lambda ()
    (define i 0)
    (define ry 0)
    (define cy 0)
    (define ty 0)
    (define v 0.0)
    (define frac 0.0)
    (define kx 0)
    (define kr 0)
    (define th 0)
    (define s "")
    (define rad 0)
    (define tx 0)
    {
      (Gfx.rounded_rect 0 TOP_H SW (- SH TOP_H) 0 0 0 0 0 0 0 130)
      (set! rad (max2 1 (u 8)))
      (panel MD_X MD_Y MD_W MD_H rad)
      (dtl "绿豆合成参数" (+ MD_X (u 8)) MD_TITLE_Y C_TXT_R C_TXT_G C_TXT_B)
      (set! i 0)
      (while (< i 8)
        {
          (set! ry (+ MD_ROW_Y (* i MD_ROW_H)))
          (set! cy (+ ry (Math.floor (/ MD_ROW_H 2.0))))
          (set! ty (+ ry (max2 0 (Math.floor (/ (- MD_ROW_H IH) 2.0)))))
          (dt (get_item P_NAMES i) MD_INX ty C_TXT_R C_TXT_G C_TXT_B)
          (set! v (p_get i))
          (set! s (clip_px (p_format i v) MD_VAL_W))
          (set! tx (- (+ MD_INX MD_INW) (tw s)))
          (dt s tx ty C_ACC_R C_ACC_G C_ACC_B)
          (set! th (max2 3 (u 4)))
          (Gfx.fill_rect MD_TRK_X (- cy (Math.floor (/ th 2.0)))
                         MD_TRK_W th C_TRK_R C_TRK_G C_TRK_B)
          (set! frac (p_frac i v))
          (set! kx (+ MD_TRK_X (Math.floor (* frac (max2 1 (- MD_TRK_W 1))))))
          (if (> kx MD_TRK_X)
              (Gfx.fill_rect MD_TRK_X (- cy (Math.floor (/ th 2.0)))
                             (- kx MD_TRK_X) th C_ACC_R C_ACC_G C_ACC_B)
              #f)
          (set! kr (max2 3 (u 4)))
          (if (== i lv_drag_idx)
              (Gfx.rounded_rect (- kx kr) (- cy kr) (* kr 2) (* kr 2)
                                kr kr kr kr C_GLD_R C_GLD_G C_GLD_B 1)
              (Gfx.rounded_rect (- kx kr) (- cy kr) (* kr 2) (* kr 2)
                                kr kr kr kr C_TXT_R C_TXT_G C_TXT_B 1))
          (set! i (+ i 1))
        })
      (set! ry (+ MD_ROW_Y (* 8 MD_ROW_H)))
      (set! ty (+ ry (max2 0 (Math.floor (/ (- MD_ROW_H IH) 2.0)))))
      (dt "说话地方" MD_INX ty C_TXT_R C_TXT_G C_TXT_B)
      (BTN.draw_state pbtn0 (if (String.equals lv_place "none") #t (== lv_btn_armed 10)))
      (BTN.draw_state pbtn1 (if (String.equals lv_place "phone") #t (== lv_btn_armed 11)))
      (BTN.draw_state pbtn2 (if (String.equals lv_place "cave") #t (== lv_btn_armed 12)))
      (BTN.draw_state pbtn3 (if (String.equals lv_place "horn") #t (== lv_btn_armed 13)))
      (BTN.set_label mbtn_preset
        (String.concat "预设:"
          (if lv_custom "自定义" (get_item (LV.voice_names) lv_voice_sel))))
      (BTN.draw_state mbtn_preset (== lv_btn_armed 1))
      (BTN.draw_state mbtn_reset (== lv_btn_armed 2))
      (BTN.draw_state mbtn_done (== lv_btn_armed 3))
      #t
    }))

(define draw_all
  (lambda ()
    (define s "")
    (define y 0)
    (define rad 0)
    {
      (Gfx.fill_rect 0 0 SW SH C_BG_R C_BG_G C_BG_B)
      (Gfx.fill_rect 0 (- TOP_H 1) SW 1 C_EDG_R C_EDG_G C_EDG_B)

      ;; 顶栏标题
      (dtl "语音合成" TITLE_X TITLE_Y C_TXT_R C_TXT_G C_TXT_B)

      ;; 文本卡
      (set! rad (max2 1 (u 8)))
      (panel TXT_X TXT_Y TXT_W TXT_H rad)
      (dt "输入文本（点按修改）" (+ TXT_X (u 6)) (+ TXT_Y (u 4))
          C_DIM_R C_DIM_G C_DIM_B)
      (set! s (clip_px (if (== (String.length text) 0) "（空）" text)
                       (- TXT_W (* 2 (u 6)))))
      (dt s (+ TXT_X (u 6)) (+ (+ TXT_Y (u 4)) LH)
          C_TXT_R C_TXT_G C_TXT_B)

      ;; 模型芯片
      (BTN.draw_state chip0 (if (== model_sel 0) #t (BTN.armed chip0)))
      (BTN.draw_state chip1 (if (== model_sel 1) #t (BTN.armed chip1)))
      (BTN.draw_state chip2 (if (== model_sel 2) #t (BTN.armed chip2)))
      (BTN.draw_state chip3 (if (== model_sel 3) #t (BTN.armed chip3)))
      (BTN.draw_state chip4 (if (== model_sel 4) #t (BTN.armed chip4)))

      ;; 波形卡
      (panel WAVE_X WAVE_Y WAVE_W WAVE_H rad)
      (set! s (clip_px (if (== (String.length reading) 0) "拼音 / 音素" reading)
                       (- WAVE_W (* 2 (u 6)))))
      (if (== (String.length reading) 0)
          (dt s (+ WAVE_X (u 6)) RD_Y C_DIM_R C_DIM_G C_DIM_B)
          (dt s (+ WAVE_X (u 6)) RD_Y C_ACC_R C_ACC_G C_ACC_B))
      (draw_wave)
      (set! s (clip_px status (- WAVE_W (* 2 (u 6)))))
      (dt s (+ WAVE_X (u 6)) ST_Y C_DIM_R C_DIM_G C_DIM_B)

      ;; 底栏按钮
      (BTN.draw_state btn_in (BTN.armed btn_in))
      (BTN.draw_state btn_sample (BTN.armed btn_sample))
      (BTN.draw_state btn_save (BTN.armed btn_save))
      (BTN.draw_state btn_voice (BTN.armed btn_voice))
      (BTN.draw_state btn_main (BTN.armed btn_main))
      #t
    }))

;; ============================================================================
;; 节拍
;; ============================================================================

(define tick
  (lambda ()
    (define rc 0)
    (define prog 0.0)
    (define sec 0.0)
    (define tenth -1)
    (define kc 0)
    (define key "")
    {
      ;; 上一拍已经画过「正在合成…」，本拍执行合成（阻塞→完成→立即上屏）
      (if pending
          { (set! pending #f)
            (do_synth) }
          #f)

      ;; 播放推进
      (if playing
          { (set! rc (Music.pump))
            (cond
              ((== rc 1)
               { (set! playing #f)
                 (set! progress 1.0)
                 (set! status "播放完成 · 点按可重播")
                 (set! last_tenth -1)
                 (set! dirty #t)
                 (display "[zhima] play done") (newline) })
              ((== rc -1)
               { (set! playing #f)
                 (set! status "播放出错")
                 (set! dirty #t) })
              (else
               { (set! prog (Music.progress))
                 (set! progress prog)
                 (set! sec (* prog res_dur))
                 (set! tenth (Math.floor (/ sec 100.0)))
                 (if (not (== tenth last_tenth))
                     { (set! last_tenth tenth)
                       (set! status (String.concat "播放中 "
                                       (String.concat (fmt_sec sec)
                                         (String.concat " / " (fmt_sec res_dur)))))
                       #t }
                     #f)
                 (set! dirty #t) })) }
          #f)

      ;; 模态框打开时：返回请求 / ESC 只关闭模态框（吞掉同一手势的后续返回请求）
      (if (> lv_esc_guard 0)
          {
            (App.back_requested)
            (set! lv_esc_guard (- lv_esc_guard 1))
          }
          #f)
      (if (== lv_modal_open 1)
          (if (App.back_requested)
              {
                (do_lv_modal_close)
                (set! lv_esc_guard 3)
              }
              #f)
          #f)

      (if (== lv_modal_open 1)
          {
            (set! kc (Key.take_press))
            (if (== kc 27)
                {
                  (do_lv_modal_close)
                  (set! lv_esc_guard 3)
                }
                #f)
            (handle_modal_touch)
          }
          {
            ;; 键盘 Enter / 空格 = 主按钮
            (set! kc (Key.take_press))
            (if (or (== kc 13) (== kc 32))
                (handle_main)
                #f)

            ;; 触屏按钮
            (if (BTN.track chip0) (do_model_click 0) #f)
            (if (BTN.track chip1) (do_model_click 1) #f)
            (if (BTN.track chip2) (do_model_click 2) #f)
            (if (BTN.track chip3) (do_model_click 3) #f)
            (if (BTN.track chip4) (do_model_click 4) #f)
            (if (BTN.track btn_in) (do_input) #f)
            (if (BTN.track btn_sample) (do_sample) #f)
            (if (BTN.track btn_save) (do_save) #f)
            (if (BTN.track btn_voice) (do_voice_click) #f)
            (if (BTN.track btn_main) (handle_main) #f)

            ;; 文本卡 / 波形卡上的点按（按钮之外的按下沿）
            (if (Touch.take_press)
                (begin
                  (if (in_rect (Touch.x) (Touch.y) TXT_X TXT_Y TXT_W TXT_H)
                      (do_input)
                      (if (in_rect (Touch.x) (Touch.y) WAVE_X WAVE_Y WAVE_W WAVE_H)
                          (handle_main)
                          #f))
                  #f)
                #f)
          })

      (update_main_label)

      (if dirty
          { (draw_all)
            (if (== lv_modal_open 1) (draw_modal) #f)
            (set! dirty #f)
            (EX.draw_button)
            (EX.check)
            (Gfx.refresh) }
          (EX.check))
      #t
    }))

(define cleanup
  (lambda ()
    {
      (if playing (Music.pause) #f)
      (Music.pcm_stop)
      (Music.close)
      (set! playing #f)
      (set! synth_active #f)
      #t
    }))

(define on_resume
  (lambda ()
    {
      (layout_init)
      (set! dirty #t)
      #t
    }))

;; ============================================================================
;; 启动
;; ============================================================================

(setup_buttons)
(ZT.set_progress on_engine_progress)
(LV.set_progress on_engine_progress)
(App.set_timeslice 1250000)
(define redraw_screen
  (lambda ()
    {
      (draw_all)
      (if (== lv_modal_open 1) (draw_modal) #f)
      #t
    }))
(lv_params_from_preset 0)
(EX.install_with redraw_screen)
(EX.on_exit cleanup)
(EX.on_resume on_resume)
(layout_init)
(load_g2p)
(Music.close)
(set! timer_id (System.set_interval TICK_MS tick))
(set! dirty #t)
(draw_all)
(EX.draw_button)
(EX.check)
(Gfx.refresh)
