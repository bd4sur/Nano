// Luckfox-Pico-86-Panel 扬声器输出HAL：基于 tinyalsa 实现（直接操作声卡 hw 节点，
// 无 ALSA 插件层）。依赖：tinyalsa（头文件 tinyalsa/pcm.h；链接 -ltinyalsa）。
//
// 硬件链路（RV1106G3 内置 ACodec，详见原理图与 Rockchip RV1106 ACodec 开发指南）：
// - ACodec DAC LINEOUT → LM4890S 功放 → MX1.25-2P 喇叭座子；
// - 声卡 rv1106-acodec（hw:0,0），playback 为 /dev/snd/pcmC0D0p；
// - 采样率支持 8k/12k/16k/24k/32k/44.1k/48k/96k，单声道 S16_LE。
//
// 与 hal_audio_out_mp135.c 语义一致（同一套契约：环形缓冲当播放队列、
// pending buffer 保证整块接受/拒绝、软件增益音量），差异仅在：
// - init 时经 tinyalsa mixer API 初始化 ACodec 播放通路 mixer
//   （DAC LINEOUT/HPMIX 音量设为 0dB 参考位），避免外部程序（如出厂 demo）
//   改动 mixer 后播放无声；mixer 设置失败不影响主流程（仅告警）；
// - RV1106 I2S0 控制器不支持单声道（channels=1 会被驱动拒绝），
//   故设备以 2 声道打开，enqueue 时将单声道采样复制到 L/R 两声道
//   （对外仍是契约规定的单声道接口；喇叭为单 PA，L/R 内容相同）；
// - 该驱动环形缓冲上限仅 4096 帧（实测：period_size × period_count > 4096
//   一律 EINVAL；period 本身最小可到 256）。故 period 取 512 × 8 = 4096 帧：
//   缓冲总帧数与旧配置（2048 × 2）相同，但“可用空间”以 11.6ms（旧 46.4ms）
//   为粒度更新，喂入判据不必再等半个环空出来（见下方 queue_free 注释）；
// - 调用方（灵机 App）是 33ms 定时器喂一块 4096 采样的，块长恰好等于整个硬件
//   环，单靠硬件环无法形成“双槽”余量，故本 HAL 在环前面加了一层软件 FIFO
//   （AUDIO_OUT_FIFO_BLOCKS 块，默认 2 块 ≈ 186ms；与旧实现“环 + pending”的理论上限
//   相同，因此 (Music.elapsed_ms) 与实听之间的超前量不会变大），enqueue 只往 FIFO 里拷，
//   每次 queue_free 都把 FIFO 能塞进环的数据全部推下去。这样调用方只要
//   “至少每 93ms（环容量）调一次 queue_free”，环就始终是满的；抖动预算
//   从旧实现的 ~13ms 提升到 ~60ms（33ms 节拍 + 60ms 余量 ≈ 93ms）。
//
// 已实测：aplay 播放 440Hz 正弦，贴片麦克风端可清晰捕获（声学回环验证通过）。

#include "platform.h"
#include "hal_audio_out.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tinyalsa/pcm.h>
#include <tinyalsa/mixer.h>

// 声卡号/设备号：默认 0/0（rv1106-acodec 为卡0设备0），
// 可用环境变量 NANO_PCM_CARD / NANO_PCM_DEVICE 覆盖
static unsigned int audio_out_card(void) {
    const char *s = getenv("NANO_PCM_CARD");
    return (s && s[0]) ? (unsigned int)atoi(s) : 0;
}

static unsigned int audio_out_device(void) {
    const char *s = getenv("NANO_PCM_DEVICE");
    if (s && s[0]) return (unsigned int)atoi(s);
    // 与环境变量共用同一语义：默认 0
    s = getenv("NANO_PCM_DEV");
    return (s && s[0]) ? (unsigned int)atoi(s) : 0;
}

// 驱动环形缓冲上限 4096 帧（实测）。period 取 512（11.6ms @44.1k）× 8。
// period 越小，“可用空间”的更新粒度越细、起播门限越低，代价是每秒多几十次
// 周期中断（512 帧 ≈ 86 次/秒），对单核 RV1106 可忽略。
#define AUDIO_OUT_PERIOD_FRAMES (512)
#define AUDIO_OUT_PERIOD_COUNT  (8)

// 软件 FIFO 深度（以“一块 PCM”为单位）：2 块 ≈ 186ms @44.1k。
// 只解决“块长 = 整个环”导致的半块等待问题，不承担跨线程缓冲职责。
#define AUDIO_OUT_FIFO_BLOCKS   (2)
// FIFO 最小容量（帧）：一个 4096 采样的块（与灵机 App 的 MUSIC_PCM_BLOCK 一致）。
// OFDM 发射整块（31680 采样）按需扩容（见 audio_out_fifo_reserve）。
#define AUDIO_OUT_FIFO_MIN      (4096)

static struct pcm *s_pcm           = NULL;
static uint32_t    s_buffer_frames = 0;    // 环形缓冲总帧数（period_size * period_count）
static uint32_t    s_sample_rate   = 44100; // 当前采样率（诊断用）
static uint32_t    s_block_samples = 4096; // 最近一次 enqueue 的块长（FIFO 空槽判据）
static uint8_t     s_volume        = 16;
static uint8_t     s_prev_volume   = 16;   // init 时保存，close 时恢复

// 软件 FIFO：int16 立体声帧（L,R 交错），线性队列（消费时 memmove）。
// 之所以是“线性 + memmove”而不是环形：块长可变（4096 / 31680），线性队列扩容
// 时无需处理回绕，代码更不容易出错；单次 memmove 最多几十 KB，约 3MB/s 量级。
static int16_t    *s_fifo          = NULL;
static uint32_t    s_fifo_cap      = 0;    // 容量（帧）
static uint32_t    s_fifo_len      = 0;    // 已存帧数
static uint32_t    s_fifo_max      = 0;    // 观测到的最大占用（诊断）

// 欠载（XRUN）诊断：第一次入队后置位；环空且 FIFO 空即判定为一次欠载。
// 只在排障时打印（限频），不影响正常路径。
static int32_t     s_stream_started = 0;
static uint32_t    s_xruns          = 0;
static uint64_t    s_xrun_log_ms    = 0;
// 余量诊断：每次 queue_free 采样一次“环里还剩多少帧空位”（越大表示越接近空环；
// 驱动 swap 的是 avail=空位数，所以“环里还剩多少音频”= buffer - avail）
static uint32_t    s_dbg_max_avail  = 0;
static uint32_t    s_dbg_dry        = 0;    // “管道空（环空 + FIFO 空）”出现次数
static int32_t     s_dbg_prev_dry   = 0;

// 按名字设置整型 mixer 控件（控件不存在或设置失败仅告警，不致命）
static void luckfox_mixer_set_int(struct mixer *mx, const char *name, int value) {
    struct mixer_ctl *ctl = mixer_get_ctl_by_name(mx, name);
    if (!ctl) {
        fprintf(stderr, "audio_out_init: mixer ctl '%s' not found\n", name);
        return;
    }
    if (mixer_ctl_set_value(ctl, 0, value) < 0) {
        fprintf(stderr, "audio_out_init: set mixer ctl '%s'=%d failed\n", name, value);
    }
}

// 初始化 RV1106 ACodec 播放通路（音量参考位 0dB；LINEOUT 最小值即静音，故必须显式设置）
static void luckfox_acodec_playback_setup(void) {
    struct mixer *mx = mixer_open(audio_out_card());
    if (!mx) {
        fprintf(stderr, "audio_out_init: mixer_open(card=%u) failed\n", audio_out_card());
        return;
    }
    luckfox_mixer_set_int(mx, "DAC LINEOUT Volume", 26); // 0dB（0..30，-39dB..+6dB，26=0dB）
    luckfox_mixer_set_int(mx, "DAC HPMIX Volume", 1);    // 0dB（前级，有效取值 1/2）
    mixer_close(mx);
}

static uint64_t audio_out_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)(ts.tv_nsec / 1000000);
}

// 确保 FIFO 至少能容纳 frames 帧。仅允许在 FIFO 为空时改变容量（避免搬移已有数据）。
// 成功返回 0，失败返回 -1。
static int32_t audio_out_fifo_reserve(uint32_t frames) {
    if (frames <= s_fifo_cap) return 0;
    if (s_fifo_len != 0) return -1;

    int16_t *new_buf = (int16_t *)platform_realloc(s_fifo, frames * 2 * sizeof(int16_t));
    if (!new_buf) return -1;
    s_fifo = new_buf;
    s_fifo_cap = frames;
    return 0;
}

// 把 FIFO 里能塞进声卡的数据写入（非阻塞；EPIPE 由 tinyalsa 内部自动 prepare 重试）。
// 每次只尝试一次写：环满时 pcm_writei 会返回 EAGAIN（部分写入则返回已写帧数），
// 剩下的留在 FIFO 里，等调用方下次 queue_free/enqueue 时继续。
// 返回本次写入的帧数。
static uint32_t audio_out_push_fifo(void) {
    int r;

    if (!s_pcm || s_fifo_len == 0) return 0;
    r = pcm_writei(s_pcm, s_fifo, s_fifo_len);
    if (r <= 0) return 0;   // EAGAIN（环满）/ 其它错误：留在 FIFO，下次再试

    s_stream_started = 1;
    if ((uint32_t)r >= s_fifo_len) {
        s_fifo_len = 0;
    } else {
        s_fifo_len -= (uint32_t)r;
        memmove(s_fifo, s_fifo + (uint32_t)r * 2, (size_t)s_fifo_len * 2 * sizeof(int16_t));
    }
    return (uint32_t)r;
}

// 欠载诊断：流已起播、FIFO 已空、环也空 ⇒ 期间断过（XRUN 被 tinyalsa 自动恢复）。
static void audio_out_check_xrun(void) {
    unsigned int avail = 0;
    struct timespec tstamp;

    if (!s_pcm || !s_stream_started || s_fifo_len != 0) return;
    if (pcm_get_htimestamp(s_pcm, &avail, &tstamp) < 0) return;

    // 余量采样（环里的空位数：等于 s_buffer_frames 即环已空）
    if (avail > s_dbg_max_avail) s_dbg_max_avail = avail;
    if (avail >= s_buffer_frames) {
        if (!s_dbg_prev_dry) { s_dbg_dry++; s_dbg_prev_dry = 1; }
    } else {
        s_dbg_prev_dry = 0;
    }

    if (avail < s_buffer_frames) return;

    s_xruns++;
    {
        uint64_t now = audio_out_now_ms();
        if (s_xruns <= 5 || (now - s_xrun_log_ms) >= 2000) {
            s_xrun_log_ms = now;
            printf("audio_out: underrun #%u (ring empty, fifo empty)\n", s_xruns);
        }
    }
}

// 排障汇总（音乐盒/百鸟园等 App 的每段音频结束时打一行；也供实机探针读取）
void audio_out_debug_report(void) {
    if (!s_pcm) return;
    printf("audio_out: stats xruns=%u dry=%u min_ring_ms=%u max_gap_ms=%u fifo_peak_ms=%u\n",
           s_xruns, s_dbg_dry,
           (unsigned)((uint64_t)(s_buffer_frames - s_dbg_max_avail) * 1000u /
                      (s_sample_rate ? s_sample_rate : 44100)),
           (unsigned)((uint64_t)s_dbg_max_avail * 1000u / (s_sample_rate ? s_sample_rate : 44100)),
           (unsigned)((uint64_t)s_fifo_max * 1000u / (s_sample_rate ? s_sample_rate : 44100)));
}

int32_t audio_out_init(uint32_t sample_rate, uint8_t volume) {
    // 允许重复 init（音乐盒切歌时采样率可能变化）：先关闭旧设备
    if (s_pcm) {
        pcm_close(s_pcm);
        s_pcm = NULL;
    }

    s_prev_volume = s_volume;
    s_volume = volume;

    // 环形缓冲 = period × count = 4096 帧（该驱动的上限；见文件头注释）
    uint32_t buf_frames = AUDIO_OUT_PERIOD_FRAMES * AUDIO_OUT_PERIOD_COUNT;

    // RV1106 I2S0 不支持单声道（channels=1 报 EINVAL），以 2 声道打开；
    // 单声道采样在 enqueue 内复制到 L/R。tinyalsa 直接操作 hw 节点，
    // 不支持软重采样，采样率须为 ACodec 硬件支持的值（44100/48000 等）。
    // 注意：pcm_config 的 period/buffer 以“帧”为单位，与声道数无关。
    struct pcm_config config;
    memset(&config, 0, sizeof(config));
    config.channels          = 2;
    config.rate              = sample_rate;
    config.period_size       = AUDIO_OUT_PERIOD_FRAMES;
    config.period_count      = AUDIO_OUT_PERIOD_COUNT;
    config.format            = PCM_FORMAT_S16_LE;
    // 攒够 2 个 period（≈23ms）即起播：起播延迟与“片头不足一块”都能兼顾
    config.start_threshold   = AUDIO_OUT_PERIOD_FRAMES * 2;
    config.stop_threshold    = buf_frames;                // 环全空才判 XRUN
    config.silence_threshold = 0;

    s_pcm = pcm_open(audio_out_card(), audio_out_device(),
                     PCM_OUT | PCM_NONBLOCK, &config);
    if (!s_pcm || !pcm_is_ready(s_pcm)) {
        fprintf(stderr, "audio_out_init: pcm_open(card=%u,dev=%u,rate=%u) failed: %s\n",
                audio_out_card(), audio_out_device(), sample_rate,
                s_pcm ? pcm_get_error(s_pcm) : "out of memory");
        if (s_pcm) {
            pcm_close(s_pcm);
            s_pcm = NULL;
        }
        return -1; // 无可用声卡或参数不受支持
    }

    pcm_prepare(s_pcm);
    s_buffer_frames = buf_frames;
    s_sample_rate = sample_rate;
    s_block_samples = AUDIO_OUT_FIFO_MIN;
    s_stream_started = 0;
    s_xruns = 0;
    s_xrun_log_ms = 0;
    s_dbg_max_avail = 0;
    s_dbg_dry = 0;
    s_dbg_prev_dry = 0;
    s_fifo_max = 0;

    // 软件 FIFO（首次 init 时分配；之后容量只增不减）
    if (audio_out_fifo_reserve((uint32_t)AUDIO_OUT_FIFO_BLOCKS * AUDIO_OUT_FIFO_MIN) != 0) {
        fprintf(stderr, "audio_out_init: fifo alloc failed (%u frames)\n",
                (unsigned)(AUDIO_OUT_FIFO_BLOCKS * AUDIO_OUT_FIFO_MIN));
        pcm_close(s_pcm);
        s_pcm = NULL;
        return -1;
    }
    s_fifo_len = 0;

    luckfox_acodec_playback_setup();
    return 0;
}

int32_t audio_out_queue_free(void) {
    if (!s_pcm) return 0;

    // 每次都把 FIFO 推到环里：调用方（33ms 定时器）只在 queue_free 里给数据“开路”，
    // 所以这一步不能只做一次。环满时 push 立即返回（EAGAIN）。
    audio_out_push_fifo();
    if (s_fifo_len > s_fifo_max) s_fifo_max = s_fifo_len;
    audio_out_check_xrun();

    // 空槽判据：软件 FIFO 里还放得下一整个块（与调用方“双槽/乒乓”语义一致）。
    // 不再用“环里空出 1 个 period”作判据——那样一次只能推半个环，且必须等
    // pending 彻底冲干净才允许投下一块，稳态余量会被吃掉大半。
    return ((s_fifo_cap - s_fifo_len) >= s_block_samples) ? 1 : 0;
}

int32_t audio_out_enqueue(const int16_t *pcm, uint32_t samples) {
    if (!pcm || samples == 0) return -1;
    if (!s_pcm) return -1;

    // 大块（如 OFDM 整帧 31680 采样）按需扩容：只在 FIFO 空时才能改容量（不改动已有数据）。
    // 正常调用路径会先查 queue_free（保证“放得下一整块”）；这里只是防御：
    // 若某调用方没查就投一个比剩余空间大的块，FIFO 非空则拒收，不许写越界。
    if (samples > s_fifo_cap - s_fifo_len) {
        if (s_fifo_len != 0) return -2; // 队列满
        if (audio_out_fifo_reserve(samples + AUDIO_OUT_FIFO_MIN) != 0) return -2;
    }

    // 软件增益（0~255 → 0.0~1.0 线性增益）+ 单声道复制到 L/R 两声道，
    // 直接写进 FIFO 尾部。注意：不再使用“先算出指针、再 realloc”的暂存缓冲，
    // 避免 realloc 搬移后写出已释放内存（旧实现在首次 enqueue 时传 NULL 给
    // pcm_writei，导致每首歌开头一块被 EFAULT 丢掉）。
    int32_t gain = s_volume;
    uint32_t i;
    int16_t *dst = s_fifo + s_fifo_len * 2;
    for (i = 0; i < samples; i++) {
        int16_t v = (int16_t)(((int32_t)pcm[i] * gain) / 255);
        dst[i * 2]     = v;
        dst[i * 2 + 1] = v;
    }
    s_fifo_len += samples;
    if (s_fifo_len > s_fifo_max) s_fifo_max = s_fifo_len;

    s_block_samples = samples; // 块长以帧计（queue_free 的空槽判据同单位）
    audio_out_push_fifo();
    return 0;
}

void audio_out_stop(void) {
    if (!s_pcm) return;
    pcm_stop(s_pcm);      // SNDRV_PCM_IOCTL_DROP：立即停止并丢弃缓冲中未播放的数据
    pcm_prepare(s_pcm);   // 复位，供后续重新入队
    s_fifo_len = 0;       // 清空软件 FIFO（对齐 ESP32“停止并清空队列”语义）
    s_stream_started = 0;
}

void audio_out_set_volume(uint8_t volume) {
    s_volume = volume;
}

// 系统级扬声器主音量（全局缓存 + 应用到软件增益；按键音/OFDM 发射/音乐盒/mic 恢复共用）
static uint8_t s_master_volume = 16; // 与 ui_init 的 volume 初值一致

void audio_out_set_master_volume(uint8_t volume) {
    s_master_volume = volume;
    s_volume = volume; // 本 HAL 音量为 enqueue 时的软件增益，立即生效
}

uint8_t audio_out_get_master_volume(void) {
    return s_master_volume;
}

// platform.h 声明的全局主音量接口：
// 由本 HAL 统一实现，确保与 audio_out 当前音量状态一致。
void platform_set_master_volume(uint8_t volume) {
    audio_out_set_master_volume(volume);
}

uint8_t platform_get_master_volume(void) {
    return audio_out_get_master_volume();
}

void audio_out_close(void) {
    if (s_xruns || s_dbg_dry) audio_out_debug_report();
    audio_out_stop();
    if (s_pcm) {
        pcm_close(s_pcm);
        s_pcm = NULL;
    }
    s_volume = s_prev_volume; // 恢复进入前的音量（对齐 ESP32 语义）
    if (s_fifo) {
        free(s_fifo);
        s_fifo = NULL;
        s_fifo_cap = 0;
        s_fifo_len = 0;
        s_fifo_max = 0;
    }
}
