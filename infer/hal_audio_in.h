#ifndef __NANO_MIC_H__
#define __NANO_MIC_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "utils.h"
#include "platform.h"

// 麦克风HAL：硬件无关的音频采集接口。
// 各平台在对应的 mic_<platform>.cpp 中实现本接口（如 mic_m5core2.cpp）。
// 注意：麦克风与扬声器通常共用同一I2S外设，mic_init/mic_close 负责
// 在其间切换（进入采集时关闭扬声器，结束时恢复）。

// 初始化麦克风（配置I2S采集通道；会关闭扬声器）
//   sample_rate    ：采样率（Hz），如 44100（频谱仪）/ 48000（OFDM 寻呼机）
//   restore_volume ：mic_close 恢复扬声器时使用的主音量（通常由调用方从系统设置
//                    Global_State.volume 注入，避免 mic HAL 反向依赖扬声器 HAL）
int32_t mic_init(uint32_t sample_rate, uint8_t restore_volume);

// 读取一帧音频采样（阻塞至数据就绪或超时）
//   buffer  ：输出缓冲（int16 采样，有符号16bit）
//   samples ：期望读取的采样点数
// 返回值：实际读取的采样点数（<0 表示错误）
// 注意：**允许返回不足 samples 的部分采样**（tinyalsa 系：Luckfox/MP135/ALSA，超时或
// 驱动一次只给得出这么多时）。调用方必须处理部分读：要么回退重试，要么像
// am_native_Rec.c 那样把零头 carry-over 到下一拍（“已读出的采样不能丢”）。
int32_t mic_read(int16_t *buffer, uint32_t samples);

// 非阻塞读取（**可选能力**，弱符号；未实现的平台由调用方回退到 mic_read）
//   buffer  ：输出缓冲（int16 采样）
//   samples ：期望读取的采样点数
// 返回值：当前**已就绪**的采样数（不足 samples 也立即返回；0 = 暂无数据；<0 错误）
// 用途：由 UI 定时器驱动的取数路径（(native Rec) 的边录边压）。阻塞式 mic_read 为了
// 凑满一帧会把整个界面停住——“每拍最多取 4 帧”在阻塞语义下等于每拍阻塞 4 帧的
// 音频时长（RV1106 上实测 ≈106ms/拍，UI 只剩 9fps，且采集环长期贴在 93ms 上限）。
// 非阻塞版只取“此刻已有的”，零头由调用方 carry-over，节拍由定时器决定。
int32_t mic_read_now(int16_t *buffer, uint32_t samples);

// 关闭麦克风（释放I2S，并恢复扬声器供按键音等使用）
int32_t mic_close();

#ifdef __cplusplus
}
#endif

#endif
