# make -f luckfox.mk pod -j16
# make -f luckfox.mk pod LCD=320x240 -j16   # 可选：320x240 档（逻辑 320x240，2 倍放大居中）
# Luckfox-Pico-86-Panel（RV1106G3，720x720 屏幕，buildroot/uClibc 系统）
# 与 mp135.mk 的 pod 目标一致，仅将显示 HAL 替换为 framebuffer 实现。
#
# 显示档位 LCD（可选，默认 720x720 = 既有分辨率与缩放尺度）：
#   LCD=720x720：逻辑 360x360（platform.h），FB_UPSCALE=2 整 2 倍放大后满屏 720x720；
#                触屏按 720 物理量程做逆变换（TOUCH_SCALE=2），产物 bin/nano_pod_luckfox
#   LCD=320x240：逻辑 320x240（platform.h 的 NANO_POD_LUCKFOX_320X240 分支），
#                同样 FB_UPSCALE=2 整 2 倍放大为 640x480 后居中于 720x720 面板
#                （左右黑边 40px、上下黑边 120px）；触屏同规律对齐：
#                TOUCH_SCALE=2 + 物理量程 720 => 逻辑 = (物理 - 黑边)/2（黑边即
#                (720-640)/2=40、(720-480)/2=120），画外触点视为未按下；
#                产物 bin/nano_pod_luckfox_320x240
# 两档仅差编译宏与产物名，HAL 与平台无关层零改动。

LCD ?= 720x720

TOOLCHAIN_DIR := toolchains/arm-rockchip830-linux-uclibcgnueabihf
SYSROOT       := $(abspath $(TOOLCHAIN_DIR)/arm-rockchip830-linux-uclibcgnueabihf/sysroot)
# 交叉编译的 tinyalsa 静态库及其头文件（设备 rootfs 中无 tinyalsa，故静态链接）
EXTRA_ROOT    := $(abspath toolchains/sysroot-extra)

CROSS_COMPILE ?= arm-rockchip830-linux-uclibcgnueabihf-
CC      = $(TOOLCHAIN_DIR)/bin/$(CROSS_COMPILE)gcc
CXX     = $(TOOLCHAIN_DIR)/bin/$(CROSS_COMPILE)g++
AR      = $(TOOLCHAIN_DIR)/bin/$(CROSS_COMPILE)ar
STRIP   = $(TOOLCHAIN_DIR)/bin/$(CROSS_COMPILE)strip

ANIMAC_DIR  := vendor/Animac
ANIMAC_INC  := $(ANIMAC_DIR)
ANIMAC_SRCS := $(filter-out $(ANIMAC_DIR)/exclude.c $(ANIMAC_DIR)/am_native_String.c, $(wildcard $(ANIMAC_DIR)/*.c))
# 录音机（(native Rec)）的 MP3 压缩内核：Aqua MP3 编码器（vendor/aqua_mp3，
# 从 /home/bd4sur/Aqua 的 aqua-c/src 原样拷贝的**编码端**文件，算法零改动）。
AQUA_SRCS := vendor/aqua_mp3/aqua_encoder.c vendor/aqua_mp3/aqua_huff.c \
             vendor/aqua_mp3/aqua_mdct.c vendor/aqua_mp3/aqua_qloop.c \
             vendor/aqua_mp3/aqua_subband.c vendor/aqua_mp3/aqua_bits.c
# String 原文件仅由根目录 ABI 适配翻译单元包含；作为依赖跟踪，但不直接编译。
ANIMAC_HEADERS := $(wildcard $(ANIMAC_DIR)/*.h)

# 灵机宿主侧源码：本地库（Gfx/Time/Diag/Touch/Imu，位于 infer/ 而**不在** vendor/Animac 里）
# + 灵机应用程序运行时。任何链接 ui_app.c 的目标都需要它们，缺一个就链接失败。
ANIMAC_HOST_SRCS := am_native_Gfx.c am_native_Time.c am_native_Diag.c \
                    am_native_Touch.c am_native_Imu.c \
                    am_native_Key.c am_native_Fs.c am_native_Ui.c am_native_App.c nano_key_events.c \
                    am_native_Chat.c am_native_Raster.c am_native_Glass.c am_native_Music.c am_native_Audio.c \
                    am_native_Rec.c am_native_Net.c am_native_Flip.c $(AQUA_SRCS) \
                    ui_scheme_app.c luckfox_am_native_String.c
ANIMAC_HOST_HEADERS := $(wildcard $(ANIMAC_HOST_SRCS:.c=.h))

ifeq ($(LCD),320x240)
    # 320x240 档：逻辑屏 320x240，整 2 倍放大为 640x480 居中显示；触屏按同规律对齐。
    # 两处居中偏移都由 HAL 既有公式自行得出（无需额外适配文件）：
    #   显示：(720 - 320*2)/2 = 40、(720 - 240*2)/2 = 120
    #   触屏：(720 - 320*2)/2 = 40、(720 - 240*2)/2 = 120（TOUCH_PHYS 为面板原始量程）
    LCD_DEFS       := -DNANO_POD_LUCKFOX_320X240 -DFB_UPSCALE=2 \
                      -DTOUCH_SCALE=2 -DTOUCH_PHYS_WIDTH=720 -DTOUCH_PHYS_HEIGHT=720
    LCD_SUFFIX     := _320x240
    LCD_EXTRA_SRCS :=
    LCD_LDFLAGS    :=
else
    # 默认 720x720 档：逻辑 360x360、2 倍放大满屏、触屏按 720 物理量程逆变换
    LCD_DEFS       := -DFB_UPSCALE=2 \
                      -DTOUCH_SCALE=2 -DTOUCH_PHYS_WIDTH=720 -DTOUCH_PHYS_HEIGHT=720
    LCD_SUFFIX     :=
    LCD_EXTRA_SRCS :=
    LCD_LDFLAGS    :=
endif

# 设备 framebuffer 节点为 /dev/fb0（720x720, 32bpp），覆盖 HAL 默认的 /dev/fb1；
# FB_SWAP_RB：修正面板红蓝互换（详见 hal_display_framebuffer_linux.c 注释），仅本机型定义；
# FB_UPSCALE / SCREEN_WIDTH / SCREEN_HEIGHT / 触屏量程：按上面 LCD 档位选（详见文件头）；
# uClibc 的宽格式输出遇非 ASCII 会退化为 "Invalid wide format string."。
# 强制包含现有兼容层，覆盖 ui_scheme_app 之外的 Animac 核心及全部宿主翻译单元。
# _GNU_SOURCE 须先于强制包含生效，否则 features.h 会提前封口，丢失 CPU_ZERO/CPU_SET。
# 版本号（YYWW）：当前 ISO 8601 年周（与 infer/Makefile 同一定义）；可 make ... LLOS_VERSION=2701 覆盖。
LLOS_VERSION ?= $(shell date +%g%V)
CCFLAGS = -D_GNU_SOURCE -DAM_NATIVE_MAX_LIBS=32 -DLLOS_VERSION='"$(LLOS_VERSION)"' -I$(EXTRA_ROOT)/include --sysroot=$(SYSROOT) -O3 -ffast-math -Wall -DFB_DEVICE='"/dev/fb0"' -DFB_SWAP_RB=1 $(LCD_DEFS) -I$(ANIMAC_INC) -I$(ANIMAC_DIR) -include nano_wfmt.h
LDFLAGS = -L$(EXTRA_ROOT)/lib --sysroot=$(SYSROOT) -lm $(LCD_LDFLAGS)

BIN_DIR := bin
# 产物名随档位区分（默认档保持既有名字，便于既有开机脚本事原样使用）
BIN     := $(BIN_DIR)/nano_pod_luckfox$(LCD_SUFFIX)

all: $(BIN_DIR) pod

$(BIN_DIR):
	mkdir -p $@

# Nano-Pod：电子鹦鹉笼（Luckfox-Pico-86-Panel），显示走 /dev/fb0 framebuffer
pod: $(BIN)
$(BIN): $(ANIMAC_SRCS) $(ANIMAC_HEADERS) $(ANIMAC_DIR)/am_native_String.c \
                        $(LCD_EXTRA_SRCS) $(ANIMAC_HOST_SRCS) $(ANIMAC_HOST_HEADERS) nano_wfmt.h \
                        main.c \
                        hal_fs_linux.c \
                        hal_ram_linux.c \
                        hal_os_linux.c \
                        hal_net_stub.c \
                        hal_audio_in_luckfox.c \
                        hal_audio_out_luckfox.c \
                        hal_display_framebuffer_linux.c \
                        hal_imu_linux.c \
                        hal_key_mp135.c \
                        hal_touch_evdev_linux.c \
                        hal_power_coremp135.c \
                        hal_misc_linux.c \
                        ll_core.c \
                        ll_astro.c \
                        ll_atmo.c \
                        ll_cloud.c \
                        ll_land.c \
                        ll_scene.c \
                        ephemeris.c \
                        flip.c \
                        gfx_font_12.c \
                        gfx_font_16.c \
                        gfx_font_24.c \
                        gfx_font_32.c \
                        gfx_font_18.c \
                        gfx_font_36.c \
                        gfx_font_ttf.c \
                        font_scale.c \
                        graphics.c \
                        infer.c \
                        nano_fft.c \
                        nano_min.c \
                        nongli.c \
                        ofdm_modem.c \
                        pinyin_ime.c \
                        tensor.c \
                        tokenizer.c \
                        utils.c \
                        vsop87c_milli.c \
                        ui_button.c \
                        ui.c \
                        ui_app.c \
                        ui_splash.c \
                        ui_dict.c \
                        ui_ebook.c \
                        ui_flip.c \
                        ui_grid16kbd.c \
                        ui_linglong.c \
                        ui_linglong_ctrl.c \
                        ui_main_menu.c \
                        ui_main_menu_model.c \
                        ui_settings.c \
                        ui_icon.c \
                        ui_llm.c \
                        ui_musicbox_mp3.c \
                        ui_musicbox.c \
                        ui_ofdm.c \
                        ui_pinyin_ime.c \
                        ui_ripple.c \
                        ui_softkbd.c \
                        ui_water.c \
                        | $(BIN_DIR)
	$(CC) -DNANO_POD_MP135 -DNANO_POD_LUCKFOX -DNANO_UI_SPLIT_EVENT_LOOP $(CCFLAGS) $(filter-out $(ANIMAC_DIR)/am_native_String.c,$(filter %.c,$^)) -o $@ $(LDFLAGS) -ltinyalsa -ldl -lpthread

clean:
	rm -f $(BIN_DIR)/nano_pod_luckfox $(BIN_DIR)/nano_pod_luckfox_320x240
