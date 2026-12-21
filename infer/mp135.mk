# make -f mp135.mk pod -j16

BUILDROOT_HOST = /home/bd4sur/mp135/CoreMP135_buildroot/output/host
SYSROOT = $(BUILDROOT_HOST)/arm-buildroot-linux-gnueabihf/sysroot

CROSS_COMPILE ?= arm-buildroot-linux-gnueabihf-
CC      = $(BUILDROOT_HOST)/bin/$(CROSS_COMPILE)gcc
CXX     = $(BUILDROOT_HOST)/bin/$(CROSS_COMPILE)g++
AR      = $(BUILDROOT_HOST)/bin/$(CROSS_COMPILE)ar
STRIP   = $(BUILDROOT_HOST)/bin/$(CROSS_COMPILE)strip

ANIMAC_DIR  := vendor/Animac
ANIMAC_INC  := $(ANIMAC_DIR)
ANIMAC_SRCS := $(filter-out $(ANIMAC_DIR)/exclude.c, $(wildcard $(ANIMAC_DIR)/*.c))
# 录音机（(native Rec)）的 MP3 压缩内核：Aqua MP3 编码器（vendor/aqua_mp3，
# 从 /home/bd4sur/Aqua 的 aqua-c/src 原样拷贝的**编码端**文件，算法零改动）。
AQUA_SRCS := vendor/aqua_mp3/aqua_encoder.c vendor/aqua_mp3/aqua_huff.c \
             vendor/aqua_mp3/aqua_mdct.c vendor/aqua_mp3/aqua_qloop.c \
             vendor/aqua_mp3/aqua_subband.c vendor/aqua_mp3/aqua_bits.c

# 灵机宿主侧源码：本地库（Gfx/Time/Diag/Touch/Imu，位于 infer/ 而**不在** vendor/Animac 里）
# + 灵机应用程序运行时。任何链接 ui_app.c 的目标都需要它们，缺一个就链接失败。
ANIMAC_HOST_SRCS := am_native_Gfx.c am_native_Time.c am_native_Diag.c \
                    am_native_Touch.c am_native_Imu.c \
                    am_native_Key.c am_native_Fs.c am_native_Ui.c am_native_App.c nano_key_events.c \
                    am_native_Chat.c am_native_Raster.c am_native_Glass.c am_native_Music.c am_native_Audio.c \
                    am_native_Rec.c am_native_Net.c $(AQUA_SRCS) \
                    am_native_Flip.c \
                    ui_scheme_app.c

# -DAM_NATIVE_MAX_LIBS=32：宿主本地库数量上限（默认 16 已用满，第 17 个是 am_native_Audio.c；
# 上游该宏有 #ifndef 保护，属构建期可覆盖项，故不改 vendor 源码）——见 am_native_Audio.c 断言
# 版本号（YYWW）：当前 ISO 8601 年周（与 infer/Makefile 同一定义）；可 make ... LLOS_VERSION=2701 覆盖。
LLOS_VERSION ?= $(shell date +%g%V)
CCFLAGS = -I$(SYSROOT)/usr/include --sysroot=$(SYSROOT) -O3 -ffast-math -Wall -DAM_NATIVE_MAX_LIBS=32 -DLLOS_VERSION='"$(LLOS_VERSION)"' -I$(ANIMAC_INC) -I$(ANIMAC_DIR)
LDFLAGS = -L$(SYSROOT)/usr/lib --sysroot=$(SYSROOT) -lm

BIN_DIR := bin

all: $(BIN_DIR) pod tty cli sort wss

$(BIN_DIR):
	mkdir -p $@

# Nano-Pod：带键盘和彩色SPI屏幕的电子鹦鹉笼（基于CoreMP135），含触屏（hal_touch_evdev_linux.c）
pod: $(BIN_DIR)/nano_pod
$(BIN_DIR)/nano_pod: $(ANIMAC_SRCS) \
                        $(ANIMAC_HOST_SRCS) \
                        main.c \
                        hal_fs_linux.c \
                        hal_ram_linux.c \
                        hal_os_linux.c \
                        hal_net_stub.c \
                        hal_audio_in_mp135.c \
                        hal_audio_out_mp135.c \
                        hal_display_ili9342c_linux.c \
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
	$(CC) -DNANO_POD_MP135 $(CCFLAGS) $^ -o $@ $(LDFLAGS) -ltinyalsa -ldl

# Nano-TTY：适用于文字终端图形交互的终端程序
tty: $(BIN_DIR)/nano_tty
$(BIN_DIR)/nano_tty: $(ANIMAC_SRCS) \
                        $(ANIMAC_HOST_SRCS) \
                        main.c \
                        hal_audio_out_alsa_linux.c \
                        hal_imu_linux.c \
                        hal_audio_in_alsa_linux.c \
                        hal_ram_linux.c \
                        hal_fs_linux.c \
                        hal_os_linux.c \
                        hal_net_stub.c \
                        hal_misc_linux.c \
                        hal_display_ncurses_linux.c \
                        hal_touch_evdev_linux.c \
                        hal_key_ncurses_linux.c \
                        vsop87c_milli.c \
                        ll_core.c \
                        ll_astro.c \
                        ll_atmo.c \
                        ll_cloud.c \
                        ll_land.c \
                        ll_scene.c \
                        ephemeris.c \
                        nongli.c \
                        flip.c \
                        nano_fft.c \
                        nano_min.c \
                        ofdm_modem.c \
                        graphics.c \
                        gfx_font_12.c \
                        gfx_font_16.c \
                        gfx_font_24.c \
                        gfx_font_32.c \
                        gfx_font_18.c \
                        gfx_font_36.c \
                        gfx_font_ttf.c \
                        font_scale.c \
                        pinyin_ime.c \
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
                        utils.c \
                        tokenizer.c \
                        tensor.c \
                        infer.c | $(BIN_DIR)
	$(CC) -DNANO_TTY $(CCFLAGS) $^ -o $@ $(LDFLAGS) -lncursesw -lasound

# Nano-CLI：适用于文字终端命令交互的终端程序
cli: $(BIN_DIR)/nano_cli
$(BIN_DIR)/nano_cli: main_cli.c hal_ram_linux.c hal_fs_linux.c hal_os_linux.c hal_misc_linux.c utils.c tokenizer.c tensor.c infer.c | $(BIN_DIR)
	$(CC) -DNANO_CLI $(CCFLAGS) $^ -o $@ $(LDFLAGS)

# Nano-Sort：演示如何用LLM解决排序问题（
sort: $(BIN_DIR)/nano_sort
$(BIN_DIR)/nano_sort: main_sort.c hal_ram_linux.c hal_fs_linux.c hal_os_linux.c hal_misc_linux.c utils.c tokenizer.c tensor.c infer.c | $(BIN_DIR)
	$(CC) -DNANO_SORT $(CCFLAGS) $^ -o $@ $(LDFLAGS)

# Nano-WSS：WebSocket服务器
wss: $(BIN_DIR)/nano_wss
$(BIN_DIR)/nano_wss: main_wss.c hal_ram_linux.c hal_fs_linux.c hal_os_linux.c hal_misc_linux.c utils.c tokenizer.c tensor.c infer.c | $(BIN_DIR)
	$(CC) -DNANO_WSS $(CCFLAGS) $^ -o $@ $(LDFLAGS) -lwebsockets


clean:
	rm -f $(BIN_DIR)/nano_pod
	rm -f $(BIN_DIR)/nano_tty
	rm -f $(BIN_DIR)/nano_cli
	rm -f $(BIN_DIR)/nano_sort
	rm -f $(BIN_DIR)/nano_wss
