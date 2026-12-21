# 检测是否是树莓派
IS_RASPBERRY_PI = $(shell cat /proc/cpuinfo 2>/dev/null | grep -i 'raspberry' > /dev/null && echo yes || echo no)

ANIMAC_DIR  := vendor/Animac
ANIMAC_INC  := $(ANIMAC_DIR)
ANIMAC_SRCS := $(wildcard $(ANIMAC_DIR)/*.c)
ANIMAC_SRCS := $(filter-out $(ANIMAC_DIR)/exclude.c, $(wildcard $(ANIMAC_DIR)/*.c))

# 录音机（(native Rec)）的 MP3 压缩内核：Aqua MP3 编码器（vendor/aqua_mp3，
# 从 /home/bd4sur/Aqua 的 aqua-c/src 原样拷贝的**编码端**文件，算法零改动）。
AQUA_SRCS := vendor/aqua_mp3/aqua_encoder.c vendor/aqua_mp3/aqua_huff.c \
             vendor/aqua_mp3/aqua_mdct.c vendor/aqua_mp3/aqua_qloop.c \
             vendor/aqua_mp3/aqua_subband.c vendor/aqua_mp3/aqua_bits.c

# 灵机宿主侧源码：本地库（Gfx/Time/Diag/Touch/Imu，位于 infer/ 而**不在** vendor/Animac 里）
# + 灵机应用程序运行时。任何链接 ui_app.c 的目标都需要它们，缺一个就在链接阶段报未定义符号。
ANIMAC_HOST_SRCS := am_native_Gfx.c am_native_Time.c am_native_Diag.c \
                    am_native_Touch.c am_native_Imu.c \
                    am_native_Key.c am_native_Fs.c am_native_Ui.c am_native_App.c nano_key_events.c \
                    am_native_Chat.c am_native_Raster.c am_native_Glass.c am_native_Music.c am_native_Audio.c \
                    am_native_Rec.c am_native_Net.c $(AQUA_SRCS) \
                    am_native_Flip.c \
                    ui_scheme_app.c

# ui_app.c 直接引用的业务模块（GUI 目标共用；同样缺一个就链接失败）
GUI_MODULE_SRCS := ui_splash.c ui_button.c ui_dict.c ui_ebook.c ui_flip.c \
                   ui_grid16kbd.c ui_linglong.c ui_linglong_ctrl.c ui_main_menu.c ui_main_menu_model.c ui_settings.c ui_icon.c ui_musicbox.c ui_musicbox_mp3.c ui_ofdm.c \
                   ui_ripple.c ui_water.c ofdm_modem.c

# 音频HAL（hal_audio_out_alsa_linux.c / hal_audio_in_alsa_linux.c）依赖 ALSA（libasound2-dev）
# 任务抽象（hal_os_linux.c）依赖 pthread
# AM_NATIVE_MAX_LIBS：上游解释器的宿主本地库数量上限（vendor/Animac 里默认 16，本项目已用满；
# 第 17 个是 am_native_Audio.c）。上游该宏有 #ifndef 保护，属"宿主可覆盖"的构建选项，
# 因此**不改 vendor 源码**，只在编译命令行覆盖。见 am_native_Audio.c 的编译期断言与 VENDOR.md。
# 版本号（YYWW）：当前 ISO 8601 年周。`date +%g%V` = 两位 ISO 周年 + 两位周数
# （第 1 周含 1 月 4 日；跨年周按 ISO 规定归属上/下一年）。构建期可覆盖：
#   make tty LLOS_VERSION=2701
# 注意：构建主机需支持 date 的 %g/%V（GNU coreutils / busybox 新版均可）。
LLOS_VERSION ?= $(shell date +%g%V)
ANIMAC_DEFS = -DAM_NATIVE_MAX_LIBS=32 -DLLOS_VERSION='"$(LLOS_VERSION)"'

ifeq ($(IS_RASPBERRY_PI),yes)
    CCFLAGS = -O3 -march=native -ffast-math -Wall -pthread $(ANIMAC_DEFS) -I$(ANIMAC_INC) -I$(ANIMAC_DIR)
    LDFLAGS = -lm -pthread
else
    CCFLAGS = -O3 -march=native -ffast-math -Wall -fopenmp -pthread $(ANIMAC_DEFS) -I$(ANIMAC_INC) -I$(ANIMAC_DIR)
    LDFLAGS = -lm -fopenmp -pthread
endif

BIN_DIR := bin

all: $(BIN_DIR) pod_lite pod tty cli sort wss web

$(BIN_DIR):
	mkdir -p $@

# Nano-Pod-Lite：带键盘和单色I2C屏幕的电子鹦鹉笼（基于RPI5/CUBIE_A7Z/MARGA）
pod_lite: $(BIN_DIR)/nano_pod_lite
$(BIN_DIR)/nano_pod_lite: $(ANIMAC_SRCS) \
                        $(ANIMAC_HOST_SRCS) \
                        main.c asr.c tts.c hal_power_rpi5.c hal_net_stub.c hal_audio_in_alsa_linux.c hal_ram_linux.c hal_fs_linux.c hal_os_linux.c hal_misc_linux.c hal_display_ssd130x_linux.c hal_imu_linux.c hal_touch_evdev_linux.c hal_key_matrix16_linux.c vsop87c_milli.c ll_core.c ll_astro.c ll_atmo.c ll_cloud.c ll_land.c ll_scene.c ephemeris.c nongli.c flip.c nano_fft.c graphics.c gfx_font_12.c gfx_font_16.c gfx_font_24.c gfx_font_32.c gfx_font_18.c gfx_font_36.c gfx_font_ttf.c font_scale.c ui_softkbd.c pinyin_ime.c ui_pinyin_ime.c ui.c ui_app.c ui_llm.c nano_min.c utils.c tokenizer.c tensor.c infer.c $(GUI_MODULE_SRCS) hal_audio_out_alsa_linux.c | $(BIN_DIR)
	$(CC) -DNANO_POD_LITE_RPI5 $(CCFLAGS) $^ -o $@ $(LDFLAGS) -lasound


# Nano-Pod：带键盘和彩色SPI屏幕的电子鹦鹉笼（基于RPI5/CUBIE_A7Z）
pod: $(BIN_DIR)/nano_pod
$(BIN_DIR)/nano_pod: $(ANIMAC_SRCS) \
                        $(ANIMAC_HOST_SRCS) \
                        main.c \
                        hal_fs_linux.c \
                        hal_ram_linux.c \
                        hal_os_linux.c \
                        hal_net_stub.c \
                        hal_audio_in_alsa_linux.c \
                        hal_audio_out_alsa_linux.c \
                        hal_display_ili9341_linux.c \
                        hal_imu_imu10_linux.c \
                        hal_key_matrix16_linux.c \
                        hal_touch_evdev_linux.c \
                        hal_power_rpi5.c \
                        hal_misc_linux.c \
                        asr.c \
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
                        tts.c \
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
	$(CC) -DNANO_POD_RPI5 $(CCFLAGS) $^ -o $@ $(LDFLAGS) -lasound

# Nano-Pod-PocketTerm35：微雪PocketTerm35掌机（RPI5 + 3.5寸DPI屏640x480 + USB全键盘 + Goodix触屏）
# 与 pod 的差异：framebuffer 显示（FB_UPSCALE=2 满屏）、控制台 stdin 全键盘、evdev 触屏（TOUCH_SCALE=2）、无IMU/UPS
# NANO_UI_SPLIT_EVENT_LOOP：输入生产/消费拆分（生产者线程 1~2ms 采样输入、SPSC 队列、主循环按帧消费），
# 解决玲珑仪/番茄表等重计算场景下串行环每帧才采样一次输入导致的短按丢失、短按误判长按、触屏点按湮灭
# -fopenmp：RPI5 四核并行（Makefile 的 Pi 分支默认不带 openmp，本目标显式启用）：
# 体积云全分辨率逐像素 ray-march、噪声/LUT 生成、infer/tensor 的 matmul 均为按行独立
# 并行（无跨线程归约，数值结果与单线程逐位一致）；线程数可用 OMP_NUM_THREADS 环境变量限制
pod_pt35: $(BIN_DIR)/nano_pod_pt35
$(BIN_DIR)/nano_pod_pt35: $(ANIMAC_SRCS) \
                        $(ANIMAC_HOST_SRCS) \
                        main.c \
                        hal_fs_linux.c \
                        hal_ram_linux.c \
                        hal_os_linux.c \
                        hal_net_stub.c \
                        hal_audio_in_alsa_linux.c \
                        hal_audio_out_alsa_linux.c \
                        hal_display_framebuffer_linux.c \
                        hal_imu_linux.c \
                        hal_key_console_linux.c \
                        hal_touch_evdev_linux.c \
                        hal_power_linux.c \
                        hal_misc_linux.c \
                        asr.c \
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
                        tts.c \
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
	$(CC) -DNANO_POD_POCKETTERM35 -DNANO_UI_SPLIT_EVENT_LOOP -DFB_UPSCALE=2 -DTOUCH_SCALE=2 -fopenmp $(CCFLAGS) $^ -o $@ $(LDFLAGS) -lasound

# Nano-TTY：适用于文字终端图形交互的终端程序
tty: $(BIN_DIR)/nano_tty
$(BIN_DIR)/nano_tty: $(ANIMAC_SRCS) \
                        $(ANIMAC_HOST_SRCS) \
                        main.c \
                        hal_fs_linux.c \
                        hal_ram_linux.c \
                        hal_os_linux.c \
                        hal_net_linux.c \
                        hal_audio_in_alsa_linux.c \
                        hal_audio_out_alsa_linux.c \
                        hal_display_ncurses_linux.c \
                        hal_imu_linux.c \
                        hal_key_ncurses_linux.c \
                        hal_touch_ncurses_linux.c \
                        hal_power_linux.c \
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
	$(CC) -DNANO_TTY $(CCFLAGS) $^ -o $@ $(LDFLAGS) -lncursesw -lasound

# Nano-CLI：适用于文字终端命令交互的终端程序
cli: $(BIN_DIR)/nano_cli
$(BIN_DIR)/nano_cli: main_cli.c hal_ram_linux.c hal_fs_linux.c hal_os_linux.c hal_misc_linux.c utils.c tokenizer.c tensor.c infer.c | $(BIN_DIR)
	$(CC) -DNANO_CLI $(CCFLAGS) $^ -o $@ $(LDFLAGS)

# Nano-Sort：演示如何用LLM解决排序问题（
sort: $(BIN_DIR)/nano_sort
$(BIN_DIR)/nano_sort: main_sort.c hal_ram_linux.c hal_fs_linux.c hal_os_linux.c hal_misc_linux.c utils.c tokenizer.c tensor.c infer.c | $(BIN_DIR)
	$(CC) -DNANO_SORT $(CCFLAGS) $^ -o $@ $(LDFLAGS)

# Nano-Web：C/S 分离架构——服务端渲染 GUI 并经 WebSocket 推流，网页薄客户端远程显示/触屏
# 与 tty 目标的差异仅在外设 HAL：显示/触屏/键盘换为 web 实现（nano_ws_server 极简
# HTTP+WebSocket 服务器，零第三方依赖），音频打桩（无声卡/麦）。客户端页面
# web_remote_client.html 由下方规则嵌入 bin/web_client_html.h（运行时磁盘优先、嵌入兜底）。
# -DNANO_WEB_TLS + -lssl -lcrypto：HTTPS/WSS 支持（浏览器姿态传感器要求安全上下文；
# 同端口协议嗅探双模，无证书时自动回退明文）。去掉二者即回退纯明文构建。
web: $(BIN_DIR)/nano_web
$(BIN_DIR)/web_client_html.h: web_remote_client.html | $(BIN_DIR)
	{ echo 'static const char WEB_CLIENT_HTML[] ='; \
	  sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/^/"/' -e 's/$$/\\n"/' $<; \
	  echo ';'; } > $@

$(BIN_DIR)/nano_web: $(BIN_DIR)/web_client_html.h $(ANIMAC_SRCS) \
                        $(ANIMAC_HOST_SRCS) \
                        main.c \
                        hal_fs_linux.c \
                        hal_ram_linux.c \
                        hal_os_linux.c \
                        hal_net_linux.c \
                        hal_audio_in_web_linux.c \
                        hal_audio_out_web_linux.c \
                        hal_display_web_linux.c \
                        hal_imu_web_linux.c \
                        hal_key_web_linux.c \
                        hal_touch_web_linux.c \
                        hal_power_linux.c \
                        hal_misc_linux.c \
                        nano_ws_server.c \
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
	$(CC) -DNANO_WEB -DNANO_WEB_TLS -I$(BIN_DIR) $(CCFLAGS) $(filter %.c,$^) -o $@ $(LDFLAGS) -lssl -lcrypto

# Nano-WSS：WebSocket服务器
wss: $(BIN_DIR)/nano_wss
$(BIN_DIR)/nano_wss: main_wss.c hal_ram_linux.c hal_fs_linux.c hal_os_linux.c hal_misc_linux.c utils.c tokenizer.c tensor.c infer.c | $(BIN_DIR)
	$(CC) -DNANO_WSS $(CCFLAGS) $^ -o $@ $(LDFLAGS) -lwebsockets


# 仅适用于OpenWrt
install:
	chmod +x $(BIN_DIR)/nano_pod
	cp -pR $(BIN_DIR)/nano_pod /usr/bin/
	grep -qxF "/usr/bin/nano_pod &" /etc/rc.local || sed -i "/^[[:space:]]*exit[[:space:]]0/i /usr/bin/nano_pod &" /etc/rc.local

clean:
	rm -f $(BIN_DIR)/nano_pod_lite
	rm -f $(BIN_DIR)/nano_pod
	rm -f $(BIN_DIR)/nano_tty
	rm -f $(BIN_DIR)/nano_cli
	rm -f $(BIN_DIR)/nano_sort
	rm -f $(BIN_DIR)/nano_wss
	rm -f $(BIN_DIR)/nano_web
	rm -f $(BIN_DIR)/web_client_html.h
