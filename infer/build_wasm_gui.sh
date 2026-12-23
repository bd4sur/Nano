#!/bin/bash
# build_wasm_gui.sh —— Nano-WASM-GUI 构建脚本（Emscripten）
#
# 把 infer/ 的完整 GUI 业务代码编译为浏览器内运行的 WebAssembly：
#   产物：infer/webgui/res/<W>x<H>/{llos_gui.js, llos_gui.wasm}（每次构建全出 5 档逻辑分辨率：
#         320x240 / 480x360 / 480x480 / 640x480 / 960x720）
#         页面文件（index.html / loader.js / store.js / vfs.js）为手写、不分档；
#         资源清单 infer/webgui/manifest.json 也只有一份（与分辨率无关）。
#   运行：cd infer/webgui && python3 ../tools/https_static_server.py 9002 .（或任意静态 HTTP 服务）
#
# 为什么是「一份产物一档分辨率」：SCREEN_WIDTH/HEIGHT 是编译期常量（帧缓冲尺寸、版面
# 常量、字号档位都按它算，见 platform.h 的 NANO_WASM_GUI 块），运行时改不了。所以这里
# 对同一套源码用 -DLLOS_SCREEN_WIDTH/HEIGHT 编 5 次，各自放进 webgui/res/<W>x<H>/；
# webgui/index.html 按 URL ?res= / localStorage 选一档加载（默认 320x240），切换即重载
# 页面（换 wasm 实例）。产物目录名与页面里的预设表必须保持一致。
# 只重建部分档位：WASM_RESOLUTIONS="320x240 960x720" bash build_wasm_gui.sh
#
# 与 build_wasm.sh（LLM-only 的 main_wasm.c/wasi-sdk 路线，产物在 infer/web/）互不相关。
#
# 业务资源【不打进产物】（隐私要求）：不使用 --preload-file，改为运行时从外部 HTTP
# 「挂载」——本脚本把 linglong 资源软链接为 webgui/files 并生成 manifest.json 清单；
# 页面启动时经 fetch 拉取写入 MEMFS（见 webgui/loader.js 与下方第 41 行起的说明）。
# 故 llos_gui.wasm / llos_gui.js 中不含任何业务文件内容与用户文件名
# （审计记录见 doc/AGENTS.md 2026-10-13 条目）。
#
# 工具链：Ubuntu noble deb 解包版 emscripten 3.1.6（安装于 /home/bd4sur/tools/emsdk，
# 含预编译 sysroot 缓存；deb 解包布局 emconfig.py + bin-wrappers/emcc，非标准 emsdk 目录）。
# 目录可用 EMSDK_DIR（兼容旧名 EMSDK_DEB）覆盖；标准 emsdk 仍可经
# EMSDK_PATH=/path/to/emsdk（存在 upstream/emscripten/emcc）优先使用之。

set -e

EMSDK_TOOLS=${EMSDK_DIR:-${EMSDK_DEB:-/home/bd4sur/tools/emsdk}}
if [ -n "${EMSDK_PATH:-}" ] && [ -x "$EMSDK_PATH/upstream/emscripten/emcc" ]; then
    source "$EMSDK_PATH/emsdk_env.sh" >/dev/null
    EMCC="$EMSDK_PATH/upstream/emscripten/emcc"
else
    export EM_CONFIG="$EMSDK_TOOLS/emconfig.py"
    export NODE_PATH="$EMSDK_TOOLS/usr/share/nodejs"
    export LD_LIBRARY_PATH="$EMSDK_TOOLS/usr/lib/llvm-15/lib:$EMSDK_TOOLS/usr/lib/x86_64-linux-gnu"
    export PATH="$EMSDK_TOOLS/bin-wrappers:$EMSDK_TOOLS/usr/bin:$EMSDK_TOOLS/usr/lib/llvm-15/bin:$PATH"
    EMCC="$EMSDK_TOOLS/bin-wrappers/emcc"
fi
if [ ! -x "$EMCC" ]; then
    echo "emcc not found (EMSDK_PATH=${EMSDK_PATH:-} EMSDK_DIR/EMSDK_DEB=$EMSDK_TOOLS)" >&2
    exit 1
fi

cd "$(dirname "$0")"
LINGLONG=/home/bd4sur/linglong
OUT_DIR=webgui

# 业务资源：不打进产物（不用 --preload-file），改为运行时从外部 HTTP「挂载」——
#   本脚本把 linglong 资源软链接进 webgui/files/ 并生成 manifest.json（文件清单+大小+优先级）；
#   页面 JS 启动时逐文件拉入 MEMFS（路径与 PLATFORM_ROOT_DIR 一致）。
#   资源分两类（见 doc/AGENTS.md 2026-11-18（五））：
#     p1 = app/ icon/ wallpaper/（含其下**任意深度**的全部内容，不做例外）：**服务器是
#          唯一来源**——每次页面加载全量重拉、无条件覆盖 MEMFS，并把 IndexedDB 里属于
#          这三处的条目（含墓碑）清空。
#     p2 = 其余一切（ebook/dict/music/llm 模型……**一个不落**，不按文件大小/模型种类
#          挑肥拣瘦）：**不自动拉**——页面状态栏有个「下载资源 <体积>」按钮，用户点了才拉，
#          写入 MEMFS + IndexedDB；两边已有同名文件则静默跳过（不重下、不覆盖）。
#
# 【写入边界】$LINGLONG 里有**两处构建产出**：
#   ① app/（下面整树镜像）；
#   ② icon/<id>.png（由人工维护的 icon/origin/ 高清素材规范化生成，
#      见 tools/normalize_app_icons.py）。
#   其余子目录（wallpaper/ ebook/ dict/ music/ llm/ doc/ data/ …）仍由人工维护；
#   清单是从磁盘读来的（只读），不改动文件。
mkdir -p "$OUT_DIR"
ln -sfn "$LINGLONG" "$OUT_DIR/files"

# 运行时矢量字体（gfx_font_ttf.c 经 hal_fs 读取）：MiSans 子集 TTF（7540 码点，约 1.6MB）。
# Regular / Bold 由 tools/gen_font_subset.py 分别从 tools/fonts/MiSans-{Regular,Bold}.ttf
# 生成（两套必须同版本）；这里只做「拷进资源目录」——生成是显式步骤（字体文件不应由
# 每次构建隐式重算）。同名 family 的 *-Regular/-Bold 在运行时自动配对。
# 可放多个字体（设置页可切换）：tools/fonts/*-subset.ttf 全量同步到 font/
mkdir -p "$LINGLONG/font"
if ls tools/fonts/*-subset.ttf >/dev/null 2>&1; then
    for f in tools/fonts/*-subset.ttf; do
        cp -f "$f" "$LINGLONG/font/$(basename "$f")"
        echo "[font] $(basename "$f") -> $LINGLONG/font/（$(($(stat -c%s "$f") / 1024)) KB）"
    done
else
    echo "[font] 警告：tools/fonts/ 下没有 *-subset.ttf，先用 tools/gen_font_subset.py 生成（否则回落到烧录字模）" >&2
fi

# 同步灵机 App 资源目录（infer/app/ → $LINGLONG/app/）
#
# app/ 是**一个整体**：里面既有 .scm 源码（含 app/lib/ 的库），也有运行时要读的数据
# （hwr/hwr2 的训练权重 txt、llm 的 base64 分块、badapple 帧数据…）。所以这里做一次
# 整树镜像，而不是按子目录分别 rsync/cp。
#
# 【为什么】以前是“scm 走两次 rsync --delete（只认 *.scm），数据走三段 cp（只加不删）”，
# 实测已经出过一次事：app/lib/hwr2/ 的 14 个权重文件漏登记（没有任何一行拷它），
# 从干净资源目录构建出来的 hwr2 App 在浏览器里读不到权重；它现在能跑，只是因为
# 那些文件早先被手工拷过一次，而 rsync 的 --delete 对 exclude 掉的文件是“保护”不是删除
#（默认的 --delete 不删被 exclude 的目的端文件），于是残骸永远留着。
# 整树镜像同时把另一个坑堵上：数据/目录增删不用再到脚本里登记一行（漏登记就静默缺文件）。
#
# --delete：源里删了什么，资源目录就跟着删（宿主 App 列表是扫描资源目录得来的，
# 残留副本会让“已删除”的 App 继续出现在主菜单；数据残骸同理）。副作用是**手工放进
# $LINGLONG/app/ 的东西也会被清掉**——那本来就是这个目录的约定（它是构建产物）。
mkdir -p "$LINGLONG/app"
# 同步是**纯粹的目录镜像**：不做任何生成/转换。app/ 里的每一样东西（含 app/lib/badapple
# 的帧数据、app/lib/llm 的 base64 分块、hwr* 的权重）都是仓库里的普通文件，构建不参与
# 生产它们（2026-11-18 起取消了 badapple.h → frames.txt 那一步）。
rsync -a --delete \
    --exclude='.DS_Store' --exclude='__pycache__/' --exclude='*.pyc' \
    app/ "$LINGLONG/app/" \
    || { echo "未装 rsync，退化为整树拷贝（不会清理已删除文件）"; cp -rf app/. "$LINGLONG/app/"; }

# 高清图标规范化：icon/origin/ 是人工维护的高清素材（源），icon/<id>.png 是
# 构建产物（36x36、透明底、统一圆角）。origin 不存在或为空时跳过。
ICON_ORIGIN="$LINGLONG/icon/origin"
if [ -d "$ICON_ORIGIN" ] && [ -n "$(find "$ICON_ORIGIN" -maxdepth 1 -name '*.png' -print -quit)" ]; then
    echo "[icons] 规范化 $ICON_ORIGIN -> $LINGLONG/icon"
    python3 tools/normalize_app_icons.py --src "$ICON_ORIGIN" --dst "$LINGLONG/icon"
fi

# 资源目录的边界：`$LINGLONG` 里构建产出 = app/ + icon/<id>.png（来自 icon/origin/）；
# 其余子目录（wallpaper/ ebook/ dict/ music/ llm/ doc/ data/ …）一律由人工维护，
# 构建脚本不得去建、去改、去删（见 doc/AGENTS.md 2026-11-18（五））。
python3 - "$LINGLONG" "$OUT_DIR/manifest.json" <<'EOF'
import json, os, sys
root, out = sys.argv[1], sys.argv[2]
# p1 = 这三个目录**递归下去的一切**，不做任何例外（app/lib/badapple、app/lib/llm 同样
#      算 p1：它们在 infer/app/ 里，就跟着 app/ 一起整体同步、一起每次全量刷新）。
#      它们也是**服务器唯一来源**（页面每次加载全量重拉、无条件覆盖 MEMFS，并清空
#      IndexedDB 里属于这三处的条目）。页面靠 p1_dirs 判定“哪些路径归服务器管”。
P1_DIRS = {"app", "icon", "wallpaper", "font"}   # font/ = 运行时矢量字体（启动即需）
SKIP_DIRS = {"data"}   # data 是 App 运行时数据（不入产物）
# 高清图标源图（icon/origin/）只用于生成 36x36 图标，不下发到浏览器：
# 它虽在 icon/ 下，但属于素材而不是运行时图标，且体积远大于成品。
SKIP_REL_DIRS = {"icon/origin"}
# 例外白名单：灵机 App 的**部署配置**（LLM 的 URL/模型/Key 三行）必须让浏览器读到，
# 否则 App 里就得写死默认值（那正是 app/remotechat.scm 要摆脱的东西）。只放这一个
# 文件，data/ 下其它东西（存档 / ilcache …）照旧不进产物。密钥随页面下发属**有意为之**
# 的取舍：不想让它出现在前端就把第 3 行留空，改由反代注入（NANO_API_KEY）。
CONFIG_WHITELIST = {"data/llm.txt"}
# 清单是 llm/ 下的**全量**：构建不对任何具体文件做取舍（大模型也一样——它们只是 p2，
# 用户不点「下载资源」就不会花那份流量）。是否"跑得动"属于运行时/App 的判断
# （如 app/nanochat.scm 的模型表按文件存在性过滤），不是构建该替用户决定的事。
files = []
for dirpath, dirnames, filenames in os.walk(root):
    rel_dir = os.path.relpath(dirpath, root)
    top = rel_dir.split(os.sep)[0]
    if rel_dir in SKIP_REL_DIRS:
        dirnames[:] = []
        continue
    if top in SKIP_DIRS:
        dirnames[:] = []
        # 白名单文件仍要收集（否则 data/ 整棵被跳过）
        for fn in filenames:
            rel = fn if rel_dir == "." else os.path.join(rel_dir, fn)
            if rel in CONFIG_WHITELIST:
                # p1：页面启动即挂载（App 一运行就要读它，不能等用户点「下载资源」）
                files.append({"path": rel, "size": os.path.getsize(os.path.join(dirpath, fn)), "priority": 1})
        continue
    for fn in filenames:
        rel = fn if rel_dir == "." else os.path.join(rel_dir, fn)
        pri = 1 if top in P1_DIRS else 2
        files.append({"path": rel, "size": os.path.getsize(os.path.join(dirpath, fn)), "priority": pri})
files.sort(key=lambda f: (f["priority"], f["path"]))
with open(out, "w") as fp:
    json.dump({"p1_dirs": sorted(P1_DIRS), "files": files}, fp, ensure_ascii=False)
n1 = sum(1 for f in files if f["priority"] == 1)
b1 = sum(f["size"] for f in files if f["priority"] == 1)
bt = sum(f["size"] for f in files)
print(f"manifest: {len(files)} files (p1={n1}/{b1/1048576:.1f}MB，其余 {len(files)-n1}/{(bt-b1)/1048576:.1f}MB 后台挂载)")
EOF

ANIMAC_DIR=vendor/Animac
ANIMAC_SRCS=$(ls $ANIMAC_DIR/*.c | grep -v '/exclude.c$')

# ---------------------------------------------------------------------------
# 代码生成选项（性能专项 A1）
#   -O3 -ffast-math        既有（-ffast-math 含 -fno-math-errno / -freciprocal-math 等）
#   -mnontrapping-fptoint  float→int 用 i32.trunc_sat（单条指令）代替 trapping 转换 +
#                          越界分支：本工程逐像素内核有大量 (int)floorf（噪声三线性采样、
#                          上采样、调色映射），默认模式下 LLVM 要为每次转换生成饱和检查。
#   -mbulk-memory          memcpy/memset → memory.copy / memory.fill（帧缓冲整行拷贝、
#                          清屏、上采样都靠它）。需 2020+ 浏览器。
#   -msimd128              开 SIMD128 自动向量化。**实测默认关**：玲珑仪的三条热点路径
#                          （大气积分、云 ray-march、海面 march/着色）都是分支密集 + 逐像素
#                          标量，LLVM 无法自动向量化；A/B 实测开/关差异在噪声内
#                          （m0+海洋 38.44 vs 38.67 fps、体积云 10.19 vs 10.13 fps），
#                          而产物大 100KB 且要求 2021+ 浏览器。手写 SIMD 内核时再打开。
#   -flto                  全程序优化（跨翻译单元内联，如 cloud ↔ celestial ↔ graphics）
# 可用环境变量覆盖做基准：WASM_SIMD=1 WASM_LTO=0 ./build_wasm_gui.sh
# ---------------------------------------------------------------------------
WASM_SIMD=${WASM_SIMD:-0}
WASM_LTO=${WASM_LTO:-1}
WASM_OPT="-O3 -ffast-math -mnontrapping-fptoint -mbulk-memory"
if [ "$WASM_SIMD" = "1" ]; then WASM_OPT="$WASM_OPT -msimd128"; fi
if [ "$WASM_LTO" = "1" ]; then WASM_OPT="$WASM_OPT -flto"; fi

# 版本号（YYWW）：当前 ISO 8601 年周。可用 LLOS_VERSION=2701 ./build_wasm_gui.sh 覆盖。
LLOS_VERSION=${LLOS_VERSION:-$(date +%g%V)}

# -DAM_NATIVE_MAX_LIBS=32：宿主本地库数量上限（默认 16 已用满，第 17 个是 am_native_Audio.c）
# 字体相关编译开关：
#   -DLLOS_FONT_BAKED=1     编入「预置字库」（12px/16px 等宽烧录字模，约 1.5MB）：
#                           它是兜底字体，也是 320x240 基本分辨率下的标准字体
#   -DLLOS_ALPHA_BIG_FONTS=0 不编入 18/24/32/36px 烧录字模（约 8.2MB）——
#                           这些字号由矢量字体按需栅格化，无需烧录
# 想完全不要内置字模（纯矢量、无兜底）：LLOS_FONT_BAKED=0 ./build_wasm_gui.sh
WASM_FONT_FLAGS="-DLLOS_FONT_BAKED=${LLOS_FONT_BAKED:-1} -DLLOS_ALPHA_BIG_FONTS=${LLOS_ALPHA_BIG_FONTS:-0}"
# 单档逻辑分辨率的编译（$1 = "<W>x<H>"，如 480x360）。
# 各档之间的差异**只有** -DLLOS_SCREEN_WIDTH/HEIGHT 与输出目录：源码、优化选项、
# 字体开关、导出符号全部一致，保证「换档」只换版面，不换行为。
build_one() {
    RES=$1
    W=${RES%x*}
    H=${RES#*x}
    DIR="$OUT_DIR/res/$RES"
    mkdir -p "$DIR"
    echo "[build] 逻辑分辨率 ${W}x${H} → $DIR/llos_gui.{js,wasm}"
"$EMCC" $WASM_OPT $WASM_FONT_FLAGS -DNANO_WASM_GUI -DAM_NATIVE_MAX_LIBS=32 -DLLOS_VERSION="\"$LLOS_VERSION\"" \
    -DLLOS_SCREEN_WIDTH=$W -DLLOS_SCREEN_HEIGHT=$H \
    -I. -I$ANIMAC_DIR \
    $ANIMAC_SRCS \
    main_wasm_gui.c \
    hal_fs_linux.c \
    hal_fs_persist_wasm.c \
    nano_key_events.c \
    hal_net_wasm.c \
    hal_ram_wasm.c \
    hal_os_wasm.c \
    hal_audio_in_wasm.c \
    hal_audio_out_wasm.c \
    hal_display_wasm.c \
    hal_imu_wasm.c \
    hal_key_wasm.c \
    hal_touch_wasm.c \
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
    am_native_Gfx.c \
    am_native_Time.c \
    am_native_Diag.c \
    am_native_Touch.c \
    am_native_Imu.c \
    am_native_Key.c \
    am_native_Fs.c \
    am_native_Ui.c \
    am_native_App.c \
    am_native_Chat.c \
    am_native_Raster.c \
    am_native_Glass.c \
    am_native_Music.c \
    am_native_Audio.c \
    am_native_Rec.c \
    am_native_Net.c \
    am_native_Flip.c \
    vendor/aqua_mp3/aqua_encoder.c \
    vendor/aqua_mp3/aqua_huff.c \
    vendor/aqua_mp3/aqua_mdct.c \
    vendor/aqua_mp3/aqua_qloop.c \
    vendor/aqua_mp3/aqua_subband.c \
    vendor/aqua_mp3/aqua_bits.c \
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
    ui_scheme_app.c \
    -o "$DIR/llos_gui.js" \
    -s WASM=1 \
    -s ALLOW_MEMORY_GROWTH=1 \
    -s INITIAL_MEMORY=402653184 \
    -s FILESYSTEM=1 \
    -s FORCE_FILESYSTEM=1 \
    -s EXIT_RUNTIME=0 \
    -s EXPORTED_RUNTIME_METHODS=ccall,cwrap,HEAPU8,FS,callMain \
    -s EXPORTED_FUNCTIONS=_main,_wasm_gui_get_fb_rgba,_wasm_gui_get_fb_epoch,_wasm_gui_get_fb_width,_wasm_gui_get_fb_height,_wasm_gui_on_touch,_wasm_gui_on_key,_wasm_gui_on_key_event,_wasm_gui_on_orientation,_wasm_gui_input_tick,_wasm_gui_get_state

    ls -lh "$DIR"/llos_gui.js "$DIR"/llos_gui.wasm | awk '{print "  ", $5, $9}'
}

# 5 档逻辑分辨率全建（可用 WASM_RESOLUTIONS="320x240 960x720" 只重建子集）；
# 顺序与 webgui/index.html 的 RES_PRESETS 一致：第一档是页面默认档。
RESOLUTIONS=${WASM_RESOLUTIONS:-"320x240 480x360 480x480 640x480 960x720"}
echo "逻辑分辨率档位：$RESOLUTIONS"
for RES in $RESOLUTIONS; do
    build_one "$RES"
done

echo "built: $OUT_DIR/res/<W>x<H>/llos_gui.js / llos_gui.wasm（资源外置：$OUT_DIR/files → $LINGLONG）"
du -sh "$OUT_DIR"/res/* 2>/dev/null
ls -lh "$OUT_DIR"/manifest.json | awk '{print "  ", $5, $9}'
