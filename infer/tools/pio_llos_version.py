# =============================================================================
# PlatformIO pre-script：向编译命令注入 LLOS_VERSION（ISO 8601 年周，YYWW）
#
# 其余构建入口（infer/Makefile、luckfox.mk、mp135.mk、build_wasm_gui.sh、
# mp135_deploy.sh、android 的 gradle）都在构建期计算同一个值；
# PlatformIO 的 build_flags 不执行 shell，故用 pre-script 追加编译宏。
#
# 定义（ISO 8601）：周一起算；第 1 周 = 含 1 月 4 日（等价于含首个星期四）的那一周。
# 两位年号用 **ISO 周年**，故 1 月 1~3 日可能属上一年第 52/53 周（如 2653），
# 12 月末也可能已属下一年第 1 周（如 2701）。
#
# 覆盖：export LLOS_VERSION=2701 后 pio run ...
# =============================================================================
import datetime
import os

Import("env")


def iso_yyww():
    iso_year, iso_week, _ = datetime.date.today().isocalendar()
    return "%02d%02d" % (iso_year % 100, iso_week)


version = os.environ.get("LLOS_VERSION") or iso_yyww()
# 反斜杠转义的引号经 PlatformIO/SCons 处理后，命令行上留下 -DLLOS_VERSION="2650"
env.Append(BUILD_FLAGS=['-DLLOS_VERSION=\\"%s\\"' % version])
print("LLOS_VERSION = %s" % version)
