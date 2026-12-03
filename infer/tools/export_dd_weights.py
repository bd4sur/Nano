#!/usr/bin/env python3
# ============================================================================
# export_dd_weights.py —— 把 digit-diffusion 的 manifest_v1.json 导出为
# 「灵机 App · 去噪生成」（infer/app/denoise.scm）用的**纯文本**权重文件
#
# 输入：训练工程的 manifest（format=f16，含 arch 拓扑 + entries + alpha_bar）
#   32×32 版：pi_ctx/202612X1/digit-diffusion/build/manifest_v1.json
#             （arch.ch=[16,32,64,96]、每级 2 个 block、mid 2 个、59.1M MAC/步）
#   16×16 版：pi_ctx/202612X1/digit-diffusion-16/build/manifest_v1.json
#             （arch.levels=[[16,1],[32,2],[72,1]]、mid 1 个、10.1M MAC/步）
# 输出：infer/app/lib/dd/weights.txt（灵机侧用 (native Fs) 分块读入并解析）
#
# 为什么是「逐通道 int8 量化 + 十进制文本」：
#   · 全部算法必须在 Scheme 层实现，权重只能以**数据**形式存放并读入。灵机的
#     (Fs.read) 上限 128KB、(Fs.read_range) 每次 64KB 且按 UTF-8 解码文本，
#     因此权重必须是文本；1,263,105 个权重若写 fp32 小数（~10 字符）要 12MB，
#     逐通道 int8 只要 ~5MB（加载后再乘回 float，内层循环看到的是 float 列表）。
#   · 量化口径：ndim>=2 的张量按**第 0 维（输出通道）**做对称 int8
#     （scale[c] = max|w[c,:]|/127，q = round(w/scale) ∈ [-127,127]），
#     ndim==1 的小张量（bias / GroupNorm 的 w,b）保持 fp32 十进制不动。
#     实测（tools/dd_quant_test.js）int8 逐通道量化后 0/3/5/7/9 五个类别的生成
#     质量与不量化看不出差别，而文件减半、加载解析也更快。
#   · 与 (native Chat)/(native Music) 的大模型不同：这里**没有 C 侧解码器**，
#     文件格式刻意保持"词法流"（空白分隔的 token），Scheme 侧的解析器只有几十行。
#
# 文件格式（纯空白分隔的 token 流，行结构只为可读性）：
#   DDW3
#   ntensors 99
#   arch 16 16 1000 8 3 128 64 10     ; H W T groups nlevels cemb temb nclass
#   levels 3                          ; 每级一行 <通道数> <ResBlock 个数>
#   16 1
#   32 2
#   72 1
#   mid 1                             ; 中间层 ResBlock 个数
#   macs 10088448                     ; 单步前向的乘加数（进度条的 100% 基准）
#   alpha 1000
#   <ᾱ 的 1000 个值>
#   T <名字> <个数> q8 <通道数>   →   <通道数 个 scale> + <个数 个 int8>
#   T <名字> <个数> f32 0        →   <个数 个 fp32 小数>
#   ...（按 manifest 顺序，跳过 clf.*：本 App 不做分类验证）
#
#   网络拓扑**以文件头为准**（灵机侧 dd.scm 按 levels/mid 循环建图）：
#   编码器第 l 级 = arch 的第 l 行，级间用 `net.ds<l>.conv`（3×3 stride2）下采样；
#   中间层是 `net.mid.<b>.*`；解码器第 l 级是 `net.u<l>.proj` + `net.u<l>.block.*`
#   （2× 上采样 + 与同层 skip 拼接 + 1×1 投影 + ResBlock）。
#
# 用法：
#   python3 tools/export_dd_weights.py \
#       /home/bd4sur/pi_ctx/202612X1/digit-diffusion/build/manifest_v1.json \
#       app/lib/dd/weights.txt
# ============================================================================

import base64
import json
import os
import struct
import sys

SKIP_PREFIX = ("clf.",)   # 演示页的分类器（反向验证用），本 App 不做分类


def f16_to_f32(u):
    s = (u & 0x8000) << 16
    e = (u >> 10) & 0x1F
    m = u & 0x3FF
    if e == 0:
        v = m * 5.9604644775390625e-08
        return -v if s else v
    if e == 31:
        v = float("nan") if m else float("inf")
        return -v if s else v
    bits = s | ((e - 15 + 127) << 23) | (m << 13)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def fmt(v):
    """最短可回读的十进制表示（保证解析后与 fp32 值一致到 7 位有效数字）"""
    if v == int(v) and abs(v) < 1e7:
        return str(int(v))
    return f"{v:.7g}"


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    manifest_path, out_path = sys.argv[1], sys.argv[2]
    with open(manifest_path, "r", encoding="utf-8") as fp:
        man = json.load(fp)
    if man.get("format") != "f16":
        print(f"只支持 format=f16 的 manifest（现在是 {man.get('format')}）")
        return 1

    blob = base64.b64decode(man["weights_b64"])
    u16 = memoryview(blob).cast("H")
    arch = man["arch"]
    # 拓扑：新版 manifest 用 arch.levels=[[ch, blocks], ...] + arch.mid_blocks；
    # 旧版（32×32）只有 arch.ch → 按"每级 2 个 block、mid 2 个"还原
    if "levels" in arch:
        levels = [[int(c), int(b)] for c, b in arch["levels"]]
        mid_blocks = int(arch.get("mid_blocks", 1))
    else:
        levels = [[int(c), 2] for c in arch["ch"]]
        mid_blocks = 2
    entries = [e for e in man["entries"] if not e["name"].startswith(SKIP_PREFIX)]

    lines = []
    lines.append("DDW3")
    lines.append(f"ntensors {len(entries)}")
    lines.append("arch %d %d %d %d %d %d %d %d" % (
        arch["H"], arch["W"], arch["T"], arch["groups"], len(levels),
        arch["cemb"], arch["temb"], arch["nclass"]))
    lines.append(f"levels {len(levels)}")
    for c, b in levels:
        lines.append(f"{c} {b}")
    lines.append(f"mid {mid_blocks}")
    lines.append(f"macs {arch.get('macs_per_step', 0)}")
    lines.append(f"alpha {arch['T']}")
    lines.append(" ".join(fmt(float(x)) for x in man["alpha_bar"]))

    n_q8 = n_f32 = w_q8 = w_f32 = 0
    for e in entries:
        name = e["name"]
        shape = list(e["shape"])
        n = 1
        for d in shape:
            n *= d
        off = int(e["offset"])
        vals = [f16_to_f32(u16[off + i]) for i in range(n)]
        if len(shape) >= 2:
            c0 = shape[0]
            inner = n // c0
            scales = []
            qs = []
            for c in range(c0):
                m = max(abs(v) for v in vals[c * inner:(c + 1) * inner])
                s = (m / 127.0) if m > 0 else 0.0
                scales.append(s)
                if s == 0:
                    qs.extend([0] * inner)
                else:
                    for i in range(inner):
                        q = int(round(vals[c * inner + i] / s))
                        q = -127 if q < -127 else (127 if q > 127 else q)
                        qs.append(q)
            lines.append(f"T {name} {n} q8 {c0}")
            lines.append(" ".join(fmt(s) for s in scales))
            lines.append(" ".join(str(q) for q in qs))
            n_q8 += 1
            w_q8 += n
        else:
            lines.append(f"T {name} {n} f32 0")
            lines.append(" ".join(fmt(v) for v in vals))
            n_f32 += 1
            w_f32 += n

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="ascii") as fp:
        fp.write("\n".join(lines))
        fp.write("\n")
    size = os.path.getsize(out_path)
    print(f"导出 {len(entries)} 个张量（q8 {n_q8} 个 / {w_q8} 权重，f32 {n_f32} 个 / {w_f32} 权重）")
    print(f"  → {out_path}  {size} 字节（{size / 1048576:.2f} MB，alpha_bar {len(man['alpha_bar'])} 项）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
