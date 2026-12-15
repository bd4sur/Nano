#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_mtower_assets.py —— 生成「魔塔 v1.12」灵机 App 的素材与关卡数据

素材与关卡数据的来源是开源项目 https://github.com/gdut-yy/MagicTower （Java 仿制版
魔塔 v1.12）。本脚本**离线**做三件事，产物全部落在仓库里（运行时不依赖上游仓库）：

  1) 贴图：把上游 res/map0/*.png、res/map1/*.png（72x72，两帧动画）缩放为
     TILE x TILE（默认 20）的 RGB PNG，按**地图里的图块 id** 命名，
     输出 infer/app/mt/t0/<id>.png、t1/<id>.png。
     两帧都留：上游的火焰/星光/怪物都有两帧摆动（见 map0/map1 的差集），
     App 以 500ms 交替引用 t0/t1（与原版 Swing 的 Timer 同节奏）。
     ImageData.java 里的别名 id（115→15、119/129→0、301/302→13、303/304→14、
     305→5）在这里**落成真实文件**，于是 Scheme 侧不需要任何别名表。
  2) 玩家：res/player/{down,left,right,up}.png（72x72 RGBA）→ app/mt/p{0..3}.png
     （20x20 RGBA，保留透明通道；**RGB 已预先叠在地面贴图 t0/0.png 上**，见 gen_player 的
     说明。App 用 (Gfx.draw_image) 把它和图块一样缩放到整格——任意分辨率下玩家都填满
     一格；draw_sprite（按原始尺寸画）同样可用）。
  3) 关卡数据：解析上游 src/com/mymt/data/MapData.java 的 LvMap / initPos / finPos，
     生成 infer/app/lib/mtower_maps.scm（27 层 × 121 格，行优先展平）。
     只做数据搬运与展平，不做任何取舍：楼层编号、上下楼梯落点与上游一致。
  4) 应用图标：玩家立绘 res/player/down.png → app/mt/icon36.png（36x36 RGBA，
     主菜单格子的图标尺寸），并可直接安装到业务资源根 icon/mtower.png。

用法（需 Pillow）：
    python3 tools/gen_mtower_assets.py --src /path/to/MagicTower
    python3 tools/gen_mtower_assets.py --src /path/to/MagicTower --install-icon \
            --linglong /home/bd4sur/linglong

依赖：Pillow（PIL）。产物是普通 PNG/文本，已入库；只有**想改贴图尺寸/换素材**时
才需要重新跑本脚本。
"""

import argparse
import os
import re
import sys

# 图块 id → 上游图片文件名（ImageData.java 的别名表；没登记的 id 用同名文件）
ALIAS = {
    115: 15,
    119: 0,
    129: 0,
    301: 13,
    302: 13,
    303: 14,
    304: 14,
    305: 5,
}

# 玩家朝向（与原版 PlayerBean 的 toward 语义一致：0 下 1 左 2 右 3 上）
PLAYER_SRC = ["down.png", "left.png", "right.png", "up.png"]

ICON_SRC = ("player", "down.png")  # 图标取玩家朝下的立绘（RGBA，透明背景）


def strip_java_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def parse_mapdata(path):
    src = strip_java_comments(open(path, encoding="utf-8").read())

    def parse_pairs(name, count):
        i = src.index(name)
        i = src.index("{", i)
        depth = 0
        j = i
        while True:
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        body = src[i + 1:j]
        pairs = []
        for m in re.finditer(r"\{([^{}]*)\}", body):
            nums = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
            # 上游 finPos 的最后一项是 `{}`（尚未使用的地下/隐藏层），保留为空表
            pairs.append((nums[0], nums[1]) if len(nums) == 2 else None)
        assert len(pairs) == count, (name, len(pairs))
        return pairs

    init_pos = parse_pairs("initPos", 24)
    fin_pos = parse_pairs("finPos", 24)

    # LvMap：{ { {11 数} x11 } x N }，按出现顺序收集所有 11 数的行
    i = src.index("LvMap = new short")
    i = src.index("{", i)
    depth = 0
    j = i
    while True:
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    body = src[i + 1:j]
    rows = []
    for m in re.finditer(r"\{([^{}]*)\}", body):
        nums = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
        if len(nums) == 11:
            rows.append(nums)
    assert len(rows) % 11 == 0, len(rows)
    floors = [rows[k * 11:(k + 1) * 11] for k in range(len(rows) // 11)]
    return floors, init_pos, fin_pos


def emit_maps_scm(floors, init_pos, fin_pos, out_path):
    lines = []
    lines.append("; 由 tools/gen_mtower_assets.py 从 MagicTower（gdut-yy/MagicTower）"
                 "的 MapData.java 生成，请勿手工编辑。")
    lines.append("; 每层 11x11 格、行优先展平为 121 个数字；楼层顺序与上游 LvMap 相同"
                 "（0..25 为各层，26 为地下层）。")
    lines.append("; 图块 id 的语义见 app/mtower.scm 文件头的对照表。")
    lines.append("")
    lines.append(";; 各层图块（每层 121 个）")
    lines.append("(define MAPS")
    lines.append("  '(")
    for k, fl in enumerate(floors):
        flat = [x for row in fl for x in row]
        assert len(flat) == 121, (k, len(flat))
        chunks = [" ".join(str(v) for v in flat[i:i + 20]) for i in range(0, len(flat), 20)]
        lines.append("    ; 第 %d 层" % k)
        lines.append("    (" + "\n     ".join(chunks) + ")")
    lines.append("  ))")
    lines.append("")
    lines.append(";; 上楼落点（进入第 N 层时玩家站在 initPos[N]）")
    lines.append("(define INITPOS '(" + " ".join("(%d %d)" % p for p in init_pos) + "))")
    lines.append("")
    lines.append(";; 下楼落点（回到第 N 层时玩家站在 finPos[N]）")
    lines.append("(define FINPOS '(" + " ".join(
        ("(%d %d)" % p) if p else "()" for p in fin_pos) + "))")
    lines.append("")
    lines.append("(define N_FLOORS %d)" % len(floors))
    lines.append("")
    open(out_path, "w", encoding="utf-8").write("\n".join(lines))
    return len(floors)


def gen_tiles(src_res, out_root, tile):
    from PIL import Image
    out0 = os.path.join(out_root, "t0")
    out1 = os.path.join(out_root, "t1")
    os.makedirs(out0, exist_ok=True)
    os.makedirs(out1, exist_ok=True)
    ids = sorted(os.listdir(os.path.join(src_res, "map0")))
    ids = [int(f[:-4]) for f in ids if f.endswith(".png") and f[:-4].isdigit()]
    # 别名 id（ImageData.java 里复用同一张图的编号，例如 115→15、301→13）也要落成
    # 独立文件：Scheme 侧按地图里的 id 直接取路径，就不需要任何别名表。
    ids = sorted(set(ids) | set(ALIAS.keys()))
    n = 0
    for tid in ids:
        alias = ALIAS.get(tid, tid)
        for sub, out in (("map0", out0), ("map1", out1)):
            sp = os.path.join(src_res, sub, "%d.png" % alias)
            if not os.path.exists(sp):
                print("  跳过缺失的贴图：%s" % sp)
                continue
            im = Image.open(sp).convert("RGB").resize((tile, tile), Image.LANCZOS)
            im.save(os.path.join(out, "%d.png" % tid), optimize=True)
        n += 1
    return n


def gen_player(src_res, out_root, tile):
    """玩家四向精灵：

    产物是**已经叠在地面贴图上**的 20x20 RGBA（保留原来的 alpha 通道）。
    为什么这么干：灵机 App 要适配任意分辨率，玩家精灵必须跟图块一起缩放到
    「每格 TILE 像素」，而 (Gfx.draw_sprite) 只能按**原始尺寸**画（没有缩放版接口）。
    走 (Gfx.draw_image)（缩放到目标矩形，但丢弃 alpha）时，alpha=0 的像素会按
    它们存的 RGB 画出来（导出的 PNG 里是黑）。所以这里把「透明像素」预先填成
    它脚下的地面贴图（t0/0.png，也是 App 里玩家实际站的那几格 0/119/129 的图），
    这样：
      · draw_image 缩放到整格 → 与图块同尺度、透明边界不显黑；
      · 保留的 alpha 通道还能让 draw_sprite 按原尺寸混合绘制（两种用法都对）。
    """
    from PIL import Image
    ground = Image.open(os.path.join(out_root, "t0", "0.png")).convert("RGBA")
    if ground.size != (tile, tile):
        ground = ground.resize((tile, tile), Image.LANCZOS)
    n = 0
    for i, fn in enumerate(PLAYER_SRC):
        sp = os.path.join(src_res, "player", fn)
        im = Image.open(sp).convert("RGBA").resize((tile, tile), Image.LANCZOS)
        comp = Image.alpha_composite(ground, im).convert("RGB")
        out = Image.merge("RGBA", (comp.getchannel("R"), comp.getchannel("G"),
                                  comp.getchannel("B"), im.getchannel("A")))
        out.save(os.path.join(out_root, "p%d.png" % i), optimize=True)
        n += 1
    return n


def gen_icon(src_res, out_root):
    from PIL import Image
    sp = os.path.join(src_res, ICON_SRC[0], ICON_SRC[1])
    im = Image.open(sp).convert("RGBA").resize((36, 36), Image.LANCZOS)
    out = os.path.join(out_root, "icon36.png")
    im.save(out, optimize=True)
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    infer = os.path.dirname(here)
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.environ.get("MT_SRC", "/tmp/MagicTower"),
                    help="上游 MagicTower 仓库根目录")
    ap.add_argument("--tile", type=int, default=20, help="贴图边长（像素，默认 20）")
    ap.add_argument("--app", default=os.path.join(infer, "app"),
                    help="灵机 App 源码目录（生成物落在 <app>/mt 与 <app>/lib）")
    ap.add_argument("--install-icon", action="store_true",
                    help="把图标安装为业务资源根下的 icon/mtower.png（主菜单用）")
    ap.add_argument("--linglong", default="/home/bd4sur/linglong",
                    help="业务资源根（--install-icon 时用）")
    args = ap.parse_args()

    res = os.path.join(args.src, "res")
    mapdata = os.path.join(args.src, "src", "com", "mymt", "data", "MapData.java")
    if not os.path.exists(mapdata):
        sys.exit("找不到上游 MapData.java：%s（用 --src 指定仓库根目录）" % mapdata)

    out_root = os.path.join(args.app, "mt")
    os.makedirs(out_root, exist_ok=True)

    floors, init_pos, fin_pos = parse_mapdata(mapdata)
    print("关卡：%d 层" % len(floors))
    paint_ids = sorted({v for fl in floors for row in fl for v in row})
    print("地图用到的图块 id：%d 种" % len(paint_ids))

    n = gen_tiles(res, out_root, args.tile)
    print("贴图：%d 个 id × 2 帧 → %s/t{0,1}/" % (n, out_root))
    print("玩家：%d 张 → %s/p{0..3}.png" % (gen_player(res, out_root, args.tile), out_root))

    scm = os.path.join(args.app, "lib", "mtower_maps.scm")
    os.makedirs(os.path.dirname(scm), exist_ok=True)
    emit_maps_scm(floors, init_pos, fin_pos, scm)
    print("关卡数据：%s" % scm)

    icon = gen_icon(res, out_root)
    print("图标源：%s" % icon)
    if args.install_icon:
        dst_dir = os.path.join(args.linglong, "icon")
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, "mtower.png")
        from PIL import Image
        Image.open(icon).save(dst, optimize=True)
        print("图标已安装：%s" % dst)


if __name__ == "__main__":
    main()
