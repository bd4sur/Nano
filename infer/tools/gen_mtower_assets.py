#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_mtower_assets.py —— 生成「魔塔 v1.12」灵机 App 的素材与关卡数据

素材与关卡数据的来源是开源项目 https://github.com/gdut-yy/MagicTower （Java 仿制版
魔塔 v1.12）。本脚本**离线**做四件事，产物全部落在仓库里（运行时不依赖上游仓库）：

  1) 贴图图集：把上游 res/map0/*.png、res/map1/*.png（72x72，两帧动画）缩放为
     TILE x TILE（默认 20）的 RGB 图块，拼进**一张**图集 infer/app/mt/tiles.png：
     上半区为 frame 0（map0），下半区为 frame 1（map1），每格按图块 id 排成网格。
     App 以 500ms 交替切帧（与原版 Swing 的 Timer 同节奏）。
     ImageData.java 里的别名 id（115→15、119/129→0、301/302→13、303/304→14、
     305→5）也各占一格（内容与别名目标相同），于是 Scheme 侧按地图 id 直接查表。
     并把图集路径/网格参数/id→格子槽位映射写入 infer/app/mtower.scm 的生成区块。
  2) 玩家：res/player/{down,left,right,up}.png（72x72 RGBA）→ app/mt/player.png
     （一张 4 格横排 RGBA 图集，每格 TILE x TILE；保留透明通道，**RGB 已预先叠在
     地面贴图 map0/0.png 上**，见 gen_player 的说明。App 用
     (Gfx.draw_image_region) 裁剪并缩放到整格——任意分辨率下玩家都填满一格）。
  3) 关卡数据：解析上游 src/com/mymt/data/MapData.java 的 LvMap / initPos / finPos，
     写入 infer/app/mtower.scm 的生成区块（27 层 × 121 格，行优先展平）。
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


def render_maps_scm(floors, init_pos, fin_pos):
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
    return "\n".join(lines)


def gen_tiles(src_res, out_root, tile):
    """生成图块图集 tiles.png（两帧合并）并返回 (ids, cols, rows_per_frame, n, 路径)。

    布局：每格 tile x tile；每帧占 cols 列、rows_per_frame 行；
    上半区 frame 0（map0），下半区 frame 1（map1）。
    """
    from PIL import Image
    ids = sorted(os.listdir(os.path.join(src_res, "map0")))
    ids = [int(f[:-4]) for f in ids if f.endswith(".png") and f[:-4].isdigit()]
    # 别名 id（ImageData.java 里复用同一张图的编号，例如 115→15、301→13）也各占一格：
    # Scheme 侧按地图里的 id 直接查表，就不需要任何别名表。
    ids = sorted(set(ids) | set(ALIAS.keys()))
    cols = 10
    rows_per_frame = (len(ids) + cols - 1) // cols
    atlas = Image.new("RGB", (cols * tile, rows_per_frame * 2 * tile), (0, 0, 0))
    for slot, tid in enumerate(ids):
        alias = ALIAS.get(tid, tid)
        col = slot % cols
        row = slot // cols
        for sub, frame in (("map0", 0), ("map1", 1)):
            sp = os.path.join(src_res, sub, "%d.png" % alias)
            if not os.path.exists(sp):
                print("  跳过缺失的贴图：%s" % sp)
                continue
            im = Image.open(sp).convert("RGB").resize((tile, tile), Image.LANCZOS)
            atlas.paste(im, (col * tile, (frame * rows_per_frame + row) * tile))
    out = os.path.join(out_root, "tiles.png")
    atlas.save(out, optimize=True)
    return ids, cols, rows_per_frame, len(ids), out


def gen_player(src_res, out_root, tile):
    """玩家四向精灵图集（一张横排 4 格 RGBA）：app/mt/player.png。

    每格是**已经叠在地面贴图上**的 tile x tile RGBA（保留原来的 alpha 通道）。
    为什么这么干：灵机 App 要适配任意分辨率，玩家精灵必须跟图块一起缩放到
    「每格 TILE 像素」；走 (Gfx.draw_image_region)（缩放到目标矩形，RGB 直写）
    时，alpha=0 的像素会按它们存的 RGB 画出来（导出的 PNG 里是黑）。所以这里把
    「透明像素」预先填成它脚下的地面贴图（map0/0.png，也是 App 里玩家实际站的
    那几格 0/119/129 的图），这样缩放到整格时透明边界不显黑。
    """
    from PIL import Image
    ground = Image.open(os.path.join(src_res, "map0", "0.png")).convert("RGB")
    if ground.size != (tile, tile):
        ground = ground.resize((tile, tile), Image.LANCZOS)
    ground = ground.convert("RGBA")
    atlas = Image.new("RGBA", (tile * len(PLAYER_SRC), tile), (0, 0, 0, 0))
    for i, fn in enumerate(PLAYER_SRC):
        sp = os.path.join(src_res, "player", fn)
        im = Image.open(sp).convert("RGBA").resize((tile, tile), Image.LANCZOS)
        comp = Image.alpha_composite(ground, im).convert("RGB")
        out = Image.merge("RGBA", (comp.getchannel("R"), comp.getchannel("G"),
                                  comp.getchannel("B"), im.getchannel("A")))
        atlas.paste(out, (i * tile, 0))
    out_path = os.path.join(out_root, "player.png")
    atlas.save(out_path, optimize=True)
    return len(PLAYER_SRC), out_path


def render_tiles_scm(ids, cols, rows_per_frame, tile):
    lines = []
    lines.append("; 由 tools/gen_mtower_assets.py 从 MagicTower 素材生成，请勿手工编辑。")
    lines.append("; 图块图集：frame 0 在上半区、frame 1 在下半区；每格 TILE x TILE。")
    lines.append("(define SHEET \"app/mt/tiles.png\")")
    lines.append("(define SHEET_COLS %d)" % cols)
    lines.append("(define SHEET_ROWS %d)" % rows_per_frame)
    lines.append("(define SHEET_FRAMES 2)")
    lines.append("(define SHEET_PX %d)" % tile)
    lines.append("")
    lines.append(";; 图块 id -> 槽位号（槽位 -> 图集列/行）")
    pairs = ["(%d %d)" % (tid, slot) for slot, tid in enumerate(ids)]
    lines.append("(define CELLS")
    lines.append("  '(")
    for i in range(0, len(pairs), 8):
        lines.append("    " + " ".join(pairs[i:i + 8]))
    lines.append("  ))")
    lines.append("")
    lines.append(";; 玩家四向精灵图集（横排 4 格，每格 SHEET_PX x SHEET_PX）")
    lines.append("(define PLAYER_SHEET \"app/mt/player.png\")")
    lines.append("(define PLAYER_PX %d)" % tile)
    lines.append("(define PLAYER_COUNT %d)" % len(PLAYER_SRC))
    return "\n".join(lines)


def replace_mtower_block(mtower_path, tag, body):
    """把 mtower.scm 中 ;; >>> tag >>> 与 ;; <<< tag <<< 之间的内容替换为 body。"""
    text = open(mtower_path, encoding="utf-8").read()
    start_marker = ";; >>> %s >>>" % tag
    end_marker = ";; <<< %s <<<" % tag
    i = text.find(start_marker)
    j = text.find(end_marker)
    if i < 0 or j < 0 or j <= i:
        sys.exit("在 %s 中找不到生成区块标记 %s / %s" % (mtower_path, start_marker, end_marker))
    head = text[:i + len(start_marker)]
    tail = text[j:]
    open(mtower_path, "w", encoding="utf-8").write(head + "\n" + body.rstrip("\n") + "\n" + tail)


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

    ids, cols, rows_per_frame, n, tiles_png = gen_tiles(res, out_root, args.tile)
    print("贴图图集：%d 个 id × 2 帧（%d 列 × %d 行/帧，%dx%d）→ %s" % (
        n, cols, rows_per_frame, cols * args.tile, rows_per_frame * 2 * args.tile, tiles_png))
    pn, player_png = gen_player(res, out_root, args.tile)
    print("玩家图集：%d 格（%dx%d）→ %s" % (pn, pn * args.tile, args.tile, player_png))

    import shutil
    for old_dir in ("t0", "t1"):
        p = os.path.join(out_root, old_dir)
        if os.path.isdir(p):
            shutil.rmtree(p)
    for old_p in ("p0.png", "p1.png", "p2.png", "p3.png"):
        p = os.path.join(out_root, old_p)
        if os.path.isfile(p):
            os.remove(p)

    mtower_scm = os.path.join(args.app, "mtower.scm")
    replace_mtower_block(mtower_scm, "MT_GENERATED_TILES",
                         render_tiles_scm(ids, cols, rows_per_frame, args.tile))
    replace_mtower_block(mtower_scm, "MT_GENERATED_MAPS",
                         render_maps_scm(floors, init_pos, fin_pos))
    print("关卡数据与图集元数据已内联：%s" % mtower_scm)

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
