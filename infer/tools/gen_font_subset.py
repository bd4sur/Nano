#!/usr/bin/env python3
"""gen_font_subset.py —— 把矢量字体裁剪到项目字符集（生成运行时用的子集 TTF）

背景：运行时矢量字体（stb_truetype）需要把整份字体读进内存。MiSans Regular 完整
字体 7.56MB（28967 字形），而项目字符集只有 7540 个码点。字符集唯一事实来源是
tools/charset.txt（UTF-8 码点清单），字模与 TTF 子集都从它导出。
裁剪后约 1.6MB —— 页面每次加载的下载量、以及 ESP32 侧 PSRAM 占用都降到可接受范围。

用法：
    # 默认：输入 tools/fonts/MiSans-Regular.ttf，字符集取自 tools/charset.txt
    python3 tools/gen_font_subset.py

    # 指定输入/输出/字符集文件（Bold 同理；两套必须来自同版本字体）
    python3 tools/gen_font_subset.py --src tools/fonts/MiSans-Regular.ttf \\
        --out tools/fonts/MiSans-Regular-subset.ttf [--charset FILE]
    python3 tools/gen_font_subset.py --src tools/fonts/MiSans-Bold.ttf \\
        --out tools/fonts/MiSans-Bold-subset.ttf [--charset FILE]

依赖：fontTools（pip install fonttools）

输出文件由构建脚本拷到资源目录（WASM: webgui/files/font/），运行时由
font_ttf.c 经 hal_fs 读取。
"""
import argparse
import os
import re
import sys


def charset_from_text(path):
    """从 UTF-8 字符集清单读取码点（升序、去重；保留空格码点）"""
    text = open(path, encoding='utf-8').read().replace('\r', '').replace('\n', '')
    return sorted({ord(ch) for ch in text})


def charset_from_header(path):
    """兼容旧用法：从 mcu_font 字模头文件的 13 字节索引表里取出码点（升序、去重）"""
    data = open(path, 'rb').read()
    i = data.find(b'mcu_font_index[] = {')
    if i < 0:
        raise SystemExit(f'{path}: 找不到 mcu_font_index[]')
    j = data.find(b'};', i)
    b = [int(x, 16) for x in re.findall(rb'0x([0-9a-fA-F]{2})', data[i:j])]
    return [b[k] | (b[k + 1] << 8) | (b[k + 2] << 16) for k in range(0, len(b), 13)]


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # infer/
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(root, 'tools/fonts/MiSans-Regular.ttf'))
    ap.add_argument('--out', default=os.path.join(root, 'tools/fonts/MiSans-Regular-subset.ttf'))
    ap.add_argument('--charset', default=os.path.join(root, 'tools/charset.txt'),
                    help='字符集唯一来源（UTF-8 清单）；也兼容旧的 .h 索引表')
    ap.add_argument('--header', default=os.path.join(root, 'font_charset.h'),
                    help='同时生成的字符集表头（运行时用于覆盖率判定与度量计算）')
    ap.add_argument('--header-only', action='store_true',
                    help='只重新生成 --header，不裁剪 TTF（用于校验字符集表）')
    args = ap.parse_args()

    if args.charset.endswith('.h'):
        cps = charset_from_header(args.charset)
    else:
        cps = charset_from_text(args.charset)
    text = ''.join(chr(c) for c in cps)
    print(f'字符集: {len(cps)} 个码点（{args.charset}）')

    if not args.header_only:
        try:
            from fontTools import subset
        except ImportError:
            raise SystemExit('需要 fontTools：pip install fonttools')
        opts = subset.Options()
        opts.layout_features = ['*']
        opts.name_IDs = ['*']
        opts.notdef_outline = True
        opts.recalc_bounds = False
        # 关掉 TrueType hinting（fpgm/prep/cvt + 每个字形的指令字节码）：
        # stb_truetype 不执行 hinting 字节码，这些数据对运行时栅格化毫无用处，
        # 却占很大体积（微软雅黑的字形 hinting 约 4MB，占子集 2/3）。
        opts.hinting = False
        # 运行时光栅化只用到轮廓 + 度量 + cmap，其余表全部丢弃
        for t in ('DSIG', 'GSUB', 'GPOS', 'GDEF', 'kern', 'feat', 'morx', 'prop', 'lcar',
                  'vhea', 'vmtx', 'MERG', 'meta'):
            if t not in opts.drop_tables:
                opts.drop_tables.append(t)

        font = subset.load_font(args.src, opts)
        sub = subset.Subsetter(options=opts)
        sub.populate(text=text)
        sub.subset(font)
        subset.save_font(font, args.out, opts)

    # 同时生成字符集表头（30KB 量级；只存码点，不存任何字形数据）
    with open(args.header, 'w', encoding='utf-8') as fp:
        fp.write(f'''/* ============================================================================
 * font_charset.h - 项目字符集（自动生成，请勿手动修改）
 *
 *   由 tools/gen_font_subset.py 从 {os.path.basename(args.charset)} 导出：{len(cps)} 个码点（升序）。
 *   运行时矢量字体（font_ttf.c）用它判定「字符是否在项目字符集内」，
 *   并按本表逐字累计墨盒范围以算出各字号的基线/行高（与字模提取脚本同一口径）。
 *
 *   只含码点，不含任何字形数据：字形轮廓运行时从 TTF 文件读取。
 * ============================================================================ */
#ifndef FONT_CHARSET_H
#define FONT_CHARSET_H

#include <stdint.h>

#define FONT_CHARSET_COUNT ({len(cps)}u)

/* 升序码点表（二分查找） */
static const uint32_t font_charset[FONT_CHARSET_COUNT] = {{
''')
        for i in range(0, len(cps), 8):
            row = cps[i:i + 8]
            fp.write('    ' + ','.join(f'0x{c:04X}' for c in row) + ',\n')
        fp.write('};\n\n#endif /* FONT_CHARSET_H */\n')
    print(f'字符集表: {args.header}（{len(cps)} 码点，'
          f'{os.path.getsize(args.header)/1024:.1f} KB）')

    if not args.header_only:
        src_sz = os.path.getsize(args.src)
        out_sz = os.path.getsize(args.out)
        print(f'{os.path.basename(args.src)}: {src_sz/1048576:.2f} MB -> '
              f'{os.path.basename(args.out)}: {out_sz/1048576:.2f} MB '
              f'({100.0*out_sz/src_sz:.1f}%)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
