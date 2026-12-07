#!/usr/bin/env python3
"""逐像素验收：App 帧缓冲（RGBA 原图）与参考渲染（PNG）求差，输出残差图与统计。

用法：
  python3 glass_ref.py /tmp/ref.png 0.8                       # 1) 生成参考渲染
  node ../tools/e2e/browser/grab_glass.js /tmp/app.rgba       # 2) 抓 App 帧缓冲
  python3 glass_diff.py /tmp/app.rgba /tmp/ref.png            # 3) 求差
验收标准：镜片区域（r ≤ R+1）残差恒为 0（App 侧两套算法的对比另见
tools/e2e/browser/regress_glass_algo.js：底部「算法」按钮切到 Scheme 参考实现后
同状态帧缓冲逐字节比对）。
镜片以外的差异是 App 自己的 UI（右上「退出」、左下「参数」按钮），不计入。
"""
import math
import sys

import numpy as np
from PIL import Image

app_path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/app_exact.rgba'
ref_path = sys.argv[2] if len(sys.argv) > 2 else '/tmp/ref_sh08.png'
cx = float(sys.argv[3]) if len(sys.argv) > 3 else 120.0
cy = float(sys.argv[4]) if len(sys.argv) > 4 else 128.0
R = float(sys.argv[5]) if len(sys.argv) > 5 else 52.0

app = np.frombuffer(open(app_path, 'rb').read(), dtype=np.uint8).reshape(240, 320, 3).astype(np.int16)
ref = np.asarray(Image.open(ref_path).convert('RGB')).astype(np.int16)
d = np.abs(app - ref).max(axis=2)
yy, xx = np.mgrid[0:240, 0:320]
dist = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
lens = dist <= R + 1
print('镜片区域（r ≤ R+1，%d 像素）：' % lens.sum())
print('  残差为 0 的像素: %d / %d' % ((d[lens] == 0).sum(), lens.sum()))
print('  最大残差: %d   非零像素: %d' % (d[lens].max(), (d[lens] > 0).sum()))
bad = np.argwhere((d > 0) & lens)
for y, x in bad[:20]:
    print('   (%d,%d) app=%s ref=%s' % (x, y, tuple(int(v) for v in app[y, x]), tuple(int(v) for v in ref[y, x])))
if len(bad) > 20:
    print('   …（共 %d 个非零像素，只列前 20 个）' % len(bad))
vis = np.zeros((240, 320, 3), dtype=np.uint8)
vis[..., 0] = np.where(lens, np.clip(d.astype(np.int32) * 16, 0, 255), 0).astype(np.uint8)
Image.fromarray(vis).resize((960, 720), Image.NEAREST).save('/tmp/diff_lens.png')
side = Image.new('RGB', (976, 480), (0, 0, 0))
side.paste(Image.open(ref_path).convert('RGB').crop((58, 66, 182, 190)).resize((480, 480), Image.NEAREST), (0, 0))
side.paste(Image.fromarray(app.astype(np.uint8)).crop((58, 66, 182, 190)).resize((480, 480), Image.NEAREST), (496, 0))
side.save('/tmp/side_lens.png')
print('残差图 → /tmp/diff_lens.png；并排对比 → /tmp/side_lens.png（左参考 / 右 App）')
ok = (d[lens] == 0).all()
print('验收：' + ('通过（残差恒为 0）' if ok else '未通过（见上面列出的像素）'))
sys.exit(0 if ok else 1)
