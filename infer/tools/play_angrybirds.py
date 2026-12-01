#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""play_angrybirds.py —— 关卡可玩性实测：按剧本连发几只鸟，跑宿主回归台看结果。

用法（在 infer/ 下）：
    python3 tools/play_angrybirds.py <关卡号 0..7> <shot1> <shot2> ...
      shot = "x,y"        —— 把小鸟拖到的触点坐标（平弓 = (18,150)，锚点 (64,150)）
      shot = "x,y@det"    —— 同上，并在发射后 det 帧点按画面引爆（炸弹鸟）
例：python3 tools/play_angrybirds.py 6 18,150 32,160 24,168@20 26,182

脚本会临时把 App 的起始关卡改成指定关，跑完自动改回。输出：猪亡数 / boom 位置 /
WIN|LOSE。关卡设计改动后用它确认"仍可通关"。
"""
import subprocess, sys, os, re

ROOT = os.path.dirname(os.path.abspath(__file__))
INFER = os.path.dirname(ROOT)   # 本脚本放在 infer/ 下运行
HOST = os.path.join(INFER, 'tools/e2e/host')

def build(level, shots, gap=340):
    steps = []
    f = 2
    for s in shots:
        if '@' in s:
            pos, det = s.split('@')
            det = int(det)
        else:
            pos, det = s, None
        x, y = pos.split(',')
        steps.append(f"{f}:1:64:150")
        steps.append(f"{f+3}:1:{x}:{y}")
        steps.append(f"{f+13}:0:0:0")
        if det is not None:
            steps.append(f"{f+13+det}:1:150:120")
            steps.append(f"{f+17+det}:0:0:0")
        f += gap
    return ",".join(steps), f

def main():
    level = int(sys.argv[1])
    shots = sys.argv[2:]
    seq, last = build(level, shots)
    app = os.path.join(INFER, 'app/angrybirds.scm')
    src = open(app).read()
    # 临时把起始关卡改成本关
    open(app, 'w').write(re.sub(r'\(build_level \d\)', f'(build_level {level})', src))
    try:
        env = dict(os.environ, HAL_TOUCH_AT=seq)
        r = subprocess.run([os.path.join(HOST, 'run_chat_probe.sh'), app, str(last + 400)],
                           cwd=HOST, env=env, capture_output=True, text=True, timeout=600)
        out = r.stdout + r.stderr
    finally:
        open(app, 'w').write(src)
    ev = re.findall(r'pig down left=(\d)|win score=(\d+)|lose score=(\d+)|boom at ([\d,]+)|bird loaded idx=(\d+)|shoot vx=(\d+)', out)
    pigs = sum(1 for e in ev if e[0])
    win = [e[1] for e in ev if e[1]]
    lose = [e[2] for e in ev if e[2]]
    boom = [e[3] for e in ev if e[3]]
    err = re.findall(r'err=(\w*)', out)
    print(f"L{level+1}: 猪亡 {pigs}，boom={boom}，"
          f"{'WIN ' + win[-1] if win else ('LOSE ' + lose[-1] if lose else '未分胜负')}"
          f"  err={err[:1]}")
    if not win and not lose:
        print('   （没打完：可能是鸟没发出去或还没结算）')

if __name__ == '__main__':
    main()
