#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_stress.py —— 生成"大函数 / 多槽位"压力用例，用来复核
「解释器对超大函数有布局敏感的槽位错乱」这一说法是否成立。

用法：
    python3 gen_stress.py > /tmp/stress.scm      # 生成一个用例
    # 或用仓库里的 wasm32 探针跑（秒级）：
    cd infer/tools/e2e/wasm && ./run_wasm_probe.sh /tmp/stress.scm 600

参数（改本文件底部或直接编辑常量）：
    N          内部 define 的数量（10 … 400）
    CAPTURE    是否在循环体里创建闭包（捕获局部变量）
    MUTATE     是否对那个被捕获的局部变量做 set!（迫使闭包走"可变绑定"路径）
    NEST       嵌套 if 的层数（1 … 5）

我们实测（2026-11-28，wasm32 探针 + 桌面 main 两个宿主）：
    N ∈ {10,30,50,60,70,90,100,120,200,300,400}
    CAPTURE/MUTATE ∈ {00,10,11}
    NEST ∈ {1,4}
全部 **通过**（无「指令执行异常」/「变量未定义」）。也就是说"槽位错乱"没有复现出来；
当年观察到的失败是本仓自己的 `(cons ev st)` 误用（见 repro_cons_flatten.scm）。
本脚本留在仓库里，供上游在自己改过帧分析/槽位指令后做回归。
"""

N = 120
CAPTURE = True
MUTATE = True
NEST = 4


def gen(n=N, capture=CAPTURE, mutate=MUTATE, nest=NEST):
    out = ["(native System)", "(native Math)",
           "(define out (cdr '(0)))",
           "(define i0 0)",
           "(while (< i0 256) { (push out 0.0) (set! i0 (+ i0 1)) })",
           "(define f (lambda (a lst out n)"]
    for i in range(n):
        out.append("    (define v%d (+ a %d))" % (i, i))
    out.append("    (define i 0)")
    out.append("    (while (< i n)")
    out.append("      {")
    if mutate:
        mid = (n - 1) // 2
        out.append("        (set! v%d (+ v%d 1.0))" % (mid, mid))
    if capture:
        out.append("        (define g (lambda (x) (+ x v%d)))" % ((n - 1) // 2))
        inner = "(g (get_item lst 1))"
    else:
        inner = "(get_item lst 1)"
    # 把 inner 包进 nest 层 if/else（每层都取一个有效值）
    expr = inner
    for k in range(nest):
        expr = "(if (> i %d) %s (set_item! out i %s))" % (k, expr, expr)
    out.append("        (set_item! out i %s)" % inner if not nest else "        " + expr)
    out.append("        (set! i (+ i 1)) })")
    out.append("    (+ v0 v%d)))" % (n - 1))
    out.append("(display (f 1.0 (cons 1.0 (cons 2.0 (cdr '(0)))) out 32)) (newline)")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    import sys
    if "--matrix" in sys.argv:
        # 生成一整族用例，串行跑完看结果（需要 PATH 里有 run_wasm_probe.sh）
        import subprocess, tempfile, os
        probe = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "..", "..", "infer", "tools", "e2e", "wasm", "run_wasm_probe.sh")
        for n in (10, 30, 70, 120, 200, 300, 400):
            for cap, mut in ((False, False), (True, False), (True, True)):
                for nest in (1, 4):
                    src = gen(n, cap, mut, nest)
                    with tempfile.NamedTemporaryFile("w", suffix=".scm", delete=False) as f:
                        f.write(src)
                        path = f.name
                    r = subprocess.run([probe, path, "600"], capture_output=True, text=True)
                    text = r.stdout + r.stderr
                    bad = [l for l in text.splitlines()
                           if "异常" in l or "未定义" in l or "compile" in l or "Parser" in l]
                    print("N=%3d cap=%d mut=%d nest=%d -> %s %s"
                          % (n, cap, mut, nest, "ERR" if bad else "ok", bad[:1]))
                    os.unlink(path)
    else:
        print(gen(), end="")
