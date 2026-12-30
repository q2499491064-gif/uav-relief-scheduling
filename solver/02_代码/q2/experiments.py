# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 实验：主方案（多起点 + 重启）、支付表（单目标优化）、Pareto 扫描。结果存 03_结果/q2/runs/*.json。

    python -m q2.experiments main       # 主方案：罚→F1→F2→Cmax→N→E
    python -m q2.experiments payoff     # 支付表：分别以 F1/F2/Cmax/N/E 为第一目标
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402

from q2.batch import run_many  # noqa: E402

RUNS = paths.RESULTS / 'q2' / 'runs'
ORDER = ('F1', 'F2', 'Cmax', 'N', 'E')


def lex_first(k):
    return dict(mode='lex', order=(k,) + tuple(x for x in ORDER if x != k), name=f'min_{k}')


def save(name, res):
    RUNS.mkdir(parents=True, exist_ok=True)
    out = []
    for r in res:
        r = dict(r)
        r['sol'] = {g: [[p[0], list(p[1]), {s: list(v) for s, v in p[2].items()}] for p in lst]
                    for g, lst in r['sol'].items()}
        out.append(r)
    (RUNS / f'{name}.json').write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')


def load(name):
    return json.loads((RUNS / f'{name}.json').read_text(encoding='utf-8'))


def to_init(sol):
    """JSON 解 → run_many 的 init 格式。"""
    return {g: [(p[0], tuple(p[1]), {s: tuple(v) for s, v in p[2].items()}) for p in lst] for g, lst in sol.items()}


def lv_key(r, scales=None):
    return tuple(r['levels'])


def main_runs(n1=8, it1=10 ** 9, t1=600, top=2, n2=4, it2=10 ** 9, t2=600):
    obj = dict(mode='lex', order=ORDER, name='main')
    t0 = time.time()
    res1 = run_many([(obj, s, it1, t1, 0.3, None) for s in range(1, n1 + 1)], procs=8)
    res1.sort(key=lv_key)
    print('第一轮最优 F2:', [round(r['metrics']['F2'], 1) for r in res1[:8]], f'{time.time() - t0:.0f}s', flush=True)
    jobs = []
    for k, r in enumerate(res1[:top]):
        for s in range(n2):
            jobs.append((obj, 1000 + 10 * k + s, it2, t2, 0.1, to_init(r['sol'])))
    res2 = run_many(jobs, procs=8)
    allr = sorted(res1 + res2, key=lv_key)
    print('第二轮最优 F2:', [round(r['metrics']['F2'], 1) for r in sorted(res2, key=lv_key)[:8]],
          f'{time.time() - t0:.0f}s', flush=True)
    save('main', allr[:10])
    return allr[0]


def payoff_runs(seeds=2, iters=10 ** 9, tlim=300):
    t0 = time.time()
    jobs = [(lex_first(k), s, iters, tlim, 0.3, None) for k in ORDER for s in range(1, seeds + 1)]
    res = run_many(jobs, procs=8)
    best = {}
    for r in res:
        k = r['obj']['name']
        if k not in best or tuple(r['levels']) < tuple(best[k]['levels']):
            best[k] = r
    save('payoff', list(best.values()))
    print('支付表（行=优化目标，列=指标）', f'{time.time() - t0:.0f}s')
    print(f'{"":10s}' + ''.join(f'{k:>12s}' for k in ORDER))
    for k in ORDER:
        m = best[f'min_{k}']['metrics']
        print(f'{"min_" + k:10s}' + ''.join(f'{m[x]:12.2f}' for x in ORDER))


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'main'
    {'main': main_runs, 'payoff': payoff_runs}[what]()
