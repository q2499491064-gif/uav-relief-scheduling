# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""ALNS 批量并行运行（多目标配置 × 多随机种子），供参数试验、支付表、Pareto 扫描使用。"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _job(args):
    obj_kw, seed, iters, tlim, T0, init = args
    from q2.alns import ALNS
    from q2.construct import construct
    from q2.core import Sortie
    from q2.objective import Objective
    obj = Objective(**obj_kw)
    if init is None:
        seqs = construct()
    else:
        seqs = {g: [Sortie(*x) for x in lst] for g, lst in init.items()}
    a = ALNS(obj, seed=seed)
    t0 = time.time()
    best = a.run(seqs, iters=iters, time_limit=tlim, T0=T0, verbose=False)
    m = best.metrics
    sol = {g: [(p.g, p.route, p.loads) for p in best.seqs[g]] for g in best.seqs}
    pool = [(p.g, p.route, p.loads) for p in a.pool.values()]
    arch = [(list(v), {g: [(p.g, p.route, p.loads) for p in sq[g]] for g in sq}) for v, sq in a.archive]
    return dict(obj=obj_kw, seed=seed, T0=T0, iters=a.iters_done, time=round(time.time() - t0, 1),
                cpu=round(a.cpu, 1), n_dec=a.n_dec, levels=best.levels, metrics=dict(pen=m.pen, F1=m.F1, F2=m.F2, Cmax=m.Cmax, N=m.N, E=m.E),
                sol=sol, history=a.history, pool=pool, archive=arch)


def run_many(jobs, procs=None):
    """jobs: [(obj_kw, seed, iters, time_limit, T0, init_sol_or_None)] → 结果列表（顺序一致）。"""
    procs = min(procs or 8, len(jobs), 8)          # 内存限制：进程池 ≤ 8
    with mp.get_context('spawn').Pool(procs) as pool:
        return pool.map(_job, jobs)


if __name__ == '__main__':
    lex = dict(mode='lex', name='lex')
    jobs = [(lex, s, 20000, 240, T0, None) for T0 in (0.03, 0.1, 0.3) for s in (1, 2, 3)]
    t0 = time.time()
    res = run_many(jobs)
    for r in res:
        m = r['metrics']
        print(f"T0={r['T0']:<5} seed={r['seed']} it={r['iters']} t={r['time']}s  pen={m['pen']:.0f} F1={m['F1']:.0f} "
              f"F2={m['F2']:.1f} Cmax={m['Cmax']:.0f} N={m['N']} E={m['E']:.3f}")
    print('总用时', round(time.time() - t0, 1))
