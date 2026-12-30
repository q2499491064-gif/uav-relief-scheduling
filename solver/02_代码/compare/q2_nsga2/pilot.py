# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""NSGA-II 预试验（参数选择 + 设计消融），固定评价次数预算（与机器负载无关，可精确复现）。

    python pilot.py                 # grid + ablation，结果写 03_结果/compare/q2_nsga2/pilot/
    python pilot.py grid            # 参数试验：pop ∈ {80,100,120} × pm_perm ∈ {0.6,1.0}
    python pilot.py ablation        # 设计消融（最终参数 pop=80, pm_perm=1.0）：
                                    #   final / 5 目标（F1 作目标）/ typed 装货 / 路线规则基因 / 路线按加权送达时刻
每组 3 个种子（31–33），每次 30 000 次解码评价；比较合格解（pen = 0 且 F1 = 0）中的字典序最优与档案 HV4。
"""
from __future__ import annotations

import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import csv  # noqa: E402
import multiprocessing as mp  # noqa: E402
import statistics as st  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
for _p in (str(CODE), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT = CODE.parent / '03_结果' / 'compare' / 'q2_nsga2' / 'pilot'
EVALS = 30000
SEEDS = (31, 32, 33)
GRID = [(f'pop{p}_pm{m}', dict(pop=p, pm_perm=m)) for p in (80, 100, 120) for m in (0.6, 1.0)]
ABL = [('final', dict()),
       ('five_objectives', dict(cv_mode='pen')),
       ('typed_fill', dict(typed=True)),
       ('route_gene', dict(route_mode='gene')),
       ('route_time', dict(route_mode='time'))]


def job(args):
    group, name, seed, kw = args
    import nsga2 as N
    from hv import hv_fixed
    kw = dict(kw)
    pop = kw.pop('pop', 80)
    kw.setdefault('pm_perm', 1.0)
    alg = N.NSGA2(seed=seed, pop_size=pop, **kw)
    P = alg.run(time_limit=1e9, max_gens=EVALS // pop)
    q = [x for x in P if N.qualified(x.m)]
    b = min(q, key=lambda x: x.lv) if q else min(P, key=lambda x: x.lv)
    pts = [tuple(float(v) for v in f) for f in alg.archive.F]
    return dict(group=group, variant=name, seed=seed, evals=alg.evals, gens=alg.gens, wall_s=round(alg.wall, 1),
                qualified=int(bool(q)), F1=b.m.F1, F2=b.m.F2, Cmax=b.m.Cmax, N=b.m.N, E=b.m.E,
                first_qualified_gen=next((h['gen'] for h in alg.history if h['n_qualified'] > 0), ''),
                archive=len(pts), HV4_fixed=float(hv_fixed(pts, N.HV4_LO, N.HV4_REF)))


def main(argv):
    what = argv[0] if argv else 'all'
    jobs = []
    if what in ('all', 'grid'):
        jobs += [('grid', n, s, kw) for n, kw in GRID for s in SEEDS]
    if what in ('all', 'ablation'):
        jobs += [('ablation', n, s, kw) for n, kw in ABL for s in SEEDS]
    OUT.mkdir(parents=True, exist_ok=True)
    from run import free_mem_gb
    mem = free_mem_gb()
    procs = 1 if mem < 0.8 else (2 if mem < 1.5 else 4)          # 与 run.py 相同的内存规则
    print(f'{len(jobs)} 个预试验运行；进程 {procs}（空闲内存 {mem:.2f} GB）', flush=True)
    t0 = time.time()
    if procs == 1:
        res = []
        for j in jobs:
            res.append(job(j))
            print(f'  {j[1]} seed={j[2]} 完成（{time.time() - t0:.0f} s）', flush=True)
    else:
        with mp.get_context('spawn').Pool(procs, maxtasksperchild=1) as pool:
            res = pool.map(job, jobs, chunksize=1)
    cols = ['group', 'variant', 'seed', 'evals', 'gens', 'wall_s', 'qualified', 'F1', 'F2', 'Cmax', 'N', 'E',
            'first_qualified_gen', 'archive', 'HV4_fixed']
    for grp in sorted({r['group'] for r in res}):
        rows = [r for r in res if r['group'] == grp]
        with open(OUT / f'{grp}.csv', 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(cols)
            for r in rows:
                w.writerow([round(r[c], 4) if isinstance(r[c], float) else r[c] for c in cols])
        summ = []
        for name in dict.fromkeys(r['variant'] for r in rows):
            rs = [r for r in rows if r['variant'] == name]
            f2 = [r['F2'] for r in rs if r['qualified']]
            hv = [r['HV4_fixed'] for r in rs]
            fq = [r['first_qualified_gen'] for r in rs if r['first_qualified_gen'] != '']
            summ.append([name, len(rs), sum(r['qualified'] for r in rs),
                         round(st.mean(f2), 1) if f2 else '', round(st.stdev(f2), 1) if len(f2) > 1 else '',
                         round(min(f2), 1) if f2 else '', round(st.mean(r['Cmax'] for r in rs), 1),
                         round(st.mean(r['N'] for r in rs), 2), round(st.mean(r['E'] for r in rs), 3),
                         round(st.mean(hv), 6), round(st.stdev(hv), 6), round(st.mean(fq), 1) if fq else ''])
        with open(OUT / f'{grp}_summary.csv', 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['variant', 'runs', 'qualified_runs', 'F2_mean', 'F2_std', 'F2_best', 'Cmax_mean', 'N_mean',
                        'E_mean', 'HV4_mean', 'HV4_std', 'first_qualified_gen_mean'])
            w.writerows(summ)
        for row in summ:
            print(grp, row, flush=True)
    print(f'预试验完成 {time.time() - t0:.0f} s → {OUT}')


if __name__ == '__main__':
    main(sys.argv[1:])
