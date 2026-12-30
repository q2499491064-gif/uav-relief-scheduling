# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 算法对比：M0 构造基线 + M1 ALNS（10 个随机种子 × 统一限时）。

    python -m q2.compare_alns [--seeds 10] [--tlim 180] [--procs 8]

输出 03_结果/compare/q2_m0/、03_结果/compare/q2_alns/：
    seeds.csv        逐种子指标（迭代数、墙钟/CPU 时间、解码评价次数、罚、F1、F2、Cmax、N、E、是否入选）
                     解码评价次数 = 机型级列表调度次数（一个完整解 = 3 次），n_full_eq = 其 1/3
    convergence.csv  收敛历史（每 50 次迭代：时间、温度、最优各层级、当前 F2/Cmax）
    pool.json        架次池（所有被接受解中出现过的不同架次：g、route、loads 及物理量）
    runs/E0/seed<k>/ 逐种子留档：solution.json、四张结果表、archive.csv（非支配存档，可还原方案）
    best/            按容差字典序（δ=1%）选出的种子的方案表（sorties/deliveries/battery_usage/metrics）
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402

from q2.batch import run_many  # noqa: E402
from q2.construct import construct  # noqa: E402
from q2.core import Sortie, decode  # noqa: E402
from q2.objective import select_tol  # noqa: E402
from q2.output import save_seed, write_transport  # noqa: E402

CMP = paths.RESULTS / 'compare'
ORDER = ('F1', 'F2', 'Cmax', 'N', 'E')
HDR = ['seed', 'iters', 'time_s', 'cpu_s', 'n_decode', 'n_full_eq', 'pen', 'F1', 'F2', 'Cmax', 'N', 'E', 'selected']


def _csv(path, hdr, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)


def m0():
    t0, c0 = time.time(), time.process_time()
    seqs = construct()
    sch = decode(seqs)
    dt, cpu = time.time() - t0, time.process_time() - c0
    out = CMP / 'q2_m0'
    m = write_transport(sch, out, 'Q2-T', {'方法': 'M0 构造基线（事件驱动贪心派遣）', '用时_s': round(dt, 2)})
    _csv(out / 'seeds.csv', HDR, [[0, 1, round(dt, 2), round(cpu, 2), 3, 1, sch.pen, round(sch.F1, 3), round(sch.F2, 3),
                                   round(sch.Cmax, 1), sch.N, round(sch.E, 4), 1]])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--tlim', type=float, default=180)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--T0', type=float, default=0.3)
    a = ap.parse_args()
    m0()
    obj = dict(mode='lex', order=ORDER, name='main')
    t0 = time.time()
    res = run_many([(obj, s, 10 ** 9, a.tlim, a.T0, None) for s in range(1, a.seeds + 1)], procs=a.procs)
    out = CMP / 'q2_alns'
    ib, f2s = select_tol([r['metrics'] for r in res])
    _csv(out / 'seeds.csv', HDR,
         [[r['seed'], r['iters'], r['time'], r['cpu'], r['n_dec'], round(r['n_dec'] / 3), r['metrics']['pen'],
           round(r['metrics']['F1'], 3), round(r['metrics']['F2'], 3), round(r['metrics']['Cmax'], 1), r['metrics']['N'],
           round(r['metrics']['E'], 4), int(k == ib)] for k, r in enumerate(res)])
    _csv(out / 'convergence.csv', ['seed', 'iter', 'time_s', 'T', 'best_pen', 'best_F1', 'best_F2', 'best_Cmax',
                                   'best_N', 'best_E', 'cur_F2', 'cur_Cmax'],
         [[r['seed'], *h] for r in res for h in r['history']])
    pool = {}
    for r in res:
        for g, route, loads in r['pool']:
            p = Sortie(g, route, loads)
            pool.setdefault(p.key, dict(g=g, route=list(route), loads={s: list(v) for s, v in p.loads.items()},
                                        feasible=p.feasible, E=round(p.E, 6), dur=round(p.dur, 3),
                                        mass=p.mass, vol=round(p.vol, 6), n=p.n))
    (out / 'pool.json').write_text(json.dumps(list(pool.values()), ensure_ascii=False), encoding='utf-8')
    sj = lambda sol: {g: [[p[0], list(p[1]), {s: list(v) for s, v in p[2].items()}] for p in lst] for g, lst in sol.items()}
    (out / 'solutions.json').write_text(json.dumps([dict(seed=r['seed'], metrics=r['metrics'], sol=sj(r['sol']))
                                                    for r in res], ensure_ascii=False), encoding='utf-8')
    (out / 'archives.json').write_text(json.dumps([dict(seed=r['seed'], archive=[[v, sj(s)] for v, s in r['archive']])
                                                   for r in res], ensure_ascii=False), encoding='utf-8')
    for r in res:
        sch_r = decode({g: [Sortie(*x) for x in lst] for g, lst in r['sol'].items()})
        save_seed(out / 'runs' / 'E0' / f"seed{r['seed']}", sch_r, r['sol'],
                  {'方法': 'M1 ALNS', '运行': 'E0', '种子': r['seed'], '限时_s': a.tlim, '迭代数': r['iters'],
                   '墙钟_s': r['time'], 'CPU_s': r['cpu'], '解码评价次数': r['n_dec']}, r['archive'])
    arows = [[r['seed'], *v] for r in res for v, _ in r['archive']]
    _csv(out / 'archive_points.csv', ['seed', 'F2', 'Cmax', 'N', 'E'], arows)
    best = res[ib]
    seqs = {g: [Sortie(*x) for x in lst] for g, lst in best['sol'].items()}
    sch = decode(seqs)
    write_transport(sch, out / 'best', 'Q2-T', {'方法': 'M1 ALNS', '种子': best['seed'], '限时_s': a.tlim,
                                               '迭代数': best['iters'], '选择规则': '口径 8.1 容差字典序 δ=1%',
                                               'F2_star_s': round(f2s, 3)})
    (out / 'best' / 'solution.json').write_text(json.dumps(
        {g: [[p[0], list(p[1]), {s: list(v) for s, v in p[2].items()}] for p in lst] for g, lst in best['sol'].items()},
        ensure_ascii=False), encoding='utf-8')
    f2 = sorted(r['metrics']['F2'] for r in res)
    bm = best['metrics']
    print(f'ALNS {a.seeds} 种子 × {a.tlim}s：F2 最优 {f2[0]:.1f} 中位 {f2[len(f2) // 2]:.1f} 最差 {f2[-1]:.1f}；'
          f'架次池 {len(pool)}；总用时 {time.time() - t0:.0f}s；δ=1% 入选种子 {best["seed"]}：F2={bm["F2"]:.1f} '
          f'Cmax={bm["Cmax"]:.1f} N={bm["N"]} E={bm["E"]:.4f}')


def reselect():
    """选择规则更新为逐层容差后不重跑，只重选：刷新 seeds.csv 的 selected 列与 best/。"""
    out = CMP / 'q2_alns'
    sols = json.loads((out / 'solutions.json').read_text(encoding='utf-8'))
    ib, f2s = select_tol([r['metrics'] for r in sols])
    best = sols[ib]
    with open(out / 'seeds.csv', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['selected'] = int(int(r['seed']) == best['seed'])
    _csv(out / 'seeds.csv', HDR, [[r[k] for k in HDR] for r in rows])
    seqs = {g: [Sortie(p[0], tuple(p[1]), {s: tuple(v) for s, v in p[2].items()}) for p in lst] for g, lst in best['sol'].items()}
    write_transport(decode(seqs), out / 'best', 'Q2-T', {'方法': 'M1 ALNS', '种子': best['seed'],
                                                          '选择规则': '口径 v1.6 逐层容差 δ=1%（F2 → Cmax → N → E）',
                                                          'F2_star_s': round(f2s, 3)})
    (out / 'best' / 'solution.json').write_text(json.dumps(best['sol'], ensure_ascii=False), encoding='utf-8')
    m = best['metrics']
    print(f"E0 重选：种子 {best['seed']} F2={m['F2']:.1f} Cmax={m['Cmax']:.1f} N={m['N']} E={m['E']:.4f}")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'reselect':
        reselect()
    else:
        main()
