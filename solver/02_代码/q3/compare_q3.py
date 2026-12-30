# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 联合调度方法对比：M-TS 两阶段分解 / M-INT 一体化通信感知 ALNS / M-IC 迭代协调（LBBD 思路）。

    python -m q3.compare_q3 [--tlim 180] [--seeds 10]      # 跨算法比较协议：随机方法 10 种子 × 180 s

输出 03_结果/compare/q3_joint/：summary.csv（逐方法逐种子联合指标 + 墙钟/CPU/解码评价次数 + δ 规则入选）、
history.csv（M-INT/M-IC 过程）、runs/<方法>/seed<k>/（逐种子留档，含 archive.csv）、
best_<方法>/（按逐层容差字典序在本方法各种子中选出的方案，完整 Q3 结果表）。
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402

OUT = paths.RESULTS / 'compare' / 'q3_joint'
GRID = [2500.0, 3000.0, 3500.0, 4000.0, 4500.0, 5000.0]
TS_SPECS = [(f, t) for f in ('P1', 'P2', 'P3', 'P4', 'P5')
            for t in {'P1': GRID, 'P2': [2000.0, 2500.0, 3000.0], 'P3': [4000.0, 4500.0, 5000.0],
                      'P4': [1400.0, 1700.0, 2000.0], 'P5': [1400.0, 1700.0, 2000.0]}[f]]
# 主站组改为 ALL 组后，三方法改用 ALL 组 + P7 的 T1 网格（必要条件窗口 [1200, 2100] 内可行部分）
# 第 3 版主方案改回 W/E/N1 组：表 7-1 在该组上按单线程干净重跑，M-FIX 取新跑的 commcostW
# （原 commcost 是 09-23 多线程时的运行，属已封口的候选池，保留不动）
GROUP_CFG = {'': dict(family='P1', grid=GRID, commcost='commcostW'),
             'ALL': dict(family='P7@ALL-cover3_min_energy', grid=[float(t) for t in range(1200, 2101, 100)],
                         commcost='commcostA')}


def ts_specs(group):
    """M-TS 的候选中继计划：采用站址用原网格；替代组取 plan_feas.csv 中该组通过必要条件的全部 (族, T1)。"""
    if not group:
        return TS_SPECS
    g = GROUP_CFG[group]['family'].partition('@')[2]
    with open(paths.RESULTS / 'compare' / 'q3_sites' / 'plan_feas.csv', encoding='utf-8-sig') as f:
        return [(f"{r['方案族']}@{g}", float(r['T1_s'])) for r in csv.DictReader(f)
                if r['站址组'] == g and r['判定'] == '通过必要条件']


def _q2_best():
    p = paths.RESULTS / 'compare' / 'q2_alns' / 'best' / 'solution.json'
    sol = json.loads(p.read_text(encoding='utf-8'))
    return {g: [(x[0], tuple(x[1]), {s: tuple(v) for s, v in x[2].items()}) for x in lst] for g, lst in sol.items()}


def job(args):
    method, seed, tlim = args[:3]
    family, grid, specs = args[3:6] if len(args) > 3 else ('P1', GRID, TS_SPECS)
    import numba
    from q3.batch_q3 import WORKER_NUMBA_THREADS
    numba.set_num_threads(min(WORKER_NUMBA_THREADS, numba.config.NUMBA_NUM_THREADS))
    from q2.construct import construct
    from q3 import methods as M
    from q3.batch_q3 import build, eval_archive
    from q3.joint import Q3Problem
    M.reset_stats()
    t0, c0 = time.time(), time.process_time()
    if method == 'M-TS':
        best, dt = M.two_stage(_q2_best(), [tuple(x) for x in specs], tlim)
        if best is None:
            return dict(method=method, seed=seed, ok=False, time=round(dt, 1), cpu=round(time.process_time() - c0, 1),
                        n_dec=M.STATS['n_dec'], tlim=tlim)
        key, met, spec, plan2, prob, seqs = best
        hist = []
    elif method == 'M-INT':
        pa = M.PlanALNS(family, grid, seed=seed)
        (key, i, st), hist, dt = pa.run(construct(), tlim=tlim)
        prob = pa.prob(i)
        seqs = st.seqs
        key, met, plan2, sch = M.joint_eval(prob, seqs)
        spec = (family, grid[i])
    else:
        best, hist, dt = M.iterative(family, grid, construct(), tlim=tlim, seed=seed)
        key, met, spec, plan2, prob, seqs = best
    wall, cpu, ndec = time.time() - t0, time.process_time() - c0, M.STATS['n_dec']
    # 各 ALNS 段存档：按运输 F2 升序去重，最多 200 个，用各自的中继计划精确评价联合指标后取非支配
    pool, seen = [], set()
    for sp, arch in M.STATS['archives']:
        for v, sq in arch:
            k = (sp, tuple(round(x, 3) for x in v))
            if k not in seen:
                seen.add(k)
                pool.append((sp, v, sq))
    pool.sort(key=lambda x: x[1][0])
    pool = pool[:200]
    archive = []
    for sp in sorted({x[0] for x in pool}):
        ss, plan = build(sp)
        archive += eval_archive(Q3Problem(ss, plan), [(v, sq) for s_, v, sq in pool if s_ == sp])
    if archive:
        from q2.experiments_v2 import nondominated
        nd = nondominated([v for v, _ in archive])
        archive = [x for x, f in zip(archive, nd) if f]
    sol = {g: [(p.g, p.route, p.loads) for p in seqs[g]] for g in seqs}
    return dict(method=method, seed=seed, ok=key[0] == 0, key=key, metrics=met, spec=spec, time=round(wall, 1),
                cpu=round(cpu, 1), n_dec=ndec, tlim=tlim, iters=None, sol=sol, archive=archive,
                plan=[(r.rid, r.st, r.start, r.end_req) for r in plan2.sorties] if plan2 else None,
                hist=[(h[0], h[1], list(h[2])) for h in hist])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tlim', type=float, default=180)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--group', default='', help="'' = 采用站址 W/E/N1 + P1；ALL = ALL 组 + P7")
    a = ap.parse_args()
    cfg = GROUP_CFG[a.group]
    extra = (cfg['family'], cfg['grid'], ts_specs(a.group))
    from q2.objective import select_tol
    from q3.batch_q3 import save_seed_q3
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [('M-TS', 0, a.tlim, *extra)] + [(m, s, a.tlim, *extra) for m in ('M-INT', 'M-IC') for s in range(1, a.seeds + 1)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(min(a.procs, len(jobs), 8)) as pool:
        res = pool.map(job, jobs)
    chosen = {}
    for meth in ('M-TS', 'M-INT', 'M-IC'):
        rs = [r for r in res if r['method'] == meth and r.get('ok')]
        if rs:
            ib, f2s = select_tol([dict(r['metrics'], N=r['metrics']['N'] + r['metrics']['N_relay']) for r in rs])
            chosen[meth] = (rs[ib], f2s)
    rows, hrows = [], []
    for r in res:
        m = r.get('metrics') or {}
        sel = int(r['method'] in chosen and chosen[r['method']][0] is r)
        rows.append([r['method'], r['seed'], r.get('ok'), r.get('spec'), r.get('time'), r.get('cpu'), r.get('n_dec'),
                     round(r['n_dec'] / 3) if r.get('n_dec') else None, m.get('F1'), m.get('F2'), m.get('Cmax'),
                     m.get('Cmax_T'), m.get('R_relay'), m.get('N'), m.get('N_relay'), m.get('E'), m.get('E_T'),
                     m.get('E_relay'), len(r.get('archive') or []), sel])
        for h in r.get('hist', []):
            hrows.append([r['method'], r['seed'], *h[:2], *h[2]])
        if 'sol' in r:
            save_seed_q3(OUT / 'runs' / r['method'] / f"seed{r['seed']}", r, {'方法': r['method']})
    with open(OUT / 'summary.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['方法', '种子', '可行', '中继计划(族,T1)', '墙钟_s', 'CPU_s', '解码评价次数', '等效完整解码次数', 'F1', 'F2',
                    '联合Cmax', '运输Cmax', '中继最晚返回', '运输架次', '中继架次', '总能耗', '运输能耗', '中继能耗',
                    '存档解数', 'δ规则入选'])
        w.writerows(rows)
    with open(OUT / 'history.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['方法', '种子', '时间s', 'T1', '罚', 'F1', 'F2', '联合Cmax', '总架次', '总能耗'])
        w.writerows(hrows)
    for meth, (r, f2s) in chosen.items():
        save_seed_q3(OUT / f'best_{meth}', r, {'方法': meth, '选择规则': '口径 8.1 容差字典序 δ=1%（本方法各种子）',
                                               'F2_star_s': round(f2s, 3)})
    (OUT / 'runs.json').write_text(json.dumps(res, ensure_ascii=False, default=list), encoding='utf-8')
    for r in sorted(res, key=lambda r: (r['method'], r.get('key', (9e9,)))):
        m = r.get('metrics') or {}
        print(r['method'], r['seed'], r.get('spec'), 'F2=%.1f Cmax=%.0f N=%s+%s E=%.3f' % (
            m.get('F2', -1), m.get('Cmax', -1), m.get('N'), m.get('N_relay'), m.get('E', -1)) if m.get('F2') else m,
            'n_dec=%s' % r.get('n_dec'))
    for meth, (r, f2s) in chosen.items():
        m = r['metrics']
        print(f"{meth} δ 规则入选：种子 {r['seed']} F2={m['F2']:.1f} 联合Cmax={m['Cmax']:.1f} N={m['N']}+{m['N_relay']} "
              f"E={m['E']:.4f}")
    print('总用时', round(time.time() - t0))


def _all_runs(group=''):
    """三方法的运行 + 通信代价中的固定计划 ALNS（M-FIX：主问题枚举选出的固定计划，同预算 10 种子 × 180 s；
    采用站址为 P1、T1=3000 的 commcost，ALL 组为 commcostA）。"""
    res = json.loads((OUT / 'runs.json').read_text(encoding='utf-8'))
    fx = paths.RESULTS / 'q3' / 'runs' / f"{GROUP_CFG[group]['commcost']}.json"
    if fx.exists():
        for r in json.loads(fx.read_text(encoding='utf-8')):
            res.append(dict(r, method='M-FIX'))
    return res


def hv_report(ref=1.1, group=''):
    """跨算法比较协议：各方法（各种子最终解 + 存档）中 pen=0、F1=0 的解 → 非支配 → 并集 min–max 归一化 → HV；
    写 03_结果/compare/q3_joint/methods.csv（方法级统计 + δ 规则入选 + HV）与 hv_seeds.csv（逐种子 HV4）。"""
    import statistics as stt
    import numpy as np
    from q2.hv import hv2, hv_mc, nondominated, normalize
    from q2.objective import select_tol
    res = _all_runs(group)
    pts, seed_pts, by = {}, {}, {}
    for r in res:
        by.setdefault(r['method'], []).append(r)
        if not r.get('ok'):
            continue
        m = r['metrics']
        P = [(m['F2'], m['Cmax'], m['N'] + m['N_relay'], m['E'])] + [tuple(v) for v, _ in r.get('archive') or []]
        pts.setdefault(r['method'], []).extend(P)
        seed_pts[(r['method'], r['seed'])] = P
    Z, lo, hi = normalize(pts)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    rows = []
    for k in ('M-TS', 'M-INT', 'M-IC', 'M-FIX'):
        rs = by.get(k, [])
        ok = [r for r in rs if r.get('ok')]
        if not ok:
            continue
        ms = [dict(r['metrics'], N=r['metrics']['N'] + r['metrics']['N_relay']) for r in ok]
        ib, f2s = select_tol(ms)
        b = ms[ib]
        v = Z[k]
        med = lambda key: round(stt.median(m[key] for m in ms), 3)
        rows.append([k, len(rs), len(ok), ok[ib]['seed'], round(b['F2'], 3), round(b['Cmax'], 1), b['N'], round(b['E'], 4),
                     round(min(m['F2'] for m in ms), 3), med('F2'), round(max(m['F2'] for m in ms), 3), med('Cmax'),
                     med('N'), med('E'), round(stt.mean(r['n_dec'] for r in ok)), round(stt.mean(r['time'] for r in ok), 1),
                     round(hv_mc(v, np.full(4, ref)), 5), round(hv2(v[:, [0, 1]], (ref, ref)), 5),
                     round(hv2(v[:, [0, 3]], (ref, ref)), 5), len(v)])
    hdr = ['方法', '运行数', '可行数', 'δ入选种子', 'δ入选F2', 'δ入选联合Cmax', 'δ入选总架次', 'δ入选总能耗', 'F2最小', 'F2中位',
           'F2最大', 'Cmax中位', 'N中位', 'E中位', '平均解码评价次数', '平均墙钟s', 'HV4', 'HV(F2,Cmax)', 'HV(F2,E)',
           '非支配点数']
    with open(OUT / 'methods.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)
        w.writerow([])
        w.writerow(['归一化下界(F2,Cmax,N,E)', *np.round(lo, 3)])
        w.writerow(['归一化上界(F2,Cmax,N,E)', *np.round(hi, 3)])
        note = ('由计划族枚举与 T1 精扫选出：ALL 组 P7' if group else          # W/E/N1 组的 T1 由扫描、加密与加长复算定下，没有精扫
                '由计划族枚举、T1 扫描与加长复算选出：P1, T1=3000')
        w.writerow(['说明', f'M-FIX = 固定中继计划（{note}）的通信感知 ALNS；T1 枚举本身的预算未计入'])
    with open(OUT / 'hv_seeds.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['方法', '种子', 'HV4', '点数'])
        for (k, sd), P in sorted(seed_pts.items()):
            Pn = (nondominated(P) - lo) / span
            w.writerow([k, sd, round(hv_mc(Pn, np.full(4, ref), m=2 ** 16), 5), len(Pn)])
    for r in rows:
        print(dict(zip(hdr, r)))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'hv':          # python -m q3.compare_q3 hv [ALL]
        hv_report(group=sys.argv[2] if len(sys.argv) > 2 else '')
    else:
        main()
