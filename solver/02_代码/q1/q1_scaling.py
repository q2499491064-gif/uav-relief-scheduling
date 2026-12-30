# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题一：算法可扩展性实验。

把最大服务区 S001 的需求 (2,8,3,2) 放大 k 倍（k=1,2,3,4,6，即 15–90 箱），
比较各方法的求解时间与结果，说明"模式化 IP 的规模只随模式数（受载重/体积上限约束）增长，
而原始指派模型因架次对称性、DP 因状态数 prod(k n_k + 1) 而迅速膨胀"。
输出：03_结果/compare/q1_scaling.csv
"""
import csv
import math
import time
from functools import lru_cache

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

import q1_backend as bk
from q1_core import enum_patterns, CATS, TOL
from q1_compare import ffd, ga_area, cpsat_assign, plan_value, key

S, RHO = 'S001', 0.20
BASE = (2, 8, 3, 2)
KS = (1, 2, 3, 4, 6)
ORDER = ('N', 'T', 'E')
OUT = bk.ROOT / '03_结果' / 'compare'


def ip_solve(dem):
    t0 = time.perf_counter()
    pats = enum_patterns(S, RHO, dem)
    A = np.array([[p['x'][i] for p in pats] for i in range(4) if dem[i] > 0], float)
    b = np.array([dem[i] for i in range(4) if dem[i] > 0], float)
    c = {'N': np.ones(len(pats)), 'T': np.array([p['T'] for p in pats]), 'E': np.array([p['E'] for p in pats])}
    ub = np.array([min(dem[i] // p['x'][i] for i in range(4) if p['x'][i] > 0) for p in pats], float)
    extra, y = [], None
    for o in ORDER:
        cons = [LinearConstraint(A, b, b)] + [LinearConstraint(v.reshape(1, -1), -np.inf, u) for v, u in extra]
        r = milp(c[o], constraints=cons, integrality=np.ones(len(pats)), bounds=Bounds(0, ub),
                 options=dict(disp=False, mip_rel_gap=0.0, time_limit=300))
        y = np.round(r.x).astype(int)
        extra.append((c[o], float(c[o] @ y) + TOL[o]))
    vals = (int(y.sum()), float(c['T'] @ y), float(c['E'] @ y))
    return vals, time.perf_counter() - t0, len(pats)


def dp_solve(dem, max_states=20000):
    n_states = int(np.prod([d + 1 for d in dem]))
    if n_states > max_states:
        return None, None, n_states
    t0 = time.perf_counter()
    pats = enum_patterns(S, RHO, dem)
    rnd = (0, 6, 9)

    @lru_cache(maxsize=None)
    def f(v):
        if sum(v) == 0:
            return (0, 0.0, 0.0)
        best = None
        for p in pats:
            if any(a > b for a, b in zip(p['x'], v)):
                continue
            r = f(tuple(b - a for a, b in zip(p['x'], v)))
            if r is None:
                continue
            tot = (r[0] + 1, r[1] + p['T'], r[2] + p['E'])
            if best is None or tuple(round(a, k) for a, k in zip(tot, rnd)) < tuple(round(a, k) for a, k in zip(best, rnd)):
                best = tot
        return best
    import sys
    sys.setrecursionlimit(10000)
    vals = f(tuple(dem))
    return vals, time.perf_counter() - t0, n_states


def main():
    rows = []
    for k in KS:
        dem = tuple(k * n for n in BASE)
        nbox = sum(dem)
        v_ip, t_ip, npat = ip_solve(dem)
        rows.append([k, nbox, 'M1 模式化IP★', *v_ip, round(t_ip, 4), f'模式数 {npat}', '最优'])
        v_dp, t_dp, nst = dp_solve(dem)
        rows.append([k, nbox, 'M2 动态规划', *(v_dp if v_dp else ('', '', '')), round(t_dp, 4) if t_dp else '',
                     f'状态数 {nst}', '最优' if v_dp and key(v_dp) == key(v_ip) else ('跳过(状态过多)' if v_dp is None else '偏差')])
        t0 = time.perf_counter()
        plan = ffd(S, RHO, dem)
        t_ffd = time.perf_counter() - t0
        v_ffd = plan_value(S, plan, RHO, dem)
        rows.append([k, nbox, 'M4 FFD', *v_ffd, round(t_ffd, 4), '', '最优' if key(v_ffd) == key(v_ip) else '次优'])
        t0 = time.perf_counter()
        plan, st = cpsat_assign(S, RHO, dem, len(ffd(S, RHO, dem)), time_limit=60.0)
        t_cp = time.perf_counter() - t0
        v_cp = plan_value(S, plan, RHO, dem) if plan else ('', '', '')
        proven = all(x == 'OPTIMAL' for x in st)
        rows.append([k, nbox, 'M3 CP-SAT指派', *v_cp, round(t_cp, 4), '/'.join(st),
                     ('最优' if proven else '达到最优值但限时内未证明') if plan and key(v_cp) == key(v_ip) else '次优'])
        t0 = time.perf_counter()
        val, plan = ga_area(S, RHO, dem, seed=0)
        t_ga = time.perf_counter() - t0
        v_ga = plan_value(S, plan, RHO, dem)
        rows.append([k, nbox, 'M6 遗传算法', *v_ga, round(t_ga, 4), 'pop30×gen60', '最优' if key(v_ga) == key(v_ip) else '次优'])
        for r in rows[-5:]:
            print(r)
    with open(OUT / 'q1_scaling.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['放大倍数k', '箱数', '方法', 'N', 'T_s', 'E_kWh', '时间_s', '规模/状态', '结果'])
        for r in rows:
            w.writerow([x if not isinstance(x, float) else round(x, 4) for x in r])


if __name__ == '__main__':
    main()
