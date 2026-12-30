# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题一：组批算法对比。

同一物理计算（common）、同一可行性判定、同一字典序目标 N > T > E。
方法：
  M1 ★模式化整数规划（HiGHS 分支定界，全局精确）
  M2 动态规划（剩余需求向量为状态，字典序精确）
  M3 CP-SAT 直接求解原始"货箱→架次"指派模型（紧凑模型 + 能耗查表，用来对照模式化重构的价值）
  M4 FFD：首次适应递减（按质量、体积降序），新开架次取载量最大机型，装完后逐架次降级为 (T,E) 最优的可行机型
  M5 贪心最大装载：每步选"装载质量最大"的可行批次模式（平手取箱数多、单位质量能耗低）
  M6 遗传算法：货箱排列编码 + 最优切分解码（Prins 2004 split）+ OX 交叉 + 交换/逆序变异，10 个随机种子
输出：03_结果/compare/q1_methods.csv、q1_methods_by_area.csv、q1_ga_seeds.csv、q1_compare_summary.json
"""
import csv
import json
import math
import random
import time

import numpy as np

import q1_backend as bk
from q1_core import (Q1Model, SITES, TYPES, CATS, CAT_MASS, CAT_VOL_L, GTYPES, VOL_CAP_L,
                     deliverable_demand, enum_patterns, feasible_energy, qmax)
from q1_dp_check import dp_lex

OUT = bk.ROOT / '03_结果' / 'compare'
OUT.mkdir(parents=True, exist_ok=True)
ORDER = ('N', 'T', 'E')
RHOS = (0.20, 0.30, 0.33)
GA_SEEDS = range(10)


def write_csv(name, header, rows):
    with open(OUT / name, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def key(v):
    """字典序比较键（带舍入容差）"""
    return (v[0], round(v[1], 6), round(v[2], 9))


# ------------------------------------------------------------------ 公共评价
def sortie_eval(g, s, x, rho):
    """单架次可行性与 (T, E)；不可行返回 None"""
    t = TYPES[g]
    mass = sum(xi * CAT_MASS[k] for xi, k in zip(x, CATS))
    vol = sum(xi * CAT_VOL_L[k] for xi, k in zip(x, CATS))
    if mass > t['Q'] or vol > VOL_CAP_L[g]:
        return None
    E = bk.rt_energy(g, s, float(mass))
    if not feasible_energy(E, g, rho):
        return None
    return bk.rt_time(g, s, sum(x)), E


def best_type(s, x, rho):
    """给定装载内容，选 (T,E) 最小的可行机型"""
    best = None
    for g in GTYPES:
        r = sortie_eval(g, s, x, rho)
        if r is not None and (best is None or (round(r[0], 6), r[1]) < (round(best[1], 6), best[2])):
            best = (g, r[0], r[1])
    return best


def plan_value(s, plan, rho, d):
    """plan: [(g, x)]；核验需求守恒与逐架次可行，返回 (N, T, E)"""
    tot = [0, 0, 0, 0]
    N, T, E = 0, 0.0, 0.0
    for g, x in plan:
        r = sortie_eval(g, s, x, rho)
        assert r is not None, (s, g, x)
        N += 1
        T += r[0]
        E += r[1]
        tot = [a + b for a, b in zip(tot, x)]
    assert tuple(tot) == tuple(d), (s, tot, d)
    return N, T, E


def cap_of(g, s, rho):
    q = qmax(g, s, rho)
    return -1.0 if math.isnan(q) else min(TYPES[g]['Q'], q)


# ------------------------------------------------------------------ M4 FFD
def ffd(s, rho, d):
    items = []
    for i, k in enumerate(CATS):
        items += [i] * d[i]
    items.sort(key=lambda i: (-CAT_MASS[CATS[i]], -CAT_VOL_L[CATS[i]]))
    g_open = max(GTYPES, key=lambda g: (cap_of(g, s, rho), VOL_CAP_L[g]))
    bins = []
    for i in items:
        for b in bins:
            x = list(b)
            x[i] += 1
            if sortie_eval(g_open, s, x, rho) is not None:
                b[i] += 1
                break
        else:
            x = [0, 0, 0, 0]
            x[i] = 1
            bins.append(x)
    return [(best_type(s, tuple(b), rho)[0], tuple(b)) for b in bins]


# ------------------------------------------------------------------ M5 贪心最大装载
def greedy_maxload(s, rho, d):
    rem = list(d)
    plan = []
    while sum(rem) > 0:
        best = None
        for p in enum_patterns(s, rho, tuple(rem)):
            k = (-p['mass'], -p['n'], p['E'] / p['mass'], p['T'])
            if best is None or k < best[0]:
                best = (k, p)
        p = best[1]
        g = best_type(s, p['x'], rho)[0]
        plan.append((g, p['x']))
        rem = [a - b for a, b in zip(rem, p['x'])]
    return plan


# ------------------------------------------------------------------ M6 遗传算法（排列 + 最优切分）
def split_decode(seq, s, rho, memo):
    """把货箱类别序列最优切分为连续段（每段一个架次，机型取 (T,E) 最优），字典序 (N,T,E)"""
    n = len(seq)
    V = [None] * (n + 1)
    V[0] = (0, 0.0, 0.0)
    pred = [None] * (n + 1)
    for i in range(n):
        if V[i] is None:
            continue
        x = [0, 0, 0, 0]
        for j in range(i, n):
            x[seq[j]] += 1
            tx = tuple(x)
            if tx not in memo:
                memo[tx] = best_type(s, tx, rho)
            bt = memo[tx]
            if bt is None:
                break          # 再加货物只会更重更大，仍不可行
            cand = (V[i][0] + 1, V[i][1] + bt[1], V[i][2] + bt[2])
            if V[j + 1] is None or key(cand) < key(V[j + 1]):
                V[j + 1] = cand
                pred[j + 1] = (i, bt[0], tx)
    plan, j = [], n
    while j > 0:
        i, g, tx = pred[j]
        plan.append((g, tx))
        j = i
    return V[n], plan[::-1]


def ga_area(s, rho, d, seed, pop=30, gens=60, pc=0.9, pm=0.3):
    rng = random.Random(seed * 1000 + SITES.index(s))
    base = []
    for i in range(4):
        base += [i] * d[i]
    n = len(base)
    memo = {}
    if n <= 1:
        v, plan = split_decode(base, s, rho, memo)
        return v, plan
    popu = [rng.sample(base, n) for _ in range(pop)]
    fit = [split_decode(ind, s, rho, memo) for ind in popu]

    def tour():
        a, b = rng.randrange(pop), rng.randrange(pop)
        return popu[a] if key(fit[a][0]) <= key(fit[b][0]) else popu[b]

    def ox(p1, p2):
        a, b = sorted(rng.sample(range(n + 1), 2))
        child = [None] * n
        child[a:b] = p1[a:b]
        need = list(p2)
        for v in p1[a:b]:
            need.remove(v)
        it = iter(need)
        return [c if c is not None else next(it) for c in child]

    for _ in range(gens):
        order = sorted(range(pop), key=lambda i: key(fit[i][0]))
        newp = [popu[order[0]], popu[order[1]]]                      # 精英保留
        while len(newp) < pop:
            c = ox(tour(), tour()) if rng.random() < pc else list(tour())
            if rng.random() < pm:
                i, j = rng.sample(range(n), 2)
                if rng.random() < 0.5:
                    c[i], c[j] = c[j], c[i]
                else:
                    i, j = min(i, j), max(i, j)
                    c[i:j + 1] = c[i:j + 1][::-1]
            newp.append(c)
        popu = newp
        fit = [split_decode(ind, s, rho, memo) for ind in popu]
    best = min(range(pop), key=lambda i: key(fit[i][0]))
    return fit[best]


# ------------------------------------------------------------------ M3 CP-SAT 原始指派模型
def cpsat_assign(s, rho, d, ub_bins, time_limit=20.0, workers=8):
    from ortools.sat.python import cp_model
    items = []
    for i in range(4):
        items += [i] * d[i]
    n = len(items)
    P = ub_bins
    Gs = [g for g in GTYPES if cap_of(g, s, rho) >= 0]
    qcap = {g: int(math.floor(cap_of(g, s, rho) + 1e-9)) for g in Gs}
    tau0 = {g: int(round(10 * bk.rt_time(g, s, 0))) for g in Gs}                  # 0.1 s
    tau1 = {g: int(round(10 * (TYPES[g]['load'] + TYPES[g]['hk']))) for g in Gs}
    maxm = sum(CAT_MASS[CATS[i]] for i in items)
    BIG = 10 ** 7            # 超过额定载重的质量：查表值取哨兵（此时该机型不会被选中）
    table = {g: [int(round(1e5 * bk.rt_energy(g, s, float(mm)))) if mm <= TYPES[g]['Q'] else BIG
                 for mm in range(maxm + 1)] for g in Gs}
    Emax = BIG
    m = cp_model.CpModel()
    z = [[m.NewBoolVar('') for _ in range(P)] for _ in range(n)]
    u = [{g: m.NewBoolVar('') for g in Gs} for _ in range(P)]
    o = [m.NewBoolVar('') for _ in range(P)]
    for b in range(n):
        m.AddExactlyOne(z[b])
    Nvar, Tterms, Eterms = [], [], []
    for p in range(P):
        m.Add(sum(u[p].values()) == o[p])
        mass = sum(CAT_MASS[CATS[items[b]]] * z[b][p] for b in range(n))
        vol = sum(CAT_VOL_L[CATS[items[b]]] * z[b][p] for b in range(n))
        cnt = sum(z[b][p] for b in range(n))
        m.Add(mass <= sum(qcap[g] * u[p][g] for g in Gs))
        m.Add(vol <= sum(VOL_CAP_L[g] * u[p][g] for g in Gs))
        for b in range(n):
            m.AddImplication(z[b][p], o[p])
        if p + 1 < P:
            m.AddImplication(o[p + 1], o[p])                                        # 架次对称性破除
        mv = m.NewIntVar(0, maxm, '')
        m.Add(mv == mass)
        for g in Gs:
            w = m.NewIntVar(0, n, '')                                               # w = cnt * u[p][g]
            m.Add(w == cnt).OnlyEnforceIf(u[p][g])
            m.Add(w == 0).OnlyEnforceIf(u[p][g].Not())
            tval = m.NewIntVar(0, Emax, '')
            m.AddElement(mv, table[g], tval)
            e = m.NewIntVar(0, Emax, '')
            m.Add(e == tval).OnlyEnforceIf(u[p][g])
            m.Add(e == 0).OnlyEnforceIf(u[p][g].Not())
            Tterms.append(tau0[g] * u[p][g] + tau1[g] * w)
            Eterms.append(e)
        Nvar.append(o[p])
    objs = {'N': sum(Nvar), 'T': sum(Tterms), 'E': sum(Eterms)}
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = workers
    solver.parameters.max_time_in_seconds = time_limit
    status_all = []
    sol = None
    for o_name in ORDER:
        m.Minimize(objs[o_name])
        if sol is not None:
            m.ClearHints()
            for b in range(n):
                for p in range(P):
                    m.AddHint(z[b][p], sol[b] == p)
        st = solver.Solve(m)
        status_all.append(solver.StatusName(st))
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None, status_all
        val = int(round(solver.ObjectiveValue()))
        sol = [next(p for p in range(P) if solver.Value(z[b][p])) for b in range(n)]
        m.Add(objs[o_name] <= val)
    plan = []
    for p in range(P):
        x = [0, 0, 0, 0]
        for b in range(n):
            if sol[b] == p:
                x[items[b]] += 1
        if sum(x):
            g = next(g for g in Gs if solver.Value(u[p][g]))
            plan.append((g, tuple(x)))
    return plan, status_all


# ------------------------------------------------------------------ 主流程
def run_rho(rho, rows_area, ga_rows):
    res = {}
    # M1 IP
    t0 = time.perf_counter()
    M = Q1Model(rho)
    y = M.lex(ORDER)
    t_ip = time.perf_counter() - t0
    v = M.values(y)
    res['M1 模式化IP(HiGHS)★'] = dict(N=v['N'], T=v['T'], E=v['E'], time=t_ip, note='全局精确')
    ip_area = {}
    for s in SITES:
        Ms = Q1Model(rho, [s])
        vs = Ms.values(Ms.lex(ORDER)) if Ms.pats else dict(N=0, T=0.0, E=0.0)
        ip_area[s] = (vs['N'], vs['T'], vs['E'])
        rows_area.append([rho, 'M1', s, *ip_area[s]])
    dem = {s: deliverable_demand(s, rho)[0] for s in SITES}

    def collect(name, fn, note=''):
        t0 = time.perf_counter()
        tot, n_opt, extra = [0, 0.0, 0.0], 0, []
        for s in SITES:
            if sum(dem[s]) == 0:
                continue
            out = fn(s)
            if out is None:
                extra.append(s)
                continue
            if isinstance(out, dict):                                   # 只返回目标值（DP）
                vals = (int(round(out['val'][0])), out['val'][1], out['val'][2])
            else:
                vals = plan_value(s, out, rho, dem[s])
            tot = [a + b for a, b in zip(tot, vals)]
            n_opt += key(vals) == key(ip_area[s])
            rows_area.append([rho, name.split()[0], s, *vals])
        res[name] = dict(N=tot[0], T=tot[1], E=tot[2], time=time.perf_counter() - t0,
                         opt_areas=n_opt, note=note + (f" 未解:{extra}" if extra else ''))

    collect('M2 动态规划', lambda s: {'val': dp_lex(s, rho, ORDER)}, '独立精确')
    collect('M4 FFD+机型选择', lambda s: ffd(s, rho, dem[s]), '启发式')
    collect('M5 贪心最大装载', lambda s: greedy_maxload(s, rho, dem[s]), '启发式')

    ub = {s: len(ffd(s, rho, dem[s])) for s in SITES if sum(dem[s])}
    cp_status = {}

    def cp_fn(s):
        plan, st = cpsat_assign(s, rho, dem[s], ub[s])
        cp_status[s] = st
        return plan
    collect('M3 CP-SAT原始指派模型', cp_fn, '精确模型(限时20s/级)')
    res['M3 CP-SAT原始指派模型']['status'] = cp_status

    # M6 GA：10 个种子
    seeds = []
    for seed in GA_SEEDS:
        t0 = time.perf_counter()
        tot, n_opt = [0, 0.0, 0.0], 0
        for s in SITES:
            if sum(dem[s]) == 0:
                continue
            val, plan = ga_area(s, rho, dem[s], seed)
            vals = plan_value(s, plan, rho, dem[s])
            tot = [a + b for a, b in zip(tot, vals)]
            n_opt += key(vals) == key(ip_area[s])
        seeds.append(dict(seed=seed, N=tot[0], T=tot[1], E=tot[2], time=time.perf_counter() - t0, opt_areas=n_opt))
        ga_rows.append([rho, seed, tot[0], round(tot[1], 1), round(tot[2], 4), round(seeds[-1]['time'], 3), n_opt])
    best = min(seeds, key=lambda d: key((d['N'], d['T'], d['E'])))
    worst = max(seeds, key=lambda d: key((d['N'], d['T'], d['E'])))
    hit = sum(key((d['N'], d['T'], d['E'])) == key((res['M1 模式化IP(HiGHS)★']['N'], res['M1 模式化IP(HiGHS)★']['T'],
                                                    res['M1 模式化IP(HiGHS)★']['E'])) for d in seeds)
    res['M6 遗传算法(10种子)'] = dict(N=worst['N'], T=worst['T'], E=worst['E'], time=float(np.mean([d['time'] for d in seeds])),
                                  opt_areas=min(d['opt_areas'] for d in seeds),
                                  note=f"最差种子；最好种子 N={best['N']},T={best['T']:.1f},E={best['E']:.4f}；{hit}/10 种子达全局最优")
    return res


def main():
    rows, rows_area, ga_rows, summ = [], [], [], {}
    for rho in RHOS:
        res = run_rho(rho, rows_area, ga_rows)
        ref = res['M1 模式化IP(HiGHS)★']
        for name, r in res.items():
            rows.append([rho, name, r['N'], round(r['T'], 1), round(r['E'], 4),
                         r['N'] - ref['N'], round(100 * (r['T'] / ref['T'] - 1), 3), round(100 * (r['E'] / ref['E'] - 1), 3),
                         round(r['time'], 4), r.get('opt_areas', 15), r.get('note', '')])
        summ[str(rho)] = {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in res.items()}
        print(f"rho={rho}")
        for name, r in res.items():
            print(f"   {name:24s} N={r['N']:3d} T={r['T']:9.1f} E={r['E']:8.4f} time={r['time']:8.3f}s "
                  f"optAreas={r.get('opt_areas', '-')} {r.get('note', '')}")
    write_csv('q1_methods.csv', ['rho', '方法', 'N', 'T_s', 'E_kWh', 'N差', 'T差_%', 'E差_%', '求解时间_s',
                                 '达到字典序最优的服务区数(共15)', '说明'], rows)
    write_csv('q1_methods_by_area.csv', ['rho', '方法', '服务区', 'N', 'T_s', 'E_kWh'],
              [[a, b, c, d, round(e, 1), round(f, 4)] for a, b, c, d, e, f in rows_area])
    write_csv('q1_ga_seeds.csv', ['rho', '种子', 'N', 'T_s', 'E_kWh', '时间_s', '达最优服务区数'], ga_rows)
    with open(OUT / 'q1_compare_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
