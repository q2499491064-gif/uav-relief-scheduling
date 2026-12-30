# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题二 F2 的"时间槽松弛"下界。

模型
- 同型的非空架次按开始时刻排序，第 k 个 g 型架次的开始时刻 ≥ σ_{g,k}：
      σ_{g,k} = max(⌊(k−1)/U_g⌋·τ_g, ⌊(k−1)/J_g⌋·(τ_g + c_g))
  τ_g：任一 g 型架次的无人机占用时长下界；c_g：任一 g 型架次的充电时长下界；U_g、J_g：无人机数、电池数。
- 箱 b 在 g 型第 k 个架次中、送往 s(b)，则 C_b ≥ σ_{g,k} + a_{g,s(b)}；
  a_{g,s}：从开始准备到在 s 交接完成的最短时长（准备 + 装 1 箱 + O01→s 最短飞行 + 交接 1 箱）。
- 每槽质量 ≤ Q_g、体积 ≤ V_g；有硬时限的箱只能进 σ+a ≤ 硬时限 的槽。
- 每个非空架次至少 1 箱，共 80 箱，所以每型取 80 个槽即覆盖全部可行方案。
- min Σ_b w_b(σ_{g,k(b)}+a_{g,s(b)}) / Σ_b w_b ≤ 任一可行方案的 F2。MILP 未证明最优时取对偶界，同样合法。

用法：python slot_lb.py [--time 600] [--cpsat-time 600] [--skip-variants]
输出：03_结果/compare/q2_lb/
"""
from __future__ import annotations

import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse
import csv
import heapq
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / '02_代码'))
from common import scenario as sc          # noqa: E402
from common.charge import t_chg            # noqa: E402
from common.energy import leg_energy, leg_time   # noqa: E402

OUT = ROOT / '03_结果' / 'compare' / 'q2_lb'
G = ['A', 'B', 'C']
SITES = list(sc.SITES)
BOX = list(sc.BOXES.values())
W_TOTAL = sum(b.pri for b in BOX)
K_SLOTS = len(BOX)                          # 每型槽数上界：非空架次数 ≤ 箱数


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- 参数
def shortest_arrival(g, via_cost):
    """O01 → s 的最短到达时长（可途经其他服务区，每经过一站加 via_cost）。Dijkstra。"""
    dist = {'O01': 0.0}
    pq, done = [(0.0, 'O01')], set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        extra = 0.0 if u == 'O01' else via_cost
        for v in SITES:
            if v != u:
                nd = d + extra + leg_time(g, u, v)
                if nd < dist.get(v, math.inf) - 1e-12:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
    return dist


def params(via='none'):
    """via：途经服务区的附加时长口径。'none' = 0（最弱假设，正式设定）；'hb' = 交接基础时间；'hbhk' = 交接 1 箱。"""
    P = {}
    for g in G:
        T = sc.TYPES[g]
        out = {s: leg_time(g, 'O01', s) for s in SITES}
        back = {s: leg_time(g, s, 'O01') for s in SITES}
        tau = T.prep + T.load + min(out.values()) + T.hb + T.hk + min(back.values())
        # 能耗下界：首段 q ≥ 0、末段 q = 0，L(q) ≤ L0、(m0+q) ≥ m0，中间段能耗 ≥ 0
        e_out = min(leg_energy(g, 'O01', s, 0.0) for s in SITES)
        e_back = min(leg_energy(g, s, 'O01', 0.0) for s in SITES)
        emin = (e_out + e_back) / T.E
        cmin = t_chg(max(0.0, 1.0 - emin), T.T_full)        # t_chg 关于返航 SOC 单调减
        vc = {'none': 0.0, 'hb': T.hb, 'hbhk': T.hb + T.hk}[via]
        dist = shortest_arrival(g, vc)
        a = {s: T.prep + T.load + dist[s] + T.hb + T.hk for s in SITES}
        direct = {s: T.prep + T.load + out[s] + T.hb + T.hk for s in SITES}
        P[g] = dict(U=len(T.uavs), J=len(T.bats), tau=tau, emin=emin, cmin=cmin, a=a, direct=direct,
                    Q=T.Q, V=T.V, out_min=min(out.values()), back_min=min(back.values()))
    return P


def sigma(p, k, use_uav=True, use_bat=True):
    t1 = ((k - 1) // p['U']) * p['tau'] if use_uav else 0.0
    t2 = ((k - 1) // p['J']) * (p['tau'] + p['cmin']) if use_bat else 0.0
    return max(t1, t2)


# ---------------------------------------------------------------- 指派模型
def build(P, K=K_SLOTS, use_uav=True, use_bat=True, use_dl=True, symbreak=True):
    """变量 (b, g, k)；约束：每箱恰一槽，每槽质量/体积容量；可选对称破缺（不改变最优值，见 README）。"""
    sig = {(g, k): sigma(P[g], k, use_uav, use_bat) for g in G for k in range(1, K + 1)}
    var = []                                              # (bi, g, k, t_lb)
    for bi, b in enumerate(BOX):
        for g in G:
            p = P[g]
            if b.w > p['Q'] + 1e-9 or b.v > p['V'] + 1e-9:
                continue
            for k in range(1, K + 1):
                t = sig[(g, k)] + p['a'][b.site]
                if use_dl and math.isfinite(b.hard_dl) and t > b.hard_dl + 1e-9:
                    continue
                var.append((bi, g, k, t))
    slots = sorted({(g, k) for _, g, k, _ in var}, key=lambda x: (G.index(x[0]), x[1]))
    sid = {s: i for i, s in enumerate(slots)}
    by_slot = {s: [] for s in slots}
    for j, (bi, g, k, _) in enumerate(var):
        by_slot[(g, k)].append(j)
    rows = []                                             # (dict j->coef, lo, hi)
    for bi in range(len(BOX)):
        rows.append(({j: 1.0 for j, v in enumerate(var) if v[0] == bi}, 1.0, 1.0))
    for s in slots:
        g = s[0]
        rows.append(({j: BOX[var[j][0]].w for j in by_slot[s]}, -np.inf, P[g]['Q']))
        rows.append(({j: BOX[var[j][0]].v for j in by_slot[s]}, -np.inf, P[g]['V'] + 1e-9))
    nsym = 0
    if symbreak:
        mcap = {g: int(P[g]['Q'] // min(b.w for b in BOX)) for g in G}   # 每槽箱数上界
        for g in G:
            ks = sorted(k for gg, k in slots if gg == g)
            for k1, k2 in zip(ks, ks[1:]):
                a1, a2 = by_slot[(g, k1)], by_slot[(g, k2)]
                if abs(sig[(g, k1)] - sig[(g, k2)]) < 1e-9:
                    # 同 σ 的槽可互换：按质量降序排列
                    r = {j: BOX[var[j][0]].w for j in a1}
                    for j in a2:
                        r[j] = r.get(j, 0.0) - BOX[var[j][0]].w
                    rows.append((r, 0.0, np.inf))
                else:
                    # 前缀性：槽 k2 非空则 k1 非空（把 k2 的整槽内容移到空的 k1 不增加目标、不破坏时限）
                    r = {j: float(mcap[g]) for j in a1}
                    for j in a2:
                        r[j] = r.get(j, 0.0) - 1.0
                    rows.append((r, 0.0, np.inf))
                nsym += 1
    A = lil_matrix((len(rows), len(var)))
    lo, hi = np.empty(len(rows)), np.empty(len(rows))
    for i, (r, l, h) in enumerate(rows):
        for j, c in r.items():
            A[i, j] = c
        lo[i], hi[i] = l, h
    c = np.array([BOX[bi].pri * t for bi, _, _, t in var])
    return dict(var=var, c=c, A=A.tocsr(), lo=lo, hi=hi, sig=sig, nsym=nsym, K=K)


def solve_milp(M, time_limit=600, relax=False):
    t0 = time.time()
    n = len(M['c'])
    res = milp(M['c'], constraints=LinearConstraint(M['A'], M['lo'], M['hi']),
               integrality=np.zeros(n) if relax else np.ones(n), bounds=Bounds(0, 1),
               options=dict(time_limit=time_limit, disp=False, mip_rel_gap=1e-7))
    dual = getattr(res, 'mip_dual_bound', None)
    obj = res.fun / W_TOTAL if res.fun is not None else None
    if relax:
        dual = res.fun                                    # LP 最优值本身就是下界
    return dict(status=int(res.status), message=str(res.message), primal=obj,
                dual=(dual / W_TOTAL if dual is not None else None), n_var=n, n_con=M['A'].shape[0],
                time_s=round(time.time() - t0, 1), x=res.x)


def solve_cpsat(M, P, time_limit=600, workers=8, hint=None):
    """同一松弛的 CP‑SAT 复核。数据取整方向保证仍是松弛：时间下取整到 0.01 s，质量/体积按精确整数（kg、L）。"""
    from ortools.sat.python import cp_model
    var = M['var']
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f'x{j}') for j in range(len(var))]
    for bi in range(len(BOX)):
        m.AddExactlyOne(x[j] for j, v in enumerate(var) if v[0] == bi)
    by_slot = {}
    for j, (bi, g, k, _) in enumerate(var):
        by_slot.setdefault((g, k), []).append(j)
    wint = {bi: int(round(b.w)) for bi, b in enumerate(BOX)}
    vint = {bi: int(round(b.v * 1000)) for bi, b in enumerate(BOX)}
    assert all(abs(b.w - wint[i]) < 1e-9 and abs(b.v * 1000 - vint[i]) < 1e-6 for i, b in enumerate(BOX))
    for (g, k), js in by_slot.items():
        m.Add(sum(wint[var[j][0]] * x[j] for j in js) <= int(math.floor(P[g]['Q'] + 1e-9)))
        m.Add(sum(vint[var[j][0]] * x[j] for j in js) <= int(math.floor(P[g]['V'] * 1000 + 1e-6)))
    cost = [int(BOX[bi].pri) * int(math.floor(t * 100 + 1e-9)) for bi, _, _, t in var]
    assert all(float(BOX[bi].pri).is_integer() for bi, _, _, _ in var)
    m.Minimize(sum(c * xi for c, xi in zip(cost, x)))
    if hint is not None:
        for j, xv in enumerate(hint):
            m.AddHint(x[j], int(round(xv)))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = workers
    s.parameters.random_seed = 20260923
    t0 = time.time()
    st = s.Solve(m)
    ok = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    return dict(status=s.StatusName(st), primal=(s.ObjectiveValue() / 100 / W_TOTAL if ok else None),
                dual=s.BestObjectiveBound() / 100 / W_TOTAL, time_s=round(time.time() - t0, 1),
                x=[s.Value(xi) for xi in x] if ok else None)


# ---------------------------------------------------------------- 主程序
def best_known():
    """问题二方案池的最小 F2 与推荐方案 F2（只读 03_结果/q2）。"""
    pool = ROOT / '03_结果' / 'q2' / 'pareto.csv'
    rows = list(csv.DictReader(open(pool, encoding='utf-8-sig')))
    fmin = min(float(r['F2']) for r in rows if float(r['pen']) == 0)
    rec = json.loads((ROOT / '03_结果' / 'q2' / 'metrics.json').read_text(encoding='utf-8'))
    f2 = rec.get('F2', rec.get('F2_加权平均送达时刻_s'))
    return fmin, (float(f2) if f2 is not None else None), len(rows)


def refresh_pool():
    """方案池更新后只刷新 best_pool_F2、recommended_F2、pool_size 与比值（下界本身不变）。"""
    f = OUT / 'lb_result.json'
    result = json.loads(f.read_text(encoding='utf-8'))
    fmin, frec, npool = best_known()
    lb = result['LB_F2']
    result.update(best_pool_F2=fmin, recommended_F2=frec, pool_size=npool,
                  ratio_best_pool_over_LB=fmin / lb, gap_best_pool_vs_LB_pct=(fmin - lb) / fmin * 100,
                  pool_refreshed=time.strftime('%Y-%m-%d %H:%M:%S'))
    f.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print('LB =', round(lb, 3), '最优池 F2 =', fmin, '推荐 F2 =', frec, '池', npool, '比值', round(fmin / lb, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--time', type=float, default=600)
    ap.add_argument('--cpsat-time', type=float, default=600)
    ap.add_argument('--variant-time', type=float, default=120)
    ap.add_argument('--skip-variants', action='store_true')
    ap.add_argument('--skip-cpsat', action='store_true')
    ap.add_argument('--refresh-pool', action='store_true',
                    help='不重算下界，只按最新的 03_结果/q2 刷新 lb_result.json 中的方案池字段与比值')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.refresh_pool:
        refresh_pool()
        return
    t0 = time.time()

    P = params('none')
    Phk = params('hbhk')
    write_csv(OUT / 'lb_params.csv',
              ['机型', '无人机数U', '电池数J', '架次占用下界τ_s', '最短去程_s', '最短回程_s', '能耗占比下界e_min',
               '充电时长下界c_min_s', 'a最小_s', 'a最大_s', '经他站更快的服务区数'],
              [[g, P[g]['U'], P[g]['J'], round(P[g]['tau'], 2), round(P[g]['out_min'], 2), round(P[g]['back_min'], 2),
                round(P[g]['emin'], 5), round(P[g]['cmin'], 2), round(min(P[g]['a'].values()), 2),
                round(max(P[g]['a'].values()), 2),
                sum(P[g]['a'][s] < P[g]['direct'][s] - 1e-9 for s in SITES)] for g in G])
    write_csv(OUT / 'lb_a.csv', ['机型', '服务区', 'a_直飞_s', 'a_最短(途经0)_s', 'a_最短(途经交接1箱)_s'],
              [[g, s, round(P[g]['direct'][s], 2), round(P[g]['a'][s], 2), round(Phk[g]['a'][s], 2)]
               for g in G for s in SITES])
    sig_rows = []
    for g in G:
        p = P[g]
        for k in range(1, 41):
            t1 = ((k - 1) // p['U']) * p['tau']
            t2 = ((k - 1) // p['J']) * (p['tau'] + p['cmin'])
            sig_rows.append([g, k, round(max(t1, t2), 2), round(t1, 2), round(t2, 2),
                             '电池' if t2 > t1 + 1e-9 else ('无人机' if t1 > t2 + 1e-9 else '相同')])
    write_csv(OUT / 'lb_sigma.csv', ['机型', 'k', 'σ_s', '无人机项_s', '电池项_s', '起作用的项'], sig_rows)

    result = dict(W_total=W_TOTAL, K_slots=K_SLOTS, params={g: {k: (round(v, 4) if isinstance(v, float) else v)
                                                                   for k, v in P[g].items() if k not in ('a', 'direct')}
                                                               for g in G})
    fmin, frec, npool = best_known()
    result.update(best_pool_F2=fmin, recommended_F2=frec, pool_size=npool, resource_relaxation_LB=1000.5)

    M = build(P)
    print('变量', len(M['var']), '对称破缺约束', M['nsym'], flush=True)
    lp = solve_milp(M, relax=True)
    print('LP', lp['status'], round(lp['dual'], 3), lp['time_s'], 's', flush=True)
    mi = solve_milp(M, args.time)
    print('MILP', mi['status'], mi['message'], 'primal', mi['primal'], 'dual', mi['dual'], mi['time_s'], 's', flush=True)
    result['LP'] = {k: v for k, v in lp.items() if k != 'x'}
    result['MILP'] = {k: v for k, v in mi.items() if k != 'x'}

    # 不加对称破缺的同一模型（检验对称破缺不改变最优值）
    M0 = build(P, symbreak=False)
    mi0 = solve_milp(M0, args.variant_time)
    print('MILP 无对称破缺', mi0['status'], mi0['primal'], mi0['dual'], mi0['time_s'], 's', flush=True)
    result['MILP_no_symbreak'] = {k: v for k, v in mi0.items() if k != 'x'}

    if not args.skip_cpsat:
        cs = solve_cpsat(M, P, args.cpsat_time, hint=mi['x'])
        print('CP-SAT', cs['status'], cs['primal'], cs['dual'], cs['time_s'], 's', flush=True)
        result['CPSAT'] = {k: v for k, v in cs.items() if k != 'x'}

    # 最优指派（MILP 可行解）
    if mi['x'] is not None:
        rows, slot_rows = [], {}
        for j, xv in enumerate(mi['x']):
            if xv > 0.5:
                bi, g, k, t = M['var'][j]
                b = BOX[bi]
                rows.append([b.id, b.site, b.pri, g, k, round(M['sig'][(g, k)], 2), round(P[g]['a'][b.site], 2),
                             round(t, 2), (b.hard_dl if math.isfinite(b.hard_dl) else '')])
                sr = slot_rows.setdefault((g, k), [g, k, round(M['sig'][(g, k)], 2), 0, 0.0, 0.0, 0.0])
                sr[3] += 1
                sr[4] += b.w
                sr[5] += b.v
                sr[6] += b.pri
        rows.sort(key=lambda r: (G.index(r[3]), r[4], r[0]))
        write_csv(OUT / 'lb_assignment.csv',
                  ['货箱编号', '服务区', '优先系数', '机型', '槽k', 'σ_s', 'a_s', '送达时刻下界_s', '硬时限_s'], rows)
        write_csv(OUT / 'lb_slots.csv', ['机型', '槽k', 'σ_s', '箱数', '质量_kg', '体积_m3', '优先系数和'],
                  [r[:4] + [round(r[4], 1), round(r[5], 3), r[6]] for r in
                   sorted(slot_rows.values(), key=lambda r: (G.index(r[0]), r[1]))])

    # 消融：各组成部分对下界的贡献（MILP 对偶界，限时）
    if not args.skip_variants:
        var_rows = []
        for name, kw, PP in [('完整（正式口径）', {}, P),
                             ('去掉电池项', dict(use_bat=False), P),
                             ('去掉无人机项', dict(use_uav=False), P),
                             ('去掉硬时限过滤', dict(use_dl=False), P),
                             ('σ≡0（只剩到达时长 a）', dict(use_uav=False, use_bat=False), P)]:
            if name.startswith('完整'):
                r = mi
            else:
                r = solve_milp(build(PP, **kw), args.variant_time)
            var_rows.append([name, round(r['dual'], 3) if r['dual'] is not None else '',
                             round(r['primal'], 3) if r['primal'] is not None else '', r['status'], r['time_s']])
            print('变体', var_rows[-1], flush=True)
        write_csv(OUT / 'lb_variants.csv', ['模型', '下界(对偶界)F2_s', '松弛最优值(可行解)_s', '状态', '用时_s'], var_rows)
        result['variants'] = var_rows

    lb = max(v for v in [result['MILP']['dual'], result.get('CPSAT', {}).get('dual')] if v is not None)
    result['LB_F2'] = lb
    result['ratio_best_pool_over_LB'] = fmin / lb
    result['gap_best_pool_vs_LB_pct'] = (fmin - lb) / fmin * 100
    result['runtime_s'] = round(time.time() - t0, 1)
    (OUT / 'lb_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print('LB =', round(lb, 3), '最优池 F2 =', fmin, '比值', round(fmin / lb, 4))


if __name__ == '__main__':
    main()
