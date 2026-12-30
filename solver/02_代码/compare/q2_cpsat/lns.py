# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""M3 的分解求解器：基于集合划分的"固定—优化"大邻域搜索（CP-SAT 子问题 + 邻域内动态枚举补列）。

全局模型（model.py）有上万个列副本，CP-SAT 在限时内很难从热启动解继续改进。本模块反复执行：
    1) 从当前解中选出一小组架次（邻近服务区 / 时间窗 / 同型连续 / 随机 / 尾部，共 5 种邻域）"释放"，
       其余架次保持被选中（开始时刻仍可调整）；
    2) 被释放的货箱构成子集合划分：候选列 = 池中所有"只含被释放货箱"的列 + 在被释放货箱上完全枚举的
       单站 / 两站 / 三站新列（动态补列，保留能耗最低与加权交付偏移最小两种访问顺序）；
    3) 子问题仍是"选列 + 排程"的 CP-SAT 模型（同样的累积约束、时限、字典序上一层的上界），限时数秒求解；
    4) 若当前阶段目标严格变好（或持平时以一定概率接受以增加多样性），更新当前解。
子问题是全局模型在"保留列必选、其余列只能从被释放货箱中选"限制下的精确子模型，因此任何接受的解
都是全局模型的可行解。
"""
from __future__ import annotations

import itertools
import math
import random
import time
from collections import Counter, defaultdict

from ortools.sat.python import cp_model

from common import scenario as sc
from compare.q2_cpsat import pool as P
from compare.q2_cpsat.model import STAGES, col_data, copies_allowed, list_schedule_int
from q2.core import TYPES

NUAV = {g: len(sc.TYPES[g].uavs) for g in TYPES}
NBAT = {g: len(sc.TYPES[g].bats) for g in TYPES}


# ============================================================================ 解（列空间）
def eval_cols(sol, cdm):
    """sol: [(Col, S_int)]；cdm: {key: ColData}。返回模型单位的各层目标。"""
    F1 = F1p = Cm = E4 = 0
    for c, S in sol:
        d = cdm[c.key]
        F1p += d.W * S + d.K
        for a, D, w in d.grp:
            F1 += w * max(0, S + a - D)
        Cm = max(Cm, S + d.du)
        E4 += d.e4
    return {'F1': F1, 'F2': F1p, 'Cmax': Cm, 'N': len(sol), 'E': E4}


def shift_cols(sol, cdm):
    """整数左移（与 model.M3Model.shift 相同）。"""
    order = sorted(range(len(sol)), key=lambda i: (sol[i][1], i))
    cd = [cdm[c.key] for c, _ in sol]
    seq = defaultdict(list)
    for i in order:
        seq[cd[i].g].append(i)
    sh = list_schedule_int(cd, seq, NUAV, NBAT)
    if any(sh[i] > sol[i][1] for i in range(len(sol))):
        return sol
    return [(sol[i][0], sh[i]) for i in range(len(sol))]


# ============================================================================ 邻域内动态枚举
def _subs_free(g, s, free):
    T = sc.TYPES[g]
    ks = [k for k in P.SITE_CLS[s] if free.get(k, 0) > 0]
    out = []
    for cc in itertools.product(*[range(free[k] + 1) for k in ks]):
        if not any(cc):
            continue
        d = {k: c for k, c in zip(ks, cc) if c}
        m = sum(P.MASS[k] * c for k, c in d.items())
        v = sum(P.VOL[k] * c for k, c in d.items())
        if m <= T.Q + P.TOL and v <= T.V + P.TOL:
            out.append((d, m, v))
    return out


def enum_free(free, R2=5000.0, R3=4500.0, cap2=1500, cap3=1000, ratio_C2=0.5, ratio3=0.6):
    """在被释放货箱（free: {类: 箱数}）上枚举单站 / 两站 / 三站列（只保留可行列；两站、三站各设组合数上限）。"""
    sites = sorted({P.SITE[k] for k, c in free.items() if c > 0})
    out = []
    for g in TYPES:
        T = sc.TYPES[g]
        subs = {s: _subs_free(g, s, free) for s in sites}
        for s in sites:
            for d, m, v in subs[s]:
                c = P.make_col(g, (s,), P.norm_cnt(d))
                if c is not None:
                    out.append(c)
        pairs = [(s1, s2) for s1, s2 in itertools.combinations(sites, 2) if P.dist(s1, s2) <= R2]
        per_pair = max(200, cap2 // max(1, len(pairs)))           # 组合数上限按站对均分
        for s1, s2 in pairs:
            combos = []
            for a, ma, va in subs[s1]:
                for b, mb, vb in subs[s2]:
                    m, v = ma + mb, va + vb
                    if m > T.Q + P.TOL or v > T.V + P.TOL:
                        continue
                    r = max(m / T.Q, v / T.V)
                    if g == 'C' and r < ratio_C2:
                        continue
                    combos.append((-r, a, b))
            combos.sort(key=lambda t: t[0])                         # 装载率高者优先
            for _, a, b in combos[:per_pair]:
                out += P.best_orders(g, (s1, s2), P.norm_cnt({**a, **b}))
        n3 = 0
        for comb in itertools.combinations(sites, 3):
            if any(P.dist(x, y) > R3 for x, y in itertools.combinations(comb, 2)):
                continue
            for parts in itertools.product(*[subs[s] for s in comb]):
                m = sum(x[1] for x in parts)
                v = sum(x[2] for x in parts)
                if m > T.Q + P.TOL or v > T.V + P.TOL or max(m / T.Q, v / T.V) < ratio3:
                    continue
                d = {}
                for x in parts:
                    d.update(x[0])
                out += P.best_orders(g, comb, P.norm_cnt(d))
                n3 += 1
                if n3 >= cap3:
                    break
            if n3 >= cap3:
                break
    return out


# ============================================================================ 子问题
class SubResult:
    def __init__(self, sol, status, val, t):
        self.sol, self.status, self.val, self.t = sol, status, val, t


def solve_sub(kept, freed, cand, cdm, stage, bounds, H, time_limit, workers, seed, archive=None, t_ref=0.0,
              fix_kept=False):
    """kept: [(Col, S)] 必选；freed: [(Col, S)] 被释放（作热启动）；cand: 候选列 [Col]（均 ⊆ 被释放货箱）。
    fix_kept=True 时保留架次的开始时刻也固定（子问题只把新列排进剩余资源轮廓，求解快；事后整体左移），
    否则保留架次的开始时刻可变。stage：本阶段目标；bounds：{层: 上界}（模型单位）。
    返回 SubResult（sol 为完整解 [(Col, S)]）。"""
    m = cp_model.CpModel()
    LE = cp_model.LinearExpr
    free = Counter()
    for c, _ in freed:
        for k, n in c.cnt:
            free[k] += n
    # 候选列副本
    items = []                     # (Col, fixed_present)
    for c, _ in kept:
        items.append((c, True))
    first = {}
    for c in cand:
        u = min(min(free[k] // n for k, n in c.cnt), copies_allowed(c.cnt))
        if u <= 0 or c.key in first:
            continue
        first[c.key] = len(items)
        for _ in range(u):
            items.append((c, False))
    n = len(items)
    cd = [cdm[c.key] for c, _ in items]
    x, S = [], []
    iu, ib = defaultdict(list), defaultdict(list)
    for i, ((c, fixed), d) in enumerate(zip(items, cd)):
        if fixed and fix_kept:
            s0 = kept[i][1]
            s = m.new_int_var(s0, s0, f's{i}')
        else:
            s = m.new_int_var(0, d.ub, f's{i}')
        S.append(s)
        if fixed:
            x.append(None)
            iu[d.g].append(m.new_fixed_size_interval_var(s, d.du, f'u{i}'))
            ib[d.g].append(m.new_fixed_size_interval_var(s, d.db, f'b{i}'))
        else:
            b = m.new_bool_var(f'x{i}')
            x.append(b)
            m.add(s == 0).only_enforce_if(~b)
            iu[d.g].append(m.new_optional_fixed_size_interval_var(s, d.du, b, f'u{i}'))
            ib[d.g].append(m.new_optional_fixed_size_interval_var(s, d.db, b, f'b{i}'))
            if i > 0 and items[i - 1][0] is c and not items[i - 1][1]:
                m.add_implication(b, x[i - 1])
                m.add(S[i - 1] <= s).only_enforce_if(b)
    for g in TYPES:
        if iu[g]:
            m.add_cumulative(iu[g], [1] * len(iu[g]), NUAV[g])
            m.add_cumulative(ib[g], [1] * len(ib[g]), NBAT[g])
    cover = defaultdict(list)
    for i, (c, fixed) in enumerate(items):
        if not fixed:
            for k, nn in c.cnt:
                cover[k].append((i, nn))
    for k, need in free.items():
        if not cover[k]:
            return None
        m.add(LE.weighted_sum([x[i] for i, _ in cover[k]], [nn for _, nn in cover[k]]) == need)

    def lit(i):
        return 1 if x[i] is None else x[i]

    # 各层表达式
    f1_cap = bounds.get('F1')
    tv, tw = [], []
    for i, d in enumerate(cd):
        for a, D, w in d.grp:
            hi = d.ub + a - D
            if hi <= 0:
                continue
            if f1_cap is not None:
                hi = min(hi, f1_cap // w)
            if hi <= 0:
                m.add(S[i] <= D - a)
                continue
            t = m.new_int_var(0, hi, 't')
            m.add(t >= S[i] + a - D)
            tv.append(t)
            tw.append(w)
    fixed_K = sum(cd[i].K for i in range(n) if x[i] is None)
    opt = [i for i in range(n) if x[i] is not None]
    ex = {
        'F1': LE.weighted_sum(tv, tw) if tv else None,
        'F2': LE.weighted_sum(S + [x[i] for i in opt], [d.W for d in cd] + [cd[i].K for i in opt]) + fixed_K,
        'N': LE.sum([x[i] for i in opt]) + (n - len(opt)),
        'E': LE.weighted_sum([x[i] for i in opt], [cd[i].e4 for i in opt]) + sum(cd[i].e4 for i in range(n)
                                                                                  if x[i] is None),
    }
    if stage == 'Cmax' or 'Cmax' in bounds:
        cm = m.new_int_var(0, H, 'cmax')
        for i, d in enumerate(cd):
            if x[i] is None:
                m.add(cm >= S[i] + d.du)
            else:
                m.add(cm >= S[i] + d.du * x[i])
        ex['Cmax'] = cm
    for st, b in bounds.items():
        if st in ex and ex[st] is not None and st != stage:
            m.add(ex[st] <= b)
    if ex.get(stage) is None:
        return None
    m.minimize(ex[stage])
    # 热启动：kept 原开始时刻 + freed 各列（候选中同列依次占副本）
    used = Counter()
    hint_S = {i: s for i, (_, s) in enumerate(kept)}
    for c, s in sorted(freed, key=lambda t: t[1]):
        j = first.get(c.key)
        if j is None:
            break
        j += used[c.key]
        used[c.key] += 1
        hint_S[j] = s
    for i in range(n):
        m.add_hint(S[i], hint_S.get(i, 0))
        if x[i] is not None:
            m.add_hint(x[i], i in hint_S)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = seed
    cb = None
    if archive is not None:
        cb = _SubCB(archive, items, x, S, stage, t_ref)
    t0 = time.time()
    st = solver.solve(m, cb) if cb else solver.solve(m)
    dt = time.time() - t0
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return SubResult(None, st, None, dt)
    sol = [(c, int(solver.value(S[i]))) for i, (c, fixed) in enumerate(items)
           if x[i] is None or solver.boolean_value(x[i])]
    return SubResult(sol, st, None, dt)


class _SubCB(cp_model.CpSolverSolutionCallback):
    def __init__(self, archive, items, x, S, stage, t_ref):
        super().__init__()
        self.archive, self.items, self.x, self.S, self.stage, self.t_ref = archive, items, x, S, stage, t_ref

    def on_solution_callback(self):
        sol = [(c, int(self.value(self.S[i]))) for i, (c, fixed) in enumerate(self.items)
               if self.x[i] is None or self.boolean_value(self.x[i])]
        self.archive.add(sol, f'{self.stage}·LNS', time.time() - self.t_ref)


# ============================================================================ 邻域选择
def _neighborhood(sol, rng, kmin=3, kmax=6):
    n = len(sol)
    idx = list(range(n))
    kind = rng.choice(['site', 'site', 'time', 'type', 'random', 'tail'])
    k = rng.randint(kmin, kmax)
    if kind == 'site':
        s0 = rng.choice(sc.SITES)
        order = sorted(sc.SITES, key=lambda s: P.dist(s0, s) + rng.random() * 800)
        chosen = set()
        for s in order:
            add = [i for i in idx if s in sol[i][0].route and i not in chosen]
            if chosen and len(chosen) + len(add) > kmax:
                break
            chosen.update(add)
            if len(chosen) >= k:
                break
        return kind, sorted(chosen)
    if kind == 'time':
        cm = max(S for _, S in sol)
        t = rng.uniform(0, cm)
        return kind, sorted(sorted(idx, key=lambda i: abs(sol[i][1] - t) + rng.random() * 500)[:k])
    if kind == 'type':
        g = rng.choice([g for g in TYPES if any(c.g == g for c, _ in sol)])
        own = sorted([i for i in idx if sol[i][0].g == g], key=lambda i: sol[i][1])
        j = rng.randrange(len(own))
        chosen = own[max(0, j - k // 2): max(0, j - k // 2) + max(2, k - 2)]
        others = [i for i in idx if i not in chosen]
        chosen = chosen + rng.sample(others, min(2, len(others)))
        return kind, sorted(chosen)
    if kind == 'tail':
        return kind, sorted(sorted(idx, key=lambda i: -(sol[i][1] + rng.random() * 600))[:k])
    return kind, sorted(rng.sample(idx, min(k, n)))


# ============================================================================ 主循环
def lns(sol, pool, H, stage, bounds, time_budget, sub_time=5.0, workers=8, seed=0, archive=None, log=print,
        accept_equal=0.3, max_enum=4000, t_ref=None, debug=False, p_fix=0.7, max_cand=1200):
    """sol: [(Col, S_int)] 当前完整可行解；pool: P.Pool（新列会加入其中，src='nb'）。
    返回 (最好解, 统计)。bounds 为上一层的上界（模型单位）。"""
    rng = random.Random(seed)
    t_ref = time.time() if t_ref is None else t_ref
    cdm = {}

    def cdata(c):
        d = cdm.get(c.key)
        if d is None:
            d = cdm[c.key] = col_data(c, H)
        return d

    pool_by_cls = defaultdict(list)        # 类 -> 含该类的池列（按列 key 去重）
    for c in pool:
        if cdata(c).ub >= 0:
            for k, _ in c.cnt:
                pool_by_cls[k].append(c)
    for c, _ in sol:
        cdata(c)
    cur = shift_cols(sol, cdm)
    cur_v = eval_cols(cur, cdm)[stage]
    best, best_v = cur, cur_v
    stats = Counter()
    t0 = time.time()
    it = 0
    while time.time() - t0 < time_budget:
        it += 1
        kind, fr = _neighborhood(cur, rng)
        if not fr:
            continue
        freed = [cur[i] for i in fr]
        kept = [cur[i] for i in range(len(cur)) if i not in set(fr)]
        free = Counter()
        for c, _ in freed:
            for k, n in c.cnt:
                free[k] += n
        # 候选列：池中 ⊆ free 的列 + 邻域内枚举的新列
        cand = {}
        for k in free:
            for c in pool_by_cls[k]:
                if c.key not in cand and all(free.get(kk, 0) >= nn for kk, nn in c.cnt):
                    cand[c.key] = c
        new = enum_free(free) if sum(free.values()) <= 36 else []
        if len(new) > max_enum:
            new = rng.sample(new, max_enum)
        for c in new:
            if c.key not in cand:
                cand[c.key] = c
        for c in cand.values():
            cdata(c)
        cand = [c for c in cand.values() if cdm[c.key].ub >= 0]
        if len(cand) > max_cand:            # 控制子问题规模（过大时 CP-SAT 在数秒内连热启动解都来不及载入）
            cand = rng.sample(cand, max_cand)
        keys = {x.key for x in cand}
        for c, _ in freed:                  # 被释放的列一定在候选中（保证热启动可行）
            if c.key not in keys:
                cand.append(c)
                keys.add(c.key)
        left = time_budget - (time.time() - t0)
        if left < 0.5:
            break
        fk = rng.random() < p_fix
        res = solve_sub(kept, freed, cand, cdm, stage, bounds, H, min(sub_time, left), workers, rng.randrange(10 ** 6),
                        archive, t_ref, fix_kept=fk)
        stats[f'{kind}_tried'] += 1
        kind = kind + ('·固定保留' if fk else '')
        if res is None or res.sol is None:
            stats['fail'] += 1
            if debug:
                log(f'  [LNS·{stage}] it={it} {kind} 释放 {len(fr)} 架次/{sum(free.values())} 箱 候选 {len(cand)} 列 '
                    f'-> 无解 {None if res is None else res.status} {0 if res is None else res.t:.1f}s')
            continue
        new_sol = shift_cols(res.sol, cdm)
        v = eval_cols(new_sol, cdm)[stage]
        stats['optimal'] += res.status == cp_model.OPTIMAL
        if debug:
            log(f'  [LNS·{stage}] it={it} {kind} 释放 {len(fr)} 架次/{sum(free.values())} 箱 候选 {len(cand)} 列 -> '
                f'{"OPT" if res.status == cp_model.OPTIMAL else "FEAS"} {res.t:.1f}s 值 {v}（当前 {cur_v}）')
        if v < cur_v or (v == cur_v and rng.random() < accept_equal):
            if v < cur_v:
                stats[f'{kind}_improve'] += 1
            cur, cur_v = new_sol, v
            for c, _ in cur:
                if pool.add(c, 'nb'):
                    stats['new_cols'] += 1
                    for k, _n in c.cnt:
                        pool_by_cls[k].append(c)
            if v < best_v:
                best, best_v = cur, v
                if archive is not None:
                    archive.add(best, f'{stage}·LNS', time.time() - t_ref)
                log(f'[LNS·{stage}] it={it} t={time.time() - t0:.0f}s {kind} 改进 -> {best_v}（候选 {len(cand)} 列）')
    stats['iters'] = it
    return best, dict(stats)
