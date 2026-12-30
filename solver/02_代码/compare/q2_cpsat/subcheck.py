# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""排程子问题最优性佐证（解码器正确性）：固定架次集合（机型、访问顺序、各站货箱都不变），
只把无人机分配、电池分配和开始时刻交给 CP-SAT 精确求解，与列表调度解码器 q2.core.decode 的结果比较。

    cd 02_代码
    python compare/q2_cpsat/subcheck.py                       # 默认对象：ALNS 最优解（种子 9）
    python compare/q2_cpsat/subcheck.py --solution 名称=路径/solution.json ... --time 300

模型（时间单位 0.1 s，与 ceil01 一致；开始时刻取 0.1 s 网格，与结果表精度一致）：
    S_p ∈ [0, ub_p]，ub_p 由硬时限 ⌊10(hard − off)⌋ 与时域决定；
    y_pu ∈ {0,1}：架次 p 由同型无人机 u 执行，Σ_u y_pu = 1，可选区间 [S_p, S_p + ⌈10·dur_p⌉) 存在 ⇔ y_pu，
        每架无人机 AddNoOverlap；
    z_pk ∈ {0,1}：架次 p 使用同型电池 k，Σ_k z_pk = 1，可选区间 [S_p, S_p + ⌈10·(dur_p + chg_p)⌉)（占用 + 充电）
        存在 ⇔ z_pk，每组电池 AddNoOverlap（左闭右开，首尾相接允许）；
    目标字典序：F1（加权延迟）→ F2（Σ w_b·C_b）→ Cmax。
不同机型的无人机、电池互不共享，子问题按机型可分解：F2 = Σ_g F2_g，且在 F2 取最优的前提下
Cmax = max_g min{Cmax_g | F2_g = F2_g*}。因此按机型分别求解（更易证明最优），另用全体架次的
AddCumulative 联合模型交叉验证（两者最优值必须一致）。
输出：03_结果/compare/q2_cpsat/subproblem_check.csv（及 subproblem_detail.json）。
"""
from __future__ import annotations

import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from ortools.sat.python import cp_model  # noqa: E402

from common import paths  # noqa: E402
from common import scenario as sc  # noqa: E402
from compare.q2_cpsat.model import STATUS, dn10, up10  # noqa: E402
from q2.core import TYPES, W_TOTAL, Sortie, decode  # noqa: E402

OUT = CODE.parent / '03_结果' / 'compare' / 'q2_cpsat'
ALNS_BEST = CODE.parent / '03_结果' / 'compare' / 'q2_alns' / 'best' / 'solution.json'


def load_solution(path):
    """ALNS 方案 JSON（{g: [...]} 或 {"meta":…, "sol": {g: [...]}}）-> {g: [Sortie]}。"""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(data, dict) and 'sol' in data:
        data = data['sol']
    return {g: [Sortie(x[0], x[1], x[2]) for x in lst] for g, lst in data.items() if g in TYPES}


def _data(p: Sortie, H: int):
    du, db = up10(p.dur), up10(p.dur + p.chg)
    ub = H - du
    grp = []                   # (a, D, w)
    K = W = 0
    for off, bd in zip(p.offs, p.bdata):
        a = up10(off)
        for w, due, hard in bd:
            grp.append((a, int(round(due * 10)), int(w)))
            K += int(w) * a
            W += int(w)
            if hard < math.inf:
                ub = min(ub, dn10(hard - off))
    return du, db, ub, grp, K, W


def solve_type(g, ps, H, S_dec, time_limit, workers, explicit=True, log=print):
    """单机型子问题（或 g=None 时的全体联合累积模型）。ps: [Sortie]；S_dec: 解码器开始时刻（0.1 s 整数，作热启动）。
    返回 dict（各阶段状态、值、界、用时与最优开始时刻）。"""
    m = cp_model.CpModel()
    D = [_data(p, H) for p in ps]
    S = [m.new_int_var(0, max(0, d[2]), f's{i}') for i, d in enumerate(D)]
    types = sorted({p.g for p in ps})
    if explicit:
        for gg in types:
            T = sc.TYPES[gg]
            idx = [i for i, p in enumerate(ps) if p.g == gg]
            for res, dur_i, n_res in (('u', 0, len(T.uavs)), ('b', 1, len(T.bats))):   # D[i] = (du, db, ub, ...)
                lits = {i: [m.new_bool_var(f'{res}{i}_{r}') for r in range(n_res)] for i in idx}
                for i in idx:
                    m.add_exactly_one(lits[i])
                for r in range(n_res):
                    m.add_no_overlap([m.new_optional_fixed_size_interval_var(S[i], D[i][dur_i], lits[i][r], f'{res}{i}{r}')
                                      for i in idx])
                # 同型资源完全相同：对称性破缺——第 j 个架次（按列表顺序）只能用前 j+1 个资源
                for j, i in enumerate(idx):
                    for r in range(j + 1, n_res):
                        m.add(lits[i][r] == 0)
    else:
        for gg in types:
            T = sc.TYPES[gg]
            idx = [i for i, p in enumerate(ps) if p.g == gg]
            m.add_cumulative([m.new_fixed_size_interval_var(S[i], D[i][0], f'u{i}') for i in idx], [1] * len(idx),
                             len(T.uavs))
            m.add_cumulative([m.new_fixed_size_interval_var(S[i], D[i][1], f'b{i}') for i in idx], [1] * len(idx),
                             len(T.bats))
    tv, tw = [], []
    for i, d in enumerate(D):
        for a, Dd, w in d[3]:
            hi = d[2] + a - Dd
            if hi > 0:
                t = m.new_int_var(0, hi, f't{i}_{a}_{Dd}')
                m.add(t >= S[i] + a - Dd)
                tv.append(t)
                tw.append(w)
    LE = cp_model.LinearExpr
    exprs = {'F1': LE.weighted_sum(tv, tw) if tv else None,
             'F2': LE.weighted_sum(S, [d[5] for d in D]) + sum(d[4] for d in D)}
    cmax = m.new_int_var(0, H, 'cmax')
    for i, d in enumerate(D):
        m.add(cmax >= S[i] + d[0])
    exprs['Cmax'] = cmax
    out = {'stages': []}
    for i, v in enumerate(S_dec):
        m.add_hint(S[i], v)
    sol = list(S_dec)
    for st in ('F1', 'F2', 'Cmax'):
        e = exprs[st]
        if e is None:
            out['stages'].append((st, 'OPTIMAL', 0, 0, 0.0, 0.0))
            continue
        m.minimize(e)
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = time_limit
        s.parameters.num_workers = workers
        t0, c0 = time.time(), time.process_time()
        r = s.solve(m)
        dt = time.time() - t0
        cpu = time.process_time() - c0
        name = STATUS.get(r, str(r))
        if r not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(f'{g} 子问题 {st} 阶段未找到可行解：{name}')
        val = int(round(s.objective_value))
        bnd = int(math.floor(s.best_objective_bound + 1e-9))
        sol = [int(s.value(x)) for x in S]
        out['stages'].append((st, name, val, bnd, round(dt, 2), round(cpu, 2)))
        log(f'  [{g or "联合"}{"·显式分配" if explicit else "·累积"}] {st}: {name} 值 {val} 界 {bnd} 用时 {dt:.1f}s')
        m.add(e <= val)
        m.clear_hints()
        for i, v in enumerate(sol):
            m.add_hint(S[i], v)
    out['S'] = sol
    return out


def dp_exact(ps, H, ub_extra=None, incumbent=None):
    """单机型精确动态规划（子集 DP + Pareto 支配），与 CP-SAT 独立的第二种精确方法。
    依据：目标（F2 与 Cmax）对开始时刻单调不减，任一可行排程按开始时刻排序后做列表调度
    （取最早空闲无人机与最早充满电池），每个架次开始时刻只会提前 ⇒ 存在最优解是某个排列的列表调度；
    而列表调度中后续架次开始时刻不早于当前时刻 t，故资源空闲时刻可截断为 max(·, t) 后比较支配。
    ub_extra：额外的开始时刻上界（如 F1 = 0 时的期望时间约束）。返回 (F2 模型值, Cmax 模型值, 状态数)。"""
    g = ps[0].g
    T = sc.TYPES[g]
    nu, nb = len(T.uavs), len(T.bats)
    D = [_data(p, H) for p in ps]
    n = len(ps)
    du = [d[0] for d in D]
    db = [d[1] for d in D]
    W = [d[5] for d in D]
    ub = [min(d[2], ub_extra[i] if ub_extra else d[2]) for i, d in enumerate(D)]
    K0 = sum(d[4] for d in D)
    layer = {0: [(0, (0,) * nu, (0,) * nb)]}
    nstates = 0
    for _ in range(n):
        nxt = {}
        for mask, states in layer.items():
            rem = [j for j in range(n) if not mask >> j & 1]
            for cost, U, B in states:
                t = U[0] if U[0] > B[0] else B[0]
                if any(ub[j] < t for j in rem):
                    continue                              # 某个剩余架次已不可能按时开始
                for j in rem:
                    U2 = tuple(sorted([u if u > t else t for u in U[1:]] + [t + du[j]]))
                    B2 = tuple(sorted([b if b > t else t for b in B[1:]] + [t + db[j]]))
                    c2 = cost + W[j] * t
                    if incumbent is not None:
                        t2 = U2[0] if U2[0] > B2[0] else B2[0]
                        lb = c2 + t2 * sum(W[k] for k in rem if k != j)
                        if lb + K0 > incumbent:
                            continue
                    nxt.setdefault(mask | 1 << j, []).append((c2, U2, B2))
        layer = {}
        for mask, sts in nxt.items():                     # Pareto 过滤
            sts.sort()
            keep = []
            for c, U, B in sts:
                if not any(all(a <= b for a, b in zip(U0, U)) and all(a <= b for a, b in zip(B0, B))
                           for c0, U0, B0 in keep):
                    keep.append((c, U, B))
            layer[mask] = keep
            nstates += len(keep)
    full = layer.get((1 << n) - 1, [])
    if not full:
        return None, None, nstates
    best = min(full, key=lambda s: (s[0], max(s[1])))
    return best[0] + K0, max(best[1]), nstates


def real_eval(ps, S01):
    """给定 0.1 s 整数开始时刻，按真实时长与交付偏移计算 F1、F2、Cmax（与解码器同口径）。"""
    F1 = F1p = 0.0
    Cm = 0.0
    for p, s in zip(ps, S01):
        S = s / 10.0
        Cm = max(Cm, S + p.dur)
        for k in range(len(p.route)):
            C = S + p.offs[k]
            for w, due, hard in p.bdata[k]:
                F1 += w * max(0.0, C - due)
                F1p += w * C
    return F1, F1p / W_TOTAL, Cm


def check_one(name, seqs, time_limit=300.0, workers=8, log=print, cross=True):
    sch = decode(seqs)
    m = sch.metrics
    log(f'[{name}] 解码器：N={m.N} F1={m.F1:.3f} F2={m.F2:.3f} Cmax={m.Cmax:.1f}')
    H = up10(1.5 * m.Cmax + 1000.0)
    # 解码器开始时刻（按 Sortie 对象对应）
    S_of = {id(pl.sortie): int(round(pl.S * 10)) for pl in sch.placed}
    res = {'对象': name, 'N': m.N, '解码器': {'F1': m.F1, 'F2': m.F2, 'Cmax': m.Cmax}, '按机型': {}}
    all_ps, all_S = [], []
    per_type_S = {}
    tot_time = 0.0
    tot_cpu = 0.0
    statuses = []
    bnd_F2 = 0
    dp_ok, dp_F2, dp_C, dp_time = True, 0, 0, 0.0
    for g in TYPES:
        ps = seqs.get(g, [])
        if not ps:
            continue
        Sd = [S_of[id(p)] for p in ps]
        r = solve_type(g, ps, H, Sd, time_limit, workers, explicit=True, log=log)
        res['按机型'][g] = r['stages']
        per_type_S[g] = r['S']
        all_ps += ps
        all_S += r['S']
        tot_time += sum(x[4] for x in r['stages'])
        tot_cpu += sum(x[5] for x in r['stages'])
        statuses += [x[1] for x in r['stages'] if x[0] in ('F2', 'Cmax')]
        bnd_F2 += next(x[3] for x in r['stages'] if x[0] == 'F2')
        # 独立精确方法：子集动态规划（F1 = 0 时以期望时间为开始时刻上界）
        Dd = [_data(p, H) for p in ps]
        dec_F2 = sum(d[5] * s + d[4] for d, s in zip(Dd, Sd))
        dec_C = max(s + d[0] for d, s in zip(Dd, Sd))
        ub_due = [min((Dx - a for a, Dx, w in d[3]), default=H) for d in Dd] if m.F1 <= 1e-9 else None
        t0 = time.time()
        f2g, cg, nst = dp_exact(ps, H, ub_due, incumbent=dec_F2)
        dts = time.time() - t0
        dp_time += dts
        log(f'  [{g}·动态规划] F2 {f2g}（解码器 {dec_F2}） Cmax {cg}（解码器 {dec_C}） 状态数 {nst} 用时 {dts:.1f}s')
        res['按机型'][g] = {'CP-SAT': r['stages'], 'DP': {'F2': f2g, 'Cmax': cg, '解码器F2': dec_F2, '解码器Cmax': dec_C,
                                                         '状态数': nst, '用时_s': round(dts, 2)}}
        if f2g is None:
            dp_ok = False
        else:
            dp_F2 += f2g
            dp_C = max(dp_C, cg)
    F1c, F2c, Cc = real_eval(all_ps, all_S)
    # Cmax 的最优值 = 各机型 min Cmax_g（F2_g 取最优）的最大者；下界同理取最大
    cm_bnd = max(next(x[3] for x in res['按机型'][g]['CP-SAT'] if x[0] == 'Cmax') for g in res['按机型']) / 10.0
    status = 'OPTIMAL' if all(s == 'OPTIMAL' for s in statuses) else 'FEASIBLE'
    # DP 的模型值 -> 真实值：F2 常数差（⌈10·off⌉ 与 10·off 之差）对给定架次集合固定，用 CP-SAT 解换算
    Dall = [_data(p, H) for p in all_ps]
    cp_model_F2 = sum(d[5] * s + d[4] for d, s in zip(Dall, all_S))
    res['CP-SAT'] = {'F1': F1c, 'F2': F2c, 'Cmax': Cc, '状态': status, 'F2下界': bnd_F2 / 10.0 / W_TOTAL,
                     'Cmax下界': cm_bnd, '用时_s': round(tot_time, 2), 'CPU_s': round(tot_cpu, 2)}
    dec_F2m = sum(v['DP']['解码器F2'] for v in res['按机型'].values())
    dec_Cm = max(v['DP']['解码器Cmax'] for v in res['按机型'].values())
    if dp_ok:
        res['DP'] = {'F2': F2c + (dp_F2 - cp_model_F2) / 10.0 / W_TOTAL, 'F2_模型': dp_F2, 'Cmax_模型': dp_C,
                     '解码器F2_模型': dec_F2m, '解码器Cmax_模型': dec_Cm,
                     '无损': dp_F2 == dec_F2m and dp_C == dec_Cm, '用时_s': round(dp_time, 2)}
    else:
        res['DP'] = None
    # 交叉验证：全体架次的 AddCumulative 联合模型
    if cross:
        Sd_all = [S_of[id(p)] for p in all_ps]
        rc = solve_type(None, all_ps, H, Sd_all, time_limit, workers, explicit=False, log=log)
        F1x, F2x, Cx = real_eval(all_ps, rc['S'])
        res['累积模型交叉验证'] = {'F2': F2x, 'Cmax': Cx, 'stages': rc['stages']}
    else:
        F2x = Cx = float('nan')
        res['累积模型交叉验证'] = {'F2': F2x, 'Cmax': Cx, 'stages': []}
    log(f'[{name}] CP-SAT：F2={F2c:.3f} Cmax={Cc:.1f} {status}；累积模型 F2={F2x:.3f} Cmax={Cx:.1f}')
    return res


HDR = ['对象', '架次数', '解码器F2_s', '解码器Cmax_s', 'CP-SAT_F2_s', 'CP-SAT_Cmax_s', '状态', 'F2下界_s', 'Cmax下界_s',
       '用时_s', 'CPU_s', 'DP_F2_s', 'DP状态', 'DP用时_s', '累积模型F2_s', '累积模型Cmax_s', '结论']


def load_sorties_csv(path):
    """任一算法导出的 sorties.csv -> {g: [Sortie]}（同型按开始时刻排序，即列表调度顺序）。"""
    rows = []
    with open(path, encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            route = [x for x in r['访问服务区顺序'].split('-') if x != 'O01']
            boxes = [b.strip() for b in r['货箱编号列表'].split(',') if b.strip()]
            loads = {s: [b for b in boxes if sc.BOXES[b].site == s] for s in route}
            rows.append((float(r['开始时刻（s）']), r['架次编号'], Sortie(r['机型编号'], route, loads)))
    rows.sort(key=lambda t: (t[0], t[1]))
    return {g: [p for _, _, p in rows if p.g == g] for g in TYPES}


def load_any(path):
    path = Path(path)
    return load_sorties_csv(path) if path.suffix.lower() == '.csv' else load_solution(path)


def row_of(nm, r):
    d, c, dp = r['解码器'], r['CP-SAT'], r['DP']
    same = abs(d['F2'] - c['F2']) < 1e-6 and abs(d['Cmax'] - c['Cmax']) < 0.051
    if dp is not None and dp['无损']:
        concl = ('动态规划精确证明最优，且与解码器相等：列表调度解码器在该架次集合上无损（F2 与 Cmax 均最优）'
                 + ('；CP-SAT 亦证明最优' if c['状态'] == 'OPTIMAL' else
                    '；CP-SAT 显式分配模型在限时内找到同值解但未闭合界'))
    elif c['状态'] == 'OPTIMAL' and same:
        concl = 'CP-SAT 证明最优且与解码器相等：列表调度解码器在该架次集合上无损'
    elif dp is not None:
        dF2 = d['F2'] - dp['F2']
        dC = (dp['解码器Cmax_模型'] - dp['Cmax_模型']) / 10
        if dF2 > 1e-6 and dC >= 0:
            concl = (f'解码器次优：按 F2→Cmax 字典序的精确最优排程 F2 少 {dF2:.3f} s（{100 * dF2 / d["F2"]:.3f}%）、'
                     f'Cmax 少 {dC:.1f} s')
        elif dF2 > 1e-6:
            concl = (f'解码器在 F2 上次优：精确最优排程 F2 少 {dF2:.3f} s（{100 * dF2 / d["F2"]:.3f}%），但 Cmax 多 '
                     f'{-dC:.1f} s（解码器方案 Cmax 更小，两者互不支配；在 δ=1% 容差字典序下解码器方案更优）')
        else:
            concl = f'F2 与解码器相同，精确排程 Cmax 少 {dC:.1f} s'
    else:
        concl = f'未证明最优；CP-SAT 最好解与解码器差 ΔF2={d["F2"] - c["F2"]:.3f} s'
    return [nm, r['N'], round(d['F2'], 3), round(d['Cmax'], 1), round(c['F2'], 3), round(c['Cmax'], 1),
            c['状态'], round(c['F2下界'], 3), round(c['Cmax下界'], 1), c['用时_s'], c['CPU_s'],
            '' if dp is None else round(dp['F2'], 3), '' if dp is None else 'OPTIMAL（精确 DP）',
            '' if dp is None else dp['用时_s'],
            '' if not r['累积模型交叉验证']['stages'] else round(r['累积模型交叉验证']['F2'], 3),
            '' if not r['累积模型交叉验证']['stages'] else round(r['累积模型交叉验证']['Cmax'], 1), concl]


def append_rows(new_rows, new_detail):
    """把新对象追加进 subproblem_check.csv / subproblem_detail.json（同名对象先删除再追加）。"""
    path = OUT / 'subproblem_check.csv'
    old = []
    if path.exists():
        with open(path, encoding='utf-8-sig', newline='') as f:
            old = [list(r.values()) for r in csv.DictReader(f)]
    names = {r[0] for r in new_rows}
    rows = [r for r in old if r[0] not in names] + new_rows
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(HDR)
        w.writerows(rows)
    dpath = OUT / 'subproblem_detail.json'
    det = json.loads(dpath.read_text(encoding='utf-8')) if dpath.exists() else []
    det = [x for x in det if x.get('对象') not in names] + new_detail
    dpath.write_text(json.dumps(det, ensure_ascii=False, indent=1, default=str), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--solution', nargs='*', default=[], help='名称=solution.json 路径（ALNS 格式）')
    ap.add_argument('--append', nargs='*', default=[],
                    help='只检验这些对象并追加进已有 CSV：标签=路径（ALNS 格式 solution.json 或任一 sorties.csv）')
    ap.add_argument('--time', type=float, default=120.0, help='重点对象：每个阶段每个机型的 CP-SAT 限时 s')
    ap.add_argument('--time-other', type=float, default=20.0, help='其余种子：CP-SAT 限时 s（DP 不限时）')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.append:
        rows, detail = [], []
        for x in a.append:
            nm, _, pth = x.partition('=')
            r = check_one(nm, load_any(pth), a.time, min(8, a.workers), cross=True)
            r['来源文件'] = paths.rel(pth)
            rows.append(row_of(nm, r))
            detail.append(r)
        append_rows(rows, detail)
        for r in rows:
            print(r)
        return
    e0 = CODE.parent / '03_结果' / 'compare' / 'q2_alns' / 'runs' / 'E0'
    objs = [('(a) ALNS v1 种子 9 最优解（F2=2510.462，Cmax=7381.1；原 best/solution.json，ALNS 重跑后已被覆盖，'
             '本目录 alns_v1_seed9_solution.json 为其保存副本）', OUT / 'alns_v1_seed9_solution.json', True)]
    for sd in (7, 4):
        objs.append((f'ALNS E0 种子 {sd}（{"F2 最优" if sd == 7 else "δ=1% 规则选中"}）', e0 / f'seed{sd}' / 'solution.json',
                     True))
    for sd in (1, 2, 3, 5, 6, 8, 9, 10):
        objs.append((f'ALNS E0 种子 {sd}', e0 / f'seed{sd}' / 'solution.json', False))
    for x in a.solution:
        nm, _, pth = x.partition('=')
        objs.append((nm, Path(pth), True))
    rows, detail = [], []
    for nm, pth, key in objs:
        if not Path(pth).exists():
            print(f'跳过 {nm}：{pth} 不存在')
            continue
        r = check_one(nm, load_any(pth), a.time if key else a.time_other, min(8, a.workers), cross=key)
        d, c, dp = r['解码器'], r['CP-SAT'], r['DP']
        same = abs(d['F2'] - c['F2']) < 1e-6 and abs(d['Cmax'] - c['Cmax']) < 0.051
        if dp is not None and dp['无损']:
            concl = ('动态规划精确证明最优，且与解码器相等：列表调度解码器在该架次集合上无损（F2 与 Cmax 均最优）'
                     + ('；CP-SAT 亦证明最优' if c['状态'] == 'OPTIMAL' else
                        '；CP-SAT 显式分配模型在限时内找到同值解但未闭合界'))
        elif c['状态'] == 'OPTIMAL' and same:
            concl = 'CP-SAT 证明最优且与解码器相等：列表调度解码器在该架次集合上无损'
        elif dp is not None:
            concl = (f'解码器与精确最优的差距：ΔF2={d["F2"] - dp["F2"]:.3f} s，'
                     f'ΔCmax(模型)={(dp["解码器Cmax_模型"] - dp["Cmax_模型"]) / 10:.1f} s')
        else:
            concl = f'未证明最优；CP-SAT 最好解与解码器差 ΔF2={d["F2"] - c["F2"]:.3f} s'
        rows.append([nm, r['N'], round(d['F2'], 3), round(d['Cmax'], 1), round(c['F2'], 3), round(c['Cmax'], 1),
                     c['状态'], round(c['F2下界'], 3), round(c['Cmax下界'], 1), c['用时_s'], c['CPU_s'],
                     '' if dp is None else round(dp['F2'], 3), '' if dp is None else 'OPTIMAL（精确 DP）',
                     '' if dp is None else dp['用时_s'],
                     '' if not r['累积模型交叉验证']['stages'] else round(r['累积模型交叉验证']['F2'], 3),
                     '' if not r['累积模型交叉验证']['stages'] else round(r['累积模型交叉验证']['Cmax'], 1), concl])
        detail.append(r)
    rows.append(['(b) ALNS v1 种子 2（F2=2531.867，Cmax=6557.9，N=23）', 23, 2531.867, 6557.9, '', '', '未做', '', '',
                 '', '', '', '', '', '', '', '架次集合无法从现有文件还原（v1 只保存了最优种子的 solution.json，且 ALNS 已按 '
                 'E0 重跑覆盖）；E0 重跑后 10 个种子的方案均已在上表逐一复核，其中种子 4 为 δ=1% 规则选中的方案'])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'subproblem_check.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['对象', '架次数', '解码器F2_s', '解码器Cmax_s', 'CP-SAT_F2_s', 'CP-SAT_Cmax_s', '状态', 'F2下界_s',
                    'Cmax下界_s', '用时_s', 'CPU_s', 'DP_F2_s', 'DP状态', 'DP用时_s', '累积模型F2_s', '累积模型Cmax_s',
                    '结论'])
        w.writerows(rows)
    (OUT / 'subproblem_detail.json').write_text(json.dumps(detail, ensure_ascii=False, indent=1, default=str),
                                                encoding='utf-8')
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
