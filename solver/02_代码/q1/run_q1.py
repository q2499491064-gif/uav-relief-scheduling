# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题一主程序（基准 rho = 0.20）。

输出（03_结果/q1/，CSV 为 UTF-8-BOM）：
    max_payload.csv / max_payload_wide.csv   最大安全载荷（机型 × 服务区）
    q1_batches.csv                           推荐组批方案（列同模板 Q1_单点组批）
    q1_batches_ext.csv                       推荐方案扩展列（箱型构成、利用率、临界 rho 等）
    q1_area_summary.csv                      各服务区汇总
    q1_payoff.csv                            6 种字典序的支付表
    q1_pareto.csv                            三目标非支配解（epsilon-约束精确枚举）
    q1_eps_curves.csv                        给定架次数 N 时的最小 E、最小 T
    q1_weighted.csv                          归一化加权扫描
    q1_single_type.csv                       单一机型组批方案对比
    q1_area_tradeoff.csv                     各服务区 N-E-T 权衡曲线
    q1_summary.json                          关键数字汇总
运行：python run_q1.py（默认使用 common；设 Q1_BACKEND=probe 仅用于调试，输出到 _probe 子目录）
"""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

import q1_backend as bk
from q1_core import (Q1Model, SITES, TYPES, BOXES, CATS, CAT_MASS, CAT_VOL_L, GTYPES, DEMAND,
                     qmax, rho1, rho2, cap, assign_boxes, enum_patterns)

RHO = 0.20
OUT = bk.ROOT / '03_结果' / 'q1'
if bk.BACKEND != 'common':
    OUT = OUT / '_probe'
OUT.mkdir(parents=True, exist_ok=True)
ORDERS = [('N', 'T', 'E'), ('N', 'E', 'T'), ('T', 'N', 'E'), ('T', 'E', 'N'), ('E', 'N', 'T'), ('E', 'T', 'N')]
REC_ORDER = ('N', 'T', 'E')          # 推荐主方案优先级（论证见论文问题一）


def write_csv(name, header, rows):
    with open(OUT / name, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def r4(x):
    return round(float(x), 4)


def mix_str(v):
    return f"A{v['NA']}/B{v['NB']}/C{v['NC']}"


# ------------------------------------------------------------------ 1. 最大安全载荷
def payload_tables():
    rows, wide, info = [], [], {}
    for s in SITES:
        d, maxdem, H, hu, hd = bk.leg_geom_os(s)
        wrow = [s]
        for g in GTYPES:
            t = TYPES[g]
            q = qmax(g, s, RHO)
            if bk.max_payload_common is not None:            # 与 common.max_payload 交叉核对
                qc = bk.max_payload_common(g, s, RHO)
                assert (math.isnan(q) and math.isnan(qc)) or abs(q - qc) < 1e-6, (g, s, q, qc)
            e0, eq = bk.rt_energy(g, s, 0.0), bk.rt_energy(g, s, t['Q'])
            neck = '不可达' if math.isnan(q) else ('额定载重' if q >= t['Q'] - 1e-12 else '返航能量')
            rows.append([g, s, round(d, 1), round(maxdem, 1), round(H, 1), round(hu, 1), round(hd, 1),
                         round(bk.rt_flight(g, s), 1), r4(e0), r4(eq), r4(cap(g, RHO)),
                         round(q, 2), neck, r4(rho1(g, s)), r4(rho2(g, s)), round(100 * (1 - e0 / t['E']), 2)])
            wrow.append(round(q, 2))
            info[(g, s)] = dict(q=q, neck=neck)
        wide.append(wrow)
    write_csv('max_payload.csv',
              ['机型', '服务区', '水平距离_m', '航段最高DEM_m', '巡航海拔_m', '去程爬升_m', '去程下降_m',
               '往返飞行时间_s', '空载往返能耗_kWh', '满载往返能耗_kWh', '允许能耗_kWh', '最大安全载荷_kg',
               '瓶颈', '载荷临界rho1', '可达临界rho2', '空载返航SOC_%'], rows)
    write_csv('max_payload_wide.csv', ['服务区', 'A型_kg', 'B型_kg', 'C型_kg'], wide)
    return info


# ------------------------------------------------------------------ 2. 支付表
def payoff(M):
    res = {}
    for od in ORDERS:
        y = M.lex(od)
        res[''.join(od)] = (M.values(y), y)
    ideal = {k: min(v[k] for v, _ in res.values()) for k in ('N', 'E', 'T')}
    nadir = {k: max(v[k] for v, _ in res.values()) for k in ('N', 'E', 'T')}
    rows = []
    for od, (v, _) in res.items():
        rows.append([' > '.join(od), v['N'], r4(v['E']), round(v['T'], 1), round(v['F'], 1),
                     v['NA'], v['NB'], v['NC'],
                     round(100 * (v['N'] / ideal['N'] - 1), 2), round(100 * (v['E'] / ideal['E'] - 1), 3),
                     round(100 * (v['T'] / ideal['T'] - 1), 2)])
    write_csv('q1_payoff.csv', ['优先级', 'N', 'E_kWh', 'T_s', '纯飞行时间_s', 'A架次', 'B架次', 'C架次',
                                'N偏离理想_%', 'E偏离理想_%', 'T偏离理想_%'], rows)
    return res, ideal, nadir


# ------------------------------------------------------------------ 3. 非支配解
def dominates(a, b, eps=(1e-9, 1e-7, 1e-4)):
    ka = (a['N'], a['E'], a['T'])
    kb = (b['N'], b['E'], b['T'])
    le = all(x <= y + e for x, y, e in zip(ka, kb, eps))
    lt = any(x < y - e for x, y, e in zip(ka, kb, eps))
    return le and lt


def pareto(M, n_lo, n_hi, dT=0.01):
    """对每个 N=n，用 epsilon-约束逐步收紧 T 上界，精确枚举 (E,T) 前沿；再做三维非支配筛选"""
    pts = []
    for n in range(n_lo, n_hi + 1):
        base = [(M.c['N'], n + 1e-6), (-M.c['N'], -n + 1e-6)]
        tau = None
        while True:
            extra = list(base) + ([(M.c['T'], tau)] if tau is not None else [])
            y = M.lex(('E', 'T'), extra)
            if y is None:
                break
            v = M.values(y)
            pts.append(dict(v, y=y))
            tau = v['T'] - dT
    nd = [p for p in pts if not any(dominates(q, p) for q in pts)]
    uniq = []
    for p in sorted(nd, key=lambda p: (p['N'], p['E'], p['T'])):
        if not any(abs(p['E'] - q['E']) < 1e-7 and abs(p['T'] - q['T']) < 1e-4 and p['N'] == q['N'] for q in uniq):
            uniq.append(p)
    return pts, uniq


def eps_curves(M, n_lo, n_hi):
    rows = []
    for n in range(n_lo, n_hi + 1):
        base = [(M.c['N'], n + 1e-6), (-M.c['N'], -n + 1e-6)]
        vE = M.values(M.lex(('E', 'T'), base))
        vT = M.values(M.lex(('T', 'E'), base))
        rows.append([n, r4(vE['E']), round(vE['T'], 1), mix_str(vE), round(vT['T'], 1), r4(vT['E']), mix_str(vT)])
    write_csv('q1_eps_curves.csv', ['N', '最小E_kWh', '该解T_s', '该解机型结构', '最小T_s', '该解E_kWh', '该解机型结构2'], rows)
    return rows


# ------------------------------------------------------------------ 4. 加权扫描
def weighted(M, ideal, nadir, step=0.05, aug=1e-3):
    """增广加权和：min sum_i (w_i + aug) f_i / scale_i，aug>0 避免零权重产生弱有效解"""
    rows, seen = [], {}
    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)
    for norm in ('理想-最差', '相对理想'):
        for wN in grid:
            for wE in grid:
                wT = round(1 - wN - wE, 4)
                if wT < -1e-9:
                    continue
                if norm == '理想-最差':
                    sc = {k: (nadir[k] - ideal[k]) if nadir[k] - ideal[k] > 1e-12 else 1.0 for k in 'NET'}
                else:
                    sc = {k: ideal[k] for k in 'NET'}
                c = ((wN + aug) * M.c['N'] / sc['N'] + (wE + aug) * M.c['E'] / sc['E']
                     + (wT + aug) * M.c['T'] / sc['T'])
                y = M.solve(c)
                v = M.values(y)
                # 帕累托抛光：HiGHS 绝对间隙容差约 1e-6，可能停在目标差 <1e-6 的弱有效解；
                # 在不劣化 N、T、E 的前提下再做一次字典序改进，得到（弱）占优它的有效解
                y = M.lex(('E', 'T', 'N'), [(M.c['N'], v['N'] + 1e-6), (M.c['T'], v['T'] + 1e-3),
                                            (M.c['E'], v['E'] + 1e-9)])
                v = M.values(y)
                key = (v['N'], round(v['E'], 6), round(v['T'], 3))
                seen.setdefault(norm, {}).setdefault(key, 0)
                seen[norm][key] += 1
                rows.append([norm, wN, wE, wT, v['N'], r4(v['E']), round(v['T'], 1), mix_str(v)])
    write_csv('q1_weighted.csv', ['归一化', 'w_N', 'w_E', 'w_T', 'N', 'E_kWh', 'T_s', '机型结构'], rows)
    return {norm: [dict(N=k[0], E=k[1], T=k[2], count=c) for k, c in d.items()] for norm, d in seen.items()}


# ------------------------------------------------------------------ 5. 单一机型与分区权衡
def single_type():
    rows, out = [], {}
    for gs in (['A'], ['B'], ['C'], ['A', 'B'], ['B', 'C'], ['A', 'C'], GTYPES):
        M = Q1Model(RHO, gtypes=gs)
        y = M.lex(REC_ORDER)
        if y is None:
            rows.append([''.join(gs), '不可行', '', '', ''])
            continue
        v = M.values(y)
        out[''.join(gs)] = v
        rows.append([''.join(gs), v['N'], r4(v['E']), round(v['T'], 1), mix_str(v)])
    write_csv('q1_single_type.csv', ['可用机型', 'N', 'E_kWh', 'T_s', '机型结构'], rows)
    return out


def area_tradeoff(extra_n=3):
    rows = []
    for s in SITES:
        M = Q1Model(RHO, [s])
        n0 = M.values(M.lex(('N', 'T', 'E')))['N']
        for n in range(n0, n0 + extra_n + 1):
            base = [(M.c['N'], n + 1e-6), (-M.c['N'], -n + 1e-6)]
            yE, yT = M.lex(('E', 'T'), base), M.lex(('T', 'E'), base)
            if yE is None:
                continue
            vE, vT = M.values(yE), M.values(yT)
            rows.append([s, n, r4(vE['E']), round(vE['T'], 1), mix_str(vE), round(vT['T'], 1), r4(vT['E']), mix_str(vT)])
    write_csv('q1_area_tradeoff.csv', ['服务区', 'N', '最小E_kWh', '该解T_s', '该解机型', '最小T_s', '该解E_kWh', '该解机型2'], rows)
    return rows


# ------------------------------------------------------------------ 6. 推荐方案输出
def export_plan(M, y):
    plan, undelivered = assign_boxes(M, y)
    assert not undelivered
    # common.eval_sortie 独立复核每个架次
    check = None
    if bk.BACKEND == 'common':
        from common.sortie import eval_sortie
        check = 0.0
        for r in plan:
            ev = eval_sortie(r['g'], [r['s']], {r['s']: r['boxes']}, start=0.0, rho=RHO)
            assert ev.feasible, (r['sid'], ev.reasons)
            assert abs(ev.E - r['E']) < 1e-9 and abs(ev.duration - r['T']) < 1e-6, r['sid']
            assert abs(ev.mass - r['mass']) < 1e-9 and abs(ev.volume - r['vol']) < 1e-9
            check = max(check, abs(ev.E - r['E']), abs(ev.duration - r['T']))
    rows, ext = [], []
    for r in plan:
        t = TYPES[r['g']]
        rows.append([r['sid'], r['s'], r['g'], ','.join(r['boxes']), r['mass'], round(r['vol'], 3),
                     round(r['T'], 1), r4(r['E']), round(100 * r['soc'], 2)])
        qm = qmax(r['g'], r['s'], RHO)
        ext.append([r['sid'], r['s'], r['g'], r['n'], *r['x'], r['mass'], round(r['vol'], 3),
                    round(r['mass'] / min(t['Q'], qm) * 100, 1), round(r['vol'] / t['V'] * 100, 1),
                    round(r['T'], 1), round(r['F'], 1), r4(r['E']), round(100 * r['soc'], 2), r4(r['rc']),
                    ','.join(b for b in r['boxes'] if next(x for x in BOXES if x['id'] == b)['first'])])
    write_csv('q1_batches.csv', ['架次编号', '服务区编号', '机型编号', '货箱编号列表', '总质量（kg）', '总体积（m³）',
                                 '往返时间（s）', '架次能耗（kWh）', '返航SOC（%）'], rows)
    write_csv('q1_batches_ext.csv', ['架次编号', '服务区', '机型', '箱数', '医疗', '饮用水', '食品', '卫生',
                                     '总质量_kg', '总体积_m3', '质量利用率_%(相对min(Q,qmax))', '体积利用率_%',
                                     '往返时间_s', '纯飞行时间_s', '能耗_kWh', '返航SOC_%', '该架次临界rho',
                                     '含首批货箱'], ext)
    area = []
    for s in SITES:
        ps = [r for r in plan if r['s'] == s]
        area.append([s, sum(DEMAND[s]), sum(n * CAT_MASS[k] for n, k in zip(DEMAND[s], CATS)),
                     round(sum(n * CAT_VOL_L[k] for n, k in zip(DEMAND[s], CATS)) / 1000, 3), len(ps),
                     sum(r['g'] == 'A' for r in ps), sum(r['g'] == 'B' for r in ps), sum(r['g'] == 'C' for r in ps),
                     r4(sum(r['E'] for r in ps)), round(sum(r['T'] for r in ps), 1), round(sum(r['F'] for r in ps), 1)])
    write_csv('q1_area_summary.csv', ['服务区', '需求箱数', '需求质量_kg', '需求体积_m3', '架次数', 'A架次', 'B架次',
                                      'C架次', '能耗_kWh', '作业时间_s', '纯飞行时间_s'], area)
    return plan, check


def structure_shares(plan):
    """固定成本占比：空载往返能耗 / 总能耗；（准备+基础交接+飞行）/ 总作业时间"""
    E = sum(r['E'] for r in plan)
    E0 = sum(bk.rt_energy(r['g'], r['s'], 0.0) for r in plan)
    T = sum(r['T'] for r in plan)
    T0 = sum(bk.rt_time(r['g'], r['s'], 0) for r in plan)
    return dict(E_fixed_share=E0 / E, T_fixed_share=T0 / T, E_fixed=E0, T_fixed=T0)


def dominance_B_over_A():
    """检验：任一 A 型可行模式，B 型同样可行，且能耗、时间都更小"""
    total = ok = 0
    worst = dict(dE=-1e9, dT=-1e9)
    for s in SITES:
        pa = {p['x']: p for p in enum_patterns(s, RHO, gtypes=['A'])}
        pb = {p['x']: p for p in enum_patterns(s, RHO, gtypes=['B'])}
        for x, p in pa.items():
            total += 1
            q = pb.get(x)
            if q and q['E'] < p['E'] and q['T'] < p['T']:
                ok += 1
                worst['dE'] = max(worst['dE'], q['E'] - p['E'])
                worst['dT'] = max(worst['dT'], q['T'] - p['T'])
    return dict(A_patterns=total, dominated_by_B=ok, max_E_diff=worst['dE'], max_T_diff=worst['dT'])


def nd_filter(pts):
    nd = [p for p in pts if not any(dominates(q, p) for q in pts)]
    uniq = []
    for p in sorted(nd, key=lambda p: (p['N'], p['E'], p['T'])):
        if not any(p['N'] == q['N'] and abs(p['E'] - q['E']) < 1e-7 and abs(p['T'] - q['T']) < 1e-4 for q in uniq):
            uniq.append(p)
    return uniq


def pareto_decomposed(rho, extra_levels=2):
    """分区分解法：目标可加且各服务区独立，全局非支配集 = 各服务区非支配集的
    Minkowski 和再做非支配筛选。单服务区前沿用 epsilon-约束精确枚举。"""
    total = None
    for s in SITES:
        M = Q1Model(rho, [s])
        if len(M.pats) == 0:
            continue
        n0 = M.values(M.lex(('N', 'T', 'E')))['N']
        nE = M.values(M.lex(('E', 'N', 'T')))['N']
        _, nd = pareto(M, n0, nE + extra_levels)
        pts = [dict(N=p['N'], E=p['E'], T=p['T'], NA=p['NA'], NB=p['NB'], NC=p['NC'], F=p['F']) for p in nd]
        if total is None:
            total = pts
        else:
            total = nd_filter([{k: a[k] + b[k] for k in a} for a in total for b in pts])
    return total


def pareto_multi_rho(rhos=(0.20, 0.25, 0.30, 0.33, 0.35)):
    """不同 rho 下的三目标非支配解，用于说明"余量越大，N/T 与 E 的冲突越强" """
    rows, out = [], {}
    for rho in rhos:
        nd = pareto_decomposed(rho)
        out[rho] = len(nd)
        for i, p in enumerate(nd):
            rows.append([rho, i + 1, p['N'], r4(p['E']), round(p['T'], 1), mix_str(p)])
    write_csv('q1_pareto_multi_rho.csv', ['rho', '序号', 'N', 'E_kWh', 'T_s', '机型结构'], rows)
    return out


def main():
    t0 = time.time()
    info = payload_tables()
    M = Q1Model(RHO)
    res, ideal, nadir = payoff(M)
    y_rec = res[''.join(REC_ORDER)][1]
    v_rec = M.values(y_rec)
    n_lo = int(ideal['N'])
    n_hi = max(v['N'] for v, _ in res.values()) + 3
    allpts, nd = pareto(M, n_lo, n_hi)
    write_csv('q1_pareto.csv', ['序号', 'N', 'E_kWh', 'T_s', '纯飞行时间_s', 'A架次', 'B架次', 'C架次', '是否推荐方案'],
              [[i + 1, p['N'], r4(p['E']), round(p['T'], 1), round(p['F'], 1), p['NA'], p['NB'], p['NC'],
                '是' if (p['N'] == v_rec['N'] and abs(p['E'] - v_rec['E']) < 1e-7 and abs(p['T'] - v_rec['T']) < 1e-4) else '']
               for i, p in enumerate(nd)])
    curves = eps_curves(M, n_lo, n_hi)
    wsum = weighted(M, ideal, nadir)
    single = single_type()
    atr = area_tradeoff()
    plan, check = export_plan(M, y_rec)
    shares = structure_shares(plan)
    dom = dominance_B_over_A()
    multi = pareto_multi_rho()

    summary = dict(
        backend=bk.BACKEND, rho=RHO, patterns=len(M.pats),
        max_payload={f"{g}-{s}": round(info[(g, s)]['q'], 4) for g in GTYPES for s in SITES},
        energy_bound_cells=[f"{g}-{s}:{info[(g, s)]['q']:.2f}" for g in GTYPES for s in SITES
                            if info[(g, s)]['neck'] == '返航能量'],
        ideal=ideal, nadir=nadir,
        payoff={k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, (v, _) in res.items()},
        recommended=dict(order=' > '.join(REC_ORDER), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in v_rec.items()}),
        pareto=[{k: (round(p[k], 4) if isinstance(p[k], float) else p[k]) for k in ('N', 'E', 'T', 'F', 'NA', 'NB', 'NC')} for p in nd],
        pareto_candidates_evaluated=len(allpts),
        pareto_size_by_rho={str(k): v for k, v in multi.items()},
        weighted_solutions=wsum,
        single_type={k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in single.items()},
        fixed_cost_shares={k: round(v, 4) for k, v in shares.items()},
        dominance_B_over_A=dom,
        eval_sortie_max_abs_diff=check,
        runtime_s=round(time.time() - t0, 1),
    )
    with open(OUT / 'q1_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in ('backend', 'recommended', 'ideal', 'pareto', 'fixed_cost_shares',
                                              'dominance_B_over_A', 'single_type', 'runtime_s')},
                     ensure_ascii=False, indent=1))
    print('energy-bound cells:', summary['energy_bound_cells'])
    print('weighted:', json.dumps(wsum, ensure_ascii=False))
    print('eps curves:'); [print('  ', r) for r in curves]


if __name__ == '__main__':
    main()
