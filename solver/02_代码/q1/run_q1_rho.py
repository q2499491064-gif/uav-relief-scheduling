# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题一：返航安全余量 rho 的灵敏度分析。

理论依据（见论文问题一的返航安全余量分析）：
  * 模式 x 可行 <=> rho <= rho_x := 1 - E_{g,s}(x)/E^use_g，模式能耗与 rho 无关；
  * 故可行模式集随 rho 单调收缩，任一字典序最优值是 rho 的阶梯函数，
    只可能在某个模式临界值 rho_x 的右侧跳变；
  * 当前最优解在其所用模式全部可行时保持最优，故可由"所用模式的最小临界值"逐段跳跃，
    精确求出全部突变点（不依赖扫描步长）。

输出（03_结果/q1/）：
    q1_rho_qmax.csv            rho 扫描（0.05–0.45，步长 0.01）下各机型各服务区最大安全载荷（长表）
    q1_rho_qmax_wide.csv       同上（宽表，列 = 机型-服务区）
    q1_rho_critical.csv        各机型各服务区的载荷临界 rho1、可达临界 rho2、单箱可送临界
    q1_rho_box_critical.csv    各服务区各物资的"单箱可送临界 rho"（取最优机型）及全交付临界 rho*
    q1_rho_sensitivity.csv     rho 扫描下的组批结果（推荐优先级 N>T>E 与能耗最优 E>N>T）
    q1_rho_area_intervals.csv  各服务区推荐方案的精确分段（区间内方案不变）
    q1_rho_breakpoints.csv     全局突变点（N/T/E/机型结构发生变化的 rho）
    q1_rho_summary.json
"""
import csv
import json
import math
import time

import numpy as np

import q1_backend as bk
from q1_core import (Q1Model, SITES, TYPES, CATS, CAT_MASS, GTYPES, DEMAND, BOXES,
                     qmax, rho1, rho2, rho_of_load)

OUT = bk.ROOT / '03_结果' / 'q1'
if bk.BACKEND != 'common':
    OUT = OUT / '_probe'
OUT.mkdir(parents=True, exist_ok=True)
RHOS = [round(0.05 + 0.01 * i, 2) for i in range(41)]
LO, HI = 0.05, 0.45
REC = ('N', 'T', 'E')
EOPT = ('E', 'N', 'T')
CAT_CN = {'MED': '医疗物资', 'WAT': '饮用水', 'FOD': '应急食品', 'HYG': '生活卫生用品'}


def write_csv(name, header, rows):
    with open(OUT / name, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fmt(v, nd=4):
    return '' if v is None or (isinstance(v, float) and math.isnan(v)) else round(v, nd)


def mix(v):
    return f"A{v['NA']}/B{v['NB']}/C{v['NC']}"


def plan_desc(M, y):
    parts = []
    for j, p in enumerate(M.pats):
        for _ in range(int(y[j])):
            parts.append(f"{p['g']}({','.join(map(str, p['x']))})")
    return '+'.join(sorted(parts))


# ------------------------------------------------------------------ 1. q_max 曲线与临界值
def qmax_scan():
    long, wide = [], []
    for rho in RHOS:
        wrow = [rho]
        for g in GTYPES:
            for s in SITES:
                q = qmax(g, s, rho)
                if bk.max_payload_common is not None:
                    qc = bk.max_payload_common(g, s, rho)
                    assert (math.isnan(q) and math.isnan(qc)) or abs(q - qc) < 1e-6
                neck = '不可达' if math.isnan(q) else ('额定载重' if q >= TYPES[g]['Q'] - 1e-12 else '返航能量')
                long.append([rho, g, s, fmt(q, 3), neck])
                wrow.append(fmt(q, 3))
        wide.append(wrow)
    write_csv('q1_rho_qmax.csv', ['rho', '机型', '服务区', '最大安全载荷_kg', '瓶颈'], long)
    write_csv('q1_rho_qmax_wide.csv', ['rho'] + [f'{g}-{s}' for g in GTYPES for s in SITES], wide)


def critical_tables():
    rows = []
    crit = {}
    for g in GTYPES:
        for s in SITES:
            r1, r2 = rho1(g, s), rho2(g, s)
            rk = {k: rho_of_load(g, s, CAT_MASS[k]) for k in CATS}
            crit[(g, s)] = dict(r1=r1, r2=r2, **rk)
            rows.append([g, s, round(r1, 4), round(r2, 4)] + [round(rk[k], 4) for k in CATS])
    write_csv('q1_rho_critical.csv', ['机型', '服务区', '载荷临界rho1(超过则qmax<Q)', '可达临界rho2(超过则空载不可达)',
                                      '单箱临界_医疗3kg', '单箱临界_饮用水14kg', '单箱临界_食品8kg', '单箱临界_卫生6kg'], rows)
    # 各服务区各物资：单箱可送临界（取最优机型）
    rows2, area_star = [], {}
    for s in SITES:
        best_area = math.inf
        for i, k in enumerate(CATS):
            if DEMAND[s][i] == 0:
                continue
            per = {g: crit[(g, s)][k] for g in GTYPES}
            gbest = max(per, key=per.get)
            best_area = min(best_area, per[gbest])
            rows2.append([s, CAT_CN[k], CAT_MASS[k], DEMAND[s][i], round(per[gbest], 4), gbest]
                         + [round(per[g], 4) for g in GTYPES])
        area_star[s] = best_area
    for r in rows2:
        r.append(round(area_star[r[0]], 4))
    write_csv('q1_rho_box_critical.csv', ['服务区', '物资类型', '单箱质量_kg', '箱数', '单箱可送临界rho(最优机型)', '最优机型',
                                          'A型临界', 'B型临界', 'C型临界', '该服务区全交付临界rho*_s'], rows2)
    s_star = min(area_star, key=area_star.get)
    return crit, area_star, s_star


# ------------------------------------------------------------------ 2. 扫描
def grid_scan():
    rows, data = [], []
    for rho in RHOS:
        M = Q1Model(rho)
        yR, yE, yT = M.lex(REC), M.lex(EOPT), M.lex(('T', 'N', 'E'))
        vR, vE, vT = M.values(yR), M.values(yE), M.values(yT)
        same_NT = (vT['N'] == vR['N'] and abs(vT['T'] - vR['T']) < 1e-3 and abs(vT['E'] - vR['E']) < 1e-6)
        lost = [(s, k, n) for s in SITES for (k, n) in M.lost[s]]
        lost_boxes = sum(n for _, _, n in lost)
        lost_mass = sum(n * CAT_MASS[k] for _, k, n in lost)
        lost_str = ';'.join(f"{s}-{k}×{n}" for s, k, n in lost)
        rows.append([rho, 80 - lost_boxes, lost_boxes, lost_mass, lost_str,
                     vR['N'], round(vR['E'], 4), round(vR['T'], 1), vR['NA'], vR['NB'], vR['NC'],
                     vE['N'], round(vE['E'], 4), round(vE['T'], 1), mix(vE),
                     vE['N'] - vR['N'], round(100 * (vR['E'] / vE['E'] - 1), 3), round(vE['T'] - vR['T'], 1),
                     vT['N'], round(vT['E'], 4), round(vT['T'], 1), '是' if same_NT else '否'])
        data.append(dict(rho=rho, rec=vR, eopt=vE, topt=vT, same_NT=same_NT, lost=lost))
    write_csv('q1_rho_sensitivity.csv',
              ['rho', '可交付箱数', '不可交付箱数', '不可交付质量_kg', '不可交付明细',
               'N(推荐N>T>E)', 'E_kWh(推荐)', 'T_s(推荐)', 'A架次', 'B架次', 'C架次',
               'N(能耗最优E>N>T)', 'E_kWh(能耗最优)', 'T_s(能耗最优)', '机型结构(能耗最优)',
               '能耗最优多用架次', '推荐方案能耗超出_%', '能耗最优多用时间_s',
               'N(T>N>E)', 'E_kWh(T>N>E)', 'T_s(T>N>E)', 'T>N>E与推荐方案相同'], rows)
    return data


# ------------------------------------------------------------------ 3. 精确分段
def area_intervals(s, order=REC):
    out = []
    rho, left_open = LO, False
    while True:
        M = Q1Model(rho, [s])
        y = M.lex(order)
        v = M.values(y)
        used = [M.pats[j] for j in range(len(y)) if y[j] > 0]
        rc = min((p['rc'] for p in used), default=math.inf)
        end = min(rc, HI)
        out.append(dict(s=s, a=rho, a_open=left_open, b=end, v=v, desc=plan_desc(M, y),
                        lost=';'.join(f"{k}×{n}" for k, n in M.lost[s]), rc=rc))
        if rc >= HI:
            break
        rho, left_open = rc + 1e-10, True
    # 合并目标值与机型结构都相同的相邻区间（仅模式替换、数值不变）
    merged = []
    for it in out:
        if merged and all(merged[-1]['v'][k] == it['v'][k] for k in ('N', 'NA', 'NB', 'NC')) \
                and abs(merged[-1]['v']['E'] - it['v']['E']) < 1e-9 and abs(merged[-1]['v']['T'] - it['v']['T']) < 1e-6 \
                and merged[-1]['lost'] == it['lost']:
            merged[-1]['b'] = it['b']
            continue
        merged.append(dict(it))
    return merged


def exact_breakpoints():
    rows, allint = [], {}
    for s in SITES:
        ints = area_intervals(s)
        allint[s] = ints
        for it in ints:
            a = it['a'] if not it['a_open'] else it['a'] - 1e-10
            rows.append([s, ('(' if it['a_open'] else '[') + f"{a:.6f}", f"{it['b']:.6f}]", it['v']['N'],
                         round(it['v']['E'], 4), round(it['v']['T'], 1), mix(it['v']), it['lost'], it['desc']])
    write_csv('q1_rho_area_intervals.csv', ['服务区', '区间左端', '区间右端', 'N', 'E_kWh', 'T_s', '机型结构',
                                            '不可交付', '批次模式(机型(医疗,饮用水,食品,卫生))'], rows)
    # 全局突变点：各服务区区间右端（最后一段除外）
    bps = []
    for s, ints in allint.items():
        for i in range(len(ints) - 1):
            a, b = ints[i], ints[i + 1]
            bps.append(dict(rho=a['b'], s=s, before=a, after=b))
    bps.sort(key=lambda d: d['rho'])
    rows2 = []
    for d in bps:
        a, b = d['before']['v'], d['after']['v']
        rows2.append([f"{d['rho']:.6f}", d['s'], f"{a['N']}→{b['N']}", f"{a['T']:.1f}→{b['T']:.1f}",
                      f"{a['E']:.4f}→{b['E']:.4f}", f"{mix(a)}→{mix(b)}",
                      d['after']['lost'] if d['after']['lost'] != d['before']['lost'] else '',
                      d['before']['desc'], d['after']['desc']])
    write_csv('q1_rho_breakpoints.csv', ['突变点rho(此值之后变化)', '服务区', 'N变化', 'T变化_s', 'E变化_kWh',
                                         '机型结构变化', '新增不可交付', '变化前模式', '变化后模式'], rows2)
    return allint, bps


def global_value_at(allint, rho):
    tot = dict(N=0, E=0.0, T=0.0, NA=0, NB=0, NC=0)
    for s, ints in allint.items():
        for it in ints:
            lo_ok = rho > it['a'] - 1e-9 if it['a_open'] else rho >= it['a'] - 1e-12
            if lo_ok and rho <= it['b'] + 1e-12:
                for k in tot:
                    tot[k] += it['v'][k]
                break
    return tot


def main():
    t0 = time.time()
    qmax_scan()
    crit, area_star, s_star = critical_tables()
    data = grid_scan()
    allint, bps = exact_breakpoints()
    # 一致性：扫描结果 = 精确分段在网格点上的取值
    worst = 0.0
    for d in data:
        g = global_value_at(allint, d['rho'])
        assert g['N'] == d['rec']['N'], (d['rho'], g, d['rec'])
        worst = max(worst, abs(g['E'] - d['rec']['E']), abs(g['T'] - d['rec']['T']) / 1000)
    # A 型是否在任何 rho 下被使用
    a_used = sorted({d['rho'] for d in data if d['rec']['NA'] > 0 or d['eopt']['NA'] > 0})
    summary = dict(
        backend=bk.BACKEND, rho_grid=[LO, HI, 0.01],
        full_delivery_critical_rho=round(area_star[s_star], 6), decided_by=s_star,
        area_full_delivery_rho={s: round(v, 6) for s, v in area_star.items()},
        rho1={f"{g}-{s}": round(crit[(g, s)]['r1'], 4) for g in GTYPES for s in SITES},
        rho2={f"{g}-{s}": round(crit[(g, s)]['r2'], 4) for g in GTYPES for s in SITES},
        n_breakpoints_in_range=len(bps),
        breakpoints=[dict(rho=round(d['rho'], 6), site=d['s'],
                          N=f"{d['before']['v']['N']}->{d['after']['v']['N']}",
                          mix=f"{mix(d['before']['v'])}->{mix(d['after']['v'])}") for d in bps],
        grid_consistency_max_diff=worst,
        A_type_used_at_rho=a_used,
        NT_conflict_at_rho=[d['rho'] for d in data if not d['same_NT']],
        grid={str(d['rho']): dict(N=d['rec']['N'], E=round(d['rec']['E'], 4), T=round(d['rec']['T'], 1),
                                  mix=mix(d['rec']), lost=sum(n for _, _, n in d['lost']),
                                  N_Eopt=d['eopt']['N'], E_Eopt=round(d['eopt']['E'], 4)) for d in data},
        runtime_s=round(time.time() - t0, 1))
    with open(OUT / 'q1_rho_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print('full-delivery rho* =', summary['full_delivery_critical_rho'], 'by', s_star)
    print('breakpoints:', len(bps), ' A used at:', a_used, ' consistency:', worst, ' time', summary['runtime_s'])
    for d in bps:
        a, b = d['before']['v'], d['after']['v']
        print(f"  {d['rho']:.4f} {d['s']}: N {a['N']}->{b['N']}  {mix(a)}->{mix(b)}  "
              f"T {a['T']:.0f}->{b['T']:.0f}  E {a['E']:.3f}->{b['E']:.3f}  lost:{d['after']['lost']}")


if __name__ == '__main__':
    main()
