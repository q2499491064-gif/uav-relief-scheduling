# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""M0 / M1(ALNS) / M2(NSGA-II) 同口径对比汇总（只读其他方法的结果文件）。

    python analyze.py      → 03_结果/compare/q2_nsga2/compare_m0_m1_m2.csv 与 compare_m0_m1_m2.json，并打印 Markdown 表
口径：只统计合格解（pen = 0 且 F1 = 0）；每个种子取纯字典序最优（F2→Cmax→N→E）与容差字典序代表解（δ = 1%）；
HV 用本目录 hv.py 的固定归一化（理想点 = 原点，参考点 = 1.1 × 构造基线）与各种子档案自身 min–max 归一化（参考点 1.1）。
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
sys.path.insert(0, str(HERE))

from hv import hv_fixed, hv_minmax  # noqa: E402

RES = CODE.parent / '03_结果' / 'compare'
M2 = RES / 'q2_nsga2'
M1 = RES / 'q2_alns'
HV3 = ((0.0, 0.0, 0.0), (3125.0, 9124.0, 90.1))
HV4 = ((0.0, 0.0, 0.0, 0.0), (3125.0, 9124.0, 30.8, 90.1))
BASE = dict(F1=15170.162, F2=2841.314, Cmax=8294.5, N=28, E=81.8879)
KEYS = ('F2', 'Cmax', 'N', 'E')


def read(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def rep(pts, delta=0.01):
    f2 = min(p[0] for p in pts)
    return min((p for p in pts if p[0] <= (1 + delta) * f2 + 1e-9), key=lambda p: (p[1], p[2], p[3]))


def ms(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, min(v), st.median(v), max(v))


def per_seed_from_archive(rows):
    by = {}
    for r in rows:
        by.setdefault(int(r['seed']), []).append(tuple(float(r[k]) for k in KEYS))
    out = {}
    for s, pts in sorted(by.items()):
        lex = min(pts)
        out[s] = dict(lex=lex, rep=rep(pts), n=len(pts),
                      HV3=hv_fixed([(a, b, d) for a, b, c, d in pts], *HV3), HV4=hv_fixed(pts, *HV4),
                      HV4_self=hv_minmax(pts, 1.1))
    return out


def main():
    methods = {}
    # M2：NSGA-II
    seeds2 = {int(r['seed']): r for r in read(M2 / 'seeds.csv')}
    arch2 = read(M2 / 'archive_points.csv')
    methods['M2_NSGA-II'] = dict(per=per_seed_from_archive(arch2),
                                 budget={s: (float(r['wall_s']), float(r['cpu_s']), int(r['n_full_eq']))
                                         for s, r in seeds2.items()})
    # M1：ALNS（只读）
    if (M1 / 'archive_points.csv').exists():
        seeds1 = {int(r['seed']): r for r in read(M1 / 'seeds.csv')}
        per1 = per_seed_from_archive(read(M1 / 'archive_points.csv'))
        for s, r in seeds1.items():                 # 档案若缺某种子，用 seeds.csv 的最优解补
            if s not in per1 and float(r['pen']) == 0 and float(r['F1']) == 0:
                p = tuple(float(r[k]) for k in KEYS)
                per1[s] = dict(lex=p, rep=p, n=1, HV3=hv_fixed([(p[0], p[1], p[3])], *HV3), HV4=hv_fixed([p], *HV4),
                               HV4_self=0.0)
        methods['M1_ALNS'] = dict(per=per1, budget={s: (float(r['time_s']), float(r.get('cpu_s') or 'nan'),
                                                        int(float(r.get('n_full_eq') or 0))) for s, r in seeds1.items()})
    rows, js = [], {}
    for name, d in methods.items():
        per = d['per']
        for kind in ('lex', 'rep'):
            for i, k in enumerate(KEYS):
                v = [per[s][kind][i] for s in per]
                rows.append([name, kind, k] + [round(x, 4) for x in ms(v)] + [len(v)])
        for k in ('HV3', 'HV4', 'HV4_self', 'n'):
            v = [per[s][k] for s in per]
            rows.append([name, 'archive', k] + [round(x, 6) for x in ms(v)] + [len(v)])
        b = d['budget']
        for i, k in enumerate(('wall_s', 'cpu_s', 'n_full_eq')):
            v = [b[s][i] for s in b]
            rows.append([name, 'budget', k] + [round(x, 2) for x in ms(v)] + [len(v)])
        js[name] = {str(s): dict(lex=per[s]['lex'], rep=per[s]['rep'], n=per[s]['n'], HV3=per[s]['HV3'],
                                 HV4=per[s]['HV4'], HV4_self=per[s]['HV4_self']) for s in per}
    for k in KEYS:
        rows.append(['M0_构造基线', 'single', k, BASE[k], 0, BASE[k], BASE[k], BASE[k], 1])
    # 显著性检验（双侧 Mann–Whitney U，10 vs 10 个种子的字典序最优 F2）
    test = {}
    if 'M1_ALNS' in methods:
        from scipy.stats import mannwhitneyu
        for kind in ('lex', 'rep'):
            for i, k in enumerate(KEYS):
                a = [methods['M2_NSGA-II']['per'][s][kind][i] for s in methods['M2_NSGA-II']['per']]
                b = [methods['M1_ALNS']['per'][s][kind][i] for s in methods['M1_ALNS']['per']]
                u = mannwhitneyu(a, b, alternative='two-sided')
                test[f'{kind}_{k}'] = dict(U=float(u.statistic), p=float(u.pvalue))
    # 集合覆盖率 C(A, B)（Zitzler & Thiele 1999）：B 中被 A 的某个解支配的比例；A = M2 合并前沿，B = M1 全部档案点
    cover = {}
    if (M1 / 'archive_points.csv').exists():
        def dom(a, b):
            return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))
        f2 = [tuple(float(r[k]) for k in KEYS) for r in read(M2 / 'pareto.csv')]
        f1 = [tuple(float(r[k]) for k in KEYS) for r in read(M1 / 'archive_points.csv')]
        c21 = sum(1 for b in f1 if any(dom(a, b) for a in f2))
        c12 = sum(1 for b in f2 if any(dom(a, b) for a in f1))
        cover = {'C(M2,M1)': [c21, len(f1), c21 / len(f1)], 'C(M1,M2)': [c12, len(f2), c12 / len(f2)]}
        rows.append(['C_metric', 'set', 'C(M2,M1)', round(c21 / len(f1), 4), '', c21, '', len(f1), len(f1)])
        rows.append(['C_metric', 'set', 'C(M1,M2)', round(c12 / len(f2), 4), '', c12, '', len(f2), len(f2)])
    with open(M2 / 'compare_m0_m1_m2.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['method', 'kind', 'metric', 'mean', 'std', 'min', 'median', 'max', 'n'])
        w.writerows(rows)
    (M2 / 'compare_m0_m1_m2.json').write_text(json.dumps(dict(per_seed=js, mannwhitney=test, set_coverage=cover,
                                                              baseline=BASE, hv3=HV3, hv4=HV4),
                                                         ensure_ascii=False, indent=1), encoding='utf-8')
    print('| 方法 | 选解 | 指标 | 均值 | 标准差 | 最优 | 中位 | 最差 |')
    print('|---|---|---|---|---|---|---|---|')
    for r in rows:
        print('| ' + ' | '.join(str(x) for x in r[:8]) + ' |')
    print(json.dumps(test, ensure_ascii=False))


if __name__ == '__main__':
    main()
