# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""按逐层容差字典序（δ = 1%）在 Q2 全部候选之并上重选主方案。

    cd 02_代码
    python compare/q2_cpsat/reselect.py [--delta 0.01]

候选之并 = 03_结果/q2/pareto.csv（M0–M3 全部候选的汇总，只读）
         ∪ 03_结果/compare/q2_cpsat/runs/*/archive.csv（M3 各次运行的全部可行解存档，pen = 0 且 F1 = 0）。
规则：pen = 0 且 F1 = 0 → F2* = min F2，保留 F2 ≤ (1+δ)F2* → Cmax* = min Cmax，保留 Cmax ≤ (1+δ)Cmax* → 按 N → E 取最优。
输出：03_结果/compare/q2_cpsat/reselect_v16.csv（两层容差带内的全部候选，按 N、E 排序）与 reselect_v16.json（结论）。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
RES = CODE.parent / '03_结果'
OUT = RES / 'compare' / 'q2_cpsat'
MAIN_LABEL = 'M1-ALNS/FINAL_s2:archive17'


def load_union():
    cands = []
    with open(RES / 'q2' / 'pareto.csv', encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            cands.append({'来源': r['来源运行'], '方法': r['方法'], 'pen': float(r['pen']), 'F1': float(r['F1']),
                          'F2': float(r['F2']), 'Cmax': float(r['Cmax']), 'N': int(float(r['N'])), 'E': float(r['E'])})
    for a in sorted((OUT / 'runs').glob('*/archive.csv')):
        run = a.parent.name
        with open(a, encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                cands.append({'来源': f'M3-CPSAT/{run}:archive{r["idx"]}（{r["阶段"]}）', '方法': 'M3-CPSAT', 'pen': 0.0,
                              'F1': 0.0, 'F2': float(r['F2']), 'Cmax': float(r['Cmax']), 'N': int(r['N']),
                              'E': float(r['E'])})
    return cands


def select(cands, delta):
    ok = [c for c in cands if c['pen'] <= 1e-9 and c['F1'] <= 1e-6]
    f2s = min(c['F2'] for c in ok)
    b1 = [c for c in ok if c['F2'] <= (1 + delta) * f2s + 1e-9]
    cms = min(c['Cmax'] for c in b1)
    b2 = [c for c in b1 if c['Cmax'] <= (1 + delta) * cms + 1e-9]
    b2.sort(key=lambda c: (c['N'], c['E'], c['F2'], c['Cmax']))
    return f2s, b1, cms, b2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--delta', type=float, default=0.01)
    a = ap.parse_args()
    cands = load_union()
    f2s, b1, cms, b2 = select(cands, a.delta)
    best = b2[0]
    f2star_src = min((c for c in cands if c['pen'] <= 1e-9 and c['F1'] <= 1e-6), key=lambda c: c['F2'])['来源']
    cm_src = min(b1, key=lambda c: c['Cmax'])['来源']
    m3 = [c for c in cands if c['方法'] == 'M3-CPSAT']
    m3_b1 = [c for c in b1 if c['方法'] == 'M3-CPSAT']
    m3_b2 = [c for c in b2 if c['方法'] == 'M3-CPSAT']
    with open(OUT / 'reselect_v16.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['名次', '来源', '方法', 'F2', 'Cmax', 'N', 'E', '是否选中'])
        for i, c in enumerate(b2, 1):
            w.writerow([i, c['来源'], c['方法'], c['F2'], c['Cmax'], c['N'], c['E'], int(i == 1)])
    res = {
        '规则': f'口径 v1.6 第 8.1 节：逐层容差字典序，δ = {a.delta:g}',
        '候选数': {'全部': len(cands), 'M3 存档': len(m3), '其中来自 03_结果/q2/pareto.csv': len(cands) - len(m3)},
        'F2*': f2s, 'F2* 来源': f2star_src, 'F2 带上限': round((1 + a.delta) * f2s, 3), 'F2 带内候选数': len(b1),
        'Cmax*': cms, 'Cmax* 来源': cm_src, 'Cmax 带上限': round((1 + a.delta) * cms, 1), '两层带内候选数': len(b2),
        '选中': best,
        '是否仍为 MAIN_v1.6（FINAL_s2:archive17）': best['来源'] == MAIN_LABEL,
        'M3 候选进入 F2 带': len(m3_b1), 'M3 候选进入两层带': len(m3_b2),
        'M3 两层带内最好': m3_b2[0] if m3_b2 else None,
    }
    (OUT / 'reselect_v16.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
