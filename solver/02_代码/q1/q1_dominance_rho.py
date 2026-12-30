# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""命题 3（B 型支配 A 型）在 ρ 扫描点上的逐一比对：
对每个 ρ ∈ {0.05, 0.06, ..., 0.45}（41 个点）、每个服务区，枚举 A 型全部可行模式，检查同一装载对 B 型是否可行，
且能耗、时间都严格更小。输出 03_结果/q1/q1_dominance_rho.csv（UTF-8-BOM）。

    python q1_dominance_rho.py
"""
import csv
from pathlib import Path

from q1_backend import SITES
from q1_core import enum_patterns

ROOT = Path(__file__).resolve().parents[2]
RHOS = [round(0.05 + 0.01 * i, 2) for i in range(41)]


def check(rho):
    total = feas = dom = 0
    dE = dT = -1e9
    for s in SITES:
        pa = {p['x']: p for p in enum_patterns(s, rho, gtypes=['A'])}
        pb = {p['x']: p for p in enum_patterns(s, rho, gtypes=['B'])}
        for x, p in pa.items():
            total += 1
            q = pb.get(x)
            if q is None:
                continue
            feas += 1
            if q['E'] < p['E'] and q['T'] < p['T']:
                dom += 1
                dE, dT = max(dE, q['E'] - p['E']), max(dT, q['T'] - p['T'])
    return total, feas, dom, dE, dT


def main():
    rows = []
    for rho in RHOS:
        total, feas, dom, dE, dT = check(rho)
        rows.append([rho, total, feas, dom, round(dE, 6) if dom else '', round(dT, 3) if dom else '',
                     '是' if total == feas == dom else '否'])
        print(rows[-1], flush=True)
    out = ROOT / '03_结果' / 'q1' / 'q1_dominance_rho.csv'
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['ρ', 'A型可行模式数', '其中B型可行数', '其中B型能耗与时间都更小数', 'B−A能耗差最大值_kWh',
                    'B−A时间差最大值_s', '全部被B支配'])
        w.writerows(rows)
    print('written', out, '全部成立' if all(r[-1] == '是' for r in rows) else '存在例外')


if __name__ == '__main__':
    main()
