# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""子实例精确求解对照的子实例抽样（抽样规则运行前冻结）。

规则（事先规定，不看结果再改）：
- 货箱：取若干个完整的服务区，含其全部货箱与原有的期望送达时间、硬时限、优先系数。
- 规模三档（按箱数 n）：[8, 12]、[13, 16]、[17, 20]。
- 抽样：random.Random(20260924)，依次对第 1、2、3 档，从"总箱数落在该档的服务区组合（2–5 个服务区）"中
  无放回抽 5 组。候选组合按 itertools.combinations（服务区编号升序，先 2 个再 3、4、5 个）的顺序排列。
- 机队两族：
    主族      U_g = max(1, ⌊U_g⁰·n/80⌋)，Q_g = max(1, ⌊Q_g⁰·n/80⌋)，U⁰ = (4, 2, 2)、Q⁰ = (6, 4, 4)（n ≤ 20 时每型 1 架、1 组）
    电池共享族 每型 1 架无人机、2 组电池
  共 15 组 × 2 族 = 30 例。
- 另加全规模已知最优算例：全部 80 箱，每型 80 架、80 组电池（资源不限），已知最优 F2 = 1000.46 s（rr_lb_check）。
- ALNS 预算：每个种子 t_n = max(15, 180·n/80) s（全规模 180 s）；破坏规模 randint(3, min(12, n))。

用法：python instances.py
输出：03_结果/compare/q2_exact/instances.json、instances.csv
"""
import csv
import itertools
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_exact import OUT  # noqa: E402
from common import scenario as sc  # noqa: E402

SEED = 20260924
TIERS = ((8, 12), (13, 16), (17, 20))
PER_TIER = 5
U0 = {'A': 4, 'B': 2, 'C': 2}
Q0 = {'A': 6, 'B': 4, 'C': 4}


def main():
    nb = {s: len(sc.BOXES_BY_SITE[s]) for s in sc.SITES}
    combos = [c for r in range(2, 6) for c in itertools.combinations(sc.SITES, r)]
    rng = random.Random(SEED)
    inst, cand_n = [], []
    for t, (lo, hi) in enumerate(TIERS, 1):
        cand = [c for c in combos if lo <= sum(nb[s] for s in c) <= hi]
        cand_n.append(len(cand))
        for j, c in enumerate(rng.sample(cand, PER_TIER), 1):
            n = sum(nb[s] for s in c)
            fleets = (('U1Q1', '主族', {g: max(1, math.floor(U0[g] * n / 80)) for g in 'ABC'},
                       {g: max(1, math.floor(Q0[g] * n / 80)) for g in 'ABC'}),
                      ('U1Q2', '电池共享族', {g: 1 for g in 'ABC'}, {g: 2 for g in 'ABC'}))
            for tag, fam, U, Q in fleets:
                inst.append(dict(id=f'G{t}-{j}-{tag}', group=f'G{t}-{j}', tier=t, tier_range=[lo, hi], sites=list(c), n=n,
                                 fleet=fam, U=U, Q=Q, t_alns=round(max(15.0, 180.0 * n / 80), 2), k_hi=min(12, n)))
    inst.append(dict(id='FULL-INF', group='FULL', tier=0, tier_range=[80, 80], sites=list(sc.SITES), n=len(sc.BOX_IDS),
                     fleet='资源不限', U={g: 80 for g in 'ABC'}, Q={g: 80 for g in 'ABC'}, t_alns=180.0, k_hi=12))
    OUT.mkdir(parents=True, exist_ok=True)
    doc = dict(规则=dict(随机数='random.Random(20260924)', 档=[list(x) for x in TIERS], 每档组数=PER_TIER,
                       候选=('2–5 个服务区的组合，总箱数落在该档；itertools.combinations 顺序（服务区编号升序，'
                             '先 2 个再 3、4、5 个）；依次对第 1、2、3 档 rng.sample(候选, 5)'),
                       各档候选数=cand_n, 机队='主族 U=max(1,⌊U⁰n/80⌋)、Q=max(1,⌊Q⁰n/80⌋)，U⁰=(4,2,2)、Q⁰=(6,4,4)；'
                                          '电池共享族每型 1 架 2 组',
                       ALNS='t_n = max(15, 180·n/80) s，种子 1–10，T0 = 0.3，破坏规模 randint(3, min(12, n))',
                       全规模='全部 80 箱、每型 80 架 80 组，已知最优 F2 = 1000.46 s（compare/q2_lb/rr_lb_check）'),
               各服务区箱数=nb, 实例=inst)
    (OUT / 'instances.json').write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    with open(OUT / 'instances.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['实例', '组', '档', '服务区', '箱数', '机队', 'U(A,B,C)', 'Q(A,B,C)', 'ALNS每种子限时_s', '破坏规模上限'])
        for x in inst:
            w.writerow([x['id'], x['group'], x['tier'], '、'.join(x['sites']) if x['tier'] else '全部 15 个', x['n'],
                        x['fleet'], ','.join(str(x['U'][g]) for g in 'ABC'), ','.join(str(x['Q'][g]) for g in 'ABC'),
                        x['t_alns'], x['k_hi']])
    print('各档候选组合数', cand_n)
    for x in inst:
        print(x['id'], x['n'], ','.join(x['sites']) if x['tier'] else 'ALL', x['U'], x['Q'], x['t_alns'])


if __name__ == '__main__':
    main()
