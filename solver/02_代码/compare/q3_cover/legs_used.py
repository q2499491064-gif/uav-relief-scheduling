# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题三覆盖预计算的航段集合与冻结方案实际用到的服务区间航段。

航段集合与 02_代码/q3/coverage.py 的 legs_set() 相同：O01 与各服务区的往返航段全部计入，服务区之间只计水平距离
≤ SS_MAX（6 km）的有向航段。距离取 common.geo.leg_geom(a, b).d（水平距离，m）。
冻结方案：问题二 03_结果/q2、问题三 03_结果/q3 的 sorties.csv（"访问服务区顺序"中相邻两个服务区即一条服务区间航段）。
另统计问题二 ALNS 架次池 compare/q2_alns/pool.json（6468 个架次）中服务区间航段的段数与超过 6 km 的段数
（"选站只覆盖 ≤ 6 km 的服务区间航段"这一取舍在候选架次中涉及多大比例）。

用法：python legs_used.py
输出：03_结果/compare/q3_cover/legs_used.csv（冻结方案用到的每条服务区间航段）、legs_used.json（汇总）。
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')                                 # 数值库单线程
import csv
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / '02_代码'))
from common import scenario as sc                                  # noqa: E402
from common.geo import leg_geom                                    # noqa: E402
from q3.coverage import SS_MAX, legs_set                           # noqa: E402

OUT = ROOT / '03_结果' / 'compare' / 'q3_cover'
PLANS = {'问题二冻结方案': ROOT / '03_结果' / 'q2', '问题三冻结方案': ROOT / '03_结果' / 'q3'}
POOL = ROOT / '03_结果' / 'compare' / 'q2_alns' / 'pool.json'


def main():
    legs = legs_set()
    n_o01 = sum(1 for a, b in legs if 'O01' in (a, b))
    pairs = list(itertools.combinations(sc.SITES, 2))
    near = [(a, b) for a, b in pairs if leg_geom(a, b).d <= SS_MAX]
    rows, used = [], {}
    for name, d in PLANS.items():
        seen = {}
        for r in csv.DictReader(open(d / 'sorties.csv', encoding='utf-8-sig')):
            rt = r['访问服务区顺序'].split('-')
            for a, b in zip(rt[:-1], rt[1:]):
                if 'O01' not in (a, b):
                    seen.setdefault((a, b), []).append(r['架次编号'])
        for (a, b), sids in sorted(seen.items(), key=lambda x: -leg_geom(*x[0]).d):
            rows.append([name, a, b, round(leg_geom(a, b).d, 1), round(leg_geom(a, b).d / 1000, 2), '、'.join(sids)])
        far = max(seen, key=lambda k: leg_geom(*k).d)
        used[name] = dict(服务区间航段条数=len(seen), 最长航段=f'{far[0]}→{far[1]}',
                          最长航段水平距离m=round(leg_geom(*far).d, 1), 最长航段水平距离km=round(leg_geom(*far).d / 1000, 2))
    # 问题二 ALNS 架次池（compare/q2_alns/pool.json：所有被接受解中出现过的不同架次）中的服务区间航段
    pool = json.loads(POOL.read_text(encoding='utf-8'))
    seg = [(a, b) for p in pool for a, b in zip(p['route'][:-1], p['route'][1:])]
    far_seg = [(a, b) for a, b in seg if leg_geom(a, b).d > SS_MAX]
    far_kind = {}
    for a, b in far_seg:
        far_kind[f'{a}→{b}'] = far_kind.get(f'{a}→{b}', 0) + 1
    pool_summ = dict(架次数=len(pool), 服务区间航段段数=len(seg), 其中超过6km=len(far_seg),
                     不超过6km的占比=round(1 - len(far_seg) / len(seg), 6),
                     不超过6km的占比_百分数一位=f'{100 * (1 - len(far_seg) / len(seg)):.1f}',
                     超过6km的航段及段数={k: [v, round(leg_geom(*k.split('→')).d / 1000, 2)] for k, v in sorted(far_kind.items())},
                     说明='按架次逐段计数（同一航段出现在多个架次中重复计）；架次池见 02_代码/q2/compare_alns.py')
    summ = dict(
        航段总数=len(legs), O01往返航段=n_o01, 服务区间有向航段=len(legs) - n_o01,
        服务区对总数=len(pairs), 水平距离不超过6km的服务区对=len(near), 超过6km的服务区对=len(pairs) - len(near),
        SS_MAX_m=SS_MAX, 冻结方案=used,
        两个冻结方案合并的最长服务区间航段km=max(v['最长航段水平距离km'] for v in used.values()),
        问题二架次池=pool_summ,
        说明='航段集合同 q3/coverage.py 的 legs_set()；距离为 common.geo.leg_geom 的水平距离',
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'legs_used.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['方案', '起点', '终点', '水平距离m', '水平距离km', '架次'])
        w.writerows(rows)
    (OUT / 'legs_used.json').write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
