# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 覆盖预计算只取水平距离 ≤ SS_MAX（6 km）的服务区间航段：统计候选架次池中服务区间航段的距离分布，
说明这一取舍对候选架次的影响。只读，不改任何结果。

候选架次池：03_结果/compare/q2_alns/pool.json（问题二 ALNS 对比实验汇总的架次池，[{g, route, loads, feasible, ...}]）。
服务区间航段：每个架次访问顺序中相邻的两个服务区；距离取 common.geo.leg_geom(a, b).d（水平距离，m），
与 q3/coverage.py 的 legs_set() 相同。
说明：SS_MAX 只决定选站时要覆盖的需求点（relay_cov.npz）；问题三排程时各航段的通信分段按所选站现算
（q3/commprof.py 的 StationSet.leg），不受 SS_MAX 限制。

    python -m q3.legs_scope          → 03_结果/compare/q3_sites/legs_scope.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402
from common import scenario as sc  # noqa: E402
from common.geo import leg_geom  # noqa: E402

from q3.coverage import SS_MAX  # noqa: E402

POOL = paths.RESULTS / 'compare' / 'q2_alns' / 'pool.json'
OUT = paths.RESULTS / 'compare' / 'q3_sites' / 'legs_scope.json'


def main():
    pool = json.loads(POOL.read_text(encoding='utf-8'))
    multi = [p for p in pool if len(p['route']) >= 2]
    legs = [(a, b, leg_geom(a, b).d) for p in multi for a, b in zip(p['route'], p['route'][1:])]
    over = [(a, b, d) for a, b, d in legs if d > SS_MAX]
    pairs = [(a, b) for i, a in enumerate(sc.SITES) for b in sc.SITES[i + 1:]]
    dp = [leg_geom(a, b).d for a, b in pairs]
    out = {
        '候选架次池': '03_结果/compare/q2_alns/pool.json',
        'SS_MAX_m': SS_MAX,
        '架次数': len(pool), '多站架次数': len(multi), '其中可行': sum(1 for p in multi if p['feasible']),
        '服务区间航段段数': len(legs),
        '超过SS_MAX的段数': len(over), '超过SS_MAX的占比': round(len(over) / len(legs), 6) if legs else 0.0,
        '涉及超过SS_MAX的多站架次数': sum(1 for p in multi
                                  if any(leg_geom(a, b).d > SS_MAX for a, b in zip(p['route'], p['route'][1:]))),
        '超过SS_MAX的航段': sorted({f'{a}→{b}（{d / 1000:.2f} km）' for a, b, d in over}),
        '池中最长服务区间航段km': round(max(d for *_, d in legs) / 1000, 2) if legs else None,
        '按km取整的段数分布': dict(sorted(Counter(round(d / 1000) for *_, d in legs).items())),
        '服务区对总数': len(pairs), '水平距离不超过SS_MAX的服务区对': sum(d <= SS_MAX for d in dp),
        '服务区对最大距离km': round(max(dp) / 1000, 2),
        '说明': 'SS_MAX 只决定选站时要覆盖的需求点；问题三排程时各航段的通信分段按所选站现算（q3/commprof.py StationSet.leg），'
              '不受 SS_MAX 限制。距离为 common.geo.leg_geom 的水平距离。',
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
