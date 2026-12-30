# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""站组的“2 架中继分时换站”动态可行性筛查（必要条件，快速）。

对给定站组（角色 W/E/N1）、余量 m、计划族（默认 P1）与 T1 网格：用主流程的 batch_q3.build + Q3Problem
（通信感知可行起飞集 F_p）检查每个服务区：是否存在某机型的单站往返架次（载该区硬时限最早的 1 箱），其航段在该站组下可保障，
且按 F_p 的最早可行起飞时刻出发时能在该箱硬时限前交付。全部服务区通过 ⇒ 通过筛查（必要条件，不含运力/电池约束）；
任一服务区不通过 ⇒ 该 (计划族, T1) 下结构性不可行（与运力无关）。

    python robust_screen.py <m> --stations '{"W":["W",lon,lat,agl],"E":[...],"N1":[...]}' [--fam P1] [--T1 3000 ...]
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robust_common as rc  # noqa: E402
import robust_q3 as rq  # noqa: E402


def screen(m, stations, fam='P1', T1s=(3000.0, 3500.0, 4000.0, 4500.0), verbose=True):
    from common import scenario as sc
    from q2.core import Sortie
    from q3.batch_q3 import build
    from q3.joint import Q3Problem
    rc.set_margin(m)
    rq.patch_stations(stations)
    out = dict(m=m, fam=fam, stations={k: list(v) for k, v in stations.items()}, T1={})
    from q3.commprof import Station
    out['backhaul_margin'] = {k: round(rc.backhaul_margin(Station(*v).pos), 3) for k, v in stations.items()}
    if min(out['backhaul_margin'].values()) < m - 1e-9:
        out['pass_any'] = False
        out['reason'] = '有站回传余量 < m'
        return out
    for T1 in T1s:
        ss, plan = build((fam, float(T1)))
        prob = Q3Problem(ss, plan)
        sites = {}
        for s in sc.SITES:
            bs = sorted(sc.BOXES_BY_SITE[s], key=lambda b: sc.BOXES[b].hard_dl)
            b = bs[0]
            hd = sc.BOXES[b].hard_dl
            best = None
            for g in sc.TYPES:
                p = Sortie(g, (s,), {s: (b,)})
                if not p.feasible or not prob.ok(p):
                    continue
                S = prob.earliest(p, 0.0)
                if S is None:
                    continue
                C = S + p.offs[0]
                if best is None or C < best[0]:
                    best = (C, g, S)
            ok = best is not None and best[0] <= hd + 1e-6
            sites[s] = dict(ok=ok, hard_dl=None if math.isinf(hd) else hd,
                            best_delivery=None if best is None else round(best[0], 1),
                            type=None if best is None else best[1],
                            reason='' if ok else ('航段不可保障或无可行起飞时刻' if best is None else '最早交付晚于硬时限'))
        bad = [s for s, v in sites.items() if not v['ok']]
        out['T1'][str(T1)] = dict(pass_=not bad, bad_sites=bad, sites=sites, relay_bad=prob.relay_bad)
        if verbose:
            print(f'   {fam} T1={T1:.0f}: {"通过" if not bad else "不通过"}' +
                  ('' if not bad else '：' + '，'.join(f'{s}({sites[s]["reason"]}，最早交付 {sites[s]["best_delivery"]}，'
                                                      f'时限 {sites[s]["hard_dl"]})' for s in bad)), flush=True)
    out['pass_any'] = any(v['pass_'] for v in out['T1'].values())
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('m', type=float)
    ap.add_argument('--stations', required=True)
    ap.add_argument('--fam', default='P1')
    ap.add_argument('--T1', type=float, nargs='+', default=[3000.0, 3500.0, 4000.0, 4500.0])
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    st = {k: tuple(v) for k, v in json.loads(a.stations).items()}
    r = screen(a.m, st, a.fam, a.T1)
    print('pass_any =', r['pass_any'], r.get('reason', ''))
    if a.tag:
        (rc.OUT / 'sites').mkdir(parents=True, exist_ok=True)
        (rc.OUT / 'sites' / f'screen_{a.tag}.json').write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding='utf-8')
