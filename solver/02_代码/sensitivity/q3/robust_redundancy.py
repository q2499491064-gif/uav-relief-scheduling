# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""站组的接入冗余与单站失效指标（全分辨率：commprof.StationSet 的 10 m / 5 m 采样 + 二分细化）。

对每个站组、每个余量 m：
    各服务区“单站往返可保障”（O01→S 与 S→O01 两航段全程被直连或所给站子集覆盖，含 S 处交接悬停）在
    7 种站子集（三站全在、任两站、任一站）下是否成立；
    交接悬停点覆盖重数（直连可用记 D，否则列出能覆盖悬停点的站）；
    单站失效：去掉某站后仍能保障的服务区数（静态，时间窗另计）。
    python robust_redundancy.py [m ...]
输出 03_结果/sensitivity/q3/robust/redundancy.json、redundancy.csv
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import csv
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robust_common as rc  # noqa: E402

GROUPS = {
    'W/E/N1（v2 原采用组）': {'W': (109.20444, 23.045, 250.0), 'E': (109.27889, 23.03056, 300.0),
                           'N1': (109.24444, 23.06389, 200.0)},
    'ALL 组（现采用组）': {'W': (109.202222, 23.018333, 300.0), 'E': (109.264444, 23.005, 150.0),
                     'N': (109.265556, 23.058333, 250.0)},
}


def analyze(m, groups=GROUPS):
    from common import comm
    from common import scenario as sc
    from q3.commprof import Station, StationSet
    rc.set_margin(m)
    out = {}
    for gname, st in groups.items():
        S = {k: Station(k, *v) for k, v in st.items()}
        bh = {k: round(rc.backhaul_margin(s.pos), 3) for k, s in S.items()}
        ok_st = [k for k in S if bh[k] >= m - 1e-9]
        res = dict(backhaul_margin=bh, subsets={}, hover={})
        # 需中继的服务区：O01 往返航段在“无中继”时不可保障
        need_sites = []
        ss0 = None
        for r in range(0, len(ok_st) + 1):
            for sub in itertools.combinations(ok_st, r):
                if r == 0:
                    # 无中继：用一个虚拟站集合（空）判断直连
                    servable = []
                    for s in sc.SITES:
                        tr_ok = True
                        for a, b in (('O01', s), (s, 'O01')):
                            tr = comm.leg_track(a, b)
                            if not comm.leg_direct(a, b).all():
                                tr_ok = False
                                break
                        if tr_ok:
                            servable.append(s)
                    need_sites = [s for s in sc.SITES if s not in servable]
                    res['direct_only_servable'] = servable
                    continue
                ss = StationSet([S[k] for k in sub])
                servable = [s for s in sc.SITES if ss.leg_ok('O01', s) and ss.leg_ok(s, 'O01')]
                res['subsets']['+'.join(sub)] = dict(n_servable=len(servable),
                                                     lost=[s for s in sc.SITES if s not in servable])
                if r == len(ok_st):
                    ss0 = ss
        res['need_relay_sites'] = need_sites
        # 交接悬停点覆盖重数
        for s in need_sites:
            p = comm.hover_pos(s)
            cov = ['D'] if comm.direct_ok(p) else []
            cov += [k for k in ok_st if comm.access_ok(p, S[k].pos)]
            res['hover'][s] = cov
        multi = sum(1 for s, c in res['hover'].items() if len([x for x in c if x != 'D']) >= 2)
        res['hover_multi_covered'] = multi
        full = '+'.join(ok_st)
        res['all_servable'] = res['subsets'].get(full, {}).get('n_servable')
        # 单站失效
        res['single_failure'] = {}
        for k in ok_st:
            rest = '+'.join(x for x in ok_st if x != k)
            res['single_failure'][k] = res['subsets'].get(rest, {}).get('n_servable')
        out[gname] = res
        print(f'[m={m}] {gname}：回传余量 {bh}；需中继服务区 {len(need_sites)}；三站全在可保障 {res["all_servable"]}/15；'
              f'悬停点被 ≥2 站覆盖 {multi}/{len(need_sites)}；单站失效后可保障 {res["single_failure"]}', flush=True)
        for s in need_sites:
            print(f'      {s} 悬停点覆盖：{res["hover"][s]}', flush=True)
    return out


def site_margins(groups=GROUPS):
    """各站组（三站同时在岗、静态）对每个服务区单站往返路线的链路余量（相对原门限）：
    余量_S = min_{O01→S、S→O01 航迹采样点 p} max( 122 − L(p,G01), max_k min(116 − L(p,k), 126 − L(k,G01)) )；
    悬停余量 = 同式在 S 交接悬停点的值。站组可静态承受的统一收紧量 = min_S 余量_S。"""
    import numpy as np
    from common import comm
    from common import scenario as sc
    from q3.commprof import Station
    rc.set_margin(0.0)
    out = {}
    for gname, st in groups.items():
        S = {k: Station(k, *v) for k, v in st.items()}
        bh = {k: rc.backhaul_margin(s.pos) for k, s in S.items()}
        res = {}
        for s in sc.SITES:
            worst = np.inf
            for a, b in (('O01', s), (s, 'O01')):
                P = comm.leg_track(a, b).P
                Ld, _, _ = comm.path_loss_many(P, np.asarray(sc.G01, float)[None, :])
                best = rc.BASE[0] - Ld
                for k, stn in S.items():
                    La, _, _ = comm.path_loss_many(P, np.asarray(stn.pos, float)[None, :])
                    best = np.maximum(best, np.minimum(rc.BASE[1] - La, bh[k]))
                worst = min(worst, float(best.min()))
            p = np.asarray(comm.hover_pos(s), float)[None, :]
            Ld, _, _ = comm.path_loss_many(p, np.asarray(sc.G01, float)[None, :])
            hb = float(rc.BASE[0] - Ld[0])
            who = 'D'
            for k, stn in S.items():
                La, _, _ = comm.path_loss_many(p, np.asarray(stn.pos, float)[None, :])
                v = float(min(rc.BASE[1] - La[0], bh[k]))
                if v > hb:
                    hb, who = v, k
            res[s] = dict(route_margin=round(worst, 3), hover_margin=round(hb, 3), hover_best=who)
        m_static = min(v['route_margin'] for v in res.values())
        out[gname] = dict(backhaul=bh, sites=res, m_static=round(m_static, 3),
                          weakest=sorted(res, key=lambda s: res[s]['route_margin'])[:4])
        print(f'{gname}：静态可承受统一收紧量 {m_static:.3f} dB；最弱服务区 ' +
              '，'.join(f'{s}({res[s]["route_margin"]:.2f}/悬停 {res[s]["hover_margin"]:.2f}@{res[s]["hover_best"]})'
                       for s in out[gname]['weakest']), flush=True)
    return out


class RouteMargin:
    """站组静态单站往返余量的快速评价（航迹采样点与直连余量预计算，逐站缓存中继余量）。"""

    def __init__(self):
        import numpy as np
        from common import comm
        from common import scenario as sc
        rc.set_margin(0.0)
        self.sites = list(sc.SITES)
        P, idx = [], []
        for i, s in enumerate(self.sites):
            for a, b in (('O01', s), (s, 'O01')):
                p = comm.leg_track(a, b).P
                P.append(p)
                idx.append(np.full(len(p), i))
        self.P = np.concatenate(P)
        self.site_of = np.concatenate(idx)
        Ld, _, _ = comm.path_loss_many(self.P, np.asarray(sc.G01, float)[None, :])
        self.d = rc.BASE[0] - Ld
        self._c = {}

    def relay(self, lon, lat, agl):
        import numpy as np
        from common import comm
        from common import scenario as sc
        key = (round(lon, 6), round(lat, 6), round(agl, 2))
        if key not in self._c:
            pos = (lon, lat, sc.DEM.elev(lon, lat) + agl)
            La, _, _ = comm.path_loss_many(self.P, np.asarray(pos, float)[None, :])
            self._c[key] = np.minimum(rc.BASE[1] - La, rc.backhaul_margin(pos))
        return self._c[key]

    def m_static(self, st):
        import numpy as np
        best = self.d.copy()
        for v in st.values():
            best = np.maximum(best, self.relay(*v))
        per = np.array([best[self.site_of == i].min() for i in range(len(self.sites))])
        return float(per.min()), dict(zip(self.sites, np.round(per, 3)))


def agl_scan(gname, st, hs=None, rounds=2):
    """坐标轮换扫描各站离地高度（(0,300] 连续取值，步长 10 m），使静态可承受收紧量 m_static 最大。"""
    import numpy as np
    from common.relay import relay_path
    hs = hs if hs is not None else np.arange(50.0, 300.0 + 1e-9, 10.0)
    rm = RouteMargin()
    cur = dict(st)
    m0, per0 = rm.m_static(cur)
    print(f'[{gname}] 原离地高度 {{{", ".join(f"{k}:{v[2]:g}" for k, v in cur.items())}}} → m_static {m0:.3f} dB', flush=True)
    trace = []
    for r in range(rounds):
        for role in list(cur):
            vals = []
            for h in hs:
                c = dict(cur)
                c[role] = (cur[role][0], cur[role][1], float(h))
                vals.append((rm.m_static(c)[0], -relay_path(float(c[role][0]), float(c[role][1]), float(h)).E_fly, h))
            best = max(vals)
            if best[0] > rm.m_static(cur)[0] + 1e-9:
                cur[role] = (cur[role][0], cur[role][1], float(best[2]))
            trace.append(dict(round=r + 1, role=role, curve=[(float(h), round(v, 3)) for v, _, h in vals],
                              chosen=cur[role][2]))
            print(f'   第 {r + 1} 轮 {role}：各离地高度下 m_static = ' +
                  ' '.join(f'{h:g}:{v:.2f}' for v, _, h in vals[::3]) + f' → 取 {cur[role][2]:g} m', flush=True)
    m1, per1 = rm.m_static(cur)
    print(f'[{gname}] 精修后 {{{", ".join(f"{k}:{v[2]:g}" for k, v in cur.items())}}} → m_static {m1:.3f} dB', flush=True)
    return dict(before=dict(stations=st, m_static=m0, per_site=per0), after=dict(stations=cur, m_static=m1, per_site=per1),
                trace=trace)


if __name__ == '__main__':
    if sys.argv[1:2] == ['aglscan']:
        res = {}
        for g in ('ALL 组（现采用组）', 'W/E/N1（v2 原采用组）'):
            res[g] = agl_scan(g, GROUPS[g])
        (rc.OUT / 'agl_scan.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
        sys.exit(0)
    if sys.argv[1:2] == ['margins']:
        extra = {}
        for x in sys.argv[2:]:                          # 名=W:lon,lat,agl;E:...;N:...
            nm, spec = x.split('=', 1)
            extra[nm] = {k: tuple(float(u) for u in v.split(',')) for k, v in (t.split(':') for t in spec.split(';'))}
        res = site_margins({**GROUPS, **extra})
        (rc.OUT / 'site_margins.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float),
                                                  encoding='utf-8')
        sys.exit(0)
    ms = [float(x) for x in sys.argv[1:]] or [0.0, 1.0, 2.0]
    allres = {f'{m:g}': analyze(m) for m in ms}
    (rc.OUT / 'redundancy.json').write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding='utf-8')
    rows = []
    for m, gr in allres.items():
        for g, r in gr.items():
            rows.append({'m': m, '站组': g, '各站回传余量dB': r['backhaul_margin'],
                         '需中继服务区数': len(r['need_relay_sites']), '三站全在可保障服务区': r['all_servable'],
                         '悬停点被≥2站覆盖的服务区': r['hover_multi_covered'],
                         '单站失效后可保障服务区(失效站:数)': r['single_failure'],
                         '各两站组合漏保障服务区': {k: v['lost'] for k, v in r['subsets'].items() if k.count('+') == 1}})
    with open(rc.OUT / 'redundancy.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('写出', rc.OUT / 'redundancy.csv')
