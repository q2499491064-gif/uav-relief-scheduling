# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""P1 三站的离地高度一维精修（离地高度可在 (0, 300] m 内连续取值）。

固定三站水平位置，逐站（坐标轮换）扫描离地高度 h，评价（抽稀需求点，门限按原值计余量）：
    直连余量 d(p) = 122 − L(p, G01)；站 X 的中继余量 r_X(p) = min(116 − L(p, X), 126 − L(X, G01))；
    前段航段（不经过 S004）逐点最优余量 = max(d, r_W, r_E)；后段航段（经过 S004）= max(d, r_W, r_N)；
    航段在余量 m 下可用 ⇔ 其全部点的最优余量 ≥ m。
目标（字典序）：可用前段航段数 → 可用后段航段数 → 结构余量 S（必需航段 O01↔S 与已可用航段上逐点最优余量的最小值，
    即该三站结构还能承受的统一收紧量）→ 三站往返飞行能耗之和（小者优）。约束：各站回传余量 ≥ m、必需航段全部可用。

    python robust_refine.py <m> [--step 4] [--src flex] [--hmin 100] [--hstep 5]
输出 03_结果/sensitivity/q3/robust/sites/refine_m{m}.json（含精修前后指标与站点）。
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robust_common as rc  # noqa: E402

from common import comm  # noqa: E402
from common import scenario as sc  # noqa: E402
from common.relay import relay_path  # noqa: E402


class Evaluator:
    def __init__(self, m, step):
        z = np.load(rc.COV_DIR / f'cov_m{m:g}_s{step}.npz')
        self.m = float(m)
        self.P = z['P']
        self.leg = z['leg']
        self.legs = [str(x) for x in z['legs']]
        t4 = np.array(['S004' in l.split('-') for l in self.legs])
        isO = np.array([l.startswith('O01-') or l.endswith('-O01') for l in self.legs])
        self.early_legs = np.nonzero(~t4)[0]
        self.late_legs = np.nonzero(t4)[0]
        self.required = np.nonzero(isO)[0]                     # O01↔S 往返航段：必须可用
        Ld, _, _ = comm.path_loss_many(self.P, np.asarray(sc.G01, float)[None, :])
        self.d = rc.BASE[0] - Ld
        self._cache = {}

    def relay_margin(self, lon, lat, h):
        key = (round(lon, 7), round(lat, 7), round(h, 3))
        if key not in self._cache:
            pos = (lon, lat, sc.DEM.elev(lon, lat) + h)
            bh = rc.backhaul_margin(pos)
            La, _, _ = comm.path_loss_many(self.P, np.asarray(pos, float)[None, :])
            self._cache[key] = (np.minimum(rc.BASE[1] - La, bh), bh)
        return self._cache[key]

    def score(self, st):
        """st: {'W': (lon, lat, h), 'E': ..., 'N': ...} → (key, info)。"""
        rW, bW = self.relay_margin(*st['W'])
        rE, bE = self.relay_margin(*st['E'])
        rN, bN = self.relay_margin(*st['N'])
        if min(bW, bE, bN) < self.m - 1e-9:
            return None, dict(reason='回传余量不足')
        be = np.maximum(self.d, np.maximum(rW, rE))
        bl = np.maximum(self.d, np.maximum(rW, rN))
        legmin = {}
        for li in self.early_legs:
            sel = self.leg == li
            legmin[li] = float(be[sel].min()) if sel.any() else np.inf
        for li in self.late_legs:
            sel = self.leg == li
            legmin[li] = float(bl[sel].min()) if sel.any() else np.inf
        use = {li: v >= self.m - 1e-9 for li, v in legmin.items()}
        if not all(use[li] for li in self.required):
            return None, dict(reason='必需航段不可用', bad=[self.legs[li] for li in self.required if not use[li]])
        fe = sum(use[li] for li in self.early_legs)
        fl = sum(use[li] for li in self.late_legs)
        S = min(min(v for li, v in legmin.items() if use[li]), bW, bE, bN)
        Ef = sum(relay_path(float(v[0]), float(v[1]), float(v[2])).E_fly for v in st.values())
        return (fe, fl, round(S, 6), -Ef), dict(early_usable=fe, late_usable=fl, S=S, backhaul=(bW, bE, bN), E_fly=Ef,
                                             legs_unusable=[self.legs[li] for li, u in use.items() if not u])


def refine(m, step=4, src='flex', hmin=100.0, hstep=5.0, rounds=2):
    rc.set_margin(m)
    js = json.loads((rc.OUT / 'sites' / f'sites_m{m:g}_s{step}.json').read_text(encoding='utf-8'))
    roles = js['flex']['roles'] if src == 'flex' else js['P1'][js['P1_best_level']]['roles']
    st = {k: (v['lon'], v['lat'], float(v['agl'])) for k, v in roles.items()}
    ev = Evaluator(m, step)
    t0 = time.time()
    k0, i0 = ev.score(st)
    print(f'[m={m}] 精修前：{st} → {k0}', flush=True)
    assert k0 is not None, i0
    best, bk = dict(st), k0
    hs = np.unique(np.concatenate([np.arange(hmin, 300.0 + 1e-9, hstep), [v[2] for v in st.values()]]))
    trace = []
    for r in range(rounds):
        changed = False
        for role in ('W', 'E', 'N'):
            for h in hs:
                cand = dict(best)
                cand[role] = (best[role][0], best[role][1], float(h))
                k, info = ev.score(cand)
                if k is not None and k > bk:
                    best, bk, changed = cand, k, True
            trace.append((r, role, best[role][2], bk))
            print(f'   第 {r + 1} 轮 {role}：离地 {best[role][2]:g} m → {bk}（{time.time() - t0:.0f}s）', flush=True)
        if not changed:
            break
    k1, i1 = ev.score(best)
    out = dict(m=m, step=step, src=src, before=dict(stations=st, key=list(k0), info=i0),
               after=dict(stations=best, key=list(k1), info=i1), trace=trace, time_s=round(time.time() - t0, 1))
    (rc.OUT / 'sites' / f'refine_m{m:g}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                                         encoding='utf-8')
    print(f'[m={m}] 精修后：{best} → {k1}', flush=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('m', type=float, nargs='+')
    ap.add_argument('--step', type=int, default=4)
    ap.add_argument('--src', default='flex')
    ap.add_argument('--hmin', type=float, default=100.0)
    ap.add_argument('--hstep', type=float, default=5.0)
    a = ap.parse_args()
    for m in a.m:
        refine(m, a.step, a.src, a.hmin, a.hstep)
