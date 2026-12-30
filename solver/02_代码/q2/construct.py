# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 构造型可行基线：事件驱动贪心派遣（紧迫度优先 + 同站装满 + 邻近站插入）。

循环：取"无人机与电池同时可用"最早的机型 g（同时刻按 C→B→A 优先）→ 以最紧迫的剩余货箱所在站为种子，
按紧迫度装入该站货箱（质量/体积/能量可行即装）→ 若仍有余量，尝试插入邻近站（最多 max_stops 站）→ 派遣。
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import itertools

from common import scenario as sc
from common.energy import max_payload
from common.geo import leg_geom

from .core import TYPES, Sortie, ceil01, decode, urgency


def _best_route(g, sites, loads):
    """给定站集合，枚举访问顺序（≤4 站全排列），返回能耗最低的可行 Sortie；无可行返回 None。"""
    best = None
    for perm in itertools.permutations(sites):
        p = Sortie(g, perm, loads)
        if p.feasible and (best is None or (p.E, p.dur) < (best.E, best.dur)):
            best = p
    return best


def _fill_site(g, route, loads, site, cand_boxes):
    """在 route（含 site）上按紧迫度尽量多装 site 的货箱；返回 (loads, sortie)。"""
    cur = None
    for b in cand_boxes:
        trial = {**loads, site: loads.get(site, ()) + (b,)}
        p = _best_route(g, route, trial)
        if p is not None:
            loads, cur = trial, p
    return loads, cur


def build_sortie(g, remaining, t, max_stops=3, radius=3.5e3, hard_guard=True):
    """为机型 g 在时刻 t 构造一个架次；无法构造返回 None。"""
    T = sc.TYPES[g]
    rem = sorted(remaining, key=urgency)
    seed = next((b for b in rem if max_payload(g, sc.BOXES[b].site) >= sc.BOXES[b].w
                 and sc.BOXES[b].v <= T.V + 1e-9), None)
    if seed is None:
        return None
    s0 = sc.BOXES[seed].site
    loads, p = _fill_site(g, (s0,), {}, s0, [b for b in rem if sc.BOXES[b].site == s0])
    if p is None:
        return None
    route = p.route
    # 邻近站插入
    while len(route) < max_stops and p.mass < T.Q - 3 and p.vol < T.V - 0.012:
        cands = sorted({sc.BOXES[b].site for b in rem if sc.BOXES[b].site not in route},
                       key=lambda s: urgency(next(b for b in rem if sc.BOXES[b].site == s)))
        added = False
        for s in cands:
            if min(leg_geom(r, s).d for r in route) > radius:
                continue
            box_s = [b for b in rem if sc.BOXES[b].site == s]
            new_loads, q = _fill_site(g, route + (s,), dict(loads), s, box_s)
            if q is None or not new_loads.get(s):
                continue
            if hard_guard:        # 不让已装货箱因绕路违反硬时限
                late = any(t + q.offs[k] > sc.BOXES[b].hard_dl for k, ss in enumerate(q.route) for b in q.loads[ss])
                if late:
                    continue
            loads, p, route = new_loads, q, q.route
            added = True
            break
        if not added:
            break
    return p


def construct(order_pref=('C', 'B', 'A'), max_stops=3, radius=3.5e3):
    """贪心派遣，返回 seqs {g: [Sortie]}（顺序即派遣顺序）。"""
    remaining = set(sc.BOX_IDS)
    uav_free = {g: {u: 0.0 for u in sc.TYPES[g].uavs} for g in TYPES}
    bat_ready = {g: {b: 0.0 for b in sc.TYPES[g].bats} for g in TYPES}
    seqs = {g: [] for g in TYPES}
    dead = set()
    while remaining:
        avail = {g: max(min(uav_free[g].values()), min(bat_ready[g].values())) for g in TYPES if g not in dead}
        if not avail:
            raise RuntimeError('没有机型能继续派遣')
        g = min(avail, key=lambda k: (ceil01(avail[k]), order_pref.index(k)))
        t = ceil01(avail[g])
        p = build_sortie(g, remaining, t, max_stops, radius)
        if p is None:
            dead.add(g)
            continue
        u = min(uav_free[g], key=lambda k: (uav_free[g][k], k))
        b = min(bat_ready[g], key=lambda k: (bat_ready[g][k], k))
        uav_free[g][u] = t + p.dur
        bat_ready[g][b] = t + p.dur + p.chg
        seqs[g].append(p)
        remaining -= set(p.boxes())
    return seqs


if __name__ == '__main__':
    import time
    t0 = time.time()
    seqs = construct()
    sch = decode(seqs)
    print(f'构造用时 {time.time() - t0:.1f}s  N={sch.N} F1={sch.F1:.0f} F2={sch.F2:.0f} Cmax={sch.Cmax:.0f} '
          f'E={sch.E:.3f} pen={sch.pen:.0f} viol={sch.nviol}')
    for pl in sch.placed:
        print(f'{pl.g} {pl.uav} {pl.bat} S={pl.S:7.1f} R={pl.R:7.1f} {"-".join(pl.sortie.route):20s} '
              f'n={pl.sortie.n} m={pl.sortie.mass:4.0f} E={pl.sortie.E:.3f}')
