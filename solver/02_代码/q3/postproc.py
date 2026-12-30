# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 后处理：中继服务窗压缩（推迟出发、提前结束，保持全部运输架次通信可行）与联合指标。"""
from __future__ import annotations

import itertools

from common import scenario as sc
from common.relay import eval_relay, relay_path

from .commprof import merge, sortie_pieces
from .joint import RelayPlan, RelaySortie


def abs_pieces(prob, sch):
    """全部运输架次的需中继分段（绝对时刻）：[(a, b, mask)]。"""
    out = []
    for pl in sch.placed:
        pcs = sortie_pieces(prob.ss, pl.sortie)
        assert pcs is not None
        out += [(pl.S + ta, pl.S + tb, m) for ta, tb, m in pcs]
    return out


def covered(pieces, wins_by_rs, rs_station, nbits):
    """检查每个分段都落在其掩码内各站服务窗并集的某个连续区间内。"""
    cache = {}
    for a, b, m in pieces:
        if m not in cache:
            iv = [w for k, w in wins_by_rs.items() if w is not None and m >> (rs_station[k] + 1) & 1]
            cache[m] = merge(iv)
        if not any(lo <= a + 1e-6 and b <= hi + 1e-6 for lo, hi in cache[m]):
            return False
    return True


def compress(prob, sch, order=None):
    """按给定顺序逐个压缩中继架次的服务窗（二分），返回新 RelayPlan。"""
    ss = prob.ss
    pieces = abs_pieces(prob, sch)
    rss = list(prob.plan.sorties)
    evs = {k: eval_relay(ss.st[rs.st].lon, ss.st[rs.st].lat, ss.st[rs.st].agl, rs.start, rs.end_req)
           for k, rs in enumerate(rss)}
    wins = {k: (ev.ready, ev.serve_end) for k, ev in evs.items()}
    rs_station = {k: rs.st for k, rs in enumerate(rss)}
    nb = len(ss.st)
    assert covered(pieces, wins, rs_station, nb), '原中继计划不能覆盖运输需求'
    order = order or list(range(len(rss)))
    for k in order:
        lo0, hi0 = wins[k]
        # 整个架次可取消？
        trial = dict(wins)
        trial[k] = None
        if covered(pieces, trial, rs_station, nb):
            wins[k] = None
            continue
        # 推迟开始：二分最大 ready'
        a, b = lo0, hi0
        for _ in range(60):
            mid = 0.5 * (a + b)
            trial = dict(wins)
            trial[k] = (mid, hi0)
            if covered(pieces, trial, rs_station, nb):
                a = mid
            else:
                b = mid
        new_lo = a
        # 提前结束：二分最小 end'
        a, b = new_lo, hi0
        for _ in range(60):
            mid = 0.5 * (a + b)
            trial = dict(wins)
            trial[k] = (new_lo, mid)
            if covered(pieces, trial, rs_station, nb):
                b = mid
            else:
                a = mid
        wins[k] = (new_lo, b)
    # 由服务窗反推开始时刻（开始 = ready - prep - t_out - link，向下取 0.1 s；服务结束向上取 0.1 s）
    out, final = [], {}
    for k, rs in enumerate(rss):
        if wins[k] is None:
            final[k] = None
            continue
        s = ss.st[rs.st]
        P = relay_path(float(s.lon), float(s.lat), float(s.agl))
        lead = sc.RELAY.prep + P.t_out + sc.RELAY.link
        start = max(rs.start, _floor01(wins[k][0] - lead))
        end = _ceil01(max(wins[k][1], start + lead))
        ev = eval_relay(s.lon, s.lat, s.agl, start, end)
        final[k] = (ev.ready, ev.serve_end)
        out.append((k, RelaySortie(rs.rid, rs.st, start, end)))
    # 用取整后的实际服务窗复核；不通过的架次回退到原服务窗
    if not covered(pieces, final, rs_station, nb):
        for k, rs in list(enumerate(rss)):
            ev0 = evs[k]
            fin2 = dict(final)
            fin2[k] = (ev0.ready, ev0.serve_end)
            if covered(pieces, fin2, rs_station, nb):
                final = fin2
                out = [(kk, r) for kk, r in out if kk != k] + [(k, rs)]
                break
        else:
            return RelayPlan(list(rss))
    return RelayPlan(_fix_turnaround([r for _, r in out], ss))


def _floor01(t):
    import math
    return math.floor(t * 10.0 + 1e-6) / 10.0


def _ceil01(t):
    import math
    return math.ceil(t * 10.0 - 1e-6) / 10.0


def _fix_turnaround(rss, ss):
    """同一中继机：若压缩后仍满足 下一开始 ≥ 上一返回 + 300 则保留，否则保持原开始（压缩只会让返回更早）。"""
    rss = sorted(rss, key=lambda x: (x.rid, x.start))
    last = {}
    for rs in rss:
        s = ss.st[rs.st]
        if rs.rid in last:
            assert rs.start >= last[rs.rid] - 1e-6, '周转冲突'
        ev = eval_relay(s.lon, s.lat, s.agl, rs.start, rs.end_req)
        last[rs.rid] = ev.ret + sc.RELAY.turn
    return rss


def best_compress(prob, sch, cmax_t=None):
    """尝试所有压缩顺序。cmax_t=None：取中继总能耗最小（再比最晚返回）的计划；
    给定运输 Cmax 时按选择规则的联合指标取：联合 Cmax → 中继架次数 → 中继能耗。"""
    ss = prob.ss
    best = None
    n = len(prob.plan.sorties)
    for order in itertools.permutations(range(n)):
        plan = compress(prob, sch, list(order))
        E = R = 0.0
        for rs in plan.sorties:
            s = ss.st[rs.st]
            ev = eval_relay(s.lon, s.lat, s.agl, rs.start, rs.end_req)
            E += ev.E
            R = max(R, ev.ret)
        key = (round(E, 6), round(R, 3)) if cmax_t is None else             (round(max(R, cmax_t), 3), len(plan.sorties), round(E, 6))
        if best is None or key < best[0]:
            best = (key, plan)
    return best[1]
