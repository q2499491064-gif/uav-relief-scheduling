# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 运输–中继联合调度：中继计划 + 通信感知解码 + ALNS。

中继计划 RelayPlan：若干中继架次 (中继机, 站下标, 开始时刻, 要求的服务结束时刻或 None=能量上限)。
    服务窗 [建链完成, 服务结束]；同一中继机下一架次开始 ≥ 上架次返回 + 300 s；每个中继架次用一组满电能源组件。
通信感知解码：运输架次开始时刻 = 不早于"无人机与电池就绪"的最早通信可行时刻（其全部需中继分段都落在覆盖它的站的
    服务窗并集内），并对齐到 0.1 s 网格；无可行时刻记罚。
联合 Cmax 代理（joint=True，第二阶段 ε 约束用）：需中继分段结束时刻 te 在岗且能保障它的中继架次中至少一个要服务到
    te，故中继最晚返回 ≥ min_k(te + 回程_k)；机型部分的 Cmax 取 max(运输返回, 该下界)，各机型取大即联合 Cmax 的下界估计
    （最终指标仍以服务窗压缩后的精确值为准）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from common import scenario as sc
from common.charge import t_chg
from common.relay import eval_relay

from q2.alns import ALNS
from q2.core import TYPES, TypePart, ceil01, combine
from q2.objective import Objective

from .commprof import StationSet, feasible_set, sortie_pieces

COMM_PEN = 1e6          # 通信不可行架次的罚（秒当量）


@dataclass
class RelaySortie:
    rid: str             # R01 / R02
    st: int              # 站下标
    start: float
    end_req: float | None = None     # 要求的服务结束时刻（None=能量上限）


@dataclass
class RelayPlan:
    sorties: list = field(default_factory=list)

    def evaluate(self, ss: StationSet):
        """返回 (windows {站: [(ready,end)]}, [RelayEval], 违规列表)。"""
        wins, evs, bad = {}, [], []
        last = {}
        for rs in sorted(self.sorties, key=lambda x: (x.rid, x.start)):
            s = ss.st[rs.st]
            ev = eval_relay(s.lon, s.lat, s.agl, rs.start, rs.end_req)
            if not ev.feasible:
                bad.append(f'{rs.rid}@{s.name}: {ev.reasons}')
            if rs.rid in last and rs.start < last[rs.rid] - 1e-6:
                bad.append(f'{rs.rid} 周转不足：{rs.start:.1f} < {last[rs.rid]:.1f}')
            last[rs.rid] = ev.ret + sc.RELAY.turn
            wins.setdefault(rs.st, []).append((ev.ready, ev.serve_end))
            evs.append((rs, ev))
        if len(self.sorties) > len(sc.RELAY.packs):
            bad.append('中继架次数超过能源组件数（需校验组件复用）')
        return wins, evs, bad


class Q3Problem:
    """给定站址集与中继计划的通信感知评价器。"""

    def __init__(self, ss: StationSet, plan: RelayPlan, joint=False):
        self.ss = ss
        self.plan = plan
        self.windows, self.relay_evals, self.relay_bad = plan.evaluate(ss)
        self._fs = {}
        self.joint = joint
        # 各中继架次：(站, 就绪, 服务结束上限, 服务结束→返回 O01 的时长)
        self._rk = [(rs.st, ev.ready, ev.serve_end, ev.ret - ev.serve_end) for rs, ev in self.relay_evals]
        self._pcs = {}

    def pieces(self, p):
        v = self._pcs.get(p.key)
        if v is None:
            v = self._pcs[p.key] = sortie_pieces(self.ss, p) or []
        return v

    def relay_lb(self, seq, starts):
        """中继最晚返回的下界：每个需中继分段结束时刻 te，在岗且能保障它的中继架次中至少一个要服务到 te，
        故最晚返回 ≥ min_k (te + 回程_k)；对全部分段取最大。"""
        lb = -math.inf
        for p, (S, _, _) in zip(seq, starts):
            for ta, tb, m in self.pieces(p):
                te = S + tb
                v = math.inf
                for st, lo, hi, d in self._rk:
                    if m >> (st + 1) & 1 and lo - 1e-6 <= te <= hi + 1e-6 and te + d < v:
                        v = te + d
                if lb < v < math.inf:
                    lb = v
        return lb

    def fs(self, p):
        """架次 p 的可行开始时刻集合（区间并）；航段不可保障返回 None。"""
        v = self._fs.get(p.key)
        if v is None:
            pcs = sortie_pieces(self.ss, p)
            v = None if pcs is None else feasible_set(pcs, self.windows, len(self.ss.st))
            self._fs[p.key] = v if v is not None else False
            return v
        return None if v is False else v

    def ok(self, p) -> bool:
        return p.feasible and sortie_pieces(self.ss, p) is not None

    def earliest(self, p, S0):
        F = self.fs(p)
        if not F:
            return None
        for lo, hi in F:
            if hi < S0 - 1e-9:
                continue
            s = ceil01(max(lo, S0))
            if s <= hi + 1e-9:
                return s
        return None

    def decode_type(self, g, seq, release=None):
        T = sc.TYPES[g]
        uf = [0.0] * len(T.uavs)
        br = [0.0] * len(T.bats)
        starts = []
        pen = F1 = F1p = E = Cmax = 0.0
        nv = ninf = 0
        ru, rb = range(len(uf)), range(len(br))
        for p in seq:
            iu = min(ru, key=uf.__getitem__)
            ib = min(rb, key=br.__getitem__)
            S0 = ceil01(max(uf[iu], br[ib]))
            S = self.earliest(p, S0)
            if S is None:
                S = S0
                pen += COMM_PEN
                ninf += 1
            R = S + p.dur
            uf[iu] = R
            br[ib] = R + p.chg
            starts.append((S, iu, ib))
            Cmax = max(Cmax, R)
            E += p.E
            ninf += not p.feasible
            for k in range(len(p.route)):
                C = S + p.offs[k]
                for w, due, hard in p.bdata[k]:
                    if C > due:
                        F1 += w * (C - due)
                    F1p += w * C
                    if C > hard + 1e-6:
                        pen += C - hard
                        nv += 1
        if self.joint:
            Cmax = max(Cmax, self.relay_lb(seq, starts))
        return TypePart(starts, pen, F1, F1p, Cmax, E, len(seq), nv, ninf)

    def decode(self, seqs):
        """完整解码（含编号），与 decode_type 规则相同；返回 q2.core.Schedule。"""
        from q2.core import Placed, Schedule
        placed, parts = [], {}
        for g in TYPES:
            T = sc.TYPES[g]
            seq = seqs.get(g, [])
            tp = self.decode_type(g, seq)
            parts[g] = tp
            for p, (S, iu, ib) in zip(seq, tp.starts):
                placed.append(Placed(p, T.uavs[iu], T.bats[ib], S, S + p.dur, S + p.dur + p.chg))
        placed.sort(key=lambda x: (x.S, x.uav))
        deliver = {}
        for pl in placed:
            for k, s in enumerate(pl.sortie.route):
                for b in pl.sortie.loads[s]:
                    deliver[b] = pl.S + pl.sortie.offs[k]
        return Schedule(placed, deliver, combine(parts, len(sc.BOXES) - len(deliver)))


def make_alns(prob: Q3Problem, obj: Objective, seed=0):
    a = ALNS(obj, seed=seed)
    a.decode_type = prob.decode_type
    a.ok = prob.ok
    return a


def relay_totals(plan: RelayPlan, ss: StationSet):
    wins, evs, bad = plan.evaluate(ss)
    E = sum(ev.E for _, ev in evs)
    ret = max((ev.ret for _, ev in evs), default=0.0)
    return E, ret, len(evs), bad
