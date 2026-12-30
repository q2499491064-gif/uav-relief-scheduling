# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2/Q3 调度核心：架次对象（带缓存的物理剖面）、列表调度解码器、目标函数。

解表示：{机型 g: [Sortie, ...]}，列表顺序即该机型的调度优先顺序。
解码器：逐个架次取"最早空闲的同型无人机"和"最早充满的同型电池"，开始时刻
    S = ceil0.1(max(无人机空闲, 电池充满, release))；
资源占用左闭右开：无人机 [S, R)、电池 [S, R + t_chg)。工位不设容量。
不同机型的无人机/电池互不共享，因此各机型可独立解码。
物理量全部来自 common（sortie_profile 与 eval_sortie 同公式，单测保证一致）。
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import scenario as sc  # noqa: E402
from common.charge import t_chg  # noqa: E402
from common.sortie import TOL_E, TOL_MASS, TOL_VOL, sortie_profile  # noqa: E402

TYPES = ('A', 'B', 'C')
_PROFILE = {}          # (g, route, loads_tuple) -> 剖面
PROFILE_CAP = 150_000  # 缓存上限（超过即清空，控制单进程内存）
INF = math.inf
BOX_DATA = {b: (bx.pri, bx.due, bx.hard_dl) for b, bx in sc.BOXES.items()}   # 逐箱共享，减少缓存内存


def ceil01(t: float) -> float:
    """向上取整到 0.1 s（保证导出值精确且不破坏资源约束）。"""
    return math.ceil(t * 10.0 - 1e-6) / 10.0


class Sortie:
    """一个运输架次（机型 + 路线 + 各站货箱），不可变。物理量由 common.sortie_profile 计算并缓存。
    offs[k]：第 k 站交付（交接结束）时刻相对开始时刻的偏移；bdata[k]：该站货箱 (w, due, hard) 列表。"""
    __slots__ = ('g', 'route', 'loads', 'key', 'feasible', 'E', 'dur', 'chg', 'offs', 'n', 'mass', 'vol',
                 'soc', 'bdata', 'why')

    def __init__(self, g: str, route, loads: dict):
        self.g = g
        self.route = tuple(route)
        self.loads = {s: tuple(sorted(loads[s])) for s in self.route}
        self.key = (g, self.route, tuple(self.loads[s] for s in self.route))
        prof = _PROFILE.get(self.key)
        if prof is None:
            prof = _profile(g, self.route, self.loads)
            if len(_PROFILE) > PROFILE_CAP:
                _PROFILE.clear()
            _PROFILE[self.key] = prof
        (self.feasible, self.E, self.dur, self.chg, self.offs, self.n, self.mass, self.vol, self.soc,
         self.bdata, self.why) = prof

    def boxes(self):
        return [b for s in self.route for b in self.loads[s]]

    def site_index(self, s):
        return self.route.index(s)

    def __repr__(self):
        return f"Sortie({self.g}, {'-'.join(self.route)}, n={self.n}, m={self.mass:.0f}, E={self.E:.3f})"


def _profile(g, route, loads):
    T = sc.TYPES[g]
    ms = [sum(sc.BOXES[b].w for b in loads[s]) for s in route]
    ns = [len(loads[s]) for s in route]
    mass = float(sum(ms))
    vol = sum(sc.BOXES[b].v for s in route for b in loads[s])
    E, dur, offs = sortie_profile(g, route, ms, ns)
    why = ''
    if any(n == 0 for n in ns):
        why = '空站'
    elif len(set(route)) < len(route):
        why = '重复站'
    elif mass > T.Q + TOL_MASS:
        why = '超载'
    elif vol > T.V + TOL_VOL:
        why = '超体积'
    elif E > T.cap + TOL_E:
        why = '能耗超限'
    soc = 1.0 - E / T.E
    chg = t_chg(min(max(soc, 0.0), 1.0), T.T_full)
    bdata = tuple(tuple(BOX_DATA[b] for b in loads[s]) for s in route)
    return (why == '', E, dur, chg, tuple(offs), sum(ns), mass, vol, soc, bdata, why)


def quick_cap_ok(g, mass, vol) -> bool:
    T = sc.TYPES[g]
    return mass <= T.Q + TOL_MASS and vol <= T.V + TOL_VOL


# ----------------------------------------------------------------------------- 解码
@dataclass
class TypePart:
    """单机型解码结果与分项指标。"""
    starts: list        # [(S, uav_idx, bat_idx)] 与 seq 对齐
    pen: float
    F1: float
    F1p: float
    Cmax: float
    E: float
    N: int
    nviol: int
    ninf: int


def decode_type(g: str, seq, release=None) -> TypePart:
    T = sc.TYPES[g]
    uf = [0.0] * len(T.uavs)
    br = [0.0] * len(T.bats)
    starts = []
    pen = F1 = F1p = E = Cmax = 0.0
    nv = ninf = 0
    ru = range(len(uf))
    rb = range(len(br))
    for p in seq:
        iu = min(ru, key=uf.__getitem__)
        ib = min(rb, key=br.__getitem__)
        S = uf[iu] if uf[iu] > br[ib] else br[ib]
        if release is not None:
            S = max(S, release.get(id(p), 0.0))
        S = ceil01(S)
        R = S + p.dur
        uf[iu] = R
        br[ib] = R + p.chg
        starts.append((S, iu, ib))
        if R > Cmax:
            Cmax = R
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
    return TypePart(starts, pen, F1, F1p, Cmax, E, len(seq), nv, ninf)


W_TOTAL = sum(b.pri for b in sc.BOXES.values())


@dataclass
class Metrics:
    pen: float
    F1: float
    F1p: float
    F2: float
    Cmax: float
    N: int
    E: float
    nviol: int
    ninf: int
    missing: int = 0

    def get(self, k):
        return getattr(self, k)


def combine(parts: dict, missing: int = 0) -> Metrics:
    pen = sum(p.pen for p in parts.values()) + 1e5 * missing
    ninf = sum(p.ninf for p in parts.values())
    F1p = sum(p.F1p for p in parts.values())
    return Metrics(pen + 1e5 * ninf, sum(p.F1 for p in parts.values()), F1p, F1p / W_TOTAL,
                   max((p.Cmax for p in parts.values()), default=0.0), sum(p.N for p in parts.values()),
                   sum(p.E for p in parts.values()), sum(p.nviol for p in parts.values()), ninf, missing)


# ----------------------------------------------------------------------------- 完整调度（输出用）
@dataclass
class Placed:
    sortie: Sortie
    uav: str
    bat: str
    S: float
    R: float
    ready: float        # 电池充满时刻 R + t_chg

    @property
    def g(self):
        return self.sortie.g


@dataclass
class Schedule:
    placed: list
    deliver: dict
    metrics: Metrics
    extra: dict = field(default_factory=dict)

    def __getattr__(self, k):          # 兼容 sch.F1 / sch.Cmax 等写法
        if k in ('pen', 'F1', 'F1p', 'F2', 'Cmax', 'N', 'E', 'nviol', 'ninf'):
            return getattr(self.metrics, k)
        raise AttributeError(k)


def decode(seqs: dict, release=None) -> Schedule:
    """完整解码（含无人机/电池编号），与 decode_type 规则完全相同。"""
    placed, parts = [], {}
    for g in TYPES:
        T = sc.TYPES[g]
        seq = seqs.get(g, [])
        tp = decode_type(g, seq, release)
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


def urgency(b: str):
    """货箱紧迫度排序键：硬时限 → 期望时间 → 优先系数（大者先）→ 编号。"""
    bx = sc.BOXES[b]
    return (bx.hard_dl, bx.due, -bx.pri, b)
