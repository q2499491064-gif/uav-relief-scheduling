# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""运输架次通信状态时间轴（状态判定、需保障阶段、航迹离散化）——Q3 通信保障表与校验程序共用。

    tl = comm_timeline(ev, relays)      # ev: common.sortie.eval_sortie 的结果；relays: [RelayWin, ...]
    tl.segments: [(t0, t1, 阶段名, 方式('直连'/'中继'/'中断'), 中继架次编号或 '')]
    tl.gap: 中断总时长（s），应为 0

判定规则：
- 需保障阶段：每个航段的爬升、巡航、下降，以及每站交接悬停；O01 地面准备不要求。
- 采样：沿航迹水平 ≤10 m、垂直 ≤5 m（common.comm.leg_track）；交接悬停取到达、离开两个采样点；
  另在每个中继服务窗边界时刻插入采样点（保证中继"在服务期"判定在采样区间内不变）。
- 某采样点的可用保障者：直连（运输↔G01 可用）；或处于服务期、接入与回传同时可用的中继。
- 相邻两采样点都被同一保障者覆盖，才认为其间由该保障者保障；若无共同保障者，二分细化（到 0.1 s），
  细化后仍无共同保障者的区间计为"中断"。
- 保障者选择（直连优先，按题目附录 3）：直连可用就记直连；否则沿用上一区间仍可用的中继；
  否则取后续可连续保障最久的中继，并列时取编号小的。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import scenario as sc
from .comm import access_ok_many, backhaul_ok, direct_ok_many, leg_track

MIN_DT = 0.1        # 二分细化的时间分辨率 s


@dataclass(frozen=True)
class RelayWin:
    rid: str            # 中继架次编号，如 Q3-R001
    lon: float
    lat: float
    z: float            # 悬停海拔
    ready: float        # 建链完成（服务开始）
    end: float          # 服务结束

    @property
    def pos(self):
        return (self.lon, self.lat, self.z)


@dataclass
class Timeline:
    segments: list = field(default_factory=list)      # (t0, t1, stage, mode, rid)
    gap: float = 0.0
    n_samples: int = 0
    n_refine: int = 0

    @property
    def ok(self) -> bool:
        return self.gap <= 1e-9


def _stage_samples(ev):
    """按阶段生成采样：[(stage, t(np), P(np,3))]。"""
    out = []
    for le in ev.legs:
        tr = leg_track(le.frm, le.to)
        off = tr.offsets(ev.g) + le.t_dep
        P = tr.P
        for ph, name in ((0, '爬升'), (1, '巡航'), (2, '下降')):
            m = tr.phase == ph
            out.append((f'{le.frm}-{le.to}{name}', off[m], P[m]))
        if le.to != 'O01':
            n = sc.NODES[le.to]
            p = np.array([[n.lon, n.lat, n.z_op], [n.lon, n.lat, n.z_op]])
            out.append((f'{le.to}交接', np.array([ev.arrive[le.to], ev.depart[le.to]]), p))
    return out


class _Avail:
    """采样点可用保障者判定（带缓存的逐点计算）。"""

    def __init__(self, relays):
        self.relays = [r for r in relays if backhaul_ok(r.pos)]
        self.bad_backhaul = [r.rid for r in relays if r not in self.relays]

    def sets(self, t, P):
        """返回每个采样点的保障者集合 list[frozenset]，元素为 'D' 或中继编号。"""
        d = direct_ok_many(P)
        acc = []
        for r in self.relays:
            ins = (t >= r.ready - 1e-9) & (t <= r.end + 1e-9)
            a = np.zeros(len(t), bool)
            if ins.any():
                a[ins] = access_ok_many(P[ins], r.pos)
            acc.append(a)
        out = []
        for k in range(len(t)):
            s = {'D'} if d[k] else set()
            for r, a in zip(self.relays, acc):
                if a[k]:
                    s.add(r.rid)
            out.append(frozenset(s))
        return out


def comm_timeline(ev, relays) -> Timeline:
    """计算运输架次 ev 在给定中继服务窗下的通信状态时间轴。"""
    av = _Avail(relays)
    bounds = sorted({x for r in av.relays for x in (r.ready, r.end)})
    tl = Timeline()
    pieces = []            # (t0, t1, stage, common_set)
    for stage, t, P in _stage_samples(ev):
        if len(t) == 0:
            continue
        # 插入服务窗边界采样点（线性插值位置）
        extra = [b for b in bounds if t[0] < b < t[-1]]
        if extra:
            tt = np.concatenate([t, extra])
            order = np.argsort(tt, kind='stable')
            tt = tt[order]
            PP = np.stack([np.interp(tt, t, P[:, i]) for i in range(3)], 1)
            t, P = tt, PP
        S = av.sets(t, P)
        tl.n_samples += len(t)
        for k in range(len(t) - 1):
            if t[k + 1] - t[k] <= 0:
                continue
            c = S[k] & S[k + 1]
            if c:
                pieces.append((t[k], t[k + 1], stage, c, S[k + 1]))
            else:
                pieces += _refine(av, stage, t[k], t[k + 1], P[k], P[k + 1], S[k], S[k + 1], tl)
    # 选择保障者并合并
    prev = None
    for i, (t0, t1, stage, c, _) in enumerate(pieces):
        if not c:
            pick = None
        elif 'D' in c:                 # 直连可用即记直连（题目附录 3）
            pick = 'D'
        elif prev in c:
            pick = prev
        else:          # 选能连续保障最久的中继（并列时 sorted 在前者，即编号小的）
            best, run = None, -1.0
            for rid in sorted(c):
                j, end = i, t1
                while j + 1 < len(pieces) and rid in pieces[j + 1][3]:
                    j += 1
                    end = pieces[j][1]
                if end > run:
                    best, run = rid, end
            pick = best
        mode = '中断' if pick is None else ('直连' if pick == 'D' else '中继')
        rid = '' if pick in (None, 'D') else pick
        if pick is None:
            tl.gap += t1 - t0
        if tl.segments and tl.segments[-1][2] == stage and tl.segments[-1][3] == mode and tl.segments[-1][4] == rid \
                and abs(tl.segments[-1][1] - t0) < 1e-9:
            tl.segments[-1] = (tl.segments[-1][0], t1, stage, mode, rid)
        else:
            tl.segments.append((t0, t1, stage, mode, rid))
        prev = pick
    # 相邻阶段为零时长的交界：确保阶段连续（交接等零长度阶段不单列）
    return tl


def _refine(av, stage, ta, tb, pa, pb, Sa, Sb, tl, depth=0):
    """区间 [ta,tb] 两端无共同保障者：二分细化。返回 pieces 列表。"""
    tl.n_refine += 1
    if tb - ta <= MIN_DT or depth > 40:
        return [(ta, tb, stage, frozenset(), Sb)]
    tm = 0.5 * (ta + tb)
    pm = 0.5 * (np.asarray(pa) + np.asarray(pb))
    Sm = av.sets(np.array([tm]), pm[None, :])[0]
    out = []
    for (t0, t1, p0, p1, S0, S1) in ((ta, tm, pa, pm, Sa, Sm), (tm, tb, pm, pb, Sm, Sb)):
        c = S0 & S1
        if c:
            out.append((t0, t1, stage, c, S1))
        else:
            out += _refine(av, stage, t0, t1, p0, p1, S0, S1, tl, depth + 1)
    return out
