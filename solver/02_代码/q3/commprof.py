# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 通信剖面：给定中继站址集，预计算各航段"保障者掩码"分段，并求运输架次的可行开始时刻集合。

掩码位：bit0 = 直连 G01；bit(j+1) = 第 j 个站（该站悬停中继的接入链路可用；站址已保证回传可用）。
航段分段：沿 common.comm.leg_track 采样（水平 ≤10 m、垂直 ≤5 m），相邻两采样点掩码取交（离散化规则：相邻两采样点
都可用才认为其间可用）；交为空的区间二分细化（位置二分，最多 MAX_DEPTH 层），仍为空则该航段在此站址集下不可保障。
架次剖面：把各航段分段按机型速度换算为相对架次开始时刻的时间区间，并加上各站交接悬停区间（掩码 = 悬停点掩码）。
可行开始时刻：对每个不含直连的分段 [τa, τb]（掩码 M），要求 [S+τa, S+τb] 落在 M 中各站服务窗并集的某个连续区间内；
各分段约束求交得到 S 的可行集合（区间并），解码器取不早于资源就绪时刻的最早可行值。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from common import comm
from common import scenario as sc
from common.energy import leg_phase_times

MAX_DEPTH = 8


@dataclass(frozen=True)
class Station:
    name: str
    lon: float
    lat: float
    agl: float

    @property
    def z(self) -> float:
        return sc.DEM.elev(self.lon, self.lat) + self.agl

    @property
    def pos(self):
        return (self.lon, self.lat, self.z)


class StationSet:
    """站址集合及其航段掩码缓存。ds/dz 为航迹采样步长：缺省 10 m/5 m 即常规离散化步长；优化时取更细的步长
    （如 1.5 m ≈ 0.1 s 航程，对应通信精细复核），可排除采样间距以内的擦边遮挡。"""

    def __init__(self, stations, ds=10.0, dz=5.0):
        self.st = list(stations)
        self.ds, self.dz = ds, dz
        self.names = [s.name for s in self.st]
        for s in self.st:
            assert comm.backhaul_ok(s.pos), f'{s.name} 回传不可用'
        self._leg = {}

    def point_mask(self, P):
        P = np.atleast_2d(P)
        m = comm.direct_ok_many(P).astype(np.int64)
        for j, s in enumerate(self.st):
            m |= comm.access_ok_many(P, s.pos).astype(np.int64) << (j + 1)
        return m

    def leg(self, a, b):
        """航段分段：[(k0, k1, mask)]，k 为采样下标（可带小数，表示两采样点间的位置比例）。"""
        key = (a, b)
        if key in self._leg:
            return self._leg[key]
        tr = comm.leg_track(a, b, self.ds, self.dz)
        P = tr.P
        m = self.point_mask(P)
        pieces = []
        for k in range(len(P) - 1):
            c = int(m[k] & m[k + 1])
            if c:
                pieces.append((float(k), float(k + 1), c))
            else:
                pieces += self._refine(P[k], P[k + 1], int(m[k]), int(m[k + 1]), float(k), float(k + 1), 0)
        out = []
        for p in pieces:            # 合并相邻同掩码
            if out and out[-1][2] == p[2] and abs(out[-1][1] - p[0]) < 1e-12:
                out[-1] = (out[-1][0], p[1], p[2])
            else:
                out.append(p)
        self._leg[key] = (out, int(m[-1]))       # 末采样点掩码 = 终点悬停点掩码
        return self._leg[key]

    def _mask1(self, P):
        """单点掩码（标量函数；避免对单点反复启动 numba 并行线程池）。"""
        P = tuple(float(x) for x in P)
        m = int(comm.direct_ok(P))
        for j, s in enumerate(self.st):
            m |= int(comm.access_ok(P, s.pos)) << (j + 1)
        return m

    def _refine(self, pa, pb, ma, mb, ka, kb, depth):
        if depth >= MAX_DEPTH:
            return [(ka, kb, 0)]
        pm = 0.5 * (pa + pb)
        mm = self._mask1(pm)
        km = 0.5 * (ka + kb)
        out = []
        for (p0, p1, m0, m1, k0, k1) in ((pa, pm, ma, mm, ka, km), (pm, pb, mm, mb, km, kb)):
            c = m0 & m1
            if c:
                out.append((k0, k1, c))
            else:
                out += self._refine(p0, p1, m0, m1, k0, k1, depth + 1)
        return out

    def leg_ok(self, a, b) -> bool:
        """该航段（含终点悬停点）在此站址集下是否可保障。"""
        pieces, mh = self.leg(a, b)
        return all(p[2] for p in pieces) and (mh != 0 or b == 'O01')

    def leg_times(self, g, a, b):
        """航段分段换算为相对航段出发时刻的时间：[(ta, tb, mask)]。"""
        pieces, mh = self.leg(a, b)
        off = comm.leg_track(a, b, self.ds, self.dz).offsets(g)
        n = len(off)

        def tf(k):
            i = min(int(math.floor(k)), n - 2)
            f = k - i
            return off[i] + f * (off[i + 1] - off[i])
        return [(tf(k0), tf(k1), m) for k0, k1, m in pieces], mh


@lru_cache(maxsize=None)
def _dummy():
    return None


def sortie_pieces(ss: StationSet, sortie):
    """架次通信分段（相对开始时刻）：[(ta, tb, mask)]，只保留不含直连的分段；不可保障返回 None。"""
    g = sortie.g
    T = sc.TYPES[g]
    t = T.prep + T.load * sortie.n
    nodes = ['O01', *sortie.route, 'O01']
    out = []
    for k in range(len(nodes) - 1):
        a, b = nodes[k], nodes[k + 1]
        lt, mh = ss.leg_times(g, a, b)
        for ta, tb, m in lt:
            if m == 0:
                return None
            if not (m & 1):
                out.append((t + ta, t + tb, m))
        tu, tc, td = leg_phase_times(g, a, b)
        t += tu + tc + td
        if b != 'O01':
            dt = T.hb + T.hk * len(sortie.loads[b])
            if mh == 0:
                return None
            if not (mh & 1):
                out.append((t, t + dt, mh))
            t += dt
    assert abs(t - sortie.dur) < 1e-6, (t, sortie.dur)
    return out


# ----------------------------------------------------------------------------- 区间运算
def merge(iv):
    iv = sorted(iv)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1] + 1e-9:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def intersect(A, B):
    i = j = 0
    out = []
    while i < len(A) and j < len(B):
        lo = max(A[i][0], B[j][0])
        hi = min(A[i][1], B[j][1])
        if lo <= hi + 1e-9:
            out.append((lo, max(lo, hi)))
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return out


def feasible_set(pieces, windows, nbits):
    """pieces: [(ta,tb,mask)]；windows: {站下标 j: [(ready,end), ...]}。返回开始时刻可行集合（区间并）。"""
    F = [(-1e18, 1e18)]
    cache = {}
    for ta, tb, m in pieces:
        if m not in cache:
            iv = []
            for j in range(nbits):
                if m >> (j + 1) & 1:
                    iv += windows.get(j, [])
            cache[m] = merge(iv)
        U = cache[m]
        allowed = [(lo - ta, hi - tb) for lo, hi in U if hi - lo >= tb - ta - 1e-9]
        F = intersect(F, allowed)
        if not F:
            return []
    return F


def earliest(F, S0):
    """可行集合 F 中不早于 S0 的最早时刻；无则 None。"""
    for lo, hi in F:
        if hi >= S0 - 1e-9:
            return max(lo, S0)
    return None
