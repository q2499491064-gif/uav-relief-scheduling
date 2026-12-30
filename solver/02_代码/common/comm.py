# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""通信链路（链路门限、传播损耗、遮挡与可用性判定）。

    L_TG / L_TR / L_RG          三条双向链路门限 122 / 116 / 126 dB
    path_loss(p, q)             (L_path, b, D)：总传播损耗 dB、遮挡 0/1、三维距离 m
    link_ok(p, q, Lmax)         单链路可用性（先用距离剪枝，再做精确视线判定）
    direct_ok(p)                运输机 p 与 G01 直连可用
    backhaul_ok(r)              中继 r 回传 G01 可用
    access_ok(p, r)             运输机 p 与中继 r 接入可用
    relay_ok(p, r)              接入与回传同时可用
    *_many                      批量版本（numba 并行），P 为 (n,3) [lon,lat,alt]
    leg_track(a, b)             运输航段航迹采样（与机型无关；垂直 ≤5 m、水平 ≤10 m）
    leg_direct(a, b)            航段各采样点直连可用性（缓存）
点坐标均为 (lon, lat, alt)，alt 为海拔 m。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import scenario as sc
from numba import njit, prange

from .geo import _hdist_nb, _sweep, dist3, hdist_arr, leg_geom, los_blocked, los_blocked_many

L_TG = sc.LINK.L_TG
L_TR = sc.LINK.L_TR
L_RG = sc.LINK.L_RG
L_OBS = sc.LINK.Lobs
FS0 = 32.45 + 20.0 * math.log10(sc.LINK.f)      # 100.05 dB（D 以 km 计）
G01 = sc.G01
D_MIN = 1e-3                                     # m，防止 log(0)

PHASE_NAMES = {0: '爬升', 1: '巡航', 2: '下降', 3: '交接'}


def fspl(D_m):
    """自由空间损耗 dB（D 以 m 输入）。"""
    return FS0 + 20.0 * np.log10(np.maximum(D_m, D_MIN) / 1000.0)


def max_range(Lmax: float, blocked: bool) -> float:
    """链路门限对应的最大三维距离 m。"""
    return 1000.0 * 10 ** ((Lmax - FS0 - (L_OBS if blocked else 0.0)) / 20.0)


def path_loss(p, q):
    """(总传播损耗 dB, 遮挡 b, 三维距离 m)。"""
    D = dist3(p, q)
    b = int(los_blocked(p, q))
    return float(fspl(D)) + L_OBS * b, b, D


def link_ok(p, q, Lmax: float) -> bool:
    """双向链路可用：L_FSPL + L_obs·b ≤ Lmax。"""
    F = float(fspl(dist3(p, q)))
    if F > Lmax:
        return False
    if F + L_OBS <= Lmax:
        return True
    return not los_blocked(p, q)


def direct_ok(p) -> bool:
    return link_ok(p, G01, L_TG)


def backhaul_ok(r) -> bool:
    return link_ok(r, G01, L_RG)


def access_ok(p, r) -> bool:
    return link_ok(p, r, L_TR)


def relay_ok(p, r) -> bool:
    return backhaul_ok(r) and access_ok(p, r)


# ----------------------------------------------------------------------------- 批量
def dist3_many(P, Q):
    P = np.atleast_2d(np.asarray(P, float))
    Q = np.atleast_2d(np.asarray(Q, float))
    d = hdist_arr(P[:, 0], P[:, 1], Q[:, 0], Q[:, 1])
    return np.hypot(d, Q[:, 2] - P[:, 2])


def link_ok_many(P, Q, Lmax: float) -> np.ndarray:
    """批量链路可用性；P、Q 可广播到 (n,3)。只对不确定的点做视线判定。"""
    P = np.atleast_2d(np.asarray(P, float))
    Q = np.atleast_2d(np.asarray(Q, float))
    P, Q = np.broadcast_arrays(P, Q)
    F = fspl(dist3_many(P, Q))
    ok = F + L_OBS <= Lmax
    mid = (~ok) & (F <= Lmax)
    if mid.any():
        idx = np.nonzero(mid)[0]
        ok[idx] = ~los_blocked_many(P[idx], Q[idx])
    return ok


def path_loss_many(P, Q):
    """批量 (L_path, b, D)。"""
    P = np.atleast_2d(np.asarray(P, float))
    Q = np.atleast_2d(np.asarray(Q, float))
    P, Q = np.broadcast_arrays(P, Q)
    D = dist3_many(P, Q)
    b = los_blocked_many(P, Q).astype(np.int8)
    return fspl(D) + L_OBS * b, b, D


def direct_ok_many(P) -> np.ndarray:
    return link_ok_many(P, np.asarray(G01, float)[None, :], L_TG)


def backhaul_ok_many(R) -> np.ndarray:
    return link_ok_many(R, np.asarray(G01, float)[None, :], L_RG)


def access_ok_many(P, r) -> np.ndarray:
    """多个运输机位置 P 对单个中继 r 的接入可用性（不含回传）。"""
    return link_ok_many(P, np.asarray(r, float)[None, :], L_TR)


@njit(cache=True, parallel=True)
def _link_bits(clon, clat, cz, cx, cy, plon, plat, pz, px, py, dem, Lmax, Lobs, fs0, nwords):
    """候选端点 c × 点 p 的链路可用性位矩阵 (nc, nwords) uint64（位 j 对应点 j）。"""
    nc = clon.shape[0]
    npt = plon.shape[0]
    out = np.zeros((nc, nwords), np.uint64)
    buf = np.zeros((1, 4))
    for i in prange(nc):
        for j in range(npt):
            d = _hdist_nb(clon[i], clat[i], plon[j], plat[j])
            dz = pz[j] - cz[i]
            D = math.sqrt(d * d + dz * dz)
            if D < 1e-3:
                D = 1e-3
            F = fs0 + 20.0 * math.log10(D / 1000.0)
            ok = False
            if F <= Lmax:
                if F + Lobs <= Lmax:
                    ok = True
                else:
                    ok = _sweep(cx[i], cy[i], cz[i], px[j], py[j], pz[j], dem, 1, buf) < 0.5
            if ok:
                out[i, j >> 6] |= np.uint64(1) << np.uint64(j & 63)
    return out


def link_bits(C, P, Lmax: float) -> np.ndarray:
    """批量链路可用性（位压缩）：C (nc,3) 候选端点，P (np,3) 点，返回 (nc, ceil(np/64)) uint64。
    用 bits_to_bool 解包。判定与 link_ok 完全相同（距离剪枝 + 精确视线）。"""
    C = np.ascontiguousarray(np.atleast_2d(C), dtype=np.float64)
    P = np.ascontiguousarray(np.atleast_2d(P), dtype=np.float64)
    cx, cy = sc.DEM.xy(C[:, 0], C[:, 1])
    px, py = sc.DEM.xy(P[:, 0], P[:, 1])
    nw = (len(P) + 63) // 64
    f = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    return _link_bits(f(C[:, 0]), f(C[:, 1]), f(C[:, 2]), f(cx), f(cy), f(P[:, 0]), f(P[:, 1]), f(P[:, 2]),
                      f(px), f(py), sc.DEM.z, float(Lmax), float(L_OBS), float(FS0), nw)


def bits_to_bool(bits: np.ndarray, n: int) -> np.ndarray:
    """位矩阵解包为 bool (…, n)。"""
    b = np.ascontiguousarray(bits).view(np.uint8)
    return np.unpackbits(b, axis=-1, bitorder='little')[..., :n].astype(bool)


# ----------------------------------------------------------------------------- 航迹采样
@dataclass(frozen=True)
class LegTrack:
    """运输航段 a→b 的航迹采样（与机型无关）。
    phase: 0 爬升（在 a 上方）/ 1 巡航 / 2 下降（在 b 上方）；
    u: 阶段内坐标 m —— 爬升为已爬高度，巡航为距 a 水平距离，下降为已降高度。
    相邻阶段交界点在两个阶段中各出现一次。"""
    a: str
    b: str
    phase: np.ndarray
    u: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    alt: np.ndarray

    @property
    def P(self) -> np.ndarray:
        return np.stack([self.lon, self.lat, self.alt], 1)

    def offsets(self, g: str) -> np.ndarray:
        """各采样点相对航段出发时刻（开始爬升）的时间偏移 s（机型 g）。"""
        T = sc.TYPES[g]
        L = leg_geom(self.a, self.b)
        t_up, t_cr = L.h_up / T.vu, L.d / T.vc
        return np.where(self.phase == 0, self.u / T.vu,
                        np.where(self.phase == 1, t_up + self.u / T.vc, t_up + t_cr + self.u / T.vd))


@lru_cache(maxsize=None)
def leg_track(a: str, b: str, ds: float = 10.0, dz: float = 5.0) -> LegTrack:
    """航迹采样：垂直段步长 ≤ dz，水平段步长 ≤ ds。"""
    L = leg_geom(a, b)
    na, nb = sc.NODES[a], sc.NODES[b]
    n1 = max(1, math.ceil(L.h_up / dz - 1e-9))
    n2 = max(1, math.ceil(L.d / ds - 1e-9))
    n3 = max(1, math.ceil(L.h_dn / dz - 1e-9))
    u1 = L.h_up * np.arange(n1 + 1) / n1
    f2 = np.arange(n2 + 1) / n2
    u3 = L.h_dn * np.arange(n3 + 1) / n3
    phase = np.concatenate([np.zeros(n1 + 1), np.ones(n2 + 1), np.full(n3 + 1, 2)]).astype(np.int8)
    u = np.concatenate([u1, L.d * f2, u3])
    lon = np.concatenate([np.full(n1 + 1, na.lon), na.lon + (nb.lon - na.lon) * f2, np.full(n3 + 1, nb.lon)])
    lat = np.concatenate([np.full(n1 + 1, na.lat), na.lat + (nb.lat - na.lat) * f2, np.full(n3 + 1, nb.lat)])
    alt = np.concatenate([L.z_a + u1, np.full(n2 + 1, L.H), L.H - u3])
    for arr in (phase, u, lon, lat, alt):
        arr.setflags(write=False)
    return LegTrack(a, b, phase, u, lon, lat, alt)


@lru_cache(maxsize=None)
def leg_direct(a: str, b: str) -> np.ndarray:
    """航段各采样点的直连可用性（bool，只读，缓存）。"""
    ok = direct_ok_many(leg_track(a, b).P)
    ok.setflags(write=False)
    return ok


def hover_pos(s: str):
    """服务区交接悬停点 (lon, lat, z_S+30)。"""
    n = sc.NODES[s]
    return (n.lon, n.lat, n.z_op)
