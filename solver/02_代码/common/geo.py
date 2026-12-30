# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""几何计算（航段几何与视线遮挡）。

- hdist            WGS-84 中纬度局部平面近似水平距离
- supercover       航段经过的像元：超覆盖遍历。定义为"闭像元与闭线段相交"的全部像元，
                   直线恰好擦过角点时相邻两像元都计入；端点恰在像元边界时两侧像元都计入（最严格）。
- seg_maxdem       航段经过像元的最高 DEM
- los_blocked      三维视线遮挡：视线在每个经过像元内的最低高度 < 像元高程 → 遮挡
- leg_geom(a, b)   运输航段几何（带缓存）：d, maxdem, H, h_up, h_dn

像元坐标：x=(lon-lon0)·3600 向东（列），y=(lat0-lat)·3600 向南（行），像元 (r,c) 覆盖 [c,c+1)×[r,r+1)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit, prange

from . import scenario as sc

A_WGS = 6378137.0
E2_WGS = 0.00669437999014
_EPS = 1e-9          # 判定"恰好擦过"的容差（像元单位，约 3e-8 m），偏严格
_TINY = 1e-12


# ----------------------------------------------------------------------------- 水平距离
def _radii(phi_rad):
    s = math.sin(phi_rad)
    w = 1.0 - E2_WGS * s * s
    return A_WGS * (1.0 - E2_WGS) / w ** 1.5, A_WGS / math.sqrt(w)     # M, N


def hdist(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """两点水平距离 m（WGS-84 中纬度局部平面近似）。"""
    phim = math.radians(0.5 * (lat1 + lat2))
    M, N = _radii(phim)
    dx = math.radians(lon2 - lon1) * N * math.cos(phim)
    dy = math.radians(lat2 - lat1) * M
    return math.hypot(dx, dy)


@njit(cache=True)
def _hdist_nb(lon1, lat1, lon2, lat2):
    d2r = math.pi / 180.0
    phim = 0.5 * (lat1 + lat2) * d2r
    s = math.sin(phim)
    w = 1.0 - E2_WGS * s * s
    M = A_WGS * (1.0 - E2_WGS) / w ** 1.5
    N = A_WGS / math.sqrt(w)
    dx = (lon2 - lon1) * d2r * N * math.cos(phim)
    dy = (lat2 - lat1) * d2r * M
    return math.sqrt(dx * dx + dy * dy)


def hdist_arr(lon1, lat1, lon2, lat2):
    """向量化水平距离（广播）。"""
    lon1, lat1, lon2, lat2 = (np.asarray(v, float) for v in (lon1, lat1, lon2, lat2))
    phim = np.radians(0.5 * (lat1 + lat2))
    s = np.sin(phim)
    w = 1.0 - E2_WGS * s * s
    M = A_WGS * (1.0 - E2_WGS) / w ** 1.5
    N = A_WGS / np.sqrt(w)
    return np.hypot(np.radians(lon2 - lon1) * N * np.cos(phim), np.radians(lat2 - lat1) * M)


def dist3(p, q) -> float:
    """三维距离 D=sqrt(d^2+dz^2)，p/q=(lon,lat,alt)。"""
    return math.hypot(hdist(p[0], p[1], q[0], q[1]), q[2] - p[2])


# ----------------------------------------------------------------------------- 超覆盖遍历
@njit(cache=True)
def _sweep(x0, y0, z0, x1, y1, z1, dem, mode, buf):
    """超覆盖遍历核心（按列扫描闭像元）。
    mode 0：返回经过像元最高 DEM；
    mode 1：视线遮挡判定，返回 1.0/0.0（遇遮挡提前返回）；
    mode 2：把 (r, c, t_in, t_out) 写入 buf，返回像元数。
    越界返回 -1e30。"""
    nr, nc = dem.shape
    dx = x1 - x0
    dy = y1 - y0
    dz = z1 - z0
    xmin = min(x0, x1)
    xmax = max(x0, x1)
    c_lo = int(math.ceil(xmin - _EPS)) - 1
    c_hi = int(math.floor(xmax + _EPS))
    best = -1e300
    n = 0
    for c in range(c_lo, c_hi + 1):
        xa = max(xmin, float(c))
        xb = min(xmax, float(c + 1))
        if xa > xb:                       # 仅在容差内"擦边"时出现
            xm = 0.5 * (xa + xb)
            xa = xm
            xb = xm
        if abs(dx) > _TINY:
            ta = (xa - x0) / dx
            tb = (xb - x0) / dx
            if ta > tb:
                ta, tb = tb, ta
            ta = min(max(ta, 0.0), 1.0)
            tb = min(max(tb, 0.0), 1.0)
        else:
            ta = 0.0
            tb = 1.0
        ya = y0 + dy * ta
        yb = y0 + dy * tb
        ylo = min(ya, yb)
        yhi = max(ya, yb)
        r_lo = int(math.ceil(ylo - _EPS)) - 1
        r_hi = int(math.floor(yhi + _EPS))
        for r in range(r_lo, r_hi + 1):
            if abs(dy) > _TINY:
                s1 = (r - y0) / dy
                s2 = (r + 1 - y0) / dy
                if s1 > s2:
                    s1, s2 = s2, s1
                t_in = max(ta, s1)
                t_out = min(tb, s2)
                if t_in > t_out:
                    tm = 0.5 * (t_in + t_out)
                    t_in = tm
                    t_out = tm
            else:
                t_in = ta
                t_out = tb
            if r < 0 or r >= nr or c < 0 or c >= nc:
                return -1e30
            if mode == 0:
                h = dem[r, c]
                if h > best:
                    best = h
            elif mode == 1:
                zi = z0 + dz * t_in
                zo = z0 + dz * t_out
                if min(zi, zo) < dem[r, c]:
                    return 1.0
            else:
                if n < buf.shape[0]:
                    buf[n, 0] = r
                    buf[n, 1] = c
                    buf[n, 2] = t_in
                    buf[n, 3] = t_out
                n += 1
    if mode == 0:
        return best
    if mode == 1:
        return 0.0
    return float(n)


_DUMMY = np.zeros((1, 4))


def supercover(x0, y0, x1, y1):
    """返回线段经过的像元数组 (n,4)：[r, c, t_in, t_out]（t 为线段参数 0~1）。"""
    cap = int(3 * (abs(x1 - x0) + abs(y1 - y0))) + 16
    buf = np.zeros((cap, 4))
    n = int(_sweep(x0, y0, 0.0, x1, y1, 0.0, sc.DEM.z, 2, buf))
    if n < 0:
        raise ValueError('线段越出 DEM 范围')
    assert n <= cap
    return buf[:n]


def seg_cells(lon1, lat1, lon2, lat2):
    """航段经过的像元 [(r, c), ...]。"""
    x0, y0 = sc.DEM.xy(lon1, lat1)
    x1, y1 = sc.DEM.xy(lon2, lat2)
    cells = supercover(float(x0), float(y0), float(x1), float(y1))
    return [(int(r), int(c)) for r, c, _, _ in cells]


def seg_maxdem(lon1, lat1, lon2, lat2) -> float:
    """航段经过像元（超覆盖遍历）的最高 DEM。"""
    x0, y0 = sc.DEM.xy(lon1, lat1)
    x1, y1 = sc.DEM.xy(lon2, lat2)
    v = _sweep(float(x0), float(y0), 0.0, float(x1), float(y1), 0.0, sc.DEM.z, 0, _DUMMY)
    if v < -1e29:
        raise ValueError('线段越出 DEM 范围')
    return float(v)


def los_blocked(p, q) -> bool:
    """三维视线是否被地形遮挡（精确法）。p/q=(lon,lat,alt)。"""
    x0, y0 = sc.DEM.xy(p[0], p[1])
    x1, y1 = sc.DEM.xy(q[0], q[1])
    v = _sweep(float(x0), float(y0), float(p[2]), float(x1), float(y1), float(q[2]), sc.DEM.z, 1, _DUMMY)
    if v < -1e29:
        raise ValueError('视线越出 DEM 范围')
    return v > 0.5


@njit(cache=True, parallel=True)
def _los_many(X0, Y0, Z0, X1, Y1, Z1, dem):
    n = X0.shape[0]
    out = np.zeros(n, np.bool_)
    buf = np.zeros((1, 4))            # mode 1 不写 buf，可在线程间共享
    for i in prange(n):
        out[i] = _sweep(X0[i], Y0[i], Z0[i], X1[i], Y1[i], Z1[i], dem, 1, buf) > 0.5
    return out


def los_blocked_many(P, Q):
    """批量视线遮挡：P、Q 为 (n,3) 或可广播到 (n,3) 的 [lon,lat,alt] 数组，返回 bool (n,)。"""
    P = np.atleast_2d(np.asarray(P, float))
    Q = np.atleast_2d(np.asarray(Q, float))
    P, Q = np.broadcast_arrays(P, Q)
    x0, y0 = sc.DEM.xy(P[:, 0], P[:, 1])
    x1, y1 = sc.DEM.xy(Q[:, 0], Q[:, 1])
    c = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    return _los_many(c(x0), c(y0), c(P[:, 2]), c(x1), c(y1), c(Q[:, 2]), sc.DEM.z)


# ----------------------------------------------------------------------------- 运输航段几何
@dataclass(frozen=True)
class LegGeom:
    a: str
    b: str
    d: float          # 水平巡航距离 m
    maxdem: float     # 经过像元最高 DEM m
    H: float          # 计划巡航海拔 m = maxdem + 50
    z_a: float        # 起点作业高度
    z_b: float        # 终点作业高度
    h_up: float       # 爬升高度 = H - z_a
    h_dn: float       # 下降高度 = H - z_b
    n_cells: int      # 经过像元数


def z_op(node_id: str) -> float:
    """作业高度：O01 取地面海拔，服务区取地面海拔 + 30。"""
    return sc.NODES[node_id].z_op


@lru_cache(maxsize=None)
def leg_geom(a: str, b: str) -> LegGeom:
    """运输航段 a→b 的几何（水平距离、巡航海拔、爬升/下降高度），结果缓存。"""
    if a == b:
        raise ValueError('航段起终点相同')
    na, nb = sc.NODES[a], sc.NODES[b]
    d = hdist(na.lon, na.lat, nb.lon, nb.lat)
    mx = seg_maxdem(na.lon, na.lat, nb.lon, nb.lat)
    n_cells = len(seg_cells(na.lon, na.lat, nb.lon, nb.lat))
    H = mx + 50.0
    h_up, h_dn = H - na.z_op, H - nb.z_op
    assert h_up >= 0 and h_dn >= 0, (a, b, h_up, h_dn)
    return LegGeom(a, b, d, mx, H, na.z_op, nb.z_op, h_up, h_dn, n_cells)


def all_nodes():
    return ['O01'] + list(sc.SITES)
