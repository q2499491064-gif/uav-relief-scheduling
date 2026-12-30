# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""连续时间通信的保守区间判定：核心函数（公共模块只读调用，不改动）。

题设链路模型（与 common.comm.link_ok 相同）：
    L = FSPL(D) + L_obs·b ≤ L_max 即链路可用；FSPL(D) = 100.05 + 20·lg(D/km)，D 为三维距离；
    b 为地形遮挡指示，按 common.geo._sweep 的闭像元超覆盖规则：视线经过的任一闭像元内，视线最低高度 < 像元高程即遮挡。
    余量 m = L_max − FSPL(D) − L_obs·b，m ≥ 0 与链路可用等价。

运动：运输机在一个运动阶段内的位置对时间是仿射的（爬升、下降竖直匀速；巡航沿经纬度直线、定高、匀速；
交接悬停静止）；中继在服务期内静止。对一个时间区间 [ta, tb] 与固定端点 Q（G01 或中继悬停点）：
  (1) 距离上界：D(t) ≤ D_ub = max(D0, D1, (D0 + D1 + λ·δ)/2)。
      D0、D1 为两端距离，δ 为两端位置之间的距离。
      λ 是局部平面距离对端点位移的利普希茨常数的上界，取 LAM = 1.01；研究区内实际不超过 1.003，见 lipschitz_const。
      FSPL 随 D 单调增，所以 F_ub = FSPL(D_ub) 是区间内损耗的上界。
  (2) 视线：Q 到区间内各点的视线扫出三角形 (Q, P_低, P_高)。
      以 Q→P_低（两端中较低的一端）为基线。族中每条视线在参数 s 处的点，相对基线点的像元偏移
      落在 [min(0,Δx), max(0,Δx)] × [min(0,Δy), max(0,Δy)] 内，高度不低于基线点（Δ = P_高 − P_低，Δz ≥ 0）。
      把每个闭像元向左外扩 max(0,Δx)、向右外扩 max(0,−Δx)，行同理。
      若基线在每个外扩像元内的最低高度都 ≥ 该像元高程，整族视线都不遮挡。
      竖直段 Δx = Δy = 0，这一判定是精确的：较低一端可见则整段可见。
  (3) 区间保守余量 m_cons = L_max − F_ub − L_obs·(1 − clear)，clear = 1 表示已证整族视线不遮挡。
      m_cons ≥ 0 即整个区间链路可用。它不超过区间内任一时刻的精确余量。
判不了的区间由调用方二分到 1 ms。叶区间在端点与中点做精确判定，找不到可用通路即为反例。
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from common import scenario as sc
from common.comm import FS0, L_OBS, fspl
from common.geo import _sweep, hdist_arr

LAM = 1.01            # 利普希茨常数上界（见 lipschitz_const，研究区内实际 ≤ 1.003）
EPS = 1e-9            # 闭像元容差（像元），与 common.geo._EPS 相同
TINY = 1e-12
_BUF = np.zeros((1, 4))


# ----------------------------------------------------------------------------- 视线：外扩像元的保守判定
@njit(cache=True)
def _dil_clear(x0, y0, z0, x1, y1, z1, dem, xl, xr, yl, yr):
    """基线 (x0,y0,z0)→(x1,y1,z1)（像元坐标、海拔 m）；闭像元 [c,c+1]×[r,r+1] 外扩为
    [c−xl, c+1+xr]×[r−yl, r+1+yr]（再各加 EPS）。基线在任一外扩像元内的最低高度 < 该像元高程时返回 0（判不了），
    全部不低于时返回 1（整族视线不遮挡），越界返回 −1。xl = xr = yl = yr = 0 时比 geo._sweep 的 mode 1 略严（多 EPS）。"""
    nr, nc = dem.shape
    dx = x1 - x0
    dy = y1 - y0
    dz = z1 - z0
    xmin = min(x0, x1)
    xmax = max(x0, x1)
    c_lo = int(math.ceil(xmin - 1.0 - xr - EPS))
    c_hi = int(math.floor(xmax + xl + EPS))
    for c in range(c_lo, c_hi + 1):
        xa = max(xmin, c - xl - EPS)
        xb = min(xmax, c + 1.0 + xr + EPS)
        if xa > xb:
            continue
        if abs(dx) > TINY:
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
        r_lo = int(math.ceil(ylo - 1.0 - yr - EPS))
        r_hi = int(math.floor(yhi + yl + EPS))
        for r in range(r_lo, r_hi + 1):
            if abs(dy) > TINY:
                s1 = (r - yl - EPS - y0) / dy
                s2 = (r + 1.0 + yr + EPS - y0) / dy
                if s1 > s2:
                    s1, s2 = s2, s1
                t_in = max(ta, s1)
                t_out = min(tb, s2)
                if t_in > t_out:
                    continue
            else:
                t_in = ta
                t_out = tb
            if r < 0 or r >= nr or c < 0 or c >= nc:
                return -1
            zi = z0 + dz * t_in
            zo = z0 + dz * t_out
            if min(zi, zo) < dem[r, c]:
                return 0
    return 1


@njit(cache=True)
def _dil_many(X0, Y0, Z0, X1, Y1, Z1, XL, XR, YL, YR, dem):
    n = X0.shape[0]
    out = np.zeros(n, np.int8)
    for i in range(n):
        out[i] = _dil_clear(X0[i], Y0[i], Z0[i], X1[i], Y1[i], Z1[i], dem, XL[i], XR[i], YL[i], YR[i])
    return out


@njit(cache=True)
def _los_exact_many(X0, Y0, Z0, X1, Y1, Z1, dem):
    """题设遮挡判定（直接调用 common.geo._sweep 的 mode 1）：1 遮挡、0 不遮挡、−1 越界。"""
    n = X0.shape[0]
    out = np.zeros(n, np.int8)
    buf = np.zeros((1, 4))
    for i in range(n):
        v = _sweep(X0[i], Y0[i], Z0[i], X1[i], Y1[i], Z1[i], dem, 1, buf)
        out[i] = -1 if v < -1e29 else (1 if v > 0.5 else 0)
    return out


def _c(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def _pts(P):
    return np.atleast_2d(np.asarray(P, float))


def dist3_arr(P, Q):
    """三维距离 m（与 common.geo.dist3 同一公式，向量化）。"""
    P, Q = np.broadcast_arrays(_pts(P), _pts(Q))
    return np.hypot(hdist_arr(P[:, 0], P[:, 1], Q[:, 0], Q[:, 1]), Q[:, 2] - P[:, 2])


# ----------------------------------------------------------------------------- 精确余量（逐时刻）
def exact_margin(P, Q, Lmax, dem=None):
    """逐点精确余量 dB：L_max − FSPL(D) − L_obs·b（b 按 geo._sweep）。与 comm.link_ok 等价：余量 ≥ 0 ⇔ 可用。"""
    dem = sc.DEM.z if dem is None else dem
    P, Q = np.broadcast_arrays(_pts(P), _pts(Q))
    F = fspl(dist3_arr(P, Q))
    x0, y0 = sc.DEM.xy(P[:, 0], P[:, 1])
    x1, y1 = sc.DEM.xy(Q[:, 0], Q[:, 1])
    b = _los_exact_many(_c(x0), _c(y0), _c(P[:, 2]), _c(x1), _c(y1), _c(Q[:, 2]), dem)
    if (b < 0).any():
        raise ValueError('视线越出 DEM 范围')
    return Lmax - F - L_OBS * b


# ----------------------------------------------------------------------------- 区间保守余量
def bound_margin(P0, P1, Q, Lmax, dem=None, lam=LAM):
    """区间 [P0, P1]（仿射运动的两端位置）对固定端点 Q 的保守余量。
    返回 (m_cons, F_ub, clear)：m_cons ≥ 0 ⇒ 区间内每一时刻链路可用；clear = 1 已证整族视线不遮挡，0 判不了。"""
    dem = sc.DEM.z if dem is None else dem
    P0, P1 = np.broadcast_arrays(_pts(P0), _pts(P1))
    Q = np.broadcast_to(_pts(Q), P0.shape)
    D0, D1, dd = dist3_arr(P0, Q), dist3_arr(P1, Q), dist3_arr(P0, P1)
    Dub = np.maximum(np.maximum(D0, D1), 0.5 * (D0 + D1 + lam * dd))
    Fub = fspl(Dub)
    low1 = P1[:, 2] < P0[:, 2]
    Pl = np.where(low1[:, None], P1, P0)
    Ph = np.where(low1[:, None], P0, P1)
    xq, yq = sc.DEM.xy(Q[:, 0], Q[:, 1])
    xa, ya = sc.DEM.xy(Pl[:, 0], Pl[:, 1])
    xb, yb = sc.DEM.xy(Ph[:, 0], Ph[:, 1])
    dX, dY = np.asarray(xb - xa, float), np.asarray(yb - ya, float)
    clear = _dil_many(_c(xq), _c(yq), _c(Q[:, 2]), _c(xa), _c(ya), _c(Pl[:, 2]),
                      _c(np.maximum(0.0, dX)), _c(np.maximum(0.0, -dX)), _c(np.maximum(0.0, dY)),
                      _c(np.maximum(0.0, -dY)), dem)
    if (clear < 0).any():
        raise ValueError('视线越出 DEM 范围')
    m = Lmax - Fub - L_OBS * (clear != 1)
    return m, Fub, clear


# ----------------------------------------------------------------------------- 利普希茨常数
def lipschitz_const(lat_deg_max: float, dlat_deg_max: float, dlon_deg_max: float) -> float:
    """局部平面距离 h(P) = hdist(P, Q)（半径取两点纬度平均 φm 处）对 P 位移的利普希茨常数上界。
    位移按 P 处的半径换算成米。对 P 的经纬度求导：
      - 经向导数的系数 a = N(φm)cosφm / (N(φP)cosφP)，|a − 1| ≤ (tanφ + e²)·|Δφ|/2；
      - 纬向导数里多出 Δλ 项，系数 |c| ≤ 1.005·|Δλ|·sinφ/2；
      - 子午圈半径 M 的变化在一阶上相消。
    于是 |∇h| ≤ 1 + (tanφ + e²)|Δφ|/2 + 1.005|Δλ|sinφ/2 + 二阶项，二阶项留 1e-4 余裕。
    三维距离 D = √(h² + Δz²) 的梯度不超过 max(1, |∇h|)。
    Δφ、Δλ 取运输机位置与端点 Q 之间的最大经纬度差，φ 取最大纬度。"""
    e2 = 0.00669437999014
    phi = math.radians(lat_deg_max)
    dphi, dlam = math.radians(dlat_deg_max), math.radians(dlon_deg_max)
    return 1.0 + (math.tan(phi) + e2) * dphi / 2 + 1.005 * dlam * math.sin(phi) / 2 + 1e-4


def max_range_m(Lmax: float, blocked: bool) -> float:
    """链路门限对应的最大三维距离 m（与 common.comm.max_range 相同）。"""
    return 1000.0 * 10 ** ((Lmax - FS0 - (L_OBS if blocked else 0.0)) / 20.0)
