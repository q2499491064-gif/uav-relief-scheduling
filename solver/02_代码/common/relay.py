# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""中继无人机架次评估。

    ev = eval_relay(lon, lat, h_agl, start=0.0, serve_end=None)
    ev.ready（建链完成=服务开始）, ev.serve_end, ev.ret, ev.E, ev.feasible, ev.serve_end_max, ev.pack_ready ...

悬停点：z_h = DEM(所在像元) + h_agl，0 < h_agl ≤ 300。
往返航段：O01 与悬停点之间直线，巡航海拔 H_r = max(经过像元最高 DEM + 50, z_h)。
去程 127.7 → 爬升至 H_r → 巡航 → 下降至 z_h；回程 z_h → 爬升至 H_r → 巡航 → 下降至 127.7。
时间线：S_r → 起飞 S_r+prep → 到达悬停点 → 建链 link → 服务开始（=建链完成）→ 服务结束 → 返航 → 落地 R_r；
同一中继机下一架次开始 ≥ R_r + turn；能源组件自 R_r 起充电。
能耗：Pc·(d_out+d_back)/vc/3600 + m·g·(h+_out+h+_back)/(η·3.6e6) + (Ph+Pcom)(T_link+T_serve)/3600 ≤ (1-ρ)E。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from . import scenario as sc
from .charge import t_chg
from .geo import hdist, seg_maxdem

TOL_E = 1e-9


@dataclass(frozen=True)
class RelayPath:
    lon: float
    lat: float
    h_agl: float
    z_ground: float      # 悬停点所在像元 DEM
    z_h: float           # 悬停海拔
    d: float             # O01 至悬停点水平距离
    maxdem: float        # 往返航段经过像元最高 DEM
    H_r: float           # 巡航海拔
    h_up_out: float
    h_dn_out: float
    h_up_back: float
    h_dn_back: float
    t_out: float         # 去程飞行时间
    t_back: float        # 回程飞行时间
    E_fly: float         # 往返飞行能耗（巡航 + 爬升附加）


@dataclass
class RelayEval:
    path: RelayPath
    start: float
    takeoff: float
    arrive: float
    ready: float           # 建链完成 = 服务开始
    serve_end: float
    ret: float
    T_serve: float
    E_hover: float
    E: float
    soc_end: float
    cap: float
    serve_end_max: float   # 能量允许的最晚服务结束时刻
    t_chg: float
    feasible: bool
    reasons: list = field(default_factory=list)

    @property
    def uav_free(self) -> float:
        """同一中继机下一架次最早开始时刻 R_r + turn。"""
        return self.ret + sc.RELAY.turn

    @property
    def pack_ready(self) -> float:
        """能源组件充满时刻 R_r + t_chg。"""
        return self.ret + self.t_chg

    @property
    def pos(self):
        """服务期间位置 (lon, lat, z_h)。"""
        return (self.path.lon, self.path.lat, self.path.z_h)


@lru_cache(maxsize=200000)
def relay_path(lon: float, lat: float, h_agl: float) -> RelayPath:
    """中继往返航段几何、时间与飞行能耗（与服务时长无关，缓存）。"""
    R = sc.RELAY
    o = sc.NODES['O01']
    zg = sc.DEM.elev(lon, lat)          # 越界抛异常
    z_h = zg + h_agl
    d = hdist(o.lon, o.lat, lon, lat)
    mx = seg_maxdem(o.lon, o.lat, lon, lat)
    H = max(mx + 50.0, z_h)
    hu_out, hd_out = H - o.z, H - z_h
    hu_back, hd_back = H - z_h, H - o.z
    t_out = hu_out / R.vu + d / R.vc + hd_out / R.vd
    t_back = hu_back / R.vu + d / R.vc + hd_back / R.vd
    E_fly = R.Pc * (2.0 * d / R.vc) / 3600.0 + R.m * sc.GRAV * (hu_out + hu_back) / (R.eta_up * 3.6e6)
    return RelayPath(lon, lat, h_agl, zg, z_h, d, mx, H, hu_out, hd_out, hu_back, hd_back, t_out, t_back, E_fly)


def eval_relay(lon: float, lat: float, h_agl: float, start: float = 0.0,
               serve_end: float | None = None) -> RelayEval:
    """评估一个中继架次。serve_end=None 时取能量允许的最晚服务结束时刻。"""
    R = sc.RELAY
    reasons = []
    if not (0.0 < h_agl <= R.h_max + 1e-9):
        reasons.append(f'悬停离地高度 {h_agl} 不在 (0, {R.h_max}]')
    if not sc.DEM.inside(lon, lat):
        raise ValueError('悬停点不在 DEM 覆盖范围内')
    P = relay_path(float(lon), float(lat), float(h_agl))
    cap = R.cap
    takeoff = start + R.prep
    arrive = takeoff + P.t_out
    ready = arrive + R.link
    p_h = R.Ph + R.Pcom
    T_serve_max = (cap - P.E_fly) * 3600.0 / p_h - R.link
    serve_end_max = ready + T_serve_max
    if serve_end is None:
        serve_end = serve_end_max
    T_serve = serve_end - ready
    if T_serve < -1e-9:
        reasons.append(f'服务结束 {serve_end:.1f} 早于建链完成 {ready:.1f}')
    E_hover = p_h * (R.link + max(T_serve, 0.0)) / 3600.0
    E = P.E_fly + E_hover
    if E > cap + TOL_E:
        reasons.append(f'能耗超限 {E:.4f}>{cap:.4f} kWh')
    ret = serve_end + P.t_back
    soc = 1.0 - E / R.E
    tc = t_chg(min(max(soc, 0.0), 1.0), R.T_full)
    return RelayEval(P, start, takeoff, arrive, ready, serve_end, ret, T_serve, E_hover, E, soc, cap,
                     serve_end_max, tc, len(reasons) == 0, reasons)


def earliest_ready(lon: float, lat: float, h_agl: float, start: float = 0.0) -> float:
    """从 start 开始准备时的最早建链完成时刻。"""
    P = relay_path(float(lon), float(lat), float(h_agl))
    return start + sc.RELAY.prep + P.t_out + sc.RELAY.link


def max_serve_time(lon: float, lat: float, h_agl: float) -> float:
    """单架次最长服务时长 T_serve_max，s。"""
    R = sc.RELAY
    P = relay_path(float(lon), float(lat), float(h_agl))
    return (R.cap - P.E_fly) * 3600.0 / (R.Ph + R.Pcom) - R.link
