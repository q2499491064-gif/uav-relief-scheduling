# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""运输架次评估（时间线、能耗与电池充电）。

    ev = eval_sortie('B', ['S002', 'S012'], {'S002': ['S002-MED-01', ...], 'S012': [...]}, start=0.0)
    ev.feasible, ev.reasons, ev.E, ev.soc_end, ev.ret, ev.deliver['S002-MED-01'], ev.bat_ready ...

时间线：S_p（开始准备，无人机与电池被占用）→ 起飞 S_p+prep+load·n_p → 各站：到达 a_k（降至 30 m 作业高度）
→ 交接 hb+hk·n_k → 离开 l_k（= 该站货箱交付完成时刻）→ … → 返回 O01 地面 R_p。
能耗：各航段用该航段机上剩余载荷，最后回 O01 段 q=0；约束 E_p ≤ (1-ρ)E_use。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from . import scenario as sc
from .charge import t_chg
from .energy import leg_energy_parts, leg_phase_times
from .geo import LegGeom, leg_geom

TOL_MASS = 1e-9      # kg
TOL_VOL = 1e-9       # m3（浮点累加容差，例如 5×0.012）
TOL_E = 1e-9         # kWh


@dataclass
class LegEval:
    frm: str
    to: str
    q: float            # 该航段机上剩余载荷 kg
    t_dep: float        # 离开起点作业高度、开始爬升
    t_top: float        # 爬升至巡航海拔
    t_desc: float       # 巡航结束、开始下降
    t_arr: float        # 降至终点作业高度（O01 为地面）
    E: float
    E_hor: float
    E_up: float
    geom: LegGeom


@dataclass
class SortieEval:
    g: str
    route: tuple                 # ('S002', 'S012')，不含 O01
    loads: dict                  # 站 -> tuple(货箱编号)
    start: float                 # S_p
    n: int                       # 总箱数
    mass: float
    volume: float
    takeoff: float
    arrive: dict                 # 站 -> a_k
    depart: dict                 # 站 -> l_k
    deliver: dict                # 货箱 -> 交付完成时刻（= 所在站 l_k）
    ret: float                   # R_p
    legs: list
    E: float                     # 架次能耗 kWh
    soc_end: float               # 返航 SOC（小数）
    rho: float
    cap: float                   # (1-ρ)E_use
    t_chg: float                 # 电池充满所需时间 s
    feasible: bool
    reasons: list = field(default_factory=list)

    @property
    def duration(self) -> float:
        """往返时间 R_p - S_p。"""
        return self.ret - self.start

    @property
    def bat_ready(self) -> float:
        """电池充满可再用时刻 R_p + t_chg（左闭右开，≥ 即可再用）。"""
        return self.ret + self.t_chg

    @property
    def route_str(self) -> str:
        return route_str(self.route)

    @property
    def box_list(self) -> list:
        return [b for s in self.route for b in self.loads.get(s, ())]

    def hover_intervals(self):
        """[(站, 到达, 离开)] 交接悬停区间。"""
        return [(s, self.arrive[s], self.depart[s]) for s in self.route]


def route_str(route) -> str:
    return '-'.join(['O01', *route, 'O01'])


def parse_route(r) -> tuple:
    """'O01-S002-S012-O01' 或 ['S002','S012'] -> ('S002','S012')。"""
    if isinstance(r, str):
        parts = [p.strip() for p in r.split('-')]
        if parts and parts[0] == 'O01':
            parts = parts[1:]
        if parts and parts[-1] == 'O01':
            parts = parts[:-1]
        return tuple(parts)
    return tuple(r)


def _group_loads(route, loads):
    if isinstance(loads, dict):
        return {s: tuple(v) for s, v in loads.items()}
    out = {s: [] for s in route}
    for b in loads:
        out.setdefault(sc.BOXES[b].site, []).append(b)
    return {s: tuple(v) for s, v in out.items()}


def eval_sortie(g: str, route, loads, start: float = 0.0, rho: float | None = None) -> SortieEval:
    """评估一个运输架次。route 为站序列（或 'O01-...-O01' 字符串）；loads 为 {站: [货箱]} 或货箱列表。
    返回 SortieEval；不可行时 feasible=False 并在 reasons 中说明（仍给出全部数值）。"""
    T = sc.TYPES[g]
    route = parse_route(route)
    loads = _group_loads(route, loads)
    rho = T.rho if rho is None else rho
    cap = (1.0 - rho) * T.E
    reasons = []

    if len(route) == 0:
        raise ValueError('空路线')
    if len(set(route)) != len(route):
        reasons.append(f'路线重复访问服务区 {route}')
    for s in route:
        if s not in sc.NODES or s == 'O01':
            raise ValueError(f'非法服务区 {s}')
    for s in loads:
        if s not in route and loads[s]:
            reasons.append(f'货箱所属站 {s} 不在路线中')
    seen = set()
    for s in route:
        bl = loads.get(s, ())
        if len(bl) == 0:
            reasons.append(f'{s} 无投送货箱')
        for b in bl:
            if b not in sc.BOXES:
                raise ValueError(f'未知货箱 {b}')
            if sc.BOXES[b].site != s:
                reasons.append(f'货箱 {b} 不属于 {s}')
            if b in seen:
                reasons.append(f'货箱 {b} 重复')
            seen.add(b)

    m_site = {s: sum(sc.BOXES[b].w for b in loads.get(s, ())) for s in route}
    v_site = {s: sum(sc.BOXES[b].v for b in loads.get(s, ())) for s in route}
    n_site = {s: len(loads.get(s, ())) for s in route}
    mass, volume, n = sum(m_site.values()), sum(v_site.values()), sum(n_site.values())
    if mass > T.Q + TOL_MASS:
        reasons.append(f'超载 {mass:.3f}>{T.Q} kg')
    if volume > T.V + TOL_VOL:
        reasons.append(f'超体积 {volume:.4f}>{T.V} m3')

    takeoff = start + T.prep + T.load * n
    t = takeoff
    q = mass
    legs, arrive, depart, deliver = [], {}, {}, {}
    E = 0.0
    nodes = ['O01', *route, 'O01']
    for k in range(len(nodes) - 1):
        a, b = nodes[k], nodes[k + 1]
        tu, tc, td = leg_phase_times(g, a, b)
        e_hor, e_up = leg_energy_parts(g, a, b, q)
        le = LegEval(a, b, q, t, t + tu, t + tu + tc, t + tu + tc + td, e_hor + e_up, e_hor, e_up, leg_geom(a, b))
        legs.append(le)
        E += le.E
        t = le.t_arr
        if b != 'O01':
            arrive[b] = t
            t = t + T.hb + T.hk * n_site[b]
            depart[b] = t
            for bx in loads.get(b, ()):
                deliver[bx] = t
            q = q - m_site[b]
            if abs(q) < 1e-9:
                q = 0.0
    ret = t
    if E > cap + TOL_E:
        reasons.append(f'能耗超限 {E:.4f}>{cap:.4f} kWh')
    soc = 1.0 - E / T.E
    tc = t_chg(min(max(soc, 0.0), 1.0), T.T_full)
    return SortieEval(g, route, loads, start, n, mass, volume, takeoff, arrive, depart, deliver, ret, legs,
                      E, soc, rho, cap, tc, len(reasons) == 0, reasons)


@lru_cache(maxsize=None)
def _leg_consts(g: str, a: str, b: str):
    """(航段飞行时间, E_use·d, 爬升系数 g·h+/(η·3.6e6))，供快速剖面使用。"""
    T = sc.TYPES[g]
    L = leg_geom(a, b)
    tu, tc, td = leg_phase_times(g, a, b)
    return tu + tc + td, T.E * L.d, sc.GRAV * L.h_up / (T.eta_up * 3.6e6)


def sortie_profile(g: str, route, site_mass, site_n):
    """快速架次剖面（与 eval_sortie 同一公式，供搜索算法高频调用；单测保证一致）。
    route: 站序列；site_mass / site_n: 与 route 对齐的各站卸货质量、箱数。
    返回 (E, dur, offs)：架次能耗 kWh、往返时间 R-S、各站离开时刻相对 S 的偏移（=交付时刻偏移）。"""
    T = sc.TYPES[g]
    q = float(sum(site_mass))
    t = T.prep + T.load * sum(site_n)
    E = 0.0
    offs = []
    prev = 'O01'
    for s, m, k in zip(route, site_mass, site_n):
        tl, ed, ku = _leg_consts(g, prev, s)
        E += ed / (T.L0 - (T.L0 - T.LF) * (q / T.Q) ** 1.5) + (T.m0 + q) * ku
        t += tl + T.hb + T.hk * k
        offs.append(t)
        q -= m
        if abs(q) < 1e-9:
            q = 0.0
        prev = s
    tl, ed, ku = _leg_consts(g, prev, 'O01')
    E += ed / T.L0 + T.m0 * ku
    return E, t + tl, offs


def sortie_energy(g: str, route, site_mass: dict) -> float:
    """快速能耗：只给各站卸货质量 {站: kg}，返回架次能耗 kWh（供搜索算法筛选用）。"""
    route = parse_route(route)
    q = sum(site_mass[s] for s in route)
    nodes = ['O01', *route, 'O01']
    E = 0.0
    for k in range(len(nodes) - 1):
        a, b = nodes[k], nodes[k + 1]
        e_hor, e_up = leg_energy_parts(g, a, b, q)
        E += e_hor + e_up
        if b != 'O01':
            q -= site_mass[b]
            if abs(q) < 1e-9:
                q = 0.0
    return E
