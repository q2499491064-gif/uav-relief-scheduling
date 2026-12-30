# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""运输无人机航段时间与能耗。

    L_eq(g, q)                   等效航程 m
    leg_time(g, a, b)            航段飞行时间 s（爬升+巡航+下降）
    leg_energy(g, a, b, q)       航段能耗 kWh（q 为该航段机上剩余载荷，可为 numpy 数组）
    roundtrip_energy(g, s, q)    O01→s→O01 单点往返能耗（回程 q=0）
    roundtrip_time(g, s, n)      单点往返作业时间 = 准备+装载+往返飞行+交接（结果表"往返时间"）
    max_payload(g, s, rho=None)  单点往返最大安全载荷 kg；空载也不可达返回 NaN
"""
from __future__ import annotations

import math

from scipy.optimize import brentq

from . import scenario as sc
from .geo import leg_geom

J_PER_KWH = 3.6e6


def L_eq(g: str, q):
    """等效航程 L_g(q)=L0-(L0-LF)(q/Q)^1.5，m。"""
    T = sc.TYPES[g]
    return T.L0 - (T.L0 - T.LF) * (q / T.Q) ** 1.5


def leg_time(g: str, a: str, b: str) -> float:
    """航段飞行时间 t = h+/v↑ + d/vc + h-/v↓，s。"""
    T = sc.TYPES[g]
    L = leg_geom(a, b)
    return L.h_up / T.vu + L.d / T.vc + L.h_dn / T.vd


def leg_phase_times(g: str, a: str, b: str):
    """(爬升时长, 巡航时长, 下降时长)，s。"""
    T = sc.TYPES[g]
    L = leg_geom(a, b)
    return L.h_up / T.vu, L.d / T.vc, L.h_dn / T.vd


def climb_coef(g: str, a: str, b: str) -> float:
    """爬升附加能耗系数 k_up = g·h+/(η·3.6e6)，kWh/kg；E_up = (m0+q)·k_up。"""
    T = sc.TYPES[g]
    return sc.GRAV * leg_geom(a, b).h_up / (T.eta_up * J_PER_KWH)


def leg_energy_parts(g: str, a: str, b: str, q):
    """(水平巡航能耗, 爬升附加能耗)，kWh。下降附加能耗为 0。"""
    T = sc.TYPES[g]
    L = leg_geom(a, b)
    e_hor = T.E * L.d / L_eq(g, q)
    e_up = (T.m0 + q) * sc.GRAV * L.h_up / (T.eta_up * J_PER_KWH)
    return e_hor, e_up


def leg_energy(g: str, a: str, b: str, q=0.0):
    """航段能耗 E = E_use·d/L(q) + (m0+q)·g·h+/(η·3.6e6)，kWh。"""
    e_hor, e_up = leg_energy_parts(g, a, b, q)
    return e_hor + e_up


def roundtrip_energy(g: str, s: str, q=0.0):
    """单点往返能耗（去程载荷 q，回程空载），kWh。q 可为数组。"""
    return leg_energy(g, 'O01', s, q) + leg_energy(g, s, 'O01', 0.0)


def roundtrip_time(g: str, s: str, n: int) -> float:
    """单点往返作业时间 R-S = 准备 + 装载·n + 去程 + 交接(hb+hk·n) + 回程，s。"""
    T = sc.TYPES[g]
    return (T.prep + T.load * n + leg_time(g, 'O01', s) + T.hb + T.hk * n + leg_time(g, s, 'O01'))


def max_payload(g: str, s: str, rho: float | None = None) -> float:
    """单点往返最大安全载荷 q_max=min(Q, q*)，E_rt(q*)=(1-ρ)E_use，kg。
    rho 缺省取机型返航电量下限；空载往返也超限时返回 NaN（与任何质量比较都为 False）。"""
    T = sc.TYPES[g]
    rho = T.rho if rho is None else rho
    cap = (1.0 - rho) * T.E
    f = lambda q: roundtrip_energy(g, s, q) - cap
    if f(0.0) > 0:
        return math.nan
    if f(T.Q) <= 0:
        return T.Q
    return brentq(f, 0.0, T.Q, xtol=1e-12, rtol=1e-14, maxiter=200)
