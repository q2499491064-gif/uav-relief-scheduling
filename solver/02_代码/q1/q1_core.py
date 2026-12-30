# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q1 核心：最大安全载荷、批次模式枚举、模式化整数规划（scipy HiGHS）。

模型：同一服务区、同一物资类型的货箱完全相同，批次模式用计数向量
x = (n_MED, n_WAT, n_FOD, n_HYG) 表示；y_{s,g,x} 为模式使用次数，约束
sum_{g,x} x_k * y_{s,g,x} = n_{s,k}（每箱恰好一次）。能量约束等价于质量上限
q(x) <= q^max_{g,s}(rho)（往返能耗关于 q 严格单调递增），这里直接用能耗判定。
"""
import math
from itertools import product

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

import q1_backend as bk
from q1_backend import SITES, TYPES, BOXES, CATS, CAT_MASS, CAT_VOL_L

GTYPES = ['A', 'B', 'C']
OBJS = ('N', 'E', 'T')
# 字典序逐级固定时的绝对容差：N 为整数；E(kWh)；T(s)
TOL = {'N': 0.5, 'E': 1e-6, 'T': 1e-3}

DEMAND = {s: tuple(sum(1 for b in BOXES if b['site'] == s and b['cat'] == k) for k in CATS)
          for s in SITES}
VOL_CAP_L = {g: int(round(TYPES[g]['V'] * 1000)) for g in GTYPES}


def cap(g, rho):
    """架次允许能耗 (1-rho)E^use"""
    return (1.0 - rho) * TYPES[g]['E']


def feasible_energy(E, g, rho):
    return E <= cap(g, rho) * (1 + 1e-12)


# ------------------------------------------------------------------ 最大安全载荷
def qmax(g, s, rho, tol=1e-9):
    """机型 g 往返服务区 s 的最大安全载荷（连续量，kg）。
    E^rt(q) 严格单调递增：E^rt(Q)<=cap 取 Q；E^rt(0)>cap 不可达返回 nan；否则二分求根。"""
    c = cap(g, rho)
    if bk.rt_energy(g, s, 0.0) > c:
        return float('nan')
    Q = float(TYPES[g]['Q'])
    if bk.rt_energy(g, s, Q) <= c:
        return Q
    lo, hi = 0.0, Q
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if bk.rt_energy(g, s, mid) <= c:
            lo = mid
        else:
            hi = mid
    return lo


def rho_of_load(g, s, q):
    """载荷 q 可行的最大返航余量：rho <= 1 - E^rt(q)/E^use"""
    return 1.0 - bk.rt_energy(g, s, float(q)) / TYPES[g]['E']


def rho1(g, s):
    """超过该值后 q^max < Q_g（能量开始成为瓶颈）"""
    return rho_of_load(g, s, TYPES[g]['Q'])


def rho2(g, s):
    """超过该值后空载也不可达"""
    return rho_of_load(g, s, 0.0)


# ------------------------------------------------------------------ 模式枚举
def enum_patterns(s, rho, dem=None, gtypes=GTYPES):
    """服务区 s 在余量 rho 下所有可行批次模式（质量、体积、能量三项约束）"""
    dem = DEMAND[s] if dem is None else dem
    pats = []
    for g in gtypes:
        t = TYPES[g]
        for x in product(*[range(n + 1) for n in dem]):
            n = sum(x)
            if n == 0:
                continue
            mass = sum(xi * CAT_MASS[k] for xi, k in zip(x, CATS))
            vol = sum(xi * CAT_VOL_L[k] for xi, k in zip(x, CATS))
            if mass > t['Q'] or vol > VOL_CAP_L[g]:
                continue
            E = bk.rt_energy(g, s, float(mass))
            if not feasible_energy(E, g, rho):
                continue
            pats.append(dict(s=s, g=g, x=x, n=n, mass=mass, vol=vol / 1000.0, E=E,
                             T=bk.rt_time(g, s, n), F=bk.rt_flight(g, s),
                             rc=1.0 - E / t['E']))
    return pats


def deliverable_demand(s, rho):
    """剔除任何机型都无法单箱送达的物资类别，返回 (可交付需求向量, [(类别, 箱数)])"""
    d = list(DEMAND[s])
    lost = []
    for i, k in enumerate(CATS):
        if d[i] == 0:
            continue
        ok = any(feasible_energy(bk.rt_energy(g, s, float(CAT_MASS[k])), g, rho)
                 and CAT_VOL_L[k] <= VOL_CAP_L[g] for g in GTYPES)
        if not ok:
            lost.append((k, d[i]))
            d[i] = 0
    return tuple(d), lost


# ------------------------------------------------------------------ 整数规划
class Q1Model:
    """若干服务区的联合模式化 IP。各服务区之间只通过全局 epsilon 约束耦合。"""

    def __init__(self, rho=0.2, sites=None, gtypes=GTYPES):
        self.rho = rho
        self.sites = list(SITES if sites is None else sites)
        self.dem, self.lost, pats = {}, {}, []
        for s in self.sites:
            d, lost = deliverable_demand(s, rho)
            self.dem[s], self.lost[s] = d, lost
            pats += enum_patterns(s, rho, d, gtypes)
        self.pats = pats
        nv = len(pats)
        rows = [(s, i) for s in self.sites for i in range(len(CATS)) if self.dem[s][i] > 0]
        ridx = {r: n for n, r in enumerate(rows)}
        A = np.zeros((len(rows), nv))
        for j, p in enumerate(pats):
            for i in range(len(CATS)):
                if p['x'][i] > 0:
                    A[ridx[(p['s'], i)], j] = p['x'][i]
        self.A = A
        self.b = np.array([self.dem[s][i] for (s, i) in rows], float)
        self.c = {'N': np.ones(nv),
                  'E': np.array([p['E'] for p in pats]),
                  'T': np.array([p['T'] for p in pats]),
                  'F': np.array([p['F'] for p in pats])}
        for g in GTYPES:
            self.c['N' + g] = np.array([1.0 if p['g'] == g else 0.0 for p in pats])
        self.ub = np.array([min(self.dem[p['s']][i] // p['x'][i] for i in range(len(CATS)) if p['x'][i] > 0)
                            for p in pats], float)

    # 单次求解：min c^T y  s.t. 需求等式 + extra 行 (vec, ub)
    def solve(self, obj, extra=(), time_limit=300):
        c = self.c[obj] if isinstance(obj, str) else np.asarray(obj, float)
        if len(c) == 0:
            return np.zeros(0, int)
        cons = [LinearConstraint(self.A, self.b, self.b)]
        for vec, ubv in extra:
            cons.append(LinearConstraint(np.asarray(vec, float).reshape(1, -1), -np.inf, ubv))
        res = milp(c, constraints=cons, integrality=np.ones(len(c)), bounds=Bounds(0, self.ub),
                   options=dict(disp=False, mip_rel_gap=0.0, time_limit=time_limit))
        if res.status != 0 or res.x is None:
            return None
        y = np.round(res.x).astype(int)
        assert np.allclose(self.A @ y, self.b), "需求等式不满足"
        return y

    def value(self, y, key):
        return float(self.c[key] @ y)

    def values(self, y):
        v = {k: self.value(y, k) for k in ('N', 'E', 'T', 'F')}
        v.update({'N' + g: self.value(y, 'N' + g) for g in GTYPES})
        v['N'] = int(round(v['N']))
        for g in GTYPES:
            v['N' + g] = int(round(v['N' + g]))
        return v

    def lex(self, order=('N', 'T', 'E'), extra=()):
        """字典序优化：逐级最优并固定（绝对容差 TOL）"""
        extra = list(extra)
        y = None
        for o in order:
            y = self.solve(o, extra)
            if y is None:
                return None
            extra.append((self.c[o], self.value(y, o) + TOL[o]))
        return y

    def sorties(self, y):
        """展开为架次列表（模式字典，重复 y 次）"""
        out = []
        for j, p in enumerate(self.pats):
            out += [p] * int(y[j])
        return out


# ------------------------------------------------------------------ 货箱编号分配
def box_priority(b):
    """首批 > 期望送达早 > 优先系数高 > 编号"""
    return (not b['first'], b['due'], -b['pri'], b['id'])


def sortie_priority(p):
    """同时含医疗与饮用水的架次在前；医疗箱多、饮用水箱多在前；往返时间短在前"""
    x = p['x']
    return (-(x[0] > 0 and x[1] > 0), -x[0], -x[1], p['T'], p['g'])


def assign_boxes(model, y):
    """把模式解落实为具体货箱：同服务区内首批/医疗箱放进前序架次。
    返回 (架次列表, 不可交付货箱列表)"""
    rows, undelivered = [], []
    for s in model.sites:
        sp = sorted([p for p in model.sorties(y) if p['s'] == s], key=sortie_priority)
        pool = {k: sorted([b for b in BOXES if b['site'] == s and b['cat'] == k], key=box_priority)
                for k in CATS}
        for idx, p in enumerate(sp, 1):
            ids = []
            for i, k in enumerate(CATS):
                for _ in range(p['x'][i]):
                    ids.append(pool[k].pop(0)['id'])
            t = TYPES[p['g']]
            rows.append(dict(sid=f"Q1-{s}-{idx:02d}", s=s, g=p['g'], boxes=ids, x=p['x'], n=p['n'],
                             mass=p['mass'], vol=p['vol'], T=p['T'], E=p['E'], F=p['F'],
                             soc=1.0 - p['E'] / t['E'], rc=p['rc']))
        for k in CATS:
            undelivered += [b['id'] for b in pool[k]]
    return rows, undelivered
