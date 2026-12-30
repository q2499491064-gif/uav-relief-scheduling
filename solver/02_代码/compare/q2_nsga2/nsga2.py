# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 对比方法 M2：NSGA-II（Deb 等 2002）+ 巨型序列时间感知分割解码（Prins 2004 思路）。

染色体（四段，均按货箱编号索引，长度 80）：
    perm   货箱优先排列（巨型序列）；
    typ    机型基因 0/1/2 = A/B/C（该货箱作为"领队箱"开新架次时使用的机型）；
    stops  最大站数基因 1..4（领队箱开的架次最多访问的服务区数）；
    rule   访问顺序规则基因 0/1（仅 route_mode='gene' 时使用；默认 'energy' 不用）。
解码（逐个架次构造，并嵌入与 q2.core.decode_type 相同的列表调度，所以开架次时就知道开始时刻 S）：
    按 perm 取第一个未分配货箱 b 为领队箱 → 机型 g = typ[b]，
    S = ceil0.1(max(最早空闲的 g 型无人机, 最早充满的 g 型电池))
    → ① 按 perm 顺序装入同站未分配货箱：载重/体积/能耗可行且不增加硬时限违约才装（"装满"）
    → ② 按 perm 顺序尝试插入邻近服务区（≤ NEAR 米）的货箱，并按 perm 顺序装入该站其余货箱，至多 stops[b] 站
    → 访问顺序：枚举全排列（≤ 4 站），取（硬时限违约, 能耗, 往返时间）字典序最小的可行排列
    → 架次追加到 seqs[g] 末尾，占用最早空闲的无人机与最早充满的电池。
目标评价：q2.core.decode_type + combine（与 ALNS、基线同一解码器、同一指标）。
约束支配（默认 cv_mode='pen_f1'）：违背度 CV = (pen, F1) 字典序，目标 = (F2, Cmax, E, N)；
    "合格解" = pen = 0 且 F1 = 0（选择规则：只有合格解计入比较），即约束支配意义下的可行解。
物理量只调用 common：common.sortie.sortie_profile（架次能耗、往返时间、各站交付偏移）、common.charge.t_chg。
"""
from __future__ import annotations

import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):     # 数值库单线程：限制 BLAS 线程省内存
    os.environ.setdefault(_v, '1')

import itertools  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]                       # 02_代码
for _p in (str(CODE), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from common import scenario as sc  # noqa: E402
from common.charge import t_chg  # noqa: E402
from common.geo import leg_geom  # noqa: E402
from common.sortie import TOL_E, TOL_MASS, TOL_VOL, sortie_profile  # noqa: E402
from q2.construct import construct  # noqa: E402
from q2.core import BOX_DATA, TYPES, Sortie, ceil01, combine, decode, decode_type, urgency  # noqa: E402

from hv import hv_fixed, hv_minmax  # noqa: E402

INF = math.inf
NEAR = 4500.0             # 邻近服务区半径 m（与 ALNS 的 NEAR 相同）
MAX_STOPS = 4             # 单架次最多服务区数（与 ALNS 相同）
LEX_KEYS = ('F1', 'F2', 'Cmax', 'N', 'E')          # 统一字典序：罚 → F1 → F2 → Cmax → N → E
ARCH_KEYS = ('F2', 'Cmax', 'N', 'E')               # 档案/HV4 的四个目标
F1_TOL = 1e-6
# 固定归一化（理想点取原点，参考点 = 1.1 × 构造基线；基线 F2=2841.3, Cmax=8294.5, N=28, E=81.89）
HV3_LO, HV3_REF = (0.0, 0.0, 0.0), (3125.0, 9124.0, 90.1)                  # (F2, Cmax, E)，事先指定
HV4_LO, HV4_REF = (0.0, 0.0, 0.0, 0.0), (3125.0, 9124.0, 30.8, 90.1)       # (F2, Cmax, N, E)

# ----------------------------------------------------------------------------- 数据（只读）
SITES = list(sc.SITES)
NS = len(SITES)
SIDX = {s: i for i, s in enumerate(SITES)}
BIDS = list(sc.BOX_IDS)
NB = len(BIDS)
BIDX = {b: i for i, b in enumerate(BIDS)}
B_SITE = [SIDX[sc.BOXES[b].site] for b in BIDS]
B_W = [float(sc.BOXES[b].w) for b in BIDS]
B_V = [float(sc.BOXES[b].v) for b in BIDS]
B_H = [float(sc.BOXES[b].hard_dl) for b in BIDS]
B_P = [float(sc.BOXES[b].pri) for b in BIDS]
B_DATA = [BOX_DATA[b] for b in BIDS]                 # (w_b, due, hard) —— q2.core 的逐箱数据
MIN_W = min(B_W)
MIN_V = min(B_V)
TYPE_CH = TYPES                                       # ('A', 'B', 'C')
TP = [sc.TYPES[g] for g in TYPE_CH]
N_UAV = [len(T.uavs) for T in TP]
N_BAT = [len(T.bats) for T in TP]
CAP_E = [T.cap + TOL_E for T in TP]
CAP_Q = [T.Q + TOL_MASS for T in TP]
CAP_V = [T.V + TOL_VOL for T in TP]
NEAR_MASK = [sum(1 << j for j in range(NS) if j != i and leg_geom(SITES[i], SITES[j]).d <= NEAR) for i in range(NS)]
PERMS = {n: list(itertools.permutations(range(n))) for n in range(1, MAX_STOPS + 1)}


class Lite:
    """轻量架次（与 q2.core.Sortie 同名属性，供 decode_type 直接使用；物理量来自 common.sortie_profile）。"""
    __slots__ = ('g', 'gi', 'route', 'order', 'loads', 'bl', 'feasible', 'E', 'dur', 'chg', 'offs', 'n', 'mass',
                 'vol', 'bdata')

    def to_sortie(self) -> Sortie:
        return Sortie(self.g, self.route, self.loads)

    def key(self):
        return (self.gi, self.order, tuple(tuple(sorted(x)) for x in self.bl))


class Decoder:
    """巨型序列 → {g: [架次]} 的时间感知贪心分割解码器。"""

    def __init__(self, typed=False, route_mode='energy', near_mask=NEAR_MASK):
        self.pc = {}          # 剖面缓存 (gi, 站序, 各站质量, 各站箱数) -> (E, dur, offs, chg)
        self.typed = typed                # True：同站装货只装 typ 与领队箱相同的货箱（消融用）
        self.route_mode = route_mode      # 'energy' | 'time' | 'gene'
        self.near_mask = near_mask
        self.calls = 0                    # 解码调用次数（= 评价次数）

    # ------------------------------------------------------------------ 物理剖面（common）
    def profile(self, gi, order, masses, counts):
        key = (gi, order, masses, counts)
        r = self.pc.get(key)
        if r is None:
            T = TP[gi]
            E, dur, offs = sortie_profile(TYPE_CH[gi], [SITES[k] for k in order], masses, counts)
            soc = 1.0 - E / T.E
            r = (E, dur, tuple(offs), t_chg(min(max(soc, 0.0), 1.0), T.T_full))
            if len(self.pc) > 100_000:
                self.pc.clear()
            self.pc[key] = r
        return r

    def best_order(self, gi, sites, st, S, rule):
        """枚举访问顺序，返回 (key, order, E, dur, offs, chg)，key[0] 为硬时限违约秒数；无可行顺序返回 None。"""
        msite, csite, hsite, psite = st
        best = None
        cap = CAP_E[gi]
        n = len(sites)
        for pm in PERMS[n]:
            order = tuple(sites[i] for i in pm) if n > 1 else (sites[0],)
            E, dur, offs, chg = self.profile(gi, order, tuple(msite[s] for s in order), tuple(csite[s] for s in order))
            if E > cap:
                continue
            pen = 0.0
            for k, s in enumerate(order):
                C = S + offs[k]
                for h in hsite[s]:
                    if C > h + 1e-6:
                        pen += C - h
            if rule:
                key = (pen, sum(psite[s] * offs[k] for k, s in enumerate(order)), E)
            else:
                key = (pen, E, dur)
            if best is None or key < best[0]:
                best = (key, order, E, dur, offs, chg)
        return best

    # ------------------------------------------------------------------ 解码
    def decode(self, perm, typ, stops, rules):
        self.calls += 1
        typed = self.typed
        mode = self.route_mode
        assigned = [False] * NB
        site_seq = [[] for _ in range(NS)]
        for b in perm:
            site_seq[B_SITE[b]].append(b)
        uf = [[0.0] * n for n in N_UAV]
        br = [[0.0] * n for n in N_BAT]
        seqs = ([], [], [])
        for b in perm:
            if assigned[b]:
                continue
            gi = typ[b]
            rule = rules[b] if mode == 'gene' else (1 if mode == 'time' else 0)
            ufg, brg = uf[gi], br[gi]
            iu = min(range(len(ufg)), key=ufg.__getitem__)
            ib = min(range(len(brg)), key=brg.__getitem__)
            S = ceil01(ufg[iu] if ufg[iu] > brg[ib] else brg[ib])
            Q, V = CAP_Q[gi], CAP_V[gi]
            s0 = B_SITE[b]
            sites = [s0]
            loads = {s0: [b]}
            st = ({s0: B_W[b]}, {s0: 1}, {s0: [B_H[b]] if B_H[b] < INF else []}, {s0: B_P[b]})
            assigned[b] = True
            state = [B_W[b], B_V[b], self.best_order(gi, sites, st, S, rule)]
            self._fill(gi, s0, site_seq[s0], assigned, sites, loads, st, state, S, Q, V, rule, typ)
            # ② 邻近服务区插入
            kmax = stops[b]
            rmask = 1 << s0
            msite, csite, hsite, psite = st
            while len(sites) < kmax and state[0] + MIN_W <= Q and state[1] + MIN_V <= V:
                failed = {}
                ok = False
                for c in perm:
                    if assigned[c] or (typed and typ[c] != gi):
                        continue
                    s1 = B_SITE[c]
                    if (rmask >> s1) & 1 or not (self.near_mask[s1] & rmask):
                        continue
                    wc, hc = B_W[c], B_H[c]
                    if state[0] + wc > Q or state[1] + B_V[c] > V:
                        continue
                    fl = failed.get(s1)
                    if fl is not None and any(wc >= fw and hc <= fh for fw, fh in fl):
                        continue          # 比已失败的同站货箱更重且时限不更宽：必然失败
                    msite[s1], csite[s1], psite[s1] = wc, 1, B_P[c]
                    hsite[s1] = [hc] if hc < INF else []
                    trial = self.best_order(gi, sites + [s1], st, S, rule)
                    if trial is not None and trial[0][0] <= state[2][0][0] + 1e-9:
                        sites.append(s1)
                        loads[s1] = [c]
                        assigned[c] = True
                        state[0] += wc
                        state[1] += B_V[c]
                        state[2] = trial
                        rmask |= 1 << s1
                        self._fill(gi, s1, site_seq[s1], assigned, sites, loads, st, state, S, Q, V, rule, typ)
                        ok = True
                        break
                    del msite[s1], csite[s1], hsite[s1], psite[s1]
                    failed.setdefault(s1, []).append((wc, hc))
                if not ok:
                    break
            _, order, E, dur, offs, chg = state[2]
            p = Lite()
            p.g, p.gi = TYPE_CH[gi], gi
            p.order = order
            p.route = tuple(SITES[k] for k in order)
            p.bl = [loads[k] for k in order]
            p.loads = {SITES[k]: tuple(BIDS[x] for x in loads[k]) for k in order}
            p.feasible = True
            p.E, p.dur, p.chg, p.offs = E, dur, chg, offs
            p.n = sum(csite[k] for k in order)
            p.mass, p.vol = state[0], state[1]
            p.bdata = tuple(tuple(B_DATA[x] for x in loads[k]) for k in order)
            R = S + dur
            ufg[iu] = R
            brg[ib] = R + chg
            seqs[gi].append(p)
        return {g: seqs[i] for i, g in enumerate(TYPE_CH)}

    def _fill(self, gi, s, cand, assigned, sites, loads, st, state, S, Q, V, rule, typ):
        """① 按 perm 顺序把站 s 的未分配货箱尽量装入（可行且不增加硬时限违约）。"""
        msite, csite, hsite, psite = st
        typed = self.typed
        for c in cand:
            if assigned[c] or (typed and typ[c] != gi):
                continue
            wc, vc, hc = B_W[c], B_V[c], B_H[c]
            if state[0] + wc > Q or state[1] + vc > V:
                continue
            m0, c0, h0, p0 = msite[s], csite[s], hsite[s], psite[s]
            msite[s], csite[s], psite[s] = m0 + wc, c0 + 1, p0 + B_P[c]
            hsite[s] = h0 + [hc] if hc < INF else h0
            trial = self.best_order(gi, sites, st, S, rule)
            if trial is not None and trial[0][0] <= state[2][0][0] + 1e-9:
                loads[s].append(c)
                assigned[c] = True
                state[0] += wc
                state[1] += vc
                state[2] = trial
            else:
                msite[s], csite[s], hsite[s], psite[s] = m0, c0, h0, p0


def evaluate_seqs(seqs):
    """统一评价：q2.core.decode_type + combine。"""
    parts = {g: decode_type(g, seqs[g]) for g in TYPE_CH}
    missing = NB - sum(p.n for g in TYPE_CH for p in seqs[g])
    return combine(parts, missing)


def lex_key(m):
    return (m.pen,) + tuple(getattr(m, k) for k in LEX_KEYS)


def qualified(m):
    """合格解：硬时限零违约且零加权延迟。"""
    return m.pen <= 1e-9 and m.F1 <= F1_TOL


# ----------------------------------------------------------------------------- 个体
class Ind:
    __slots__ = ('perm', 'typ', 'stops', 'rule', 'm', 'obj', 'cv', 'lv', 'rank', 'crowd', 'seqs')

    def __init__(self, perm, typ, stops, rule):
        self.perm, self.typ, self.stops, self.rule = perm, typ, stops, rule
        self.m = None
        self.seqs = None
        self.rank = 0
        self.crowd = 0.0

    def genome(self):
        return genome_str(self.perm, self.typ, self.stops, self.rule)


def genome_str(perm, typ, stops, rule):
    """紧凑染色体串：perm 为货箱编号序（空格分隔）| 机型串 | 站数串 | 规则串（后三者按 BOX_IDS 顺序）。"""
    return ' '.join(BIDS[i] for i in perm) + '|' + ''.join(TYPE_CH[t] for t in typ) + '|' + \
        ''.join(str(s) for s in stops) + '|' + ''.join(str(r) for r in rule)


def genome_from_str(s) -> Ind:
    a, t, k, r = s.split('|')
    return Ind([BIDX[b] for b in a.split()], [TYPE_CH.index(c) for c in t], [int(c) for c in k], [int(c) for c in r])


def seed_from_seqs(seqs) -> Ind:
    """由已有解（构造基线）导出染色体：架次按开始时刻排序后依次列出其货箱（站内按紧迫度）；
    机型基因 = 所在架次机型，站数基因 = 所在架次站数，规则基因 = 0（能耗最低，与 construct._best_route 相同）。"""
    sch = decode(seqs)
    perm, typ, stops, rule = [], [0] * NB, [1] * NB, [0] * NB
    for pl in sch.placed:
        p = pl.sortie
        gi = TYPE_CH.index(p.g)
        for s in p.route:
            for b in sorted(p.loads[s], key=urgency):
                i = BIDX[b]
                perm.append(i)
                typ[i] = gi
                stops[i] = max(1, min(MAX_STOPS, len(p.route)))
    return Ind(perm, typ, stops, rule)


# ----------------------------------------------------------------------------- 非支配排序与拥挤距离
def dominance_matrix(F):
    le = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    lt = (F[:, None, :] < F[None, :, :]).any(axis=2)
    return le & lt                              # [i, j]：i 支配 j


def nd_sort(F):
    """快速非支配排序（Deb 2002），F: (n, m) 最小化；返回前沿下标数组列表。"""
    n = len(F)
    if n == 0:
        return []
    dom = dominance_matrix(F)
    cnt = dom.sum(axis=0).astype(np.int64)     # 支配 j 的个体数
    alive = np.ones(n, dtype=bool)
    fronts = []
    cur = np.flatnonzero(cnt == 0)
    while cur.size:
        fronts.append(cur)
        alive[cur] = False
        cnt = cnt - dom[cur].sum(axis=0)
        cur = np.flatnonzero((cnt == 0) & alive)
    return fronts


def crowding(F):
    """拥挤距离（各目标按本前沿极差归一化；边界点为无穷）。"""
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        d[:] = np.inf
        return d
    for k in range(m):
        idx = np.argsort(F[:, k], kind='stable')
        f = F[idx, k]
        rng = f[-1] - f[0]
        d[idx[0]] = d[idx[-1]] = np.inf
        if rng > 0:
            d[idx[1:-1]] += (f[2:] - f[:-2]) / rng
    return d


def x_feasible(x):
    return all(v <= 1e-9 for v in x.cv)


def rank_population(pop):
    """约束支配排序（Deb 2002）：可行解（CV = 0）按目标非支配分层；不可行解按 CV 字典序升序分层；
    目标与 CV 完全相同的重复个体排到最后（克隆剔除）。写入 rank / crowd，返回前沿列表（pop 下标）。"""
    seen = set()
    uniq, dups = [], []
    for i, x in enumerate(pop):
        key = tuple(round(v, 6) for v in x.cv) + tuple(round(v, 6) for v in x.obj)
        if key in seen:
            dups.append(i)
        else:
            seen.add(key)
            uniq.append(i)
    feas = [i for i in uniq if x_feasible(pop[i])]
    infe = sorted((i for i in uniq if not x_feasible(pop[i])), key=lambda i: pop[i].cv)
    fronts = []
    if feas:
        F = np.array([pop[i].obj for i in feas], dtype=float)
        for fr in nd_sort(F):
            fronts.append([feas[j] for j in fr])
    k = 0
    while k < len(infe):                       # CV 相同者同层
        j = k
        while j + 1 < len(infe) and all(abs(a - b) < 1e-9 for a, b in zip(pop[infe[j + 1]].cv, pop[infe[k]].cv)):
            j += 1
        fronts.append(infe[k:j + 1])
        k = j + 1
    nf = len(fronts)
    if dups:
        fronts.append(dups)
    for r, fr in enumerate(fronts):
        cd = crowding(np.array([pop[i].obj for i in fr], dtype=float)) if r < nf else np.zeros(len(fr))
        for i, c in zip(fr, cd):
            pop[i].rank = r
            pop[i].crowd = float(c)
    lex_best = min(range(len(pop)), key=lambda i: pop[i].lv)
    pop[lex_best].crowd = INF                  # 字典序精英保护：当前字典序最优个体必然保留
    return fronts


class Archive:
    """合格解（pen = 0 且 F1 = 0）的外部非支配档案，目标 (F2, Cmax, N, E)。"""

    def __init__(self):
        self.F = np.zeros((0, 4))
        self.G = []              # 染色体（Ind 的四段列表）

    def add(self, cand):
        """cand: [(obj4 tuple, Ind)]，批量并入。"""
        if not cand:
            return
        Fn = np.array([c[0] for c in cand], dtype=float)
        A = self.F
        if len(A):
            le = (A[:, None, :] <= Fn[None, :, :]).all(axis=2)
            lt = (A[:, None, :] < Fn[None, :, :]).any(axis=2)
            eq = (A[:, None, :] == Fn[None, :, :]).all(axis=2)
            drop = ((le & lt) | eq).any(axis=0)
            keep = np.flatnonzero(~drop)
            if keep.size == 0:
                return
            Fn = Fn[keep]
            cand = [cand[i] for i in keep]
        # 新点之间：去重 + 非支配
        _, first = np.unique(np.round(Fn, 9), axis=0, return_index=True)
        first = np.sort(first)
        Fn = Fn[first]
        cand = [cand[i] for i in first]
        dom = dominance_matrix(Fn)
        nd = np.flatnonzero(~dom.any(axis=0))
        Fn = Fn[nd]
        cand = [cand[i] for i in nd]
        if len(A):                                   # 删除被新点支配的旧成员
            le = (Fn[:, None, :] <= A[None, :, :]).all(axis=2)
            lt = (Fn[:, None, :] < A[None, :, :]).any(axis=2)
            alive = np.flatnonzero(~(le & lt).any(axis=0))
            A = A[alive]
            self.G = [self.G[i] for i in alive]
        self.F = np.vstack([A, Fn]) if len(A) else Fn
        self.G += [(x.perm, x.typ, x.stops, x.rule) for _, x in cand]


# ----------------------------------------------------------------------------- NSGA-II
class NSGA2:
    def __init__(self, seed=1, pop_size=80, pc=0.9, pm_perm=1.0, pm_typ=2.0 / NB, pm_stop=1.0 / NB,
                 pm_rule=1.0 / NB, inv_max=10, frac_heur=0.5, typed=False, route_mode='energy', cv_mode='pen_f1',
                 pool_keep=3000):
        self.seed = seed
        self.rng = random.Random(seed)
        self.N = pop_size
        self.pc, self.pm_perm, self.pm_typ, self.pm_stop, self.pm_rule = pc, pm_perm, pm_typ, pm_stop, pm_rule
        self.inv_max = inv_max
        self.frac_heur = frac_heur
        self.cv_mode = cv_mode
        self.obj_keys = ('F2', 'Cmax', 'E', 'N') if cv_mode == 'pen_f1' else ('F1', 'F2', 'Cmax', 'E', 'N')
        self.dec = Decoder(typed=typed, route_mode=route_mode)
        self.history = []
        self.snap = []                 # 每代合格个体的 (F2, Cmax, N, E)，运行结束后再算 HV（不占搜索预算）
        self.archive = Archive()
        self.pool = {}                 # 架次 key -> (所在解的最优字典序层级, Lite)
        self.pool_keep = pool_keep

    @property
    def evals(self):
        return self.dec.calls

    # ------------------------------------------------------------------ 评价
    def evaluate(self, x: Ind):
        seqs = self.dec.decode(x.perm, x.typ, x.stops, x.rule)
        m = evaluate_seqs(seqs)
        x.m = m
        x.seqs = seqs
        x.obj = tuple(float(getattr(m, k)) for k in self.obj_keys)
        x.cv = (float(m.pen), float(m.F1) if m.F1 > F1_TOL else 0.0) if self.cv_mode == 'pen_f1' else (float(m.pen),)
        x.lv = lex_key(m)
        return x

    def update_archive(self, xs):
        self.archive.add([(tuple(float(getattr(x.m, k)) for k in ARCH_KEYS), x) for x in xs if qualified(x.m)])

    def harvest(self, pop):
        """把存活的合格个体的架次记入架次池，保留每个架次所在解的最优字典序层级。"""
        pool = self.pool
        for x in pop:
            if x.seqs is None:
                continue
            if qualified(x.m):
                lv = x.lv
                for g in TYPE_CH:
                    for p in x.seqs[g]:
                        k = p.key()
                        old = pool.get(k)
                        if old is None or lv < old[0]:
                            pool[k] = (lv, p)
            x.seqs = None              # 只收一次，并释放内存
        if len(pool) > 6 * self.pool_keep:
            self.pool = dict(sorted(pool.items(), key=lambda kv: kv[1][0])[:2 * self.pool_keep])

    # ------------------------------------------------------------------ 初始化
    def init_population(self):
        rng = self.rng
        pop = [seed_from_seqs(construct())]                       # 构造基线导出的种子个体（1 个）
        n_heur = int(round(self.frac_heur * (self.N - 1)))
        urg_rank = sorted(range(NB), key=lambda i: urgency(BIDS[i]))
        pos = {i: r for r, i in enumerate(urg_rank)}
        for k in range(self.N - 1):
            if k < n_heur:         # 启发式：紧迫度排序 + 随机扰动；机型按服务区随机指定
                noise = rng.uniform(5, 40)
                perm = sorted(range(NB), key=lambda i: pos[i] + rng.uniform(0, noise))
                ts = [rng.randrange(3) for _ in range(NS)]
                typ = [ts[B_SITE[i]] for i in range(NB)]
            else:                  # 完全随机
                perm = list(range(NB))
                rng.shuffle(perm)
                typ = [rng.randrange(3) for _ in range(NB)]
            stops = [rng.randint(1, MAX_STOPS) for _ in range(NB)]
            rule = [rng.randrange(2) for _ in range(NB)]
            pop.append(Ind(perm, typ, stops, rule))
        for x in pop:
            self.evaluate(x)
        return pop

    # ------------------------------------------------------------------ 算子
    def tournament(self, pop):
        """二元锦标赛 + 拥挤比较算子：rank 小者胜，同 rank 拥挤距离大者胜。"""
        xa, xb = pop[self.rng.randrange(len(pop))], pop[self.rng.randrange(len(pop))]
        if xa.rank != xb.rank:
            return xa if xa.rank < xb.rank else xb
        if xa.crowd != xb.crowd:
            return xa if xa.crowd > xb.crowd else xb
        return xa if self.rng.random() < 0.5 else xb

    def ox(self, p1, p2):
        """顺序交叉 OX（Davis 1985）：保留 p1 的一段，其余位置按 p2 的相对顺序填充。"""
        n = len(p1)
        i, j = sorted(self.rng.sample(range(n + 1), 2))
        seg = p1[i:j]
        inseg = [False] * NB
        for g in seg:
            inseg[g] = True
        rest = [g for g in p2[j:] + p2[:j] if not inseg[g]]
        child = [None] * n
        child[i:j] = seg
        k = 0
        for pos in list(range(j, n)) + list(range(0, i)):
            child[pos] = rest[k]
            k += 1
        return child

    def crossover(self, a: Ind, b: Ind):
        rng = self.rng
        if rng.random() < self.pc:
            c1p, c2p = self.ox(a.perm, b.perm), self.ox(b.perm, a.perm)
            t1, t2, s1, s2, r1, r2 = list(a.typ), list(b.typ), list(a.stops), list(b.stops), list(a.rule), list(b.rule)
            for i in range(NB):                      # 均匀交叉（整数基因逐位独立）
                if rng.random() < 0.5:
                    t1[i], t2[i] = t2[i], t1[i]
                if rng.random() < 0.5:
                    s1[i], s2[i] = s2[i], s1[i]
                if rng.random() < 0.5:
                    r1[i], r2[i] = r2[i], r1[i]
            return Ind(c1p, t1, s1, r1), Ind(c2p, t2, s2, r2)
        return (Ind(list(a.perm), list(a.typ), list(a.stops), list(a.rule)),
                Ind(list(b.perm), list(b.typ), list(b.stops), list(b.rule)))

    def mutate(self, x: Ind):
        rng = self.rng
        p = x.perm
        if rng.random() < self.pm_perm:
            op = rng.randrange(3)
            n = len(p)
            if op == 0:                                  # 交换
                i, j = rng.sample(range(n), 2)
                p[i], p[j] = p[j], p[i]
            elif op == 1:                                # 插入
                i, j = rng.sample(range(n), 2)
                p.insert(j, p.pop(i))
            else:                                        # 反转（短段）
                L = rng.randint(2, self.inv_max)
                i = rng.randrange(0, n - L + 1)
                p[i:i + L] = p[i:i + L][::-1]
        for i in range(NB):
            if rng.random() < self.pm_typ:               # 机型重置
                x.typ[i] = (x.typ[i] + rng.randint(1, 2)) % 3
            if rng.random() < self.pm_stop:              # 站数重置
                x.stops[i] = rng.randint(1, MAX_STOPS)
            if rng.random() < self.pm_rule:              # 规则翻转
                x.rule[i] = 1 - x.rule[i]
        return x

    # ------------------------------------------------------------------ 环境选择
    def select(self, R):
        fronts = rank_population(R)
        new = []
        for fr in fronts:
            if len(new) + len(fr) <= self.N:
                new += fr
            else:
                need = self.N - len(new)
                new += sorted(fr, key=lambda i: -R[i].crowd)[:need]
                break
        P = [R[i] for i in new]
        rank_population(P)                               # 重新计算本代的 rank/crowd（供锦标赛使用）
        return P

    # ------------------------------------------------------------------ 记录（只记原始数据，HV 在运行后计算）
    def log(self, gen, wall, cpu, pop):
        best = min(pop, key=lambda x: x.lv)
        m = best.m
        q = [x for x in pop if qualified(x.m)]
        self.snap.append(np.array([[x.m.F2, x.m.Cmax, x.m.N, x.m.E] for x in q], dtype=float).reshape(-1, 4))
        self.history.append(dict(seed=self.seed, gen=gen, wall_s=round(wall, 3), cpu_s=round(cpu, 3),
                                 evals=self.evals, min_F2=min((x.m.F2 for x in q), default=float('nan')),
                                 best_pen=m.pen, best_F1=m.F1, best_F2=m.F2, best_Cmax=m.Cmax, best_N=m.N, best_E=m.E,
                                 n_qualified=len(q), n_front1=sum(1 for x in pop if x.rank == 0 and x_feasible(x)),
                                 archive=len(self.archive.G)))

    def post_hv(self):
        """运行结束后按快照计算每代种群（合格解）的固定参考点 HV（三维与四维）。"""
        for h, S in zip(self.history, self.snap):
            pts = [tuple(r) for r in S]
            h['HV3_fixed'] = float(hv_fixed([(a, b, d) for a, b, c, d in pts], HV3_LO, HV3_REF))
            h['HV4_fixed'] = float(hv_fixed(pts, HV4_LO, HV4_REF))

    # ------------------------------------------------------------------ 主循环
    def run(self, time_limit=180.0, max_gens=None, verbose=False):
        t0, c0 = time.perf_counter(), time.process_time()
        P = self.init_population()
        rank_population(P)
        self.update_archive(P)
        self.harvest(P)
        gen = 0
        self.log(gen, time.perf_counter() - t0, time.process_time() - c0, P)
        while True:
            if max_gens is not None:
                if gen >= max_gens:
                    break
            elif time.perf_counter() - t0 >= time_limit:
                break
            Q = []
            while len(Q) < self.N:
                a, b = self.tournament(P), self.tournament(P)
                for c in self.crossover(a, b):
                    self.mutate(c)
                    self.evaluate(c)
                    Q.append(c)
            Q = Q[:self.N]
            self.update_archive(Q)
            P = self.select(P + Q)
            self.harvest(P)
            gen += 1
            self.log(gen, time.perf_counter() - t0, time.process_time() - c0, P)
            if verbose and gen % 50 == 0:
                h = self.history[-1]
                print(f'[seed {self.seed}] gen={gen} t={h["wall_s"]:.0f}s evals={self.evals} pen={h["best_pen"]:.0f} '
                      f'F1={h["best_F1"]:.0f} F2={h["best_F2"]:.1f} Cmax={h["best_Cmax"]:.0f} N={h["best_N"]} '
                      f'E={h["best_E"]:.3f} qual={h["n_qualified"]} front1={h["n_front1"]} arch={h["archive"]}',
                      flush=True)
        self.gens = gen
        self.wall = time.perf_counter() - t0
        self.cpu = time.process_time() - c0
        self.pop = P
        return P

    def pool_export(self):
        """架次池（与 ALNS pool.json 同格式）：按所在解的字典序层级取前 pool_keep 个，再并上档案全部解的架次。"""
        out = {}
        for lv, p in sorted(self.pool.values(), key=lambda v: v[0])[:self.pool_keep]:
            out[p.key()] = p
        for g4 in self.archive.G:
            for lst in self.dec.decode(*g4).values():
                for p in lst:
                    out.setdefault(p.key(), p)
        return [pool_row(p) for p in out.values()]


def pool_row(p):
    return dict(g=p.g, route=list(p.route), loads={s: sorted(v) for s, v in p.loads.items()}, feasible=True,
                E=round(p.E, 6), dur=round(p.dur, 3), mass=round(p.mass, 6), vol=round(p.vol, 6), n=p.n)


# ----------------------------------------------------------------------------- 工具：解的序列化与复核
def seqs_to_json(seqs):
    return {g: [[p.g, list(p.route), {s: list(v) for s, v in p.loads.items()}] for p in seqs[g]] for g in TYPE_CH}


def seqs_from_json(d):
    return {g: [Sortie(x[0], tuple(x[1]), {s: tuple(v) for s, v in x[2].items()}) for x in d.get(g, [])]
            for g in TYPE_CH}


def to_real(seqs):
    """Lite → q2.core.Sortie（导出与复核用）。"""
    return {g: [p.to_sortie() for p in seqs[g]] for g in TYPE_CH}


def verify(dec, g4, lv_expect=None):
    """用完整解码器（q2.core.Sortie + decode）复核一个染色体，返回 (Metrics, 解 JSON)。"""
    seqs = dec.decode(*g4)
    real = to_real(seqs)
    assert all(p.feasible for g in TYPE_CH for p in real[g]), '存在不可行架次'
    m = decode(real).metrics
    if lv_expect is not None:
        assert all(abs(a - b) <= 1e-6 * max(1.0, abs(b)) for a, b in zip(lex_key(m), lv_expect)), \
            '轻量架次与 q2.core.Sortie 评价不一致'
    return m, seqs_to_json(real)


def run_seed(args):
    """多进程工作函数：一个随机种子跑一次 NSGA-II，返回可序列化结果。"""
    seed, time_limit, pop_size, max_gens, kw, verbose = args
    alg = NSGA2(seed=seed, pop_size=pop_size, **kw)
    P = alg.run(time_limit=time_limit, max_gens=max_gens, verbose=verbose)
    evals, gens, wall, cpu = alg.evals, alg.gens, alg.wall, alg.cpu        # 预算统计（复核解码不计入）
    best = min(P, key=lambda x: x.lv)
    m_best, sol_best = verify(alg.dec, (best.perm, best.typ, best.stops, best.rule), best.lv)
    arch = []
    for k, (f, g4) in enumerate(zip(alg.archive.F, alg.archive.G)):
        m, sol = verify(alg.dec, g4)
        assert qualified(m) and abs(m.F2 - f[0]) < 1e-6 and abs(m.E - f[3]) < 1e-6
        arch.append(dict(seed=seed, id=f's{seed}-{k:04d}', F2=m.F2, Cmax=m.Cmax, N=m.N, E=m.E, F1=m.F1, pen=m.pen,
                         genome=genome_str(*g4), plan=sol))
    alg.post_hv()
    pts4 = [(a['F2'], a['Cmax'], a['N'], a['E']) for a in arch]
    hv = dict(HV4_self=float(hv_minmax(pts4, 1.1)) if pts4 else 0.0,
              HV4_fixed=float(hv_fixed(pts4, HV4_LO, HV4_REF)),
              HV3_fixed=float(hv_fixed([(a, b, d) for a, b, c, d in pts4], HV3_LO, HV3_REF)))
    m = m_best
    return dict(seed=seed, gens=gens, evals=evals, wall_s=round(wall, 2), cpu_s=round(cpu, 2),
                lex=dict(pen=m.pen, F1=m.F1, F2=m.F2, Cmax=m.Cmax, N=m.N, E=m.E), lex_genome=best.genome(),
                lex_plan=sol_best, archive=arch, hv=hv, history=alg.history, pool=alg.pool_export(),
                params=dict(pop_size=pop_size, **kw))
