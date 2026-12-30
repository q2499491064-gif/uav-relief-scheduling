# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 联合调度三种方法（统一：同一站址集、同一通信判定、同一目标、同一限时）。

M-TS 两阶段分解：运输方案固定为 Q2 最优解（路线/装载/序列），只对中继计划族与换站时刻做枚举，
        用通信感知解码推迟不满足通信的运输架次；取联合目标最优者。
M-INT 一体化通信感知 ALNS（主方法）：解 = 运输架次序列 + 中继计划参数（换站时刻 T1）；ALNS 在运输算子之外
        增加"中继计划算子"（T1 在网格上 ±1 步），与运输解一起按分层模拟退火接受。
M-IC 迭代协调（逻辑 Benders 分解思路）：主问题 = 中继计划（按运输方案的"站–时段需求"反推最省计划），
        子问题 = 给定中继计划的运输 ALNS；子问题解回传各站需求时段（割），主问题据此重定 T1，迭代至收敛。
联合目标（字典序）：罚 → F1 → F2 → 联合Cmax → 总架次（运输+中继）→ 总能耗（运输+中继）。
"""
from __future__ import annotations

import math
import random
import time

from common import scenario as sc
from common.relay import eval_relay

from q2.core import Sortie, TYPES, combine
from q2.objective import Objective, better, first_diff

from .batch_q3 import build
from .joint import Q3Problem, make_alns
from .output_q3 import relay_table
from .postproc import abs_pieces, best_compress

OBJ = Objective(mode='lex', order=('F1', 'F2', 'Cmax', 'N', 'E'), name='q3')
# 预算记录（跨算法比较协议）：本进程内当前方法的机型级解码次数；各 ALNS 段的存档 [(中继计划 spec, archive)]（事后精确评价）
STATS = {'n_dec': 0, 'archives': []}


def reset_stats():
    STATS['n_dec'] = 0
    STATS['archives'] = []


def joint_eval(prob, seqs):
    """解码 + 压缩中继窗 → (联合字典序键, 指标, 压缩后计划, schedule)。"""
    sch = prob.decode(seqs)
    STATS['n_dec'] += 3
    m = sch.metrics
    if m.pen > 1e-6:
        return (m.pen, 0, 0, 0, 0, 0), dict(pen=m.pen), None, sch
    plan2 = best_compress(prob, sch, m.Cmax)            # 选择规则的联合指标次序：联合 Cmax → 中继架次 → 中继能耗
    rel = relay_table(prob.ss, plan2)
    Er = sum(ev.E for _, _, ev, _ in rel)
    Rr = max(ev.ret for _, _, ev, _ in rel)
    Cj = max(m.Cmax, Rr)
    met = dict(pen=0.0, F1=m.F1, F2=m.F2, Cmax=Cj, Cmax_T=m.Cmax, R_relay=Rr, N=m.N, N_relay=len(rel),
               E=m.E + Er, E_T=m.E, E_relay=Er)
    return (0.0, round(m.F1, 3), round(m.F2, 4), round(Cj, 1), m.N + len(rel), round(m.E + Er, 5)), met, plan2, sch


# ----------------------------------------------------------------------------- M-TS
def two_stage(q2_sol, specs, tlim=300):
    """q2_sol: {g: [(g, route, loads)]}（Q2 最优解）。"""
    t0 = time.time()
    seqs = {g: [Sortie(*x) for x in lst] for g, lst in q2_sol.items()}
    best = None
    for spec in specs:
        if time.time() - t0 > tlim:
            break
        ss, plan = build(spec)
        prob = Q3Problem(ss, plan)
        # 运输架次若有航段在该站址集下不可保障，两阶段法无法修复 → 记为不可行
        if not all(prob.ok(p) for g in TYPES for p in seqs[g]):
            continue
        key, met, plan2, sch = joint_eval(prob, seqs)
        if best is None or key < best[0]:
            best = (key, met, spec, plan2, prob, seqs)
    return best, time.time() - t0


# ----------------------------------------------------------------------------- M-INT
class PlanALNS:
    """一体化：运输 ALNS + 中继计划参数 T1（网格）联合搜索。"""

    def __init__(self, family, grid, seed=0, T0=0.3):
        self.family, self.grid = family, list(grid)
        self.rng = random.Random(seed)
        self.seed, self.T0 = seed, T0
        self.probs = {}

    def prob(self, i):
        if i not in self.probs:
            ss, plan = build((self.family, self.grid[i]))
            self.probs[i] = Q3Problem(ss, plan)
        return self.probs[i]

    def run(self, init_seqs, tlim=300, i0=None, seg_time=20.0):
        """分段运行：每段在当前 T1 下跑 ALNS seg_time 秒，段末尝试 T1±1 步（用当前运输解评价），按 SA 接受。"""
        t0 = time.time()
        i = len(self.grid) // 2 if i0 is None else i0
        seqs = init_seqs
        a = make_alns(self.prob(i), OBJ, self.seed)
        cur = a.evaluate(_state(seqs))
        STATS['n_dec'] += a.n_dec
        best = (joint_eval(self.prob(i), cur.seqs)[0], i, cur.copy())
        hist = []
        k = 0
        while time.time() - t0 < tlim:
            k += 1
            a = make_alns(self.prob(i), OBJ, self.seed * 1000 + k)
            rem = tlim - (time.time() - t0)
            st = a.run(cur.seqs, iters=10 ** 9, time_limit=min(seg_time, max(rem, 1.0)), T0=self.T0 * 0.5 ** (k // 4),
                       verbose=False)
            STATS['n_dec'] += a.n_dec
            STATS['archives'].append(((self.family, self.grid[i]), a.archive))
            cur = st
            key = joint_eval(self.prob(i), cur.seqs)[0]
            if key < best[0]:
                best = (key, i, cur.copy())
            hist.append((round(time.time() - t0, 1), self.grid[i], key))
            # 中继计划算子：T1 邻域
            for j in (i - 1, i + 1):
                if 0 <= j < len(self.grid) and time.time() - t0 < tlim:
                    aj = make_alns(self.prob(j), OBJ, 0)
                    stj = aj.evaluate(_state(cur.seqs))
                    STATS['n_dec'] += aj.n_dec
                    keyj = joint_eval(self.prob(j), stj.seqs)[0]
                    if keyj < key or self.rng.random() < 0.2:
                        if keyj < best[0]:
                            best = (keyj, j, stj.copy())
                        i, cur, key = j, stj, keyj
                        break
        return best, hist, time.time() - t0


def _state(seqs):
    from q2.alns import State
    return State({g: list(seqs.get(g, [])) for g in TYPES}, {})


# ----------------------------------------------------------------------------- M-IC
def demand_T1(prob, sch, family):
    """由运输方案反推换站时刻 = 换站中继离开的那个站的最后需求时刻：P1/P7 → E 站；P3/P6 → W 站；P2/P4/P5 → N 站。
    （build() 的站序恒为 [W, E, N]；族名可带 '@替代站址组'。）"""
    pieces = abs_pieces(prob, sch)
    names = prob.ss.names
    iW, iE, iN = 0, 1, 2
    def last_need(j, only=True):
        t = 0.0
        for a, b, m in pieces:
            bits = [k for k in range(len(names)) if m >> (k + 1) & 1]
            if (only and bits == [j]) or (not only and j in bits):
                t = max(t, b)
        return t
    return last_need({'P1': iE, 'P7': iE, 'P3': iW, 'P6': iW}.get(family.partition('@')[0], iN))


def iterative(family, grid, init_seqs, tlim=300, seed=1, sub_time=60.0, max_iter=8):
    t0 = time.time()
    T1 = grid[len(grid) // 2]
    seqs = init_seqs
    best, hist = None, []
    for it in range(max_iter):
        if time.time() - t0 > tlim:
            break
        ss, plan = build((family, T1))
        prob = Q3Problem(ss, plan)
        a = make_alns(prob, OBJ, seed + it)
        st = a.run(seqs, iters=10 ** 9, time_limit=min(sub_time, max(1.0, tlim - (time.time() - t0))), T0=0.3,
                   verbose=False)
        STATS['n_dec'] += a.n_dec
        STATS['archives'].append(((family, T1), a.archive))
        seqs = st.seqs
        key, met, plan2, sch = joint_eval(prob, seqs)
        hist.append((round(time.time() - t0, 1), T1, key))
        if best is None or key < best[0]:
            best = (key, met, (family, T1), plan2, prob, seqs)
        if key[0] > 0:
            T1 = T1 + 500.0
            continue
        newT = demand_T1(prob, sch, family) + 60.0            # 割：新计划恰好覆盖该站需求（留 60 s 余量）
        newT = math.ceil(newT / 100.0) * 100.0
        if abs(newT - T1) < 1.0:
            break
        T1 = newT
    return best, hist, time.time() - t0
