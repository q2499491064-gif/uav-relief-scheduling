# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""M3 集合划分数学启发式：CP-SAT 选列 + 排程模型（字典序分阶段求解）。

时间单位：0.1 s 整数（与 q2.core.ceil01 一致）。对池中每个列 c（机型 g）：
    x_c ∈ {0,1}；S_c ∈ [0, ub_c]（x_c = 0 时 S_c = 0，使目标保持线性）
    无人机区间 [S_c, S_c + ⌈10·dur_c⌉)，电池区间 [S_c, S_c + ⌈10·(dur_c + chg_c)⌉)，均为可选区间（存在 ⇔ x_c）
    AddCumulative：同型无人机数、同型电池数为容量（区间图着色 ⇒ 与逐个编号分配等价）
    集合划分（货箱类形式）：Σ_c a_{ck} x_c = m_k
    交付时刻：C_b = S_c + ⌈10·off_{c,b}⌉；硬时限：S_c ≤ ⌊10·(hard_b − off_{c,b})⌋（向下取整，保守）
目标（字典序）：F1 = Σ w_b·max(0, C_b − 10·due_b) → F1' = Σ w_b·C_b（⇔ F2）→ Cmax → N → E（×10⁴ 取整）。
每阶段把上一阶段的最好值作为上界约束加入模型，再以上一阶段的解热启动（AddHint）。
"""
from __future__ import annotations

import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from ortools.sat.python import cp_model  # noqa: E402

from common import scenario as sc  # noqa: E402
from compare.q2_cpsat import pool as P  # noqa: E402
from q2.core import W_TOTAL, TYPES, Placed, Schedule, Sortie, TypePart, combine, decode  # noqa: E402

STAGES = ('F1', 'F2', 'Cmax', 'N', 'E')
STATUS = {cp_model.OPTIMAL: 'OPTIMAL', cp_model.FEASIBLE: 'FEASIBLE', cp_model.INFEASIBLE: 'INFEASIBLE',
          cp_model.MODEL_INVALID: 'MODEL_INVALID', cp_model.UNKNOWN: 'UNKNOWN'}


def up10(t):
    """秒 -> 0.1 s 整数，向上取整（与 ceil01 同容差）。"""
    return math.ceil(t * 10.0 - 1e-6)


def dn10(t):
    """秒 -> 0.1 s 整数，向下取整（保守；容差 1e-7 s 远小于校验器的 1e-6 s）。"""
    return math.floor(t * 10.0 + 1e-6)


@dataclass
class ColData:
    g: str
    du: int                  # 无人机占用时长 ⌈10·dur⌉
    db: int                  # 电池占用时长 ⌈10·(dur+chg)⌉
    ub: int                  # 最晚开始（硬时限、时域）
    W: int                   # Σ w_b
    K: int                   # Σ w_b·⌈10·off_b⌉
    grp: list                # 延迟分组 [(a=⌈10·off⌉, D=10·due, w)]
    e4: int                  # round(E·10⁴)
    cnt: tuple


def col_data(c: P.Col, H: int) -> ColData:
    p = c.p
    du, db = up10(p.dur), up10(p.dur + p.chg)
    ub = H - du
    grp, K, W = [], 0, 0
    for off, bd in zip(p.offs, p.bdata):
        a = up10(off)
        by_due = defaultdict(int)
        for w, due, hard in bd:
            by_due[int(round(due * 10))] += int(w)
            K += int(w) * a
            W += int(w)
            if hard < math.inf:
                ub = min(ub, dn10(hard - off))
        grp += [(a, D, w) for D, w in sorted(by_due.items())]
    return ColData(c.g, du, db, ub, W, K, grp, int(round(p.E * 1e4)), c.cnt)


# ============================================================================ 解的整数评价（与模型一致）
def eval_int(cd: list, sol: dict) -> dict:
    """sol: {列号: S(0.1 s)}；返回模型单位的各层目标。"""
    F1 = F1p = 0
    Cm = 0
    E4 = 0
    for i, S in sol.items():
        d = cd[i]
        F1p += d.W * S + d.K
        for a, D, w in d.grp:
            F1 += w * max(0, S + a - D)
        Cm = max(Cm, S + d.du)
        E4 += d.e4
    return {'F1': F1, 'F2': F1p, 'Cmax': Cm, 'N': len(sol), 'E': E4}


def to_real(stage, v):
    """模型单位 -> 报告单位：F1 (w·s)、F2 (s，= F1'/Σw)、Cmax (s)、N、E (kWh)。"""
    if v is None:
        return None
    return {'F1': v / 10.0, 'F2': v / 10.0 / W_TOTAL, 'Cmax': v / 10.0, 'N': v, 'E': v / 1e4}[stage]


def check_int(cd: list, sol: dict, n_uav: dict, n_bat: dict) -> list:
    """独立复核整数解：箱类覆盖、硬时限（ub）、同型无人机/电池最大重叠。返回问题列表。"""
    errs = []
    cov = defaultdict(int)
    for i in sol:
        for k, c in cd[i].cnt:
            cov[k] += c
    for k in range(P.NCLS):
        if cov[k] != P.MULT[k]:
            errs.append(f'类 {k} 覆盖 {cov[k]} ≠ {P.MULT[k]}')
    for i, S in sol.items():
        if S < 0 or S > cd[i].ub:
            errs.append(f'列 {i} 开始 {S} 超出 [0,{cd[i].ub}]')
    for g in TYPES:
        for cap, attr in ((n_uav[g], 'du'), (n_bat[g], 'db')):
            ev = []
            for i, S in sol.items():
                if cd[i].g == g:
                    ev += [(S, 1), (S + getattr(cd[i], attr), -1)]
            ev.sort(key=lambda e: (e[0], e[1]))           # 同一时刻先结束后开始（左闭右开）
            cur = 0
            for t, dlt in ev:
                cur += dlt
                if cur > cap:
                    errs.append(f'{g} 型 {attr} 在 {t / 10:.1f}s 重叠 {cur} > {cap}')
                    break
    return errs


def list_schedule_int(cd: list, seq_by_type: dict, n_uav: dict, n_bat: dict) -> dict:
    """整数列表调度（与 q2.core.decode_type 同规则，时长用模型的上取整值）：返回 {列号: S}。"""
    sol = {}
    for g in TYPES:
        uf = [0] * n_uav[g]
        br = [0] * n_bat[g]
        for i in seq_by_type.get(g, []):
            iu = min(range(len(uf)), key=uf.__getitem__)
            ib = min(range(len(br)), key=br.__getitem__)
            S = max(uf[iu], br[ib])
            uf[iu] = S + cd[i].du
            br[ib] = S + cd[i].db
            sol[i] = S
    return sol


# ============================================================================ 模型
@dataclass
class StageRec:
    stage: str
    status: str
    value: int
    bound: int
    time: float
    value_real: float = 0.0
    bound_real: float = 0.0
    note: str = ''
    cpu: float = 0.0
    hint_value: int = 0
    lns: dict = None


def copies_allowed(cnt) -> int:
    """同一列（机型、顺序、各类箱数都相同）最多可被选几次：min_k ⌊m_k / a_ck⌋。"""
    return min(P.MULT[k] // c for k, c in cnt)


class M3Model:
    """变量按"列副本"建立：列 c 最多可用 u_c = min_k ⌊m_k/a_ck⌋ 次（例如 S001 的 7 箱同类饮用水可由
    7 个相同的单箱架次分别运送），每个副本各有 x、S 与区间；副本间加对称性破缺 x_{c,j} ≥ x_{c,j+1}、
    S_{c,j} ≤ S_{c,j+1}。下文"列号"均指副本号。"""

    def __init__(self, cols: list, H: int, log=print):
        self.log = log
        self.H = H
        self.n_uav = {g: len(sc.TYPES[g].uavs) for g in TYPES}
        self.n_bat = {g: len(sc.TYPES[g].bats) for g in TYPES}
        cd_all = [col_data(c, H) for c in cols]
        keep = [i for i, d in enumerate(cd_all) if d.ub >= 0]
        self.dropped = len(cols) - len(keep)
        self.ucols = [cols[i] for i in keep]                   # 不同的列
        self.icols, self.cd, self.first = [], [], {}            # 副本 -> 列对象 / 数据；列 key -> 首个副本号
        for c, d in zip(self.ucols, (cd_all[i] for i in keep)):
            self.first[c.key] = len(self.icols)
            for _ in range(copies_allowed(c.cnt)):
                self.icols.append(c)
                self.cd.append(d)
        self.cols = self.icols
        self.m = None                   # 延迟建模（需要热启动解的 F1 值来收紧延迟变量的值域）

    # ------------------------------------------------------------------ 建模
    def build(self, f1_cap=None):
        """f1_cap：F1 的已知上界（热启动解的 F1，模型单位）。任何 F1 ≤ f1_cap 的解中每项 w·T ≤ f1_cap，
        故延迟变量取值域可收紧为 [0, ⌊f1_cap/w⌋]（为 0 时直接写成 S ≤ D − a），不丢失任何这样的解。"""
        m = self.m = cp_model.CpModel()
        self.f1_cap = f1_cap
        cd = self.cd
        n = len(cd)
        self.x = [m.new_bool_var(f'x{i}') for i in range(n)]
        self.S = [m.new_int_var(0, cd[i].ub, f's{i}') for i in range(n)]
        iu = defaultdict(list)
        ib = defaultdict(list)
        for i in range(n):
            m.add(self.S[i] == 0).only_enforce_if(~self.x[i])
            iu[cd[i].g].append(m.new_optional_fixed_size_interval_var(self.S[i], cd[i].du, self.x[i], f'u{i}'))
            ib[cd[i].g].append(m.new_optional_fixed_size_interval_var(self.S[i], cd[i].db, self.x[i], f'b{i}'))
            if i > 0 and self.icols[i] is self.icols[i - 1]:           # 同列副本：对称性破缺
                m.add_implication(self.x[i], self.x[i - 1])
                m.add(self.S[i - 1] <= self.S[i]).only_enforce_if(self.x[i])
        for g in TYPES:
            if iu[g]:
                m.add_cumulative(iu[g], [1] * len(iu[g]), self.n_uav[g])
                m.add_cumulative(ib[g], [1] * len(ib[g]), self.n_bat[g])
        # 集合划分（货箱类）
        cover = defaultdict(list)
        for i in range(n):
            for k, c in cd[i].cnt:
                cover[k].append((i, c))
        LE = cp_model.LinearExpr
        for k in range(P.NCLS):
            if not cover[k]:
                raise ValueError(f'货箱类 {k}（{P.CLS_BOXES[k]}）在池中没有任何可用列')
            m.add(LE.weighted_sum([self.x[i] for i, _ in cover[k]], [c for _, c in cover[k]]) == P.MULT[k])
        # 延迟变量（S=0 时 S+a−D<0，故无需条件约束）
        self.T = []                       # (i, j, var)
        tv, tw = [], []
        self.n_tight = 0
        self.f1_span = 0                 # Σ w·(延迟变量上界)：用于检查组合目标是否可能溢出 int64
        for i in range(n):
            for j, (a, D, w) in enumerate(cd[i].grp):
                assert a < D, '交付偏移不应超过期望时间'
                hi = cd[i].ub + a - D
                if hi <= 0:
                    continue
                if f1_cap is not None:
                    hi = min(hi, f1_cap // w)
                    if hi <= 0:          # 不允许任何延迟：S ≤ D − a
                        m.add(self.S[i] <= D - a)
                        self.n_tight += 1
                        continue
                t = m.new_int_var(0, hi, f't{i}_{j}')
                m.add(t >= self.S[i] + a - D)
                self.T.append((i, j, t))
                tv.append(t)
                tw.append(w)
                self.f1_span += w * hi
        self.expr = {
            'F1': LE.weighted_sum(tv, tw) if tv else None,        # None：池内任何列都不可能延迟
            'F2': LE.weighted_sum(self.S + self.x, [d.W for d in cd] + [d.K for d in cd]),
            'N': LE.sum(self.x),
            'E': LE.weighted_sum(self.x, [d.e4 for d in cd]),
        }
        self.Cmax = None

    def shift(self, sol: dict) -> dict:
        """整数左移：按开始时刻顺序做列表调度（同型取最早空闲无人机与最早充满电池）。
        可证每个架次的开始时刻只会提前（累积约束下，排在前面且仍占用资源的架次不超过容量 − 1），
        因此 F1、F2、Cmax 均不增加，N、E 不变。"""
        seq = defaultdict(list)
        for i, S in sorted(sol.items(), key=lambda t: (t[1], t[0])):
            seq[self.cd[i].g].append(i)
        sh = list_schedule_int(self.cd, seq, self.n_uav, self.n_bat)
        if self.check(sh) or any(sh[i] > sol[i] for i in sol):
            return sol
        return sh

    def check(self, sol: dict) -> list:
        """复核整数解（含同列副本的对称性破缺约束）。"""
        errs = check_int(self.cd, sol, self.n_uav, self.n_bat)
        for i in sol:
            if i > 0 and self.icols[i] is self.icols[i - 1] and (i - 1 not in sol or sol[i - 1] > sol[i]):
                errs.append(f'副本 {i} 违反对称性破缺')
        return errs

    def _ensure_cmax(self):
        if self.Cmax is None:
            m = self.m
            self.Cmax = m.new_int_var(0, self.H, 'Cmax')
            for i, d in enumerate(self.cd):
                m.add(self.Cmax >= self.S[i] + d.du * self.x[i])
            self.expr['Cmax'] = self.Cmax

    # ------------------------------------------------------------------ 热启动
    def hint_from(self, sol_cols: list) -> dict:
        """外部方案 [(Col, S_real)] -> 模型整数解（按原开始时刻排序，整数列表调度重排；同列依次占用副本）。
        列不在模型中（或副本不够）返回 None。"""
        seq = defaultdict(list)
        used = defaultdict(int)
        for c, S in sorted(sol_cols, key=lambda t: t[1]):
            if c is None or c.key not in self.first:
                return None
            i = self.first[c.key] + used[c.key]
            if i >= len(self.icols) or self.icols[i] is not self.icols[self.first[c.key]]:
                return None
            used[c.key] += 1
            seq[c.g].append(i)
        return list_schedule_int(self.cd, seq, self.n_uav, self.n_bat)

    def _set_hint(self, sol: dict):
        m = self.m
        m.clear_hints()
        for i in range(len(self.cd)):
            m.add_hint(self.x[i], i in sol)
            m.add_hint(self.S[i], sol.get(i, 0))
        for i, j, t in self.T:
            if i in sol:
                a, D, w = self.cd[i].grp[j]
                m.add_hint(t, max(0, sol[i] + a - D))
            else:
                m.add_hint(t, 0)
        if self.Cmax is not None:
            m.add_hint(self.Cmax, max((sol[i] + self.cd[i].du for i in sol), default=0))

    # ------------------------------------------------------------------ 列空间 <-> 副本
    def from_cols(self, sol_cols: list) -> dict:
        """[(Col, S_int)] -> {副本号: S}（同列按开始时刻依次占副本，满足对称性破缺）；列不在模型中返回 None。"""
        used = defaultdict(int)
        out = {}
        for c, S in sorted(sol_cols, key=lambda t: (t[1], t[0].g)):
            if c.key not in self.first:
                return None
            i = self.first[c.key] + used[c.key]
            if i >= len(self.icols) or self.icols[i] is not self.icols[self.first[c.key]]:
                return None
            used[c.key] += 1
            out[i] = S
        return out

    def to_cols(self, sol: dict) -> list:
        return [(self.icols[i], S) for i, S in sol.items()]

    # ------------------------------------------------------------------ 上一层上界
    def add_bound(self, st, b):
        if st == 'Cmax':
            self._ensure_cmax()
        if self.expr.get(st) is not None:
            self.m.add(self.expr[st] <= b)

    # ------------------------------------------------------------------ 单阶段求解
    def solve_stage(self, st, sol, time_limit, workers=8, seed=0, archive=None, t_ref=None, tiebreak=True):
        """以 sol 热启动，最小化第 st 层（上一层的上界已通过 add_bound 加入）。返回 (新解, StageRec)。"""
        if st == 'Cmax':
            self._ensure_cmax()
        expr = self.expr[st]
        hv = eval_int(self.cd, sol)[st]
        if expr is None:
            return sol, StageRec(st, 'OPTIMAL', 0, 0, 0.0, 0.0, 0.0,
                                 '热启动解 F1=0，延迟约束已直接收紧为期望时间约束（F1≥0，平凡最优）')
        self._set_hint(sol)
        # F1 阶段以 M·F1 + F1' 为目标（M > F1' 的取值范围，字典序等价），使本阶段的解同时是下一阶段的好热启动
        big = None
        if st == 'F1' and tiebreak:
            big = int(round(W_TOTAL)) * self.H + 1               # F1' = Σ w_b·C_b ≤ Σw·H < big
            if big * (self.f1_span + 1) > 4e18:                  # 防止 int64 溢出：退回纯 F1 目标
                big = None
        self.m.minimize(big * expr + self.expr['F2'] if big is not None else expr)
        solver = cp_model.CpSolver()
        prm = solver.parameters
        prm.max_time_in_seconds = float(time_limit)
        prm.num_workers = int(workers)
        prm.random_seed = int(seed)
        cb = _GlobalCB(self, archive, st, t_ref if t_ref is not None else time.time()) if archive is not None else None
        t0, c0 = time.time(), time.process_time()
        status = solver.solve(self.m, cb) if cb else solver.solve(self.m)
        dt, cpu = time.time() - t0, time.process_time() - c0
        name = STATUS.get(status, str(status))
        note = ''
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            new = {i: int(solver.value(self.S[i])) for i in range(len(self.cd)) if solver.boolean_value(self.x[i])}
            new = self.shift(new)                # 左移：各层目标只会变好
            val = eval_int(self.cd, new)[st]
            if val <= hv:
                sol = new
            else:                                # 理论上不会发生（有热启动解）
                val = hv
            bound = int(math.floor(solver.best_objective_bound + 1e-9))
            if big is not None:                  # 组合目标的下界 -> F1 的下界
                bound = max(0, bound // big)
                note = "目标 M·F1 + F1'（字典序等价）"
        else:
            val, bound, note = hv, None, '未找到新解，沿用热启动解'
        bound = None if bound is None else min(bound, val)
        if name == 'OPTIMAL':
            bound = val
        elif big is not None and bound is not None and bound == val:
            name = 'OPTIMAL'                     # F1 的界已闭合（组合目标中的 F1' 部分未证最优，不影响 F1）
            note += '；F1 下界 = 值，已证最优'
        rec = StageRec(st, name, val, bound, round(dt, 2), to_real(st, val), to_real(st, bound), note)
        rec.cpu = round(cpu, 2)
        rec.hint_value = hv
        self.log(f'[CP-SAT] 阶段 {st}: {name} 值 {rec.value_real:.4f} 界 '
                 f'{"-" if bound is None else f"{rec.bound_real:.4f}"} 用时 {dt:.1f}s CPU {cpu:.0f}s'
                 f'（热启动值 {to_real(st, hv):.4f}）')
        errs = self.check(sol)
        if errs:
            raise RuntimeError('阶段解复核失败：' + '；'.join(errs[:5]))
        return sol, rec


class _GlobalCB(cp_model.CpSolverSolutionCallback):
    """全局模型的解回调：把每个可行解（左移后）记入存档。"""

    def __init__(self, model, archive, stage, t_ref):
        super().__init__()
        self.mdl, self.archive, self.stage, self.t_ref = model, archive, stage, t_ref

    def on_solution_callback(self):
        mdl = self.mdl
        sol = [(mdl.icols[i], int(self.value(mdl.S[i]))) for i in range(len(mdl.icols)) if self.boolean_value(mdl.x[i])]
        self.archive.add(sol, f'{self.stage}·全局', time.time() - self.t_ref)


# ============================================================================ 可行解存档（四维 HV 用）
class Archive:
    """记录求解过程中找到的全部可行解（只收 pen = 0 且 F1 = 0 的解）：先做整数左移，再按真实时长与交付偏移
    计算 F2、Cmax、N、E（与解码器同口径）。"""

    def __init__(self, H):
        self.H = H
        self.cdm = {}
        self.rows = []            # (序号, 阶段, 时刻, F2, Cmax, N, E, sol)
        self.keys = set()

    def _cd(self, c):
        d = self.cdm.get(c.key)
        if d is None:
            d = self.cdm[c.key] = col_data(c, self.H)
        return d

    def add(self, sol_cols, stage, t):
        from compare.q2_cpsat.lns import shift_cols
        for c, _ in sol_cols:
            self._cd(c)
        sh = shift_cols(sol_cols, self.cdm)
        F1 = F1p = Cm = E = 0.0
        for c, S in sh:
            Sr, p = S / 10.0, c.p
            Cm = max(Cm, Sr + p.dur)
            E += p.E
            for k, off in enumerate(p.offs):
                C = Sr + off
                for w, due, hard in p.bdata[k]:
                    F1 += w * max(0.0, C - due)
                    F1p += w * C
                    if C > hard + 1e-6:
                        return
        if F1 > 1e-6:
            return
        key = (round(F1p / W_TOTAL, 4), round(Cm, 1), len(sh), round(E, 4))
        if key in self.keys:
            return
        self.keys.add(key)
        self.rows.append((len(self.rows), stage, round(t, 2)) + key + (sh,))

    def nondominated(self):
        pts = [r[3:7] for r in self.rows]
        nd = []
        for i, a in enumerate(pts):
            if not any(all(b[j] <= a[j] for j in range(4)) and any(b[j] < a[j] for j in range(4))
                       for k, b in enumerate(pts) if k != i):
                nd.append(i)
        return set(nd)

    def write(self, path):
        import csv
        import json
        nd = self.nondominated()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['idx', '阶段', '时刻_s', 'F2', 'Cmax', 'N', 'E', '非支配', '方案JSON'])
            for r in self.rows:
                js = ''
                if r[0] in nd:
                    items = {i: S for i, (c, S) in enumerate(r[7])}
                    srt = realize([c for c, _ in r[7]], items)
                    js = json.dumps({g: [[p.g, list(p.route), {s: list(v) for s, v in p.loads.items()}]
                                         for p, S in srt if p.g == g] for g in 'ABC'}, ensure_ascii=False)
                w.writerow([r[0], r[1], r[2], r[3], r[4], r[5], r[6], int(r[0] in nd), js])
        return len(self.rows), len(nd)


# ============================================================================ 资源松弛下界（F2）
def resource_relaxation_lb(cols: list, time_limit=60.0, workers=8, log=print):
    """F2 的资源松弛下界：去掉无人机与电池数量约束后，每个架次都可以在 t = 0 开始，C_b = off_{c,b}。
    (1) 解析式（对任何可行方案成立，不依赖池）：每箱交付偏移 ≥ min_g [准备 + 装载 1 箱 + 交接 1 箱 +
        从 O01 到该站的最短"飞行 + 中途停靠"时间]（中途每停一站至少加 1 箱装载与 1 箱交接），
        F2_LB = Σ_b w_b·off_LB(b) / Σ_b w_b；
    (2) 池上版本：min Σ_c (Σ_{b∈c} w_b·off_{c,b}) x_c，s.t. 集合划分（池中含全部单箱单站列，故与 (1) 相同）。"""
    import heapq

    from common.energy import leg_time
    nodes = ['O01'] + list(sc.SITES)
    best = {}
    for g in TYPES:
        T = sc.TYPES[g]
        stop_cost = T.load + T.hb + T.hk            # 中途每停一站至少增加的时间
        dist = {v: math.inf for v in nodes}
        dist['O01'] = 0.0
        pq = [(0.0, 'O01')]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v in sc.SITES:
                if v == u:
                    continue
                nd = d + leg_time(g, u, v) + (stop_cost if u != 'O01' else 0.0)
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        for s in sc.SITES:
            off = T.prep + T.load + dist[s] + T.hb + T.hk
            best[s] = min(best.get(s, math.inf), off)
    lb1 = sum(bx.pri * best[bx.site] for bx in sc.BOXES.values()) / W_TOTAL
    # (2) 池上集合划分（真实偏移，×1000 取整）
    m = cp_model.CpModel()
    x = [m.new_bool_var(f'x{i}') for i in range(len(cols))]
    cover = defaultdict(list)
    for i, c in enumerate(cols):
        for k, n in c.cnt:
            cover[k].append((i, n))
    for k in range(P.NCLS):
        m.add(cp_model.LinearExpr.weighted_sum([x[i] for i, _ in cover[k]], [n for _, n in cover[k]]) == P.MULT[k])
    cost = [int(round(1000 * sum(off * sum(w for w, _, _ in bd) for off, bd in zip(c.p.offs, c.p.bdata))))
            for c in cols]
    m.minimize(cp_model.LinearExpr.weighted_sum(x, cost))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = workers
    st = s.solve(m)
    lb2 = s.best_objective_bound / 1000.0 / W_TOTAL
    out = {'解析式_s': round(lb1, 3), '池上集合划分_s': round(lb2, 3), '池上状态': STATUS.get(st, str(st)),
           '含义': '资源松弛下界：去掉无人机与电池数量（及充电周转）约束，所有架次都可在 t=0 同时开始，'
                   '每箱由最快机型单箱直飞交付；对任何可行方案成立（解析式不依赖架次池），但完全忽略资源竞争，'
                   '因此很松。CP-SAT 在 F2 阶段报告的最好界（线性松弛 + 累积约束传播）与之基本相同，说明'
                   '该界只反映物理最短送达时间，不反映无人机/电池瓶颈。'}
    log(f'[下界] F2 资源松弛下界：解析式 {lb1:.3f} s，池上 {lb2:.3f} s（{out["池上状态"]}）')
    return out


# ============================================================================ 池内下界
def pool_lower_bounds(cols: list, time_limit=60.0, workers=8, log=print):
    """忽略时间约束的集合划分：min Σx（最少架次）与 min ΣE·x（最小总能耗）。只是池内下界。"""
    out = {}
    for name in ('N', 'E'):
        m = cp_model.CpModel()
        x = [m.new_bool_var(f'x{i}') for i in range(len(cols))]
        cover = defaultdict(list)
        for i, c in enumerate(cols):
            for k, n in c.cnt:
                cover[k].append((i, n))
        LE = cp_model.LinearExpr
        for k in range(P.NCLS):
            m.add(LE.weighted_sum([x[i] for i, _ in cover[k]], [n for _, n in cover[k]]) == P.MULT[k])
        if name == 'N':
            m.minimize(LE.sum(x))
        else:
            m.minimize(LE.weighted_sum(x, [int(round(c.p.E * 1e4)) for c in cols]))
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = time_limit
        s.parameters.num_workers = workers
        t0 = time.time()
        st = s.solve(m)
        val = s.objective_value if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
        bnd = s.best_objective_bound
        sel = [i for i in range(len(cols)) if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) and s.boolean_value(x[i])]
        k = 1.0 if name == 'N' else 1e-4
        out[name] = {'status': STATUS.get(st, str(st)), 'value': None if val is None else val * k,
                     'bound': bnd * k, 'time': round(time.time() - t0, 2),
                     'N_of_sol': len(sel), 'E_of_sol': round(sum(cols[i].p.E for i in sel), 4)}
        log(f'[下界] min {name}: {out[name]}')
    return out


# ============================================================================ 实现：具体货箱、编号分配、导出
def realize(cols: list, sol: dict):
    """整数解 -> (具体架次列表 [(Sortie, S_real)] 按开始时刻排序)。同类货箱按交付先后分配编号（仅为美观）。"""
    items = sorted(sol.items(), key=lambda t: (t[1], cols[t[0]].g, t[0]))
    # 每类货箱的"需求位置"：(交付偏移时刻, 列序号)
    need = defaultdict(list)
    for pos, (i, S) in enumerate(items):
        c = cols[i]
        for k_stop, s in enumerate(c.route):
            C = S / 10.0 + c.p.offs[k_stop]
            for k, n in c.cnt:
                if P.SITE[k] == s:
                    need[k] += [(C, pos)] * n
    loads = [defaultdict(list) for _ in items]
    for k, lst in need.items():
        lst.sort()
        assert len(lst) == P.MULT[k]
        for (C, pos), b in zip(lst, P.CLS_BOXES[k]):
            loads[pos][P.SITE[k]].append(b)
    out = []
    for pos, (i, S) in enumerate(items):
        c = cols[i]
        p = Sortie(c.g, c.route, {s: loads[pos][s] for s in c.route})
        assert p.feasible and abs(p.E - c.p.E) < 1e-12 and abs(p.dur - c.p.dur) < 1e-9 and \
            all(abs(a - b) < 1e-9 for a, b in zip(p.offs, c.p.offs)), '具体化后物理量不一致'
        out.append((p, S / 10.0))
    return out


def _metrics_parts(placed_by_type: dict):
    """与 q2.core.decode_type 相同的指标累计口径（给定开始时刻）。"""
    parts = {}
    for g in TYPES:
        pen = F1 = F1p = E = Cm = 0.0
        nv = ninf = 0
        lst = placed_by_type.get(g, [])
        for pl in lst:
            p, S = pl.sortie, pl.S
            Cm = max(Cm, S + p.dur)
            E += p.E
            ninf += not p.feasible
            for k in range(len(p.route)):
                C = S + p.offs[k]
                for w, due, hard in p.bdata[k]:
                    if C > due:
                        F1 += w * (C - due)
                    F1p += w * C
                    if C > hard + 1e-6:
                        pen += C - hard
                        nv += 1
        parts[g] = TypePart([], pen, F1, F1p, Cm, E, len(lst), nv, ninf)
    return parts


def assign_exact(sorties: list) -> Schedule:
    """按 CP-SAT 开始时刻（不移动）做区间贪心：按开始时刻依次取编号最小的空闲无人机与已充满电池。"""
    placed = []
    by_type = defaultdict(list)
    for g in TYPES:
        T = sc.TYPES[g]
        uf = {u: 0.0 for u in T.uavs}
        br = {b: 0.0 for b in T.bats}
        for p, S in sorted([x for x in sorties if x[0].g == g], key=lambda x: x[1]):
            u = next((u for u in T.uavs if uf[u] <= S + 1e-9), None)
            b = next((b for b in T.bats if br[b] <= S + 1e-9), None)
            if u is None or b is None:
                raise RuntimeError(f'{g} 型在 {S:.1f}s 没有空闲无人机或满电电池（累积约束与着色不一致）')
            R = S + p.dur
            uf[u] = R
            br[b] = R + p.chg
            pl = Placed(p, u, b, S, R, R + p.chg)
            placed.append(pl)
            by_type[g].append(pl)
    placed.sort(key=lambda x: (x.S, x.uav))
    deliver = {}
    for pl in placed:
        for k, s in enumerate(pl.sortie.route):
            for bx in pl.sortie.loads[s]:
                deliver[bx] = pl.S + pl.sortie.offs[k]
    return Schedule(placed, deliver, combine(_metrics_parts(by_type), len(sc.BOXES) - len(deliver)))


def assign_shift(sorties: list) -> Schedule:
    """左移（半主动化）：按 CP-SAT 开始时刻排序后交给统一解码器 q2.core.decode；每个架次开始时刻只会提前。"""
    seqs = {g: [p for p, S in sorted([x for x in sorties if x[0].g == g], key=lambda x: x[1])] for g in TYPES}
    return decode(seqs)


def lex_key(m):
    return (round(m.pen, 6), round(m.F1, 6), round(m.F2, 6), round(m.Cmax, 6), m.N, round(m.E, 9))
