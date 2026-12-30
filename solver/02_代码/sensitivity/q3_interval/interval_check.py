# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题三主方案：连续时间通信的保守区间判定（区间复核）。

对主方案每个运输架次的需保障阶段，按 0.1 s 区间做保守判定（判定方法见 ivcore.py）：
  第一层（无中断）：区间内每一时刻至少有一条可用通路。
      可用通路指直连，或某架在服务期、回传可用、接入可用的中继。
      对象为内部计划的原值，按 solution.json 重建，与 q3.run_q3.finalize 同一流程。
  第二层（所记保障方式可用）：发布的 03_结果/q3/comm_phases.csv 中，每条记录所记的保障方式（直连或某架中继），
      在所记区间 [t0, t1] 内每一时刻都可用。
      运动与服务窗用内部计划的原值，记录时刻用发布值（0.1 s）。
      发布值超出内部原值的部分（舍入缝）单独统计。
判不了的区间二分到 1 ms。叶区间在端点与中点做精确判定，找不到可用通路（第二层为所记保障方式不可用）即为反例。
重点时刻单列：建链完成、服务结束、阶段切换、保障方式切换、遮挡变化，以及交接悬停。

用法：python interval_check.py [--grid 0.1] [--min-dt 0.001] [--only Q3-T001,Q3-T002]
      运行前设 NUMBA_CACHE_DIR 到可写目录；数值库与 numba 线程数本脚本设为 1。
输出：03_结果/validation/q3_interval/ 下（--only 时写到 --out 指定处）：
      interval_check.json（汇总、参数、输入 SHA-256、键）、by_sortie.csv、layer2_records.csv、
      unproven.csv（未证与反例的叶区间）、focus.csv（重点时刻）。
"""
import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, replace  # noqa: E402
from decimal import ROUND_HALF_UP, Decimal  # noqa: E402
from pathlib import Path  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]                   # 02_代码
ROOT = CODE.parent                       # 开发布局为项目根，提交包为 程序/
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from common import scenario as sc  # noqa: E402
from common.comm import L_OBS, L_RG, L_TG, L_TR, fspl  # noqa: E402
from common.commcheck import RelayWin, comm_timeline  # noqa: E402
from common.sortie import eval_sortie  # noqa: E402
from ivcore import LAM, bound_margin, dist3_arr, exact_margin, lipschitz_const  # noqa: E402

G01 = np.asarray(sc.G01, float)
PAPER = {'N': '北站', 'E': '东站', 'W': '西站'}   # 站显示名首字母 → 论文站名
INF = float('inf')
TOL = 1e-9                                      # 服务期判定容差 s，与 common.commcheck 相同


def find_input(rel):
    """输入先找 03_结果/<rel>，再（只读地）找提交包中与 程序/ 同级的 支撑材料/<rel>。"""
    cand = (ROOT / '03_结果' / rel, ROOT.parent / '支撑材料' / rel)
    for p in cand:
        if p.is_file():
            return p
    raise FileNotFoundError(f'找不到 {rel}，已查：' + '；'.join(str(p) for p in cand))


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rcsv(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def wcsv(p, hdr, rows):
    with open(p, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)


def r1(x):                                # 与 q2.output.r1 相同
    return round(float(x) + 1e-9, 1)


def fmt(x, nd=4):
    return None if x is None or not math.isfinite(x) else round(float(x), nd)


def rnd(x, nd):
    """论文键：由原值按十进制四舍五入（ROUND_HALF_UP）一次舍入到 nd 位小数。"""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ============================================================================ 内部计划
def load_internal(sol_path):
    """按 q3.run_q3.finalize 的流程重建：build → 解码 → best_compress → 用压缩后的计划再解码。"""
    from q2.core import Sortie
    from q2.output import sortie_ids
    from q3.batch_q3 import build
    from q3.joint import Q3Problem
    from q3.output_q3 import display_name, relay_table
    from q3.postproc import best_compress
    js = json.loads(Path(sol_path).read_text(encoding='utf-8'))
    ss, plan = build(tuple(js['spec']))
    sol = js['sol'] if 'sol' in js else js
    seqs = {g: [Sortie(p[0], tuple(p[1]), {s: tuple(v) for s, v in p[2].items()}) for p in lst]
            for g, lst in sol.items()}
    prob = Q3Problem(ss, plan)
    sch = prob.decode(seqs)
    plan2 = best_compress(prob, sch, max(pl.R for pl in sch.placed))
    prob2 = Q3Problem(ss, plan2)
    sch2 = prob2.decode(seqs)
    assert [round(p.S, 3) for p in sch.placed] == [round(p.S, 3) for p in sch2.placed], '压缩后开始时刻变化'
    rel = relay_table(ss, plan2)
    wins = [RelayWin(rid, ev.path.lon, ev.path.lat, ev.path.z_h, ev.ready, ev.serve_end) for rid, rs, ev, pk in rel]
    names = {rid: PAPER[display_name(ss.st[rs.st].name)[0]] for rid, rs, ev, pk in rel}
    evs = [(sid, eval_sortie(pl.sortie.g, pl.sortie.route, pl.sortie.loads, start=pl.S))
           for sid, pl in zip(sortie_ids(sch2, 'Q3-T'), sch2.placed)]
    return js['spec'], wins, names, evs


# ============================================================================ 运动阶段
@dataclass
class Phase:
    sid: str
    stage: str          # 与 comm_phases.csv 的"通信阶段"同名
    kind: str           # 爬升 / 巡航 / 下降 / 交接 / 地面（地面在需保障阶段之外，只在第二层的舍入缝用到）
    t0: float
    t1: float
    P0: np.ndarray
    P1: np.ndarray

    @property
    def static(self):
        return self.kind in ('交接', '地面') or bool(np.all(self.P0 == self.P1))

    def pos(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        if self.static or not (self.t1 > self.t0):
            return np.repeat(self.P0[None, :], len(t), 0)
        f = np.clip((t - self.t0) / (self.t1 - self.t0), 0.0, 1.0)
        return self.P0[None, :] + f[:, None] * (self.P1 - self.P0)[None, :]


def phases_of(sid, ev):
    """架次的需保障阶段（按时间顺序）：爬升、下降竖直匀速；巡航沿经纬度直线、定高、匀速；交接静止。"""
    out = []
    for le in ev.legs:
        a, b, G = le.frm, le.to, le.geom
        na, nb = sc.NODES[a], sc.NODES[b]
        assert abs(G.z_a - na.z_op) < 1e-9 and abs(G.z_b - nb.z_op) < 1e-9
        pa0 = np.array([na.lon, na.lat, G.z_a])
        pa1 = np.array([na.lon, na.lat, G.H])
        pb1 = np.array([nb.lon, nb.lat, G.H])
        pb0 = np.array([nb.lon, nb.lat, G.z_b])
        for name, t0, t1, P0, P1 in (('爬升', le.t_dep, le.t_top, pa0, pa1), ('巡航', le.t_top, le.t_desc, pa1, pb1),
                                     ('下降', le.t_desc, le.t_arr, pb1, pb0)):
            if t1 - t0 > 1e-12:
                out.append(Phase(sid, f'{a}-{b}{name}', name, t0, t1, P0, P1))
        if b != 'O01':
            assert abs(ev.arrive[b] - le.t_arr) < 1e-9
            p = np.array([nb.lon, nb.lat, nb.z_op])
            if ev.depart[b] - ev.arrive[b] > 1e-12:
                out.append(Phase(sid, f'{b}交接', '交接', ev.arrive[b], ev.depart[b], p, p))
    for x, y in zip(out, out[1:]):
        assert abs(x.t1 - y.t0) < 1e-9, (sid, x.stage, y.stage)
    return out


def with_ground(ph):
    """首尾各加一段静止的"地面"阶段（第二层的舍入缝可能越出需保障阶段）。"""
    a, b = ph[0], ph[-1]
    return [Phase(a.sid, '地面', '地面', -INF, a.t0, a.P0, a.P0)] + ph + [Phase(b.sid, '地面', '地面', b.t1, INF, b.P1, b.P1)]


def cut_points(t0, t1, extra, grid):
    """[t0, t1] 按 0.1 s 整格与额外切点切段；相距 < 1e-7 s 的切点合并（保留区间两端）。"""
    if not t1 > t0:
        return [t0, t1]
    k0, k1 = math.floor(t0 / grid) + 1, math.ceil(t1 / grid) - 1
    pts = sorted({t0, t1, *(k * grid for k in range(k0, k1 + 1)), *(x for x in extra if t0 < x < t1)})
    out = [pts[0]]
    for x in pts[1:-1]:
        if x - out[-1] >= 1e-7 and pts[-1] - x >= 1e-7:
            out.append(x)
    out.append(pts[-1])
    return out


# ============================================================================ 候选通路（保障方式）
class Cands:
    """候选通路：'D' 直连；各中继（在服务期 [ready, end] 内、回传可用）。"""

    def __init__(self, wins, names, dem=None):
        self.dem = sc.DEM.z if dem is None else dem
        self.C = {'D': (G01, L_TG, -INF, INF, True)}
        self.bh = {}
        for w in wins:
            mb = float(exact_margin(np.array(w.pos), G01, L_RG, self.dem)[0])
            self.bh[w.rid] = mb
            self.C[w.rid] = (np.array(w.pos, float), L_TR, w.ready, w.end, mb >= 0)
        self.names = dict(names, D='直连')

    def live(self, k, a, b):
        Q, L, r0, r1, bh = self.C[k]
        return bool(bh) and a >= r0 - TOL and b <= r1 + TOL

    def margin(self, k, ph, a, b):
        """候选 k 在区间 [a, b] 上的保守余量（静止阶段为精确余量）；不在服务期返回 −inf。"""
        if not self.live(k, a, b):
            return -INF
        Q, L = self.C[k][0], self.C[k][1]
        if ph.static or not b > a:
            return float(exact_margin(ph.pos(a)[0], Q, L, self.dem)[0])
        P = ph.pos([a, b])
        return float(bound_margin(P[0], P[1], Q, L, self.dem)[0][0])

    def exact(self, k, ph, t):
        if not self.live(k, t, t):
            return -INF
        Q, L = self.C[k][0], self.C[k][1]
        return float(exact_margin(ph.pos(t)[0], Q, L, self.dem)[0])


def refine(C, keys, ph, ta, tb, min_dt):
    """二分：返回叶 [(a, b, 状态, 说明, 余量)]。
    状态：ok（某候选整段可用）/ und（到 min_dt 仍判不了，端点与中点都有可用通路）/ cex（反例：该时刻各候选都不可用）。"""
    leaves, stack = [], [(ta, tb)]
    while stack:
        a, b = stack.pop()
        best, bk = -INF, ''
        for k in keys:
            m = C.margin(k, ph, a, b)
            if m > best:
                best, bk = m, k
        if best >= 0:
            leaves.append((a, b, 'ok', bk, best))
            continue
        tm = 0.5 * (a + b)
        pts = (tm,) if b - a > min_dt else (a, tm, b)
        cex = None
        for t in pts:
            ex = max((C.exact(k, ph, t) for k in keys), default=-INF)
            if ex < 0:
                cex = (t, ex)
                break
        if cex is not None:
            leaves.append((a, b, 'cex', f'{cex[0]:.6f}', cex[1]))
            continue
        if b - a <= min_dt:
            leaves.append((a, b, 'und', '', best))
            continue
        stack.append((tm, b))
        stack.append((a, tm))
    return sorted(leaves)


def positions(phs, I, A, B):
    n = len(I)
    P0, P1, stat = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, bool)
    for i in np.unique(I):
        m = I == i
        P0[m], P1[m] = phs[i].pos(A[m]), phs[i].pos(B[m])
        stat[m] = phs[i].static
    return P0, P1, stat


def cand_margins(C, k, P0, P1, stat, A, B, want):
    """候选 k 对区间集合（want 为需要计算的掩码）：
    M 保守余量（静止为精确），EA/EB 两端精确余量（按端点时刻判服务期），liveI 整段在服务期。"""
    Q, L, r0, r1, bh = C.C[k]
    n = len(A)
    liveI = want & (A >= r0 - TOL) & (B <= r1 + TOL) & bool(bh)
    liveA = want & (A >= r0 - TOL) & (A <= r1 + TOL) & bool(bh)
    liveB = want & (B >= r0 - TOL) & (B <= r1 + TOL) & bool(bh)
    M, EA, EB = np.full(n, -INF), np.full(n, -INF), np.full(n, -INF)
    for live, E, P in ((liveA, EA, P0), (liveB, EB, P1)):
        idx = np.nonzero(live)[0]
        if len(idx):
            E[idx] = exact_margin(P[idx], Q, L, C.dem)
    mv = np.nonzero(liveI & ~stat)[0]
    if len(mv):
        M[mv] = bound_margin(P0[mv], P1[mv], Q, L, C.dem)[0]
    st = np.nonzero(liveI & stat)[0]
    M[st] = EA[st]
    return M, EA, EB, liveI


def layer1_run(C, evs, grid, min_dt):
    """第一层判定（与主程序内部原值那一遍同一做法），供发布值复算调用。"""
    keys_all = list(C.C)
    cuts = sorted({x for k in keys_all if k != 'D' for x in (C.C[k][2], C.C[k][3])})
    PH = [p for s, ev in evs for p in phases_of(s, ev)]
    I, A, B = [], [], []
    for i, ph in enumerate(PH):
        pts = cut_points(ph.t0, ph.t1, cuts, grid)
        I += [i] * (len(pts) - 1)
        A += pts[:-1]
        B += pts[1:]
    I, A, B = np.array(I, int), np.array(A), np.array(B)
    P0, P1, stat = positions(PH, I, A, B)
    T = {k: cand_margins(C, k, P0, P1, stat, A, B, np.ones(len(I), bool)) for k in keys_all}
    viol = sum(int(np.sum(T[k][3] & (T[k][0] > np.minimum(T[k][1], T[k][2]) + 1e-9))) for k in keys_all)
    assert viol == 0, f'保守余量超过端点精确余量 {viol} 处'
    Mall = np.vstack([T[k][0] for k in keys_all])
    best = Mall.max(0)
    leaves = []
    for j in np.nonzero(best < 0)[0]:
        keys = [k for k in keys_all if C.live(k, A[j], B[j])]
        leaves += [(int(j),) + lf for lf in refine(C, keys, PH[I[j]], A[j], B[j], min_dt)]
    return dict(PH=PH, I=I, A=A, B=B, best=best, bestk=np.array(keys_all)[Mall.argmax(0)], leaves=leaves,
                EA=np.vstack([T[k][1] for k in keys_all]).max(0), EB=np.vstack([T[k][2] for k in keys_all]).max(0))


# ============================================================================ 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', type=float, default=0.1)
    ap.add_argument('--min-dt', type=float, default=1e-3)
    ap.add_argument('--only', default='', help='只算这些运输架次（逗号分隔），用于小测试')
    ap.add_argument('--out', default=str(ROOT / '03_结果' / 'validation' / 'q3_interval'))
    args = ap.parse_args()
    t_start = time.time()

    def log(*a):
        print(f'[{time.time() - t_start:7.1f}s]', *a, flush=True)

    GRID, MIN_DT = args.grid, args.min_dt
    f_sol, f_cp = find_input('q3/solution.json'), find_input('q3/comm_phases.csv')
    f_rs, f_so = find_input('q3/relay_sorties.csv'), find_input('q3/sorties.csv')
    spec, wins, names, evs = load_internal(f_sol)
    only = {s for s in args.only.split(',') if s}
    if only:
        evs = [(s, e) for s, e in evs if s in only]
    log(f'内部计划 {spec}：运输架次 {len(evs)}，中继架次 {len(wins)}')

    # ---------------------------------------------------------------- 内部计划与发布表一致性
    chk = {}
    rs = rcsv(f_rs)
    chk['中继表逐项一致'] = len(rs) == len(wins) and all(
        r['中继架次编号'] == w.rid and float(r['建链完成时刻（s）']) == r1(w.ready) and float(r['服务结束时刻（s）']) == r1(w.end)
        and float(r['悬停经度（°）']) == round(w.lon, 7) and float(r['悬停纬度（°）']) == round(w.lat, 7)
        and abs(float(r['悬停海拔（m）']) - w.z) < 1e-4 for r, w in zip(rs, wins))
    so = {r['架次编号']: r for r in rcsv(f_so)}
    chk['运输表开始时刻一致'] = all(float(so[s]['开始时刻（s）']) == r1(ev.start) for s, ev in evs)
    tls, tl_rows = {}, []
    for s, ev in evs:
        tl = comm_timeline(ev, wins)
        tls[s] = tl
        tl_rows += [(s, st, r1(a), r1(b), md, rid, a, b) for a, b, st, md, rid in tl.segments]
    pub = [(r['运输架次编号'], r['通信阶段'], float(r['开始时刻（s）']), float(r['结束时刻（s）']), r['保障方式'], r['中继架次编号'])
           for r in rcsv(f_cp) if not only or r['运输架次编号'] in only]
    chk['通信记录逐条一致'] = len(pub) == len(tl_rows) and all(p == t[:6] for p, t in zip(pub, tl_rows))
    chk['通信记录条数'] = len(pub)
    chk['内部时间轴中断总时长_s'] = round(sum(tl.gap for tl in tls.values()), 6)
    assert chk['通信记录逐条一致'], '发布的 comm_phases.csv 不是内部时间轴舍入到 0.1 s 的结果'
    log('一致性：', chk)

    C = Cands(wins, names)
    keys_all = list(C.C)
    PH, per = [], {}
    for s, ev in evs:
        ph = phases_of(s, ev)
        per[s] = (len(PH), len(PH) + len(ph))
        PH += ph
    # 利普希茨常数：研究区上界须不超过取值 LAM
    allP = np.array([p for ph in PH for p in (ph.P0, ph.P1)])
    Qs = np.array([C.C[k][0] for k in keys_all])
    lam_bd = lipschitz_const(float(max(allP[:, 1].max(), Qs[:, 1].max())),
                             float(np.abs(allP[:, 1][:, None] - Qs[None, :, 1]).max()),
                             float(np.abs(allP[:, 0][:, None] - Qs[None, :, 0]).max()))
    assert lam_bd <= LAM, (lam_bd, LAM)

    # ---------------------------------------------------------------- 第一层：无中断（内部计划原值）
    relay_cuts = sorted({x for w in wins for x in (w.ready, w.end)})
    I, A, B = [], [], []
    for i, ph in enumerate(PH):
        pts = cut_points(ph.t0, ph.t1, relay_cuts, GRID)
        I += [i] * (len(pts) - 1)
        A += pts[:-1]
        B += pts[1:]
    I, A, B = np.array(I, int), np.array(A), np.array(B)
    n1, dur = len(I), B - A
    P0, P1, stat = positions(PH, I, A, B)
    T = {k: cand_margins(C, k, P0, P1, stat, A, B, np.ones(n1, bool)) for k in keys_all}
    viol = sum(int(np.sum(T[k][3] & (T[k][0] > np.minimum(T[k][1], T[k][2]) + 1e-9))) for k in keys_all)
    assert viol == 0, f'保守余量超过端点精确余量 {viol} 处'
    Mall = np.vstack([T[k][0] for k in keys_all])
    best = Mall.max(0)
    bestk = np.array(keys_all)[Mall.argmax(0)]
    EA = np.vstack([T[k][1] for k in keys_all]).max(0)
    EB = np.vstack([T[k][2] for k in keys_all]).max(0)
    p0 = best >= 0
    log(f'第一层：区间 {n1}，第 0 级已证 {int(p0.sum())}，待二分 {int((~p0).sum())}')
    leaves1 = []
    for j in np.nonzero(~p0)[0]:
        keys = [k for k in keys_all if C.live(k, A[j], B[j])]
        leaves1 += [(int(j),) + lf for lf in refine(C, keys, PH[I[j]], A[j], B[j], MIN_DT)]
    und1 = [lf for lf in leaves1 if lf[3] == 'und']
    cex1 = [lf for lf in leaves1 if lf[3] == 'cex']
    T1 = float(dur.sum())
    proven1 = float(dur[p0].sum()) + sum(lf[2] - lf[1] for lf in leaves1 if lf[3] == 'ok')
    und1_s = sum(lf[2] - lf[1] for lf in und1)
    log(f'第一层二分后：未证叶 {len(und1)}（{und1_s:.6f} s），反例叶 {len(cex1)}，已证占比 {100 * proven1 / T1:.6f}%')
    # 发布值复算（第一层）：中继悬停坐标、建链完成、服务结束取 relay_sorties.csv 的发布值；
    # 运输架次按 sorties.csv 的机型、访问顺序、货箱与发布开始时刻，用题设物理重建航迹（common.sortie.eval_sortie）
    wins_pub = [RelayWin(r['中继架次编号'], float(r['悬停经度（°）']), float(r['悬停纬度（°）']), float(r['悬停海拔（m）']),
                         float(r['建链完成时刻（s）']), float(r['服务结束时刻（s）'])) for r in rs]
    evs_pub = []
    for s_, ev in evs:
        r = so[s_]
        boxes = [x.strip() for x in r['货箱编号列表'].split(',') if x.strip()]
        evs_pub.append((s_, eval_sortie(r['机型编号'], r['访问服务区顺序'], boxes, start=float(r['开始时刻（s）']))))
    Cp = Cands(wins_pub, names)
    Lp = layer1_run(Cp, evs_pub, GRID, MIN_DT)
    dur_p = Lp['B'] - Lp['A']
    ok_p = float(dur_p[Lp['best'] >= 0].sum()) + sum(lf[2] - lf[1] for lf in Lp['leaves'] if lf[3] == 'ok')
    jm = int(np.argmin(Lp['best']))
    php = Lp['PH']
    pub_chk = {
        '对象': '中继悬停坐标、建链完成、服务结束取 relay_sorties.csv 的发布值；运输架次按 sorties.csv 的发布开始时刻用题设物理重建航迹',
        '区间数': len(Lp['I']), '需保障时长_s': round(float(dur_p.sum()), 4),
        '第0级已证区间数': int((Lp['best'] >= 0).sum()), '需二分区间数': int((Lp['best'] < 0).sum()),
        '已证时长_s': round(ok_p, 6), '已证占比_pct': round(100 * ok_p / float(dur_p.sum()), 6),
        '未证叶数': sum(1 for lf in Lp['leaves'] if lf[3] == 'und'),
        '反例叶数': sum(1 for lf in Lp['leaves'] if lf[3] == 'cex'),
        '未证与反例的叶': [[php[Lp['I'][lf[0]]].sid, php[Lp['I'][lf[0]]].stage, round(lf[1], 6), round(lf[2], 6),
                       {'und': '未证', 'cex': '反例'}[lf[3]], lf[4], fmt(lf[5])] for lf in Lp['leaves'] if lf[3] != 'ok'],
        '最小保守余量_dB': fmt(Lp['best'].min()), '最小保守余量原值_dB': float(Lp['best'].min()),
        '最小保守余量位置': [php[Lp['I'][jm]].sid, php[Lp['I'][jm]].stage, round(float(Lp['A'][jm]), 4),
                     round(float(Lp['B'][jm]), 4), Cp.names[str(Lp['bestk'][jm])]],
        '整格时刻最小精确余量_dB': fmt(min(Lp['EA'].min(), Lp['EB'].min())),
        '运输开始时刻_发布值减原值_最大绝对值_s': round(max(abs(e1.start - e0.start) for (_, e0), (_, e1) in zip(evs, evs_pub)), 6),
        '建链完成_发布值减原值_s': {Cp.names[w.rid]: round(w1.ready - w.ready, 6) for w, w1 in zip(wins, wins_pub)},
        '服务结束_发布值减原值_s': {Cp.names[w.rid]: round(w1.end - w.end, 6) for w, w1 in zip(wins, wins_pub)},
        '回传余量_dB': {Cp.names[k]: round(v, 4) for k, v in Cp.bh.items()},
    }
    log('发布值复算：', {k: v for k, v in pub_chk.items() if k != '对象'})
    # 遮挡变化：某候选在区间两端的精确遮挡状态不同（b = (L − F − m)/L_obs）
    occ = np.zeros(n1, bool)
    for k in keys_all:
        M_, EA_, EB_, liveI = T[k]
        Q, L = C.C[k][0], C.C[k][1]
        idx = np.nonzero(liveI & ~stat)[0]
        if len(idx):
            bA = np.rint((L - fspl(dist3_arr(P0[idx], Q)) - EA_[idx]) / L_OBS).astype(int)
            bB = np.rint((L - fspl(dist3_arr(P1[idx], Q)) - EB_[idx]) / L_OBS).astype(int)
            occ[idx[bA != bB]] = True

    # ---------------------------------------------------------------- 第二层：发布记录的保障方式
    PHG, perg = [], {}
    for s, (a, b) in per.items():
        g = with_ground(PH[a:b])
        perg[s] = (len(PHG), len(PHG) + len(g))
        PHG += g
    RI, I2, A2, B2 = [], [], [], []
    for ri, ((s, st, t0p, t1p, md, rid), trow) in enumerate(zip(pub, tl_rows)):
        ga, gb = perg[s]
        bnds = sorted({x for p in PHG[ga:gb] for x in (p.t0, p.t1) if math.isfinite(x)} | set(relay_cuts)
                      | {trow[6], trow[7]})                  # 内部原值记录的起止也作切点，舍入缝的叶不跨界
        pts = cut_points(t0p, t1p, bnds, GRID)
        for a, b in zip(pts[:-1], pts[1:]):
            tm = 0.5 * (a + b)
            i = next(i for i in range(ga, gb) if PHG[i].t0 - 1e-12 <= tm <= PHG[i].t1 + 1e-12)
            RI.append(ri)
            I2.append(i)
            A2.append(a)
            B2.append(b)
    RI, I2, A2, B2 = np.array(RI, int), np.array(I2, int), np.array(A2), np.array(B2)
    n2 = len(RI)
    Q0, Q1, stat2 = positions(PHG, I2, A2, B2)
    rkey = np.array(['D' if md == '直连' else rid for s, st, t0p, t1p, md, rid in pub])
    M2 = np.full(n2, -INF)
    for k in keys_all:
        want = rkey[RI] == k
        if want.any():
            M_, EA_, EB_, liveI = cand_margins(C, k, Q0, Q1, stat2, A2, B2, want)
            M2[want] = M_[want]
    log(f'第二层：记录 {len(pub)}，区间 {n2}，第 0 级已证 {int((M2 >= 0).sum())}')
    leaves2 = []
    for j in np.nonzero(M2 < 0)[0]:
        ri = RI[j]
        leaves2 += [(int(j), int(ri)) + lf for lf in refine(C, [str(rkey[ri])], PHG[I2[j]], A2[j], B2[j], MIN_DT)]
    rec = []
    for ri, ((s, st, t0p, t1p, md, rid), trow) in enumerate(zip(pub, tl_rows)):
        t0i, t1i = trow[6], trow[7]
        js = np.nonzero(RI == ri)[0]
        lv = [lf for lf in leaves2 if lf[1] == ri]
        z = dict(ok=float(np.sum((B2 - A2)[js][M2[js] >= 0])), und=0.0, cex=0.0, und_in=0.0, cex_in=0.0, n_und_in=0,
                 n_cex_in=0, n_und_out=0, n_cex_out=0, cex_t='')
        ms = list(M2[js][M2[js] >= 0])
        inn = js[(A2[js] >= t0i - 1e-12) & (B2[js] <= t1i + 1e-12)]
        ms_in = list(M2[inn][M2[inn] >= 0])              # 第 0 级已证的；二分后已证的叶在下面补
        for j, _, a, b, lst, d, m in lv:
            ov = min(b, t1i) - max(a, t0i)
            inside = ov > 0 or (a == b and t0i <= a <= t1i)
            if lst == 'ok':
                z['ok'] += b - a
                ms.append(m)
                if a >= t0i - 1e-12 and b <= t1i + 1e-12:
                    ms_in.append(m)
            else:
                z[lst] += b - a
                z[lst + '_in'] += max(ov, 0.0)
                z[f'n_{lst}_' + ('in' if inside else 'out')] += 1
                if lst == 'cex' and not z['cex_t']:
                    z['cex_t'] = d
        rec.append(dict(ri=ri, s=s, st=st, t0p=t0p, t1p=t1p, md=md, key=str(rkey[ri]), t0i=t0i, t1i=t1i, n=len(js),
                        mmin=min(ms) if ms else INF, mmin_in=min(ms_in) if ms_in else INF, **z))
    T2 = sum(r['t1p'] - r['t0p'] for r in rec)
    proven2 = sum(r['ok'] for r in rec)
    log(f'第二层二分后：已证 {proven2:.6f}/{T2:.6f} s；'
        f"内部区间内反例叶 {sum(r['n_cex_in'] for r in rec)}、未证叶 {sum(r['n_und_in'] for r in rec)}；"
        f"舍入缝反例叶 {sum(r['n_cex_out'] for r in rec)}、未证叶 {sum(r['n_und_out'] for r in rec)}")

    # ---------------------------------------------------------------- 重点时刻（第一层区间）
    sid_of = np.array([PH[i].sid for i in I])
    stage_of = np.array([PH[i].stage for i in I])
    leaf_by = {}
    for lf in leaves1:
        leaf_by.setdefault(lf[0], []).append(lf)

    def near(t, s=None):
        js = np.nonzero((np.abs(A - t) < 1e-7) | (np.abs(B - t) < 1e-7) | ((A < t) & (t < B)))[0]
        return [int(j) for j in js if s is None or sid_of[j] == s]

    def fres(js):
        lv = [lf for j in js for lf in leaf_by.get(j, [])]
        return (len(js), int(p0[js].sum()) if js else 0, sum(1 for lf in lv if lf[3] == 'und'),
                sum(1 for lf in lv if lf[3] == 'cex'), float(np.min(best[js])) if js else INF)

    focus = []
    for w in wins:
        for cat, t in (('建链完成', w.ready), ('服务结束', w.end)):
            focus.append((cat, C.names[w.rid], w.rid, t, '') + fres(near(t)))
    for s, (a, b) in per.items():
        for p, q in zip(PH[a:b], PH[a + 1:b]):
            focus.append(('阶段切换', s, f'{p.stage}→{q.stage}', p.t1, '') + fres(near(p.t1, s)))
    for s, tl in tls.items():
        for x, y in zip(tl.segments, tl.segments[1:]):
            if (x[3], x[4]) != (y[3], y[4]):
                gx = '中断' if x[3] == '中断' else C.names['D' if x[3] == '直连' else x[4]]
                gy = '中断' if y[3] == '中断' else C.names['D' if y[3] == '直连' else y[4]]
                focus.append(('保障方式切换', s, f'{x[2]}：{gx}→{gy}', x[1], '') + fres(near(x[1], s)))
    for j in np.nonzero(occ)[0]:
        focus.append(('遮挡变化', str(sid_of[j]), str(stage_of[j]), float(A[j]), f'{A[j]:.4f}–{B[j]:.4f}') + fres([int(j)]))
    for i, ph in enumerate(PH):
        if ph.kind == '交接':
            js = [int(j) for j in np.nonzero(I == i)[0]]
            focus.append(('交接悬停', ph.sid, ph.stage, 0.5 * (ph.t0 + ph.t1), f'{ph.t0:.4f}–{ph.t1:.4f}') + fres(js))

    # ---------------------------------------------------------------- 输出
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by = []
    for s, (a, b) in per.items():
        js = np.nonzero((I >= a) & (I < b))[0]
        lv = [lf for j in js for lf in leaf_by.get(int(j), [])]
        by.append([s, len(js), f'{dur[js].sum():.4f}', int(p0[js].sum()), int((~p0[js]).sum()),
                   sum(1 for lf in lv if lf[3] == 'und'), f"{sum(lf[2] - lf[1] for lf in lv if lf[3] == 'und'):.6f}",
                   sum(1 for lf in lv if lf[3] == 'cex'), fmt(best[js].min())])
    wcsv(out / 'by_sortie.csv', ['运输架次编号', '区间数', '需保障时长_s', '第0级已证', '需二分', '未证叶数', '未证时长_s', '反例叶数',
                                 '最小保守余量_dB'], by)
    wcsv(out / 'layer2_records.csv',
         ['运输架次编号', '通信阶段', '开始时刻（s）', '结束时刻（s）', '保障方式', '所记保障方式', '内部开始_s', '内部结束_s', '区间数',
          '已证_s', '未证_s', '反例_s', '内部区间内未证_s', '内部区间内反例_s', '反例时刻_s', '最小保守余量_dB'],
         [[r['s'], r['st'], r['t0p'], r['t1p'], r['md'], C.names[r['key']], f"{r['t0i']:.6f}", f"{r['t1i']:.6f}", r['n'],
           f"{r['ok']:.6f}", f"{r['und']:.6f}", f"{r['cex']:.6f}", f"{r['und_in']:.6f}", f"{r['cex_in']:.6f}", r['cex_t'],
           fmt(r['mmin'])] for r in rec])
    un = [['第一层', sid_of[j], stage_of[j], f'{a:.6f}', f'{b:.6f}', {'und': '未证', 'cex': '反例'}[st], d, fmt(m)]
          for j, a, b, st, d, m in und1 + cex1]
    for j, ri, a, b, lst, d, m in leaves2:
        if lst != 'ok':
            r = rec[ri]
            ins = min(b, r['t1i']) - max(a, r['t0i']) > 0 or (a == b and r['t0i'] <= a <= r['t1i'])
            un.append(['第二层', r['s'], r['st'], f'{a:.6f}', f'{b:.6f}',
                       {'und': '未证', 'cex': '反例'}[lst] + ('' if ins else '（舍入缝）'),
                       f"{C.names[r['key']]}；记录 [{r['t0p']}, {r['t1p']}]，内部 [{r['t0i']:.4f}, {r['t1i']:.4f}]；{d}", fmt(m)])
    wcsv(out / 'unproven.csv', ['层', '运输架次编号', '通信阶段', '区间起_s', '区间止_s', '状态', '说明', '保守余量_dB'], un)
    wcsv(out / 'focus.csv', ['类别', '对象', '说明', '时刻_s', '范围', '相邻区间数', '第0级已证', '未证叶', '反例叶', '最小保守余量_dB'],
         [[c, o, d, f'{t:.4f}', rg, n, k0, u, x, fmt(m)] for c, o, d, t, rg, n, k0, u, x, m in focus])
    cats = {}
    for c, o, d, t, rg, n, k0, u, x, m in focus:
        z = cats.setdefault(c, dict(时刻数=0, 相邻区间数=0, 第0级已证=0, 未证叶=0, 反例叶=0, 最小保守余量_dB=INF))
        z['时刻数'] += 1
        z['相邻区间数'] += n
        z['第0级已证'] += k0
        z['未证叶'] += u
        z['反例叶'] += x
        z['最小保守余量_dB'] = min(z['最小保守余量_dB'], m)
    for z in cats.values():
        z['最小保守余量_dB'] = fmt(z['最小保守余量_dB'])
    jmin = int(np.argmin(best))
    r2min = min(rec, key=lambda r: r['mmin'])
    r2in = min(rec, key=lambda r: r['mmin_in'])
    slv = [lf for lf in leaves2 if lf[4] != 'ok'                       # 舍入缝：落在内部原值区间之外
           and not min(lf[3], rec[lf[1]]['t1i']) - max(lf[2], rec[lf[1]]['t0i']) > 0]
    # 舍入缝内所记保障方式不可用的时长：在反例叶内按 10 µs 取点计数（叶长只是上界）
    DT_S = 1e-5
    slv_un = []
    for lf in slv:
        j, ri, a, b = lf[0], lf[1], lf[2], lf[3]
        ts = a + DT_S * (np.arange(max(1, int(round((b - a) / DT_S)))) + 0.5)
        slv_un.append(DT_S * sum(1 for t in ts if C.exact(rec[ri]['key'], PHG[I2[j]], t) < 0))
    n_cex_in2 = sum(r['n_cex_in'] for r in rec)
    n_und_in2 = sum(r['n_und_in'] for r in rec)
    summ = {
        '说明': '问题三主方案连续时间通信的保守区间判定；判定方法见 02_代码/sensitivity/q3_interval/ivcore.py',
        '生成时间': time.strftime('%Y-%m-%d %H:%M:%S'),
        '输入SHA256': {'q3/solution.json': sha256(f_sol), 'q3/comm_phases.csv': sha256(f_cp),
                     'q3/relay_sorties.csv': sha256(f_rs), 'q3/sorties.csv': sha256(f_so)},
        '参数': {'区间长度_s': GRID, '二分下限_s': MIN_DT, '利普希茨常数取值': LAM, '研究区利普希茨上界': round(lam_bd, 6),
               '闭像元容差_像元': 1e-9, '运输架次': sorted(only) if only else '全部'},
        '内部计划与发布表': chk,
        '回传余量_dB': {C.names[k]: round(v, 4) for k, v in C.bh.items()},
        '第一层_无中断': {
            '区间数': n1, '需保障时长_s': round(T1, 4), '第0级已证区间数': int(p0.sum()), '需二分区间数': int((~p0).sum()),
            '已证时长_s': round(proven1, 6), '已证占比_pct': round(100 * proven1 / T1, 6),
            '未证叶数': len(und1), '未证时长_s': round(und1_s, 6), '反例叶数': len(cex1),
            '整格时刻无可用通路数': int(np.sum(EA < 0) + np.sum(EB < 0)),
            '最小保守余量_dB': fmt(best.min()),
            '最小保守余量原值_dB': float(best.min()),
            '最小保守余量位置': [str(sid_of[jmin]), str(stage_of[jmin]), round(float(A[jmin]), 4), round(float(B[jmin]), 4),
                         C.names[str(bestk[jmin])]],
            '整格时刻最小精确余量_dB': fmt(min(EA.min(), EB.min())),
            '整格时刻最小精确余量原值_dB': float(min(EA.min(), EB.min())),
            '遮挡变化区间数': int(occ.sum()),
        },
        '第一层_发布值复算': pub_chk,
        '第二层_所记保障方式': {
            '记录条数': len(pub), '区间数': n2, '记录时长_s': round(T2, 4), '已证时长_s': round(proven2, 6),
            '已证占比_pct': round(100 * proven2 / T2, 6) if T2 > 0 else None,
            '全程已证记录数': sum(1 for r in rec if r['und'] == 0 and r['cex'] == 0),
            '内部区间内反例叶数': n_cex_in2, '内部区间内未证叶数': n_und_in2,
            '内部区间内未证时长_s': round(sum(r['und_in'] for r in rec), 6),
            '舍入缝反例叶数': sum(r['n_cex_out'] for r in rec), '舍入缝未证叶数': sum(r['n_und_out'] for r in rec),
            '舍入缝反例叶总长_s': round(sum(r['cex'] - r['cex_in'] for r in rec), 6),
            '舍入缝内不可用时长_s（10 µs 取点）': round(sum(slv_un), 6),
            '最小保守余量_dB（含舍入缝）': fmt(r2min['mmin']),
            '最小保守余量所在记录（含舍入缝）': [r2min['s'], r2min['st'], r2min['t0p'], r2min['t1p'], C.names[r2min['key']]],
            '内部区间内最小保守余量_dB': fmt(r2in['mmin_in']),
            '内部区间内最小保守余量原值_dB': float(r2in['mmin_in']),
            '内部区间内最小保守余量所在记录': [r2in['s'], r2in['st'], r2in['t0p'], r2in['t1p'], C.names[r2in['key']]],
            '二分后证毕的区间': [[rec[int(ri)]['s'], rec[int(ri)]['st'], round(float(A2[j]), 6), round(float(B2[j]), 6),
                          C.names[rec[int(ri)]['key']], fmt(float(M2[j])),
                          sum(1 for lf in leaves2 if lf[0] == j), fmt(min(lf[6] for lf in leaves2 if lf[0] == j))]
                         for j, ri in zip(np.nonzero(M2 < 0)[0], RI[M2 < 0])
                         if all(lf[4] == 'ok' for lf in leaves2 if lf[0] == j)],
            '舍入缝明细': [[rec[lf[1]]['s'], rec[lf[1]]['st'], rec[lf[1]]['t0p'], rec[lf[1]]['t1p'], C.names[rec[lf[1]]['key']],
                       round(rec[lf[1]]['t0i'], 6), round(rec[lf[1]]['t1i'], 6), round(lf[2], 6), round(lf[3], 6),
                       {'und': '未证', 'cex': '反例'}[lf[4]], round(u, 6)] for lf, u in zip(slv, slv_un)],
        },
        '重点时刻': cats,
    }
    summ['键'] = {
        'q3.iv.n': f'{n1}',
        'q3.iv.T': rnd(T1, 1),
        'q3.iv.cov_pct': rnd(100 * proven1 / T1, 4),
        'q3.iv.n_und': f'{len(und1)}',
        'q3.iv.und_s': rnd(und1_s, 3),
        'q3.iv.n_cex': f'{len(cex1)}',
        'q3.iv.m_min': rnd(best.min(), 4),
        'q3.iv.l2.n_rec': f'{len(pub)}',
        'q3.iv.l2.n_cex_in': f'{n_cex_in2}',
        'q3.iv.l2.n_und_in': f'{n_und_in2}',
        'q3.iv.l2.n_ok': f"{sum(1 for r in rec if r['und'] == 0 and r['cex'] == 0)}",
        'q3.iv.l2.n_sliver': f'{len(slv)}',
        'q3.iv.l2.sliver_ms': rnd(1000 * sum(slv_un), 1),
        'q3.iv.l2.m_min_in': rnd(r2in['mmin_in'], 4),
        'q3.iv.m_grid': rnd(min(EA.min(), EB.min()), 4),
        'q3.iv.pub.m_min': rnd(Lp['best'].min(), 4),
        'q3.iv.pub.n': f"{len(Lp['I'])}",
        'q3.iv.pub.n_und': f"{pub_chk['未证叶数']}",
        'q3.iv.pub.n_cex': f"{pub_chk['反例叶数']}",
        'q3.iv.n_occ': f'{int(occ.sum())}',
        'q3.iv.n_hover': f"{cats['交接悬停']['时刻数']}",
        'q3.iv.grid': f'{GRID:g}',
        'q3.iv.min_dt_ms': f'{MIN_DT * 1000:g}',
    }
    (out / 'interval_check.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding='utf-8')
    log('完成')
    print(json.dumps({k: v for k, v in summ.items() if k != '输入SHA256'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
