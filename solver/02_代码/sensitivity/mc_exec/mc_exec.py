# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""执行偏差下的蒙特卡洛评价（只读补充分析）：固定问题二、问题三冻结方案的架次、顺序与所用无人机和电池，
给飞行速度、能耗、充电时长加随机偏差，只按原规则重排时刻，统计时效、返航余量与（问题三）通信中断。
规则在计算前写定；本评价只作验证，不改动冻结方案。
  规则 1  扰动：每个运输架次独立抽取乘性因子 U[1-eps, 1+eps]，eps ∈ {5%, 10%}。四组：
          speed  只扰动飞行速度（各航段爬升、巡航、下降时间 ÷ f_v；准备、装载、交接不变；能耗与速度无关，不变）；
          energy 只扰动能耗（E' = f_e·E；返航 SOC = 1 - E'/E_use，充电时长按两段式充电公式由该 SOC 算出）；
          charge 只扰动充电时长（t_chg' = f_c·t_chg(SOC)）；
          all    三者同时（三个因子独立）。
          种子 s = 0..999：U = default_rng(s).random((3, N))，第 0/1/2 行给速度/能耗/充电，第 j 列为 solution.json
          中第 j 个运输架次（A、B、C 列表依次拼接）；因子 = 1 + eps(2U - 1)；四组两档共用同一 U（公共随机数）。
          中继计划固定为冻结方案（服务时段不变），中继架次不扰动。
  规则 2  只重排时刻：固定架次集合、列表顺序与各架次的无人机/电池（冻结解码的结果）；
          S0 = ceil0.1(max(无人机空闲, 电池充满))，无人机 [S, R)、电池 [S, R + t_chg)（左闭右开，充满才能再用）；
          问题二 S = S0；问题三 S = 不早于 S0 的最早通信可行时刻（冻结的通信感知解码规则 q3.joint.Q3Problem.earliest，
          需中继分段按扰动后的飞行时间换算），无可行时刻则 S = S0（冻结解码器同样取 S0 并记罚），中断计入统计。
  规则 3  统计：硬时限按时率（31 箱；另报按 80 箱计的比例）、任一违反、F2、全部完成时刻、跌破返航余量
          （E' > (1-rho)E_use + 1e-9，与 common.sortie / 校验程序相同）的架次占比；问题三另用
          common.commcheck.comm_timeline 计中断秒数（与冻结 metrics.json 的"通信中断总时长_s"同一函数）。
  规则 4  汇总：中位数、5% / 95% 分位数（numpy.percentile 线性插值）、均值；各项违反与任一违反的概率。
物理量与判定只调用程序目录下的 common 与冻结解码代码（q2.core、q3.joint、q3.commprof、q3.postproc），不另写公式。
速度扰动下的通信时间轴：在本进程内对 common.commcheck._stage_samples 做运行时替换（只对带 fv 属性的架次对象生效，
把航迹采样点的时间偏移 ÷ fv），不修改程序目录中任何已有文件。

目录：本文件位于 <程序目录>/sensitivity/mc_exec/（开发布局中程序目录为 02_代码，提交包中为 程序/02_代码）。
  输入数据一律读程序目录上一级（开发布局为项目根，提交包为 程序/）下的 03_结果/q2、03_结果/q3（提交包中由
  run_all.py --quick 重建）。冻结记录 FROZEN.json 按两种布局查找：先找 03_结果/q2、03_结果/q3 下的，找不到再
  只读地找提交包中与 程序/ 同级的 支撑材料/q2、支撑材料/q3 下的，两处都没有才报错。
用法：python <程序目录>/sensitivity/mc_exec/mc_exec.py            （任意工作目录；单进程；重复运行结果逐字节相同）
      python <程序目录>/sensitivity/mc_exec/mc_exec.py --check    （只做复现核对，不写文件）
      python <程序目录>/sensitivity/mc_exec/mc_exec.py --dry 20   （每种设定只跑前 20 个种子，不写文件，用于计时）
      python <程序目录>/sensitivity/mc_exec/mc_exec.py --out 目录  （写到指定目录，供重复运行后逐字节比对）
      python <程序目录>/sensitivity/mc_exec/mc_exec.py --overlap 18  （变体：问题三各中继服务时段两端各延长 18 s，
            运输方案不变；只跑问题三，缺省写到 03_结果/sensitivity/mc_exec_overlap18/。只加宽通信判定用的服务时段，
            中继的飞行时刻、能耗与联合完成时刻不重算，故只引中断各项；首架中继 18.5 s 起飞，提前 30 s 不可行）
输入（只读）：03_结果/q2/{solution.json, sorties.csv, metrics.json}；
            03_结果/q3/{solution.json, sorties.csv, relay_sorties.csv, deliveries.csv, metrics.json}；
            q2、q3 的 FROZEN.json（位置见上）。SHA-256 只核对 run_all.py --quick 能逐字节重现、且 FROZEN.json
            有记录的文件（q2 的 sorties.csv；q3 的 solution.json、sorties.csv、relay_sorties.csv、deliveries.csv）；
            metrics.json 每次重建的生成时间不同，不核对哈希，其数值由复现核对逐项比较。
输出：03_结果/sensitivity/mc_exec/{q2,q3}_{speed,energy,charge,all}_eps{05,10}.csv（每行一次抽样）
      与 summary.json（可用 --out 改写到别处）
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                          # 数值库单线程：必须在 import numpy 之前
os.environ.setdefault("NUMBA_NUM_THREADS", "1")   # common 的 numba 并行函数也只用 1 个线程（机器满负荷时反而更快）

import sys  # noqa: E402

sys.dont_write_bytecode = True                    # 不写 .pyc（common 与本目录）

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[2]        # 程序目录（开发布局为 02_代码，提交包为 程序/02_代码）
ROOT = CODE.parent                                # 程序目录的上一级（开发布局为项目根，提交包为 程序/），其下为 03_结果
sys.path.insert(0, str(CODE))

import numpy as np  # noqa: E402

from common import commcheck as cc  # noqa: E402
from common import scenario as sc  # noqa: E402
from common.charge import t_chg  # noqa: E402
from common.commcheck import RelayWin, comm_timeline  # noqa: E402
from common.energy import leg_phase_times  # noqa: E402
from common.metrics import delivery_metrics  # noqa: E402
from common.sortie import TOL_E, _leg_consts, eval_sortie  # noqa: E402

from q2.core import TYPES, Sortie, ceil01, decode_type  # noqa: E402
from q3.batch_q3 import build  # noqa: E402
from q3.commprof import feasible_set, sortie_pieces  # noqa: E402
from q3.joint import Q3Problem  # noqa: E402
from q3.output_q3 import display_name, relay_table  # noqa: E402
from q3.postproc import best_compress  # noqa: E402

def frozen_json(q):
    """冻结记录：先找 03_结果/<q>/FROZEN.json，找不到再（只读地）找提交包中与 程序/ 同级的
    支撑材料/<q>/FROZEN.json，两处都没有才报错。"""
    cand = (ROOT / '03_结果' / q / 'FROZEN.json', ROOT.parent / '支撑材料' / q / 'FROZEN.json')
    for p in cand:
        if p.is_file():
            return p
    raise FileNotFoundError(f'找不到 {q}/FROZEN.json，已查：' + '；'.join(str(p) for p in cand))


Q2D, Q3D = ROOT / '03_结果' / 'q2', ROOT / '03_结果' / 'q3'   # 输入数据一律读 03_结果
OUT = ROOT / '03_结果' / 'sensitivity' / 'mc_exec'
EPS = (0.05, 0.10)
GROUPS = ('speed', 'energy', 'charge', 'all')
GROUP_ROWS = {'speed': (0,), 'energy': (1,), 'charge': (2,), 'all': (0, 1, 2)}
GROUP_CN = {'speed': '只扰动飞行速度', 'energy': '只扰动能耗', 'charge': '只扰动充电时长', 'all': '三者同时扰动'}
NSEED = 1000
PAPER = {'N″': '北站', 'E″': '东站', 'W″': '西站'}   # 结果文件中的站位显示名 → 论文站名
HARD_BOXES = [(b, bx.hard_dl) for b, bx in sc.BOXES.items() if math.isfinite(bx.hard_dl)]
N_HARD = len(HARD_BOXES)
N_BOX = len(sc.BOXES)
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def mem_mb():
    """本进程峰值工作集与峰值私有内存（MB），只用于日志；取不到时返回 None。"""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        k32 = ctypes.WinDLL('kernel32')
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return round(c.PeakWorkingSetSize / 2 ** 20), round(c.PeakPagefileUsage / 2 ** 20)
    except Exception:            # noqa: BLE001  非 Windows 或无权限：只影响日志
        pass
    return None


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def rcsv(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def rjson(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


# ============================================================================ 扰动后的时间换算（因子为 1 时与原函数逐位相等）
def times(p, fv):
    """架次时长与各站交付偏移（同 common.sortie.sortie_profile 的时间部分，航段飞行时间 ÷ fv）。"""
    T = sc.TYPES[p.g]
    t = T.prep + T.load * p.n
    offs = []
    prev = 'O01'
    for s in p.route:
        tl = _leg_consts(p.g, prev, s)[0]
        t += tl / fv + T.hb + T.hk * len(p.loads[s])
        offs.append(t)
        prev = s
    tl = _leg_consts(p.g, prev, 'O01')[0]
    return t + tl / fv, offs


def pieces(ss, p, fv, lt_cache):
    """需中继分段（同 q3.commprof.sortie_pieces，航段内时间 ÷ fv）；航段不可保障返回 None。"""
    g = p.g
    T = sc.TYPES[g]
    t = T.prep + T.load * p.n
    nodes = ['O01', *p.route, 'O01']
    out = []
    for k in range(len(nodes) - 1):
        a, b = nodes[k], nodes[k + 1]
        key = (g, a, b)
        v = lt_cache.get(key)
        if v is None:
            v = lt_cache[key] = ss.leg_times(g, a, b)
        lt, mh = v
        for ta, tb, m in lt:
            if m == 0:
                return None
            if not (m & 1):
                out.append((t + ta / fv, t + tb / fv, m))
        tu, tc, td = leg_phase_times(g, a, b)
        t += (tu + tc + td) / fv
        if b != 'O01':
            dt = T.hb + T.hk * len(p.loads[b])
            if mh == 0:
                return None
            if not (mh & 1):
                out.append((t, t + dt, mh))
            t += dt
    return out


def earliest(F, S0):
    """同 q3.joint.Q3Problem.earliest：可行集合 F 中不早于 S0 的最早 0.1 s 网格时刻；无则 None。"""
    if not F:
        return None
    for lo, hi in F:
        if hi < S0 - 1e-9:
            continue
        s = ceil01(max(lo, S0))
        if s <= hi + 1e-9:
            return s
    return None


class _Leg:
    __slots__ = ('frm', 'to', 't_dep')

    def __init__(self, frm, to, t_dep):
        self.frm, self.to, self.t_dep = frm, to, t_dep


class _Ev:
    """速度扰动下的架次时间线（只含 comm_timeline 用到的字段）；fv 为速度因子。"""
    __slots__ = ('g', 'legs', 'arrive', 'depart', 'ret', 'fv')


def scaled_ev(p, S, fv):
    """同 common.sortie.eval_sortie 的时间线（各航段爬升、巡航、下降时间 ÷ fv）。"""
    T = sc.TYPES[p.g]
    ev = _Ev()
    ev.g, ev.fv, ev.legs, ev.arrive, ev.depart = p.g, fv, [], {}, {}
    t = S + T.prep + T.load * p.n
    nodes = ['O01', *p.route, 'O01']
    for k in range(len(nodes) - 1):
        a, b = nodes[k], nodes[k + 1]
        tu, tc, td = leg_phase_times(p.g, a, b)
        ev.legs.append(_Leg(a, b, t))
        t = t + tu / fv + tc / fv + td / fv
        if b != 'O01':
            ev.arrive[b] = t
            t = t + T.hb + T.hk * len(p.loads[b])
            ev.depart[b] = t
    ev.ret = t
    return ev


_ORIG_STAGE = cc._stage_samples


def _stage_samples_fv(ev):
    """common.commcheck._stage_samples 的包装：带 fv 属性的架次把航迹采样点时间偏移 ÷ fv，其余照原函数。"""
    fv = getattr(ev, 'fv', None)
    if fv is None:
        return _ORIG_STAGE(ev)
    out = []
    for le in ev.legs:
        tr = cc.leg_track(le.frm, le.to)
        off = tr.offsets(ev.g) / fv + le.t_dep
        P = tr.P
        for ph, name in ((0, '爬升'), (1, '巡航'), (2, '下降')):
            m = tr.phase == ph
            out.append((f'{le.frm}-{le.to}{name}', off[m], P[m]))
        if le.to != 'O01':
            n = sc.NODES[le.to]
            pp = np.array([[n.lon, n.lat, n.z_op], [n.lon, n.lat, n.z_op]])
            out.append((f'{le.to}交接', np.array([ev.arrive[le.to], ev.depart[le.to]]), pp))
    return out


cc._stage_samples = _stage_samples_fv            # 运行时替换（只在本进程内）


# ============================================================================ 冻结方案
class Item:
    __slots__ = ('j', 'g', 'p', 'iu', 'ib', 'S', 'uav', 'bat', 'sid', 'cap')

    def __init__(self, j, g, p, iu, ib, S):
        T = sc.TYPES[g]
        self.j, self.g, self.p, self.iu, self.ib, self.S = j, g, p, iu, ib, S
        self.uav, self.bat = T.uavs[iu], T.bats[ib]
        self.cap = T.cap
        self.sid = ''


class Plan:
    """冻结方案：架次（含所用无人机/电池）、按机型的列表顺序；问题三另有站址集、压缩后的中继计划与服务窗。"""

    def __init__(self, q, seqs, prob=None):
        self.q = q
        self.prob = prob
        self.items, self.idx = [], {g: [] for g in TYPES}
        for g in TYPES:
            seq = seqs.get(g, [])
            tp = prob.decode_type(g, seq) if prob is not None else decode_type(g, seq)
            for p, (S, iu, ib) in zip(seq, tp.starts):
                it = Item(len(self.items), g, p, iu, ib, S)
                self.idx[g].append(it.j)
                self.items.append(it)
        # 冻结编号：按 (开始时刻, 无人机编号) 排序（同 q2.core.decode 与 q2.output.sortie_ids）
        pre = 'Q2-T' if q == 'q2' else 'Q3-T'
        for k, it in enumerate(sorted(self.items, key=lambda x: (x.S, x.uav))):
            it.sid = f'{pre}{k + 1:03d}'
        self.N = len(self.items)
        self.ss = prob.ss if prob is not None else None
        self._lt, self._F1, self._gap1 = {}, {}, {}
        self.wins, self.relay_ret, self.relay_rows = [], None, []
        if prob is not None:
            rel = relay_table(prob.ss, prob.plan)
            self.wins = [RelayWin(rid, ev.path.lon, ev.path.lat, ev.path.z_h, ev.ready, ev.serve_end)
                         for rid, rs, ev, pk in rel]
            self.relay_ret = max(ev.ret for _, _, ev, _ in rel)
            self.relay_rows = [(rid, rs.rid, pk, prob.ss.st[rs.st].name, ev.start, ev.ready, ev.serve_end, ev.ret)
                               for rid, rs, ev, pk in rel]
            self.nbits = len(prob.ss.st)
            self.st_name = [PAPER.get(display_name(s.name), display_name(s.name)) for s in prob.ss.st]
            self.fly = 0.0                        # 冻结时刻表下运输架次起飞到返回的时长之和（中断占比的分母）
            for it in self.items:
                ev = eval_sortie(it.p.g, it.p.route, it.p.loads, start=it.S)
                self.fly += ev.ret - ev.takeoff

    # ---- 问题三：可行开始时刻集合与中断秒数
    def fset(self, it, fv):
        if fv == 1.0:
            F = self._F1.get(it.j)
            if F is None:
                pcs = pieces(self.ss, it.p, 1.0, self._lt)
                F = self._F1[it.j] = (feasible_set(pcs, self.prob.windows, self.nbits) if pcs is not None else [])
            return F
        pcs = pieces(self.ss, it.p, fv, self._lt)
        return feasible_set(pcs, self.prob.windows, self.nbits) if pcs is not None else []

    def gap(self, it, S, fv):
        if fv == 1.0:
            key = (it.j, S)
            v = self._gap1.get(key)
            if v is None:
                p = it.p
                v = self._gap1[key] = comm_timeline(eval_sortie(p.g, p.route, p.loads, start=S), self.wins).gap
            return v
        return comm_timeline(scaled_ev(it.p, S, fv), self.wins).gap

    def stations_needed(self, it):
        """该架次需中继的分段可由哪些站保障（论文站名，按掩码位）。"""
        pcs = pieces(self.ss, it.p, 1.0, self._lt) or []
        bits = 0
        for _, _, m in pcs:
            bits |= m
        return [self.st_name[k] for k in range(self.nbits) if bits >> (k + 1) & 1]


def load_seqs(js):
    sol = js['sol'] if 'sol' in js else js
    return {g: [Sortie(p[0], tuple(p[1]), {s: tuple(v) for s, v in p[2].items()}) for p in lst]
            for g, lst in sol.items()}


def load_q2():
    return Plan('q2', load_seqs(rjson(Q2D / 'solution.json')))


def load_q3():
    """按 q3.run_q3.finalize 的流程重建冻结的中继计划：build → 解码 → best_compress → 用压缩后的计划再解码。"""
    js = rjson(Q3D / 'solution.json')
    ss, plan = build(tuple(js['spec']))
    seqs = load_seqs(js)
    prob = Q3Problem(ss, plan)
    sch = prob.decode(seqs)
    plan2 = best_compress(prob, sch, max(pl.R for pl in sch.placed))
    prob2 = Q3Problem(ss, plan2)
    sch2 = prob2.decode(seqs)
    same = [round(p.S, 3) for p in sch.placed] == [round(p.S, 3) for p in sch2.placed]
    P = Plan('q3', seqs, prob2)
    P.compress_same = same
    P.pen = sch2.pen
    return P


# ============================================================================ 重排与统计
def evaluate(P, fv, fe, fc, want_gap=True):
    """fv/fe/fc：长度 N 的因子（按 P.items 顺序）。返回一次抽样的统计量与逐架次结果。"""
    N = P.N
    S, R, E, soc, S0 = [0.0] * N, [0.0] * N, [0.0] * N, [0.0] * N, [0.0] * N
    offs_all = [None] * N
    fb = [False] * N
    for g in TYPES:
        T = sc.TYPES[g]
        uf = [0.0] * len(T.uavs)
        br = [0.0] * len(T.bats)
        for j in P.idx[g]:
            it = P.items[j]
            p = it.p
            a, b = uf[it.iu], br[it.ib]
            s0 = ceil01(a if a > b else b)
            dur, offs = times(p, fv[j])
            s = s0
            if P.prob is not None:
                e = earliest(P.fset(it, fv[j]), s0)
                if e is None:
                    fb[j] = True
                else:
                    s = e
            Ej = p.E * fe[j]
            sj = 1.0 - Ej / T.E
            chg = t_chg(min(max(sj, 0.0), 1.0), T.T_full) * fc[j]
            r = s + dur
            uf[it.iu] = r
            br[it.ib] = r + chg
            S[j], R[j], E[j], soc[j], S0[j], offs_all[j] = s, r, Ej, sj, s0, offs
    deliver = {}
    for j in sorted(range(N), key=lambda k: (S[k], P.items[k].uav)):     # 同 q2.core.decode 的交付字典顺序
        p = P.items[j].p
        for k, st in enumerate(p.route):
            C = S[j] + offs_all[j][k]
            for bx in p.loads[st]:
                deliver[bx] = C
    dm = delivery_metrics(deliver)
    viol = [b for b, _, _ in dm['hard_violations']]
    over = [j for j in range(N) if E[j] > P.items[j].cap + TOL_E]
    cmax_t = max(R)
    res = {
        'S': S, 'R': R, 'E': E, 'soc': soc, 'S0': S0, 'fb': fb, 'deliver': deliver,
        'F2': dm['F2'], 'F1': dm['F1'], 'ontime_due': dm['on_time_rate'], 'last': dm['last_delivery'],
        'viol': viol, 'n_viol': len(viol), 'hard_slack': min(h - deliver[b] for b, h in HARD_BOXES),
        'ontime_hard': (N_HARD - len(viol)) / N_HARD, 'ontime_all': (N_BOX - len(viol)) / N_BOX,
        'over': over, 'n_over': len(over), 'share_over': len(over) / N, 'min_soc': min(soc),
        'cmax_t': cmax_t, 'cmax': cmax_t if P.relay_ret is None else max(cmax_t, P.relay_ret),
        'wait': sum(S[j] - S0[j] for j in range(N)), 'n_fb': sum(fb),
    }
    if P.prob is not None and want_gap:
        gaps = [P.gap(P.items[j], S[j], fv[j]) for j in range(N)]
        res['gaps'] = gaps
        res['gap'] = sum(gaps)
        res['n_gap'] = sum(1 for x in gaps if x > 1e-9)
    return res


# ============================================================================ 复现核对
class Checker:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=''):
        self.items.append({'项目': name, '通过': bool(ok), '说明': detail})
        log(('通过 ' if ok else '不通过 ') + name + (f'：{detail}' if detail else ''))

    @property
    def ok(self):
        return all(x['通过'] for x in self.items)


def check_frozen_hash(ck, d, files):
    """只核对 run_all.py --quick 能逐字节重现的文件（metrics.json 重建时生成时间不同，不在此核对）。"""
    fp = frozen_json(d.name)
    rel = fp.relative_to(ROOT) if ROOT in fp.parents else Path('..') / fp.relative_to(ROOT.parent)
    log(f'{d.name} 冻结记录：{rel.as_posix()}')
    fz = rjson(fp).get('SHA256', {})
    for f in files:
        h = sha256(d / f)
        if f in fz:
            ck.add(f'{d.name}/{f} 的 SHA-256 与 FROZEN.json 一致', h == fz[f], h[:16])


def check_internal(ck, P):
    """因子为 1 时，本脚本的时间换算与原函数逐位相等。"""
    bad = []
    for it in P.items:
        dur, offs = times(it.p, 1.0)
        if dur != it.p.dur or list(offs) != list(it.p.offs):
            bad.append(it.sid)
    ck.add(f'{P.q} 时间换算（fv=1）与 q2.core 架次剖面逐位相等（{P.N} 个架次）', not bad, ','.join(bad))
    if P.prob is None:
        return
    bad_p, bad_t, bad_r = [], [], []
    for it in P.items:
        if pieces(P.ss, it.p, 1.0, P._lt) != sortie_pieces(P.ss, it.p):
            bad_p.append(it.sid)
        ev0 = eval_sortie(it.p.g, it.p.route, it.p.loads, start=it.S)
        ev1 = scaled_ev(it.p, it.S, 1.0)
        if ev1.ret != ev0.ret or ev1.arrive != ev0.arrive or ev1.depart != ev0.depart \
                or [le.t_dep for le in ev1.legs] != [le.t_dep for le in ev0.legs]:
            bad_r.append(it.sid)
        if comm_timeline(ev0, P.wins).segments != comm_timeline(ev1, P.wins).segments:
            bad_t.append(it.sid)
    ck.add('q3 需中继分段（fv=1）与 q3.commprof.sortie_pieces 逐位相等', not bad_p, ','.join(bad_p))
    ck.add('q3 架次时间线（fv=1）与 common.sortie.eval_sortie 逐位相等', not bad_r, ','.join(bad_r))
    ck.add('q3 通信时间轴（fv=1，经运行时替换的采样函数）与原函数逐段相等', not bad_t, ','.join(bad_t))
    # 速度扰动下两条时间换算路径（架次剖面、时间线）的一致性
    worst = 0.0
    for fv in (0.9, 0.95, 1.05, 1.1):
        for it in P.items:
            dur, offs = times(it.p, fv)
            ev = scaled_ev(it.p, 0.0, fv)
            worst = max(worst, abs(ev.ret - dur), *[abs(ev.depart[s] - o) for s, o in zip(it.p.route, offs)])
    ck.add('q3 速度扰动下架次剖面与时间线两种换算一致（≤1e-6 s）', worst <= 1e-6, f'最大差 {worst:.2e} s')


def check_repro(ck, P, d, prefix):
    """所有因子取 1 时与冻结结果文件逐项核对（容差为文件小数位数的半个单位）。"""
    ones = [1.0] * P.N
    res = evaluate(P, ones, ones, ones)
    # 与冻结解码的开始时刻逐位相等
    ck.add(f'{P.q} 重排开始时刻与冻结解码逐位相等', all(res['S'][it.j] == it.S for it in P.items))
    rows = rcsv(d / 'sorties.csv')
    by = {it.sid: it for it in P.items}
    bad = []
    for r in rows:
        it = by.get(r['架次编号'])
        if it is None:
            bad.append(f"{r['架次编号']} 缺失")
            continue
        j = it.j
        route = '-'.join(['O01', *it.p.route, 'O01'])
        dif = [(r['无人机编号'], it.uav), (r['电池编号'], it.bat), (r['访问服务区顺序'], route)]
        if any(a != b for a, b in dif):
            bad.append(f"{r['架次编号']} 资源或路线不符")
        for col, v, tol in (('开始时刻（s）', res['S'][j], 0.05), ('返回O01时刻（s）', res['R'][j], 0.05),
                            ('架次能耗（kWh）', res['E'][j], 5e-5)):
            if abs(float(r[col]) - v) > tol + 1e-9:
                bad.append(f"{r['架次编号']} {col} 表 {r[col]} 重排 {v:.4f}")
        chg = t_chg(min(max(res['soc'][j], 0.0), 1.0), sc.TYPES[it.g].T_full)
        if abs(float(r['电池充满时刻（s）']) - (res['R'][j] + chg)) > 0.05 + 1e-9:
            bad.append(f"{r['架次编号']} 电池充满时刻不符")
    ck.add(f'{P.q} 逐架次无人机、电池、路线、开始与返回时刻、能耗、电池充满时刻与 sorties.csv 一致'
           f'（{len(rows)} 行）', not bad and len(rows) == P.N, '; '.join(bad[:5]))
    m = rjson(d / 'metrics.json')
    cmp = [('F2_加权平均送达时刻_s', res['F2'], 5e-4), ('Cmax_s', res['cmax'], 0.05),
           ('最后交付时刻_s', res['last'], 0.05), ('总能耗_kWh' if P.q == 'q2' else '运输能耗_kWh', sum(res['E']), 5e-5)]
    if P.q == 'q3':
        cmp += [('运输Cmax_s', res['cmax_t'], 0.05), ('中继最晚返回_s', P.relay_ret, 0.05),
                ('通信中断总时长_s', res['gap'], 5e-4)]
    bad = [f'{k} 表 {m[k]} 重排 {v:.4f}' for k, v, tol in cmp if abs(float(m[k]) - v) > tol + 1e-9]
    ck.add(f'{P.q} F2、全部完成时刻、最后交付、能耗' + ('、运输最晚返回、中继最晚返回、中断秒数' if P.q == 'q3' else '')
           + ' 与 metrics.json 一致', not bad, '; '.join(bad))
    ck.add(f'{P.q} 无硬时限违反、无跌破返航余量的架次（与冻结结果相同）',
           res['n_viol'] == 0 and len(m['硬时限违约']) == 0 and res['n_over'] == 0,
           f"违反 {res['n_viol']} 箱，跌破 {res['n_over']} 架次，最低返航 SOC {100 * res['min_soc']:.2f}%")
    if P.q == 'q3':
        rr = rcsv(d / 'relay_sorties.csv')
        bad = []
        for r, (rid, uid, pk, st, s, ready, end, ret) in zip(rr, P.relay_rows):
            if r['中继架次编号'] != rid or r['中继无人机编号'] != uid or r['能源组件编号'] != pk or r['站名'] != st:
                bad.append(f'{rid} 编号或站名不符')
            for col, v in (('开始时刻（s）', s), ('建链完成时刻（s）', ready), ('服务结束时刻（s）', end),
                           ('返回O01时刻（s）', ret)):
                if abs(float(r[col]) - v) > 0.05 + 1e-9:
                    bad.append(f'{rid} {col} 表 {r[col]} 重建 {v:.3f}')
        ck.add(f'q3 重建的中继计划（{len(P.relay_rows)} 个架次的开始、建链完成、服务结束、返回时刻）与 relay_sorties.csv 一致',
               not bad and len(rr) == len(P.relay_rows), '; '.join(bad))
        ck.add('q3 服务时段压缩前后运输开始时刻不变、罚为 0（同 finalize 的断言）', P.compress_same and P.pen < 1e-6)
        ck.add('q3 无扰动时无通信等待、无找不到可行时刻的架次', res['wait'] == 0.0 and res['n_fb'] == 0,
               f"等待 {res['wait']:.1f} s，找不到 {res['n_fb']} 个")
    return res


# ============================================================================ 抽样与汇总
def factors(N, s):
    return np.random.default_rng(s).random((3, N))


def stats(x):
    a = np.asarray(x, dtype=float)
    p5, p50, p95 = np.percentile(a, [5, 50, 95])
    return {'中位数': float(p50), 'P5': float(p5), 'P95': float(p95), '均值': float(a.mean()),
            '最小': float(a.min()), '最大': float(a.max())}


def rnd(d, k=4):
    if isinstance(d, dict):
        return {a: rnd(b, k) for a, b in d.items()}
    if isinstance(d, list):
        return [rnd(b, k) for b in d]
    if isinstance(d, float):
        return round(d, k)
    return d


HDR_COMMON = ['种子', 'F2（s）', '全部完成时刻（s）', '运输最晚返回（s）', '最后交付（s）', '硬时限违反箱数', '任一违反硬时限',
              '硬时限最小余量（s）', '硬时限按时率（31箱）', '硬时限按时率（80箱）', '期望时间准时率', 'F1', '跌破返航余量架次数',
              '跌破返航余量架次占比', '最低返航SOC（%）', '跌破返航余量的架次', '违反硬时限的货箱']
HDR_Q3 = ['中断秒数（s）', '有中断架次数', '无通信可行时刻架次数', '等待通信推迟（s）', '有中断的架次']


def run_setting(P, U, group, eps, nseed, base):
    """一种设定：nseed 次抽样。返回 (csv 行, 汇总 dict)。"""
    N = P.N
    rows = []
    rec = {k: [] for k in ('F2', 'cmax', 'cmax_t', 'last', 'n_viol', 'hard_slack', 'ontime_hard', 'ontime_all',
                           'ontime_due', 'F1', 'n_over', 'share_over', 'min_soc', 'gap', 'n_gap', 'n_fb', 'wait')}
    any_viol = any_over = any_gap = any_all = 0
    cnt_over = [0] * N
    cnt_gap, sum_gap, cnt_fb = [0] * N, [0.0] * N, [0] * N
    cnt_box = {}
    for s in range(nseed):
        f = np.ones((3, N))
        for r in GROUP_ROWS[group]:
            f[r] = 1.0 + eps * (2.0 * U[s][r] - 1.0)
        fv, fe, fc = f[0].tolist(), f[1].tolist(), f[2].tolist()
        res = evaluate(P, fv, fe, fc)
        for k in rec:
            if k in res:
                rec[k].append(res[k])
        v, o = res['n_viol'] > 0, res['n_over'] > 0
        gp = P.prob is not None and res['gap'] > 1e-9
        any_viol += v
        any_over += o
        any_gap += gp
        any_all += v or o or gp
        for j in res['over']:
            cnt_over[j] += 1
        for b in res['viol']:
            cnt_box[b] = cnt_box.get(b, 0) + 1
        row = [s, round(res['F2'], 4), round(res['cmax'], 2), round(res['cmax_t'], 2), round(res['last'], 2),
               res['n_viol'], int(v), round(res['hard_slack'], 2), round(res['ontime_hard'], 6), round(res['ontime_all'], 6),
               round(res['ontime_due'], 6), round(res['F1'], 3), res['n_over'], round(res['share_over'], 6),
               round(100 * res['min_soc'], 4), ';'.join(P.items[j].sid for j in sorted(res['over'],
                                                                                        key=lambda k: P.items[k].sid)),
               ';'.join(sorted(res['viol']))]
        if P.prob is not None:
            for j in range(N):
                if res['gaps'][j] > 1e-9:
                    cnt_gap[j] += 1
                    sum_gap[j] += res['gaps'][j]
                if res['fb'][j]:
                    cnt_fb[j] += 1
            row += [round(res['gap'], 3), res['n_gap'], res['n_fb'], round(res['wait'], 1),
                    ';'.join(sorted(P.items[j].sid for j in range(N) if res['gaps'][j] > 1e-9))]
        rows.append(row)
    n = float(nseed)
    summ = {
        '设定': f'{GROUP_CN[group]}，ε = {eps:.0%}',
        '抽样次数': nseed,
        'F2_s': stats(rec['F2']),
        'F2相对无扰动_%': stats([100 * (x / base['F2'] - 1) for x in rec['F2']]),
        '全部完成时刻_s': stats(rec['cmax']),
        '全部完成时刻相对无扰动_%': stats([100 * (x / base['cmax'] - 1) for x in rec['cmax']]),
        '最后交付_s': stats(rec['last']),
        '硬时限按时率_31箱': stats(rec['ontime_hard']),
        '硬时限按时率_80箱': stats(rec['ontime_all']),
        '期望时间准时率': stats(rec['ontime_due']),
        '硬时限违反箱数': stats(rec['n_viol']),
        '硬时限最小余量_s': stats(rec['hard_slack']),
        '跌破返航余量架次占比': stats(rec['share_over']),
        '跌破返航余量架次数': stats(rec['n_over']),
        '最低返航SOC_%': stats([100 * x for x in rec['min_soc']]),
        '概率_任一箱违反硬时限': any_viol / n,
        '概率_任一架次跌破返航余量': any_over / n,
        '概率_任一违反': any_all / n,
        '各架次跌破返航余量的频率': {P.items[j].sid: cnt_over[j] / n
                            for j in sorted(range(N), key=lambda k: P.items[k].sid) if cnt_over[j]},
        '各货箱违反硬时限的频率': {b: c / n for b, c in sorted(cnt_box.items())},
    }
    if P.prob is not None:
        summ['全部完成时刻_s（运输最晚返回）'] = stats(rec['cmax_t'])
        summ['中断秒数_s'] = stats(rec['gap'])
        summ['中断秒数占运输飞行总时长_%'] = stats([100 * x / P.fly for x in rec['gap']])
        summ['有中断架次数'] = stats(rec['n_gap'])
        summ['无通信可行时刻架次数'] = stats(rec['n_fb'])
        summ['等待通信推迟_s'] = stats(rec['wait'])
        summ['概率_任一中断'] = any_gap / n
        summ['各架次出现中断的频率与平均中断秒数'] = {
            P.items[j].sid: {'频率': cnt_gap[j] / n,
                             '有中断时平均中断_s': (sum_gap[j] / cnt_gap[j]) if cnt_gap[j] else 0.0,
                             '找不到可行时刻的频率': cnt_fb[j] / n}
            for j in sorted(range(N), key=lambda k: P.items[k].sid) if cnt_gap[j] or cnt_fb[j]}
    return rows, summ


def plan_info(P, base):
    info = []
    for it in sorted(P.items, key=lambda x: x.sid):
        T = sc.TYPES[it.g]
        d = {'架次': it.sid, '机型': it.g, '路线': '-'.join(['O01', *it.p.route, 'O01']), '无人机': it.uav,
             '电池': it.bat, '开始_s': it.S, '能耗占上限': it.p.E / T.cap, '返航SOC_%': 100 * it.p.soc,
             '跌破返航余量的能耗因子阈值': T.cap / it.p.E}
        if P.prob is not None:
            F = P.fset(it, 1.0)
            d['需中继的站'] = P.stations_needed(it)
            d['可行开始时刻集合'] = [[max(lo, -1e9), min(hi, 1e9)] for lo, hi in F]
            iv = [(lo, hi) for lo, hi in F if lo - 1e-9 <= it.S <= hi + 1e-9]
            if iv:     # 不改服务时段时，开始时刻可推迟 / 提前的量（无需中继的架次为 None）
                lo, hi = iv[0]
                d['推迟容许量_s'] = None if hi > 1e17 else hi - it.S
                d['提前容许量_s'] = None if lo < -1e17 else it.S - lo
        info.append(d)
    return info


def key_numbers(summary):
    """论文可能用到的关键数字（从各设定汇总中摘出，不另算）。"""
    out = {}
    for q in ('q2', 'q3'):
        if q not in summary:                      # --overlap 变体只评价问题三
            continue
        S = summary[q]['设定']
        d = {}
        for eps in EPS:
            tag = f'eps{round(eps * 100):02d}'
            a, e = S[f'{q}_all_{tag}'], S[f'{q}_energy_{tag}']
            item = {
                '三者同时_F2中位数_s': a['F2_s']['中位数'], '三者同时_F2_P5_s': a['F2_s']['P5'],
                '三者同时_F2_P95_s': a['F2_s']['P95'], '三者同时_F2相对无扰动_P95_%': a['F2相对无扰动_%']['P95'],
                '三者同时_全部完成时刻中位数_s': a['全部完成时刻_s']['中位数'],
                '三者同时_全部完成时刻_P95_s': a['全部完成时刻_s']['P95'],
                '四组中任一箱违反硬时限的最大概率': max(S[f'{q}_{g}_{tag}']['概率_任一箱违反硬时限'] for g in GROUPS),
                '四组中硬时限最小余量的最小值_s': min(S[f'{q}_{g}_{tag}']['硬时限最小余量_s']['最小'] for g in GROUPS),
                '只扰动能耗_任一架次跌破返航余量的概率': e['概率_任一架次跌破返航余量'],
                '只扰动能耗_跌破架次占比均值': e['跌破返航余量架次占比']['均值'],
                '只扰动能耗_最低返航SOC的最小值_%': e['最低返航SOC_%']['最小'],
            }
            if q == 'q3':
                item.update({'三者同时_中断秒数中位数_s': a['中断秒数_s']['中位数'],
                             '三者同时_中断秒数P95_s': a['中断秒数_s']['P95'],
                             '三者同时_任一中断的概率': a['概率_任一中断'],
                             '三者同时_中断占运输飞行总时长P95_%': a['中断秒数占运输飞行总时长_%']['P95']})
            d[f'ε={eps:.0%}'] = item
        out[q] = d
    return out


def main():
    global OUT
    args = sys.argv[1:]
    only_check = '--check' in args
    nseed = NSEED
    if '--dry' in args:
        nseed = int(args[args.index('--dry') + 1])
    ovl = float(args[args.index('--overlap') + 1]) if '--overlap' in args else 0.0    # 中继服务时段两端延长（s）
    if ovl:
        OUT = ROOT / '03_结果' / 'sensitivity' / f'mc_exec_overlap{ovl:g}'
    if '--out' in args:                           # 重复运行核对用：写到另一目录后逐字节比对
        OUT = Path(args[args.index('--out') + 1]).resolve()
    write = not only_check and ('--dry' not in args or '--out' in args)   # 试跑只在指定 --out 时写文件
    log(f'项目根 {ROOT}；种子数 {nseed}；写文件 {write}')
    ck = Checker()
    check_frozen_hash(ck, Q2D, ['sorties.csv'])   # q2/FROZEN.json 记录 metrics.json、pareto.csv、sorties.csv，只有它能逐字节重现
    check_frozen_hash(ck, Q3D, ['solution.json', 'sorties.csv', 'relay_sorties.csv', 'deliveries.csv'])
    P2 = load_q2()
    log(f'问题二冻结方案：{P2.N} 个运输架次；内存 {mem_mb()}')
    P3 = load_q3()
    log(f'问题三冻结方案：{P3.N} 个运输架次、{len(P3.wins)} 个中继架次；内存 {mem_mb()}')
    if ovl:                                       # 变体：各中继服务时段两端各延长 ovl 秒（悬停点与运输方案不变）
        P3.wins = [RelayWin(w.rid, w.lon, w.lat, w.z, w.ready - ovl, w.end + ovl) for w in P3.wins]
        log(f'变体：问题三中继服务时段两端各延长 {ovl:g} s')
    check_internal(ck, P2)
    check_internal(ck, P3)
    base2 = check_repro(ck, P2, Q2D, 'Q2-T')
    base3 = check_repro(ck, P3, Q3D, 'Q3-T')
    if not ck.ok:
        log('复现核对不通过，停止（不写任何结果文件）。')
        sys.exit(2)
    log('复现核对全部通过。')
    if only_check:
        return
    summary = {
        '说明': ('执行偏差下的蒙特卡洛评价（只读补充分析）：固定冻结方案的架次、顺序与所用无人机和电池，'
               '令各架次的飞行速度、能耗、充电时长在 ±ε 内独立随机偏离，只按原规则重排时刻；'
               '问题三的中继计划与服务时段固定不变。本评价只作验证，不改动冻结方案。'),
        '输入SHA256': {f'q2/{f}': sha256(Q2D / f) for f in ('solution.json', 'sorties.csv')},
        '复现核对': ck.items,
        '统计说明': {'硬时限货箱数': N_HARD, '货箱数': N_BOX, '种子': f'0–{nseed - 1}', 'ε': list(EPS),
                 '分位数': 'numpy.percentile 线性插值', '跌破返航余量': 'E′ > (1−ρ)E_use + 1e-9 kWh（ρ = 0.20）',
                 '中断占比的分母': '冻结时刻表下各运输架次起飞到返回的时长之和'},
    }
    summary['输入SHA256'].update({f'q3/{f}': sha256(Q3D / f) for f in ('solution.json', 'sorties.csv',
                                                                        'relay_sorties.csv')})
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
    if ovl:
        summary['说明'] += (f'（变体：问题三各中继服务时段两端各延长 {ovl:g} s，只评价问题三。只加宽通信判定用的服务时段，'
                            '中继的飞行时刻、能耗与联合完成时刻不重算，故本变体只看中断各项；F2、全部完成时刻、SOC 等与主运行相同，不作引用）')
        summary['中继服务时段两端延长_s'] = ovl
    for P, base in (((P3, base3),) if ovl else ((P2, base2), (P3, base3))):
        U = [factors(P.N, s) for s in range(nseed)]
        bsum = {'F2_s': base['F2'], '全部完成时刻_s': base['cmax'], '运输最晚返回_s': base['cmax_t'],
                '最后交付_s': base['last'], '最低返航SOC_%': 100 * base['min_soc'], '跌破返航余量架次数': base['n_over'],
                '硬时限违反箱数': base['n_viol']}
        if P.prob is not None:
            bsum.update({'中断秒数_s': base['gap'], '中继最晚返回_s': P.relay_ret,
                         '运输飞行总时长_s（起飞到返回，按架次累加）': P.fly,
                         '中继服务时段_s': {P.st_name[k]: [list(w) for w in v] for k, v in sorted(P.prob.windows.items())}})
        summary[P.q] = {'无扰动': bsum, '架次': plan_info(P, base), '设定': {}}
        for group in GROUPS:
            for eps in EPS:
                t1 = time.time()
                rows, summ = run_setting(P, U, group, eps, nseed, base)
                name = f'{P.q}_{group}_eps{round(eps * 100):02d}'
                summary[P.q]['设定'][name] = summ
                if write:
                    with open(OUT / f'{name}.csv', 'w', encoding='utf-8-sig', newline='') as f:
                        w = csv.writer(f)
                        w.writerow(HDR_COMMON + (HDR_Q3 if P.prob is not None else []))
                        w.writerows(rows)
                extra = ''
                if P.prob is not None:
                    extra = (f"；中断 P50 {summ['中断秒数_s']['中位数']:.1f} s，P95 {summ['中断秒数_s']['P95']:.1f} s，"
                             f"P(任一中断) {summ['概率_任一中断']:.3f}")
                log(f"{name}：F2 P50 {summ['F2_s']['中位数']:.1f} [{summ['F2_s']['P5']:.1f}, {summ['F2_s']['P95']:.1f}]；"
                    f"P(违反硬时限) {summ['概率_任一箱违反硬时限']:.3f}；P(跌破余量) {summ['概率_任一架次跌破返航余量']:.3f}；"
                    f"跌破占比均值 {summ['跌破返航余量架次占比']['均值']:.4f}{extra}；用时 {time.time() - t1:.1f} s；"
                    f"内存 {mem_mb()}")
    kn = key_numbers(summary)
    summary = {'说明': summary['说明'], '论文关键数字': kn, **{k: v for k, v in summary.items() if k != '说明'}}
    if write:
        (OUT / 'summary.json').write_text(json.dumps(rnd(summary, 6), ensure_ascii=False, indent=1),
                                          encoding='utf-8')
        log(f'写出 {OUT}：{len(GROUPS) * len(EPS) * 2} 个 csv 与 summary.json')
    log(f'完成；峰值内存（工作集, 私有）MB = {mem_mb()}')


if __name__ == '__main__':
    main()
