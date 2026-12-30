# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题四核心：读取问题三方案 → 原子单元 → 各单元子集的资源需求（区间图最大重叠）→ 分区评价。

计数规则：资源占用区间左闭右开
    运输机 [S, R)；电池 [S, 电池充满时刻)；中继机 [S_r, R_r + 300)；能源组件 [S_r, 组件充满时刻)。
同类资源在组内可任意重新指派 → 该类资源最少数量 = 该组占用区间的最大重叠数（区间图着色定理）。
若一个中继架次保障多个任务组的运输架次，每组各配一份同位置、同时段的副本（H22）。
"""
import csv
import math
import os
from pathlib import Path

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'                    # 数值库单线程：import numpy 之前限制 BLAS 线程数，省内存
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_TYPES = ['UA', 'UB', 'UC', 'BA', 'BB', 'BC', 'RU', 'RE']          # 运输机 A/B/C、电池 A/B/C、中继机、能源组件
RES_CN = {'UA': 'A型运输无人机', 'UB': 'B型运输无人机', 'UC': 'C型运输无人机', 'BA': 'A型电池组',
          'BB': 'B型电池组', 'BC': 'C型电池组', 'RU': '中继无人机', 'RE': '中继能源组件'}
STOCK = {'UA': 4, 'UB': 2, 'UC': 2, 'BA': 6, 'BB': 4, 'BC': 4, 'RU': 2, 'RE': 6}
WORK_KEYS = ['sorties', 'uav_time', 'energy', 'boxes', 'mass', 'pop', 'wsum']
WORK_CN = {'sorties': '运输架次数', 'uav_time': '运输机占用时长_s', 'energy': '运输能耗_kWh', 'boxes': '箱数',
           'mass': '交付质量_kg', 'pop': '保障人口', 'wsum': '优先系数和'}


def _f(x):
    return float(x) if x not in ('', None) else math.nan


def load_q3(q3dir):
    """读取问题三结果。返回 dict(transport, relays, relay_of, sites, pop, xy)"""
    q3dir = Path(q3dir)
    tr = []
    for r in csv.DictReader(open(q3dir / 'sorties.csv', encoding='utf-8-sig')):
        route = r['访问服务区顺序'].split('-')[1:-1]
        boxes = [b for b in r['货箱编号列表'].split(',') if b]
        tr.append(dict(id=r['架次编号'], uav=r['无人机编号'], g=r['机型编号'], bat=r['电池编号'],
                       S=_f(r['开始时刻（s）']), R=_f(r['返回O01时刻（s）']), full=_f(r['电池充满时刻（s）']),
                       E=_f(r['架次能耗（kWh）']), route=route, boxes=boxes, mass=_f(r['总质量（kg）'])))
    rel = []
    for r in csv.DictReader(open(q3dir / 'relay_sorties.csv', encoding='utf-8-sig')):
        rel.append(dict(id=r['中继架次编号'], uav=r['中继无人机编号'], pack=r['能源组件编号'],
                        S=_f(r['开始时刻（s）']), R=_f(r['返回O01时刻（s）']),
                        turn_end=_f(r['下一架次最早开始（s）']), full=_f(r['组件充满时刻（s）']),
                        E=_f(r['架次能耗（kWh）']), site=r.get('站名', ''),
                        lon=_f(r['悬停经度（°）']), lat=_f(r['悬停纬度（°）']),
                        ready=_f(r['建链完成时刻（s）']), serve_end=_f(r['服务结束时刻（s）']),
                        h_agl=_f(r.get('悬停离地高度（m）', ''))))
    relay_of = {p['id']: set() for p in tr}
    phases = []                                     # (运输架次, 开始, 结束, 中继架次)：中继副本服务时段收缩变体用
    for r in csv.DictReader(open(q3dir / 'comm_phases.csv', encoding='utf-8-sig')):
        if r['中继架次编号']:
            relay_of[r['运输架次编号']].add(r['中继架次编号'])
            phases.append((r['运输架次编号'], _f(r['开始时刻（s）']), _f(r['结束时刻（s）']), r['中继架次编号']))
    # 场景数据（人口、坐标、货箱优先系数）来自 common
    import sys
    sys.path.insert(0, str(ROOT / '02_代码'))
    from common import scenario as sc
    pop = {s: sc.NODES[s].pop for s in sc.SITES}
    xy = {s: (sc.NODES[s].lon, sc.NODES[s].lat) for s in sc.SITES}
    pri = {b: sc.BOXES[b].pri for b in sc.BOXES}
    for p in tr:
        assert p['full'] >= p['R'] - 1e-9 and p['R'] > p['S'], p['id']
    for r in rel:
        assert abs(r['turn_end'] - (r['R'] + 300.0)) < 0.2, r['id']        # 规则：周转 300 s
    return dict(transport=tr, relays=rel, relay_of=relay_of, phases=phases, sites=list(sc.SITES), pop=pop, xy=xy,
                pri=pri)


# ------------------------------------------------------------------ 原子单元
def atomic_units(data):
    par = {s: s for s in data['sites']}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for p in data['transport']:
        for s in p['route'][1:]:
            par[find(s)] = find(p['route'][0])
    groups = {}
    for s in data['sites']:
        groups.setdefault(find(s), []).append(s)
    units = sorted((sorted(v) for v in groups.values()), key=lambda u: data['sites'].index(u[0]))
    return units


# ------------------------------------------------------------------ 最大重叠（区间图着色数）
def max_overlap(intervals):
    """左闭右开区间 [a,b) 的最大重叠数（扫描线：同一时刻先处理结束再处理开始）"""
    ev = []
    for a, b in intervals:
        ev.append((a, 1))
        ev.append((b, -1))
    ev.sort(key=lambda e: (e[0], e[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


class Q4Instance:
    """原子单元级的预计算：任意单元子集（位掩码）的资源需求向量与工作量向量。

    relay_mode：'copy' = 主设定，各组复制整个中继架次（悬停点、时段都相同）；
                'shrink' = 讨论变体（服务时段收缩），各组的副本只覆盖本组运输架次实际需要该中继的时段
                （需求时段取 comm_phases 中本组各架次由该中继保障的阶段之包络 [最早, 最晚]；
                 副本在最早需求时刻恰好建链完成，服务到最晚需求时刻，往返、能耗与充电由 common.relay 重算）。"""

    def __init__(self, data, units=None, relay_mode='copy'):
        assert relay_mode in ('copy', 'shrink'), relay_mode
        self.relay_mode = relay_mode
        self.data = data
        self.units = units if units is not None else atomic_units(data)
        self.n = len(self.units)
        unit_of = {s: i for i, u in enumerate(self.units) for s in u}
        self.unit_of = unit_of
        self.relay_ids = [r['id'] for r in data['relays']]
        rid = {r: k for k, r in enumerate(self.relay_ids)}
        # 各单元的运输区间、所需中继集合、工作量
        self.iv = {t: [[] for _ in range(self.n)] for t in RES_TYPES[:6]}
        self.rmask = np.zeros(self.n, dtype=np.int64)
        self.work = np.zeros((self.n, len(WORK_KEYS)))
        for p in data['transport']:
            u = unit_of[p['route'][0]]
            assert all(unit_of[s] == u for s in p['route'])
            self.iv['U' + p['g']][u].append((p['S'], p['R']))
            self.iv['B' + p['g']][u].append((p['S'], p['full']))
            for r in data['relay_of'][p['id']]:
                self.rmask[u] |= (1 << rid[r])
            self.work[u] += [1, p['R'] - p['S'], p['E'], len(p['boxes']), p['mass'], 0,
                             sum(data['pri'][b] for b in p['boxes'])]
        for i, un in enumerate(self.units):
            self.work[i, WORK_KEYS.index('pop')] = sum(data['pop'][s] for s in un)
        self.riv_u = [(r['S'], r['turn_end']) for r in data['relays']]
        self.riv_e = [(r['S'], r['full']) for r in data['relays']]
        # 服务时段收缩变体：各单元对各中继架次的需求时段包络
        self.rwin = [[None] * len(self.relay_ids) for _ in range(self.n)]
        if relay_mode == 'shrink':
            unit_of_sortie = {p['id']: unit_of[p['route'][0]] for p in data['transport']}
            for pid, a, b, r in data['phases']:
                u, k = unit_of_sortie[pid], rid[r]
                lo, hi = self.rwin[u][k] or (math.inf, -math.inf)
                self.rwin[u][k] = (min(lo, a), max(hi, b))
        self._precompute()

    def _shrunk_copy(self, k, lo, hi):
        """中继架次 k 的收缩副本：在 lo 恰好建链完成、服务到 hi。返回 (无人机区间, 组件区间, RelayEval)"""
        import sys
        sys.path.insert(0, str(ROOT / '02_代码'))
        from common import scenario as sc
        from common.relay import earliest_ready, eval_relay
        r = self.data['relays'][k]
        lead = earliest_ready(r['lon'], r['lat'], r['h_agl'], 0.0)      # 准备 + 去程 + 建链
        ev = eval_relay(r['lon'], r['lat'], r['h_agl'], start=lo - lead, serve_end=hi)
        assert ev.feasible and abs(ev.ready - lo) < 1e-6, (r['id'], ev.reasons)
        return (ev.start, ev.ret + sc.RELAY.turn), (ev.start, ev.ret + ev.t_chg), ev

    def relay_iv(self, mask, t):
        """子集 mask 的中继类占用区间（t = 'RU' 中继机，'RE' 能源组件）"""
        rm = int(self.sub_rmask[mask])
        ks = [k for k in range(len(self.relay_ids)) if rm >> k & 1]
        if self.relay_mode == 'copy':
            ivs = self.riv_u if t == 'RU' else self.riv_e
            return [ivs[k] for k in ks]
        return [self.riv_mask[mask][k][0 if t == 'RU' else 1] for k in ks]

    def _precompute(self):
        n, M = self.n, 1 << self.n
        self.need = np.zeros((M, len(RES_TYPES)), dtype=np.int32)
        # 运输类：事件网格上的逐单元占用剖面，子集剖面按位累加
        for k, t in enumerate(RES_TYPES[:6]):
            allv = [iv for u in range(n) for iv in self.iv[t][u]]
            if not allv:
                continue
            grid = np.array(sorted({a for a, _ in allv}))              # 最大重叠必在某区间起点取得
            prof = np.zeros((n, len(grid)), dtype=np.int32)
            for u in range(n):
                for a, b in self.iv[t][u]:
                    prof[u] += (grid >= a) & (grid < b)
            sub = np.zeros((M, len(grid)), dtype=np.int32)
            for m in range(1, M):
                low = (m & -m).bit_length() - 1
                sub[m] = sub[m & (m - 1)] + prof[low]
            self.need[:, k] = sub.max(axis=1)
        # 中继类：子集所需中继架次 = 各单元所需集合之并；按并集掩码查表
        R = len(self.relay_ids)
        peak_u = np.zeros(1 << R, dtype=np.int32)
        peak_e = np.zeros(1 << R, dtype=np.int32)
        for rm in range(1, 1 << R):
            sel = [k for k in range(R) if rm >> k & 1]
            peak_u[rm] = max_overlap([self.riv_u[k] for k in sel])
            peak_e[rm] = max_overlap([self.riv_e[k] for k in sel])
        self.sub_rmask = np.zeros(M, dtype=np.int64)
        for m in range(1, M):
            low = (m & -m).bit_length() - 1
            self.sub_rmask[m] = self.sub_rmask[m & (m - 1)] | self.rmask[low]
        if self.relay_mode == 'copy':
            self.need[:, 6] = peak_u[self.sub_rmask]
            self.need[:, 7] = peak_e[self.sub_rmask]
        else:
            # 服务时段收缩变体：子集对中继 k 的需求包络 = 各单元包络的包络；副本区间由 common.relay 重算
            self.riv_mask = [dict() for _ in range(M)]
            cache = {}
            for m in range(1, M):
                for k in range(R):
                    if not (int(self.sub_rmask[m]) >> k & 1):
                        continue
                    w = [self.rwin[u][k] for u in range(n) if m >> u & 1 and self.rwin[u][k] is not None]
                    key = (k, min(a for a, _ in w), max(b for _, b in w))
                    if key not in cache:
                        cache[key] = self._shrunk_copy(*key)[:2]
                    self.riv_mask[m][k] = cache[key]
                self.need[m, 6] = max_overlap([v[0] for v in self.riv_mask[m].values()])
                self.need[m, 7] = max_overlap([v[1] for v in self.riv_mask[m].values()])
        # 工作量
        self.sub_work = np.zeros((M, len(WORK_KEYS)))
        for m in range(1, M):
            low = (m & -m).bit_length() - 1
            self.sub_work[m] = self.sub_work[m & (m - 1)] + self.work[low]
        self.full = M - 1
        self.stock = np.array([STOCK[t] for t in RES_TYPES])
        # 空间紧凑度：各子集服务区到其质心的平均距离（km），按掩码查表
        xy = self.data['xy']
        lat0 = np.mean([v[1] for v in xy.values()])
        kx = 111.32 * math.cos(math.radians(lat0))
        site_list = [s for u in self.units for s in u]
        pts = np.array([[xy[s][0] * kx, xy[s][1] * 110.57] for s in site_list])
        uid = np.array([i for i, u in enumerate(self.units) for _ in u])
        self.comp_mask = np.zeros(M)
        for m in range(1, M):
            q = pts[(m >> uid) & 1 == 1]
            self.comp_mask[m] = np.sqrt(((q - q.mean(axis=0)) ** 2).sum(axis=1)).mean()

    def sites_of(self, mask):
        return [s for i, u in enumerate(self.units) if mask >> i & 1 for s in u]

    def group_need(self, mask):
        return self.need[mask]


# ------------------------------------------------------------------ 分区枚举与评价
def enumerate_partitions(n, K):
    """集合划分（恰好 K 个非空块）的位掩码元组；块按最低位单元升序（规范形）"""
    full = (1 << n) - 1
    out = []
    if K == 1:
        return [(full,)]
    if K == 2:
        for a in range(1, full + 1):
            if a & 1 and a != full:
                out.append((a, full ^ a))
        return out
    if K == 3:
        for a in range(1, full + 1):
            if not a & 1 or a == full:
                continue
            rest = full ^ a
            low = rest & -rest
            b = rest
            while b:
                if b & low and b != rest:
                    out.append((a, b, rest ^ b))
                b = (b - 1) & rest
        return out
    raise ValueError(K)


def iter_partitions(n, K, chunk=200000):
    """enumerate_partitions 的分块 numpy 版本（同一规范形），单元数多时控制内存"""
    if K <= 2:
        P = np.array(enumerate_partitions(n, K), dtype=np.int64)
        for i in range(0, len(P), chunk):
            yield P[i:i + chunk]
        return
    if K != 3:
        raise ValueError(K)
    full = (1 << n) - 1
    buf, cnt = [], 0
    for a in range(1, full, 2):                                # 块 a 含单元 0
        rest = full ^ a
        low = rest & -rest
        bits = [1 << i for i in range(n) if rest >> i & 1 and (1 << i) != low]
        idx = np.arange(1 << len(bits), dtype=np.int64)
        b = np.full(len(idx), low, dtype=np.int64)
        for j, bt in enumerate(bits):
            b |= ((idx >> j) & 1) * bt
        b = b[b != rest]                                       # 块 b 含 rest 的最低位，且第三块非空
        if len(b) == 0:
            continue
        buf.append(np.stack([np.full(len(b), a, dtype=np.int64), b, rest ^ b], axis=1))
        cnt += len(b)
        if cnt >= chunk:
            yield np.concatenate(buf)
            buf, cnt = [], 0
    if buf:
        yield np.concatenate(buf)


def evaluate(inst, parts, balance_key='uav_time', full=True):
    """对分区列表做向量化评价。返回 dict of arrays（full=False 时不计算各工作量指标的 CV）"""
    P = np.asarray(parts, dtype=np.int64)                     # (np, K)
    needs = inst.need[P]                                      # (np, K, 8)
    tot = needs.sum(axis=1)                                   # (np, 8)
    gap = np.maximum(0, tot - inst.stock)                     # (np, 8)
    base = inst.need[inst.full]
    red = tot - base                                          # 冗余：分组需求之和 − 不分组需求
    W = inst.sub_work[P]                                      # (np, K, 7)
    wk = W[:, :, WORK_KEYS.index(balance_key)]                # (np, K)
    cv = wk.std(axis=1) / np.maximum(wk.mean(axis=1), 1e-9)
    rng = (wk.max(axis=1) - wk.min(axis=1)) / np.maximum(wk.mean(axis=1), 1e-9)
    allcv = {}                                                # 各工作量指标的 CV（报告用）
    if full:
        for j, k in enumerate(WORK_KEYS):
            w = W[:, :, j]
            allcv[k] = w.std(axis=1) / np.maximum(w.mean(axis=1), 1e-9)
    return dict(parts=P, needs=needs, tot=tot, gap=gap, gap_sum=gap.sum(axis=1), tot_sum=tot.sum(axis=1),
                red=red, red_sum=red.sum(axis=1), cv=cv, rng=rng, allcv=allcv)


def compactness(inst, parts):
    """空间紧凑度：各组服务区到组质心的平均距离（km），分区取各组最大值"""
    return inst.comp_mask[np.asarray(parts, dtype=np.int64)].max(axis=1)


def lex_order(ev, comp):
    """字典序：缺口总量 → 资源总量 → 工作量 CV → 空间紧凑度"""
    return np.lexsort((comp, np.round(ev['cv'], 9), ev['tot_sum'], ev['gap_sum']))


def pareto_mask(ev):
    """(缺口总量, 资源总量, CV) 三目标非支配标记"""
    F = np.stack([ev['gap_sum'], ev['tot_sum'], np.round(ev['cv'], 9)], axis=1).astype(float)
    n = len(F)
    nd = np.ones(n, dtype=bool)
    for i in range(n):
        if not nd[i]:
            continue
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        if dom.any():
            nd[i] = False
    return nd
