# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 中继站址选择：贪心集合覆盖 vs 精确 ILP 集合覆盖（HiGHS）vs 最大覆盖 MCLP（p=2,3）vs 分层 ILP。

数据：03_结果/q3/relay_cov.npz（候选 × 需求点的接入可用位矩阵，候选均已满足回传可用）。
需求点集：
    ESS = O01↔S 往返航段上直连不可用的点（含交接悬停点）——必须覆盖；
    ALL = ESS + 服务区间航段（≤6 km）的需求点——多点路线的灵活性。
规模化简：① 覆盖集合相同的需求点合并为一类（列去重）；② 覆盖模式相同的候选只留往返飞行能耗最低者（行去重）。
ILP：min Σ(1+ε·E_fly,c)·x_c  s.t. 每类需求点至少被 1 个所选站覆盖（ε 使站数优先、能耗次之）。
MCLP：max Σ w_k·y_k  s.t. y_k ≤ Σ_{c 覆盖 k} x_c，Σx_c = p（w_k 为该类点数）。
分层 ILP（选址层主模型）：在 ALL 需求类上，① min 站数 s.t. ESS 全覆盖；② 站数 = p*，max 全部需求点覆盖数；
    ③ 覆盖数不低于 ② 的最优值，min 往返飞行能耗。即"先保证 O01 往返全覆盖，再尽量覆盖站间航段（多点路线的灵活性），
    最后省能"。
输出 03_结果/compare/q3_sites/：summary.csv、各方法所选站、与采用站址（W/E/N1）的对照 vs_adopted.csv、
覆盖热力图数据 cand_heat.csv。

    python -m q3.site_select
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, identity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402
from common import scenario as sc  # noqa: E402
from common.relay import relay_path  # noqa: E402

from q3.sites import load  # noqa: E402

OUT = paths.RESULTS / 'compare' / 'q3_sites'


def dense(bits, n, rows=None):
    b = bits if rows is None else bits[rows]
    return np.unpackbits(b.view(np.uint8), axis=1, bitorder='little')[:, :n].astype(bool)


def reduce_problem(bits, n_pts, sel, E_fly, flag=None):
    """位压缩化简。返回 (A 候选×类 bool, 类权重 w, 候选原下标 cidx[, 类标记 = 类内任一点 flag])。
    ① 点等价类：覆盖该点的候选集合相同的点合并；② 候选行去重（留能耗最低）；③ 支配剔除（覆盖为他人子集且不更省）。"""
    idx = np.nonzero(sel)[0]
    nc = bits.shape[0]
    nb = (nc + 7) // 8
    PT = np.zeros((len(idx), nb), np.uint8)                 # 点 × 候选（压缩）
    for s in range(0, nc, 4000):
        blk = dense(bits[s:s + 4000], n_pts)[:, idx].T       # n_sel × blk
        pk = np.packbits(blk, axis=1, bitorder='little')
        PT[:, s // 8: s // 8 + pk.shape[1]] |= pk
    _, first, inv, cnt = np.unique(PT, axis=0, return_index=True, return_inverse=True, return_counts=True)
    cflag = None
    if flag is not None:
        cflag = np.zeros(len(first), bool)
        np.logical_or.at(cflag, inv.ravel(), flag[idx])
    A = np.unpackbits(PT[first], axis=1, bitorder='little')[:, :nc].astype(bool).T   # 候选 × 类
    # 行去重
    rowkey = np.packbits(A, axis=1)
    seen, keep = set(), []
    for i in np.argsort(E_fly, kind='stable'):
        if not A[i].any():
            continue
        k = rowkey[i].tobytes()
        if k not in seen:
            seen.add(k)
            keep.append(i)
    keep = np.array(sorted(keep))
    A = A[keep]
    # 支配剔除
    W = np.packbits(A, axis=1, bitorder='little')
    W = np.ascontiguousarray(np.pad(W, ((0, 0), (0, (-W.shape[1]) % 8))).view(np.uint64))
    dom = _dominated(W, E_fly[keep].astype(np.float64), A.sum(1).astype(np.int64))
    keep2 = ~dom
    if flag is not None:
        return A[keep2], cnt.astype(float), keep[keep2], cflag
    return A[keep2], cnt.astype(float), keep[keep2]


@njit(cache=True, parallel=True)
def _dominated(W, cost, cnt):
    """行已去重：i 被支配 ⇔ 存在 j，覆盖(i) ⊊ 覆盖(j) 且 cost_j ≤ cost_i。"""
    n, w = W.shape
    out = np.zeros(n, np.bool_)
    for i in prange(n):
        for j in range(n):
            if j == i or cnt[j] <= cnt[i] or cost[j] > cost[i]:
                continue
            sub = True
            for k in range(w):
                if W[i, k] & ~W[j, k]:
                    sub = False
                    break
            if sub:
                out[i] = True
                break
    return out


def mclp2_exact(bits, cidx, sel):
    """p=2 最大覆盖的精确枚举：在化简后的全部候选对上按"点"计数（位运算 popcount，numba 并行）。"""
    from q3.sites import best_pairs, mask_of
    m = mask_of(sel, bits.shape[1])
    idx = np.asarray(cidx, np.int64)
    bj, bc = best_pairs(bits, idx, m, np.zeros(bits.shape[1], np.uint64))
    a = int(np.argmax(bc))
    return [int(idx[a]), int(bj[a])], int(bc[a])


def greedy(A, w, cost):
    unc = np.ones(A.shape[1], bool)
    chosen = []
    while unc.any():
        gain = (A[:, unc] * w[unc]).sum(1)
        if gain.max() <= 0:
            break
        best = np.lexsort((cost, -gain))[0]
        chosen.append(int(best))
        unc &= ~A[best]
    return chosen, unc


def ilp_cover(A, cost, eps=0.01, time_limit=300):
    n_c, n_k = A.shape
    c = 1.0 + eps * cost
    M = csr_matrix(A.T.astype(float))
    res = milp(c, constraints=LinearConstraint(M, lb=np.ones(n_k), ub=np.inf), integrality=np.ones(n_c),
               bounds=Bounds(0, 1), options={'time_limit': time_limit, 'disp': False})
    x = np.round(res.x).astype(int) if res.x is not None else np.zeros(n_c, int)
    return list(np.nonzero(x)[0]), res


def mclp(A, w, p, cost, eps=1e-4, time_limit=300):
    n_c, n_k = A.shape
    # 变量 [x (n_c), y (n_k)]；max Σw y - eps Σcost x  →  min -Σw y + eps Σcost x
    c = np.concatenate([eps * cost, -w])
    M1 = hstack([csr_matrix(-A.T.astype(float)), identity(n_k, format='csr')]).tocsr()   # y_k - Σ x_c ≤ 0
    M2 = csr_matrix(np.concatenate([np.ones(n_c), np.zeros(n_k)])[None, :])  # Σx = p
    res = milp(c, constraints=[LinearConstraint(M1, -np.inf, 0), LinearConstraint(M2, p, p)],
               integrality=np.concatenate([np.ones(n_c), np.zeros(n_k)]), bounds=Bounds(0, 1),
               options={'time_limit': time_limit, 'disp': False})
    x = np.round(res.x[:n_c]).astype(int)
    return list(np.nonzero(x)[0]), res


def ilp_lex(A, w, must, cost, time_limit=300):
    """分层 ILP：① min Σx s.t. must 类全覆盖；② Σx = p*，max Σw·y；③ Σw·y ≥ 最优覆盖，min Σcost·x。"""
    n_c, n_k = A.shape
    AT = csr_matrix(A.T.astype(float))
    opt = {'time_limit': time_limit, 'disp': False}
    r1 = milp(np.ones(n_c), constraints=LinearConstraint(AT[must], lb=1, ub=np.inf), integrality=np.ones(n_c),
              bounds=Bounds(0, 1), options=opt)
    p = int(round(r1.fun))
    Z = csr_matrix((int(must.sum()), n_k))
    cons = [LinearConstraint(hstack([-AT, identity(n_k, format='csr')]).tocsr(), -np.inf, 0),               # y ≤ A^T x
            LinearConstraint(hstack([AT[must], Z]).tocsr(), 1, np.inf),                                      # must 全覆盖
            LinearConstraint(csr_matrix(np.concatenate([np.ones(n_c), np.zeros(n_k)])[None, :]), p, p)]      # 站数 = p*
    integ = np.concatenate([np.ones(n_c), np.zeros(n_k)])
    r2 = milp(np.concatenate([np.zeros(n_c), -w]), constraints=cons, integrality=integ, bounds=Bounds(0, 1), options=opt)
    cov = -r2.fun
    cons3 = cons + [LinearConstraint(csr_matrix(np.concatenate([np.zeros(n_c), w])[None, :]), cov - 0.5, np.inf)]
    r3 = milp(np.concatenate([cost, np.zeros(n_k)]), constraints=cons3, integrality=integ, bounds=Bounds(0, 1),
              options=opt)
    x = np.round(r3.x[:n_c]).astype(int)
    return list(np.nonzero(x)[0]), p, cov, (r1.status, r2.status, r3.status)


ADOPTED = {'W': 28621, 'E': 37983, 'N1': 20239}       # run_q3.STATIONS 对应的候选下标（W 另经离地高度精修为 270 m）


def compare_adopted(bits, n, sets, picks, C, E_fly):
    """各方法所选站 vs 采用站址 W/E/N1：逐站覆盖是否等价（在该需求点集上覆盖集合相同）、并集覆盖是否等价。"""
    rows = []
    for (sn, mth), lst in picks.items():
        sel = sets[sn]
        cov = {i: dense(bits[[i]], n)[0] & sel for i in lst}
        ad = {k: dense(bits[[i]], n)[0] & sel for k, i in ADOPTED.items()}
        U = np.zeros(n, bool)
        for v in cov.values():
            U |= v
        UA = np.zeros(n, bool)
        for v in ad.values():
            UA |= v
        match = []
        for i, v in cov.items():
            same = [k for k, a in ad.items() if (a == v).all()]
            sup = [k for k, a in ad.items() if (v >= a).all() and not (a == v).all()]
            match.append(f'{i}:' + ('=' + '/'.join(same) if same else ('⊋' + '/'.join(sup) if sup else '—')))
        rows.append([sn, mth, len(lst), int(U.sum()), int(UA.sum()), int((U & ~UA).sum()), int((UA & ~U).sum()),
                     int((U == UA).all()), ';'.join(match), round(float(E_fly[lst].sum()), 4),
                     round(float(E_fly[list(ADOPTED.values())].sum()), 4)])
    with open(OUT / 'vs_adopted.csv', 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['需求点集', '方法', '站数', '所选覆盖点数', 'W/E/N1覆盖点数', '所选多覆盖', 'W/E/N1多覆盖',
                     '并集覆盖等价', '逐站对照(=等价, ⊋严格包含)', '所选往返能耗kWh', 'W/E/N1往返能耗kWh'])
        wr.writerows(rows)
    for r in rows:
        print('   对照', r, flush=True)
    return rows


@njit(cache=True)
def _cover3(W, full, cost, ptr, lst, cnt):
    """≤3 站全覆盖的最小能耗精确搜索：每层在"剩余未覆盖类中覆盖候选最少的类"上分支（该类必须由本层所选站覆盖），
    候选按能耗升序、累计能耗 ≥ 当前最优即剪枝。W: 候选×类 位集；ptr/lst: 类 → 覆盖候选（能耗升序，CSR）。"""
    n_c, nw = W.shape
    n_k = len(cnt)
    best = 1e30
    b1 = b2 = b3 = -1
    R0 = full.copy()
    for d1 in range(1):
        k1 = -1
        m1 = 1 << 60
        for k in range(n_k):
            if (R0[k >> 6] >> np.uint64(k & 63)) & np.uint64(1) and cnt[k] < m1:
                m1 = cnt[k]
                k1 = k
        for a in range(ptr[k1], ptr[k1 + 1]):
            c1 = lst[a]
            if cost[c1] >= best:
                break
            R1 = R0 & ~W[c1]
            if not R1.any():
                best, b1, b2, b3 = cost[c1], c1, -1, -1
                continue
            k2 = -1
            m2 = 1 << 60
            for k in range(n_k):
                if (R1[k >> 6] >> np.uint64(k & 63)) & np.uint64(1) and cnt[k] < m2:
                    m2 = cnt[k]
                    k2 = k
            for b_ in range(ptr[k2], ptr[k2 + 1]):
                c2 = lst[b_]
                if cost[c1] + cost[c2] >= best:
                    break
                R2 = R1 & ~W[c2]
                if not R2.any():
                    best, b1, b2, b3 = cost[c1] + cost[c2], c1, c2, -1
                    continue
                k3 = -1
                m3 = 1 << 60
                for k in range(n_k):
                    if (R2[k >> 6] >> np.uint64(k & 63)) & np.uint64(1) and cnt[k] < m3:
                        m3 = cnt[k]
                        k3 = k
                for c_ in range(ptr[k3], ptr[k3 + 1]):
                    c3 = lst[c_]
                    if cost[c1] + cost[c2] + cost[c3] >= best:
                        break
                    if not (R2 & ~W[c3]).any():
                        best, b1, b2, b3 = cost[c1] + cost[c2] + cost[c3], c1, c2, c3
                        break
    return best, b1, b2, b3


def cover3_exact(A, cost):
    """A: 候选×类 bool；返回 (所选候选下标列表, 能耗和)。≤3 站不能全覆盖时返回 ([], inf)。"""
    n_c, n_k = A.shape
    Wb = np.packbits(A, axis=1, bitorder='little')
    Wb = np.ascontiguousarray(np.pad(Wb, ((0, 0), (0, (-Wb.shape[1]) % 8))).view(np.uint64))
    fb = np.packbits(np.ones(n_k, bool), bitorder='little')
    full = np.ascontiguousarray(np.pad(fb, (0, (-len(fb)) % 8)).view(np.uint64))
    order = np.argsort(cost, kind='stable')
    cols = [order[A[order, k]] for k in range(n_k)]
    cnt = np.array([len(c) for c in cols], np.int64)
    ptr = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    lst = np.concatenate(cols).astype(np.int64)
    best, b1, b2, b3 = _cover3(Wb, full, cost.astype(np.float64), ptr, lst, cnt)
    ch = [int(x) for x in (b1, b2, b3) if x >= 0]
    return ch, best


def ilp_energy(A, cost, p, time_limit=300):
    """全覆盖且站数 = p 的最小往返能耗站址：min Σ cost·x  s.t. 每类需求点至少被 1 站覆盖，Σx = p。"""
    n_c, n_k = A.shape
    cons = [LinearConstraint(csr_matrix(A.T.astype(float)), lb=np.ones(n_k), ub=np.inf),
            LinearConstraint(csr_matrix(np.ones((1, n_c))), p, p)]
    res = milp(cost, constraints=cons, integrality=np.ones(n_c), bounds=Bounds(0, 1),
               options={'time_limit': time_limit, 'disp': False})
    x = np.round(res.x).astype(int) if res.x is not None else np.zeros(n_c, int)
    return list(np.nonzero(x)[0]), res


def main():
    """分层选址模型（选址层）：
        第 1 层 min 站数 s.t. ESS（O01 往返）全覆盖 —— p=2 的最大覆盖精确枚举 < 100% ⇒ p* ≥ 3；采用站址 W/E/N1 全覆盖 ⇒ p* = 3；
        第 2 层 站数 = 3，max 全部需求点（含 ≤6 km 站间航段）覆盖 —— W/E/N1 覆盖 100%，达到上界 ⇒ 第 2 层最优；
        第 3 层 全覆盖且 3 站，min 往返飞行能耗 —— ILP（HiGHS）。
    对照方法：贪心集合覆盖、ILP 集合覆盖（min 站数 + ε·能耗）、MCLP(p=2) 精确枚举。"""
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    bits, C, n = d['bits'], d['cand'], len(d['P'])
    legs = [str(x) for x in d['legs']]
    leg_of = np.array([legs[i] for i in d['leg']])
    need = ~d['direct']
    ess = need & np.array([s.startswith('O01-') or s.endswith('-O01') for s in leg_of])
    E_fly = np.array([relay_path(float(c[0]), float(c[1]), float(c[3])).E_fly for c in C])
    rows, picks = [], {}
    sets = {'ESS(O01往返)': ess, 'ALL(含站间≤6km)': need}

    def add(row, key, lst):
        rows.append(row)
        picks[key] = lst
        print('   ', row, flush=True)
    for set_name, sel in sets.items():
        t0 = time.time()
        A, w, cidx = reduce_problem(bits, n, sel, E_fly)
        cost = E_fly[cidx]
        print(f'[{set_name}] 需求点 {int(sel.sum())} → {A.shape[1]} 类；候选 {len(C)} → {A.shape[0]}（化简 {time.time() - t0:.1f}s）',
              flush=True)
        t0 = time.time()
        ch, unc = greedy(A, w, cost)
        add([set_name, '贪心集合覆盖', len(ch), f'{1 - w[unc].sum() / w.sum():.4f}', round(cost[ch].sum(), 4),
             round(time.time() - t0, 2), ''], (set_name, 'greedy'), [int(cidx[i]) for i in ch])
        t0 = time.time()
        ch4, v4 = mclp2_exact(bits, cidx, sel)
        add([set_name, 'MCLP(p=2)精确枚举', 2, f'{v4 / sel.sum():.4f}', round(E_fly[ch4].sum(), 4), round(time.time() - t0, 2),
             f'未覆盖 {int(sel.sum() - v4)} 点（两站不能全覆盖 ⇒ 全覆盖至少 3 站）'], (set_name, 'mclp2_enum'), ch4)
        t0 = time.time()
        ch5, e5 = cover3_exact(A, cost)
        cov5 = (A[ch5].any(0) * w).sum() / w.sum() if ch5 else 0.0
        add([set_name, '分层模型第3层(≤3站全覆盖,min能耗)精确分支搜索', len(ch5), f'{cov5:.4f}', round(float(e5), 4),
             round(time.time() - t0, 2), '最难覆盖类分支 + 能耗界剪枝，全局最优'],
            (set_name, 'cover3_min_energy'), [int(cidx[i]) for i in ch5])
        t0 = time.time()
        ch2, res = ilp_cover(A, cost, time_limit=120)
        cov2 = (A[ch2].any(0) * w).sum() / w.sum() if ch2 else 0.0
        add([set_name, '精确ILP集合覆盖(min站数+ε能耗, HiGHS)', len(ch2), f'{cov2:.4f}', round(cost[ch2].sum(), 4),
             round(time.time() - t0, 2), f'status={res.status}'], (set_name, 'ilp'), [int(cidx[i]) for i in ch2])
    with open(OUT / 'summary.csv', 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['需求点集', '方法', '站数', '覆盖率(按点)', '往返飞行能耗和kWh', '求解时间s', '备注'])
        wr.writerows(rows)
        UA = np.zeros(n, bool)
        for i in ADOPTED.values():
            UA |= dense(bits[[i]], n)[0]
        for sn, sel in sets.items():
            wr.writerow([sn, '采用站址 W/E/N1（W 为 250 m 网格候选，D-025 精修为 270 m）', 3,
                         f'{(UA & sel).sum() / sel.sum():.4f}', round(float(E_fly[list(ADOPTED.values())].sum()), 4), '',
                         '全覆盖 ⇒ 分层模型第 1、2 层最优'])
    with open(OUT / 'chosen_stations.csv', 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['需求点集', '方法', '经度', '纬度', '悬停海拔m', '离地高度m', '往返飞行能耗kWh'])
        for (sn, mth), lst in picks.items():
            for i in lst:
                wr.writerow([sn, mth, round(C[i, 0], 6), round(C[i, 1], 6), round(C[i, 2], 2), C[i, 3], round(E_fly[i], 4)])
    compare_adopted(bits, n, sets, picks, C, E_fly)
    cnt_ess = dense_count(bits, n, ess)
    cnt_all = dense_count(bits, n, need)
    key = {}
    for i in range(len(C)):
        k = (int(C[i, 5]), int(C[i, 6]))
        if k not in key or cnt_ess[i] > cnt_ess[key[k]]:
            key[k] = i
    with open(OUT / 'cand_heat.csv', 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['经度', '纬度', '最佳离地高度m', '覆盖O01往返需求点数', '覆盖全部需求点数', 'O01往返需求点总数', '全部需求点总数'])
        for (r_, c_), i in sorted(key.items()):
            wr.writerow([round(C[i, 0], 6), round(C[i, 1], 6), C[i, 3], int(cnt_ess[i]), int(cnt_all[i]),
                         int(ess.sum()), int(need.sum())])
    write_alt()
    print('输出', OUT)


def dense_count(bits, n, sel):
    out = np.zeros(bits.shape[0], np.int64)
    for s in range(0, bits.shape[0], 5000):
        out[s:s + 5000] = (dense(bits[s:s + 5000], n) & sel).sum(1)
    return out


ROLE_SITES = {'W': ('S003', 'S015'), 'E': ('S010', 'S012', 'S014'), 'N': ('S004',)}   # 各角色必须覆盖的服务区悬停点


def write_alt():
    """由 chosen_stations.csv 中的三站方案按悬停点覆盖分配角色（W/E/N），写 alt_stations.json，供 P1 流水线对比。"""
    import itertools
    import json
    from common import comm
    rows = list(csv.DictReader(open(OUT / 'chosen_stations.csv', encoding='utf-8-sig')))
    groups = {}
    for r in rows:
        groups.setdefault(f"{r['需求点集'][:3]}-{r['方法']}", []).append((float(r['经度']), float(r['纬度']), float(r['离地高度m']),
                                                                       float(r['悬停海拔m'])))
    H = {s: comm.hover_pos(s) for sites in ROLE_SITES.values() for s in sites}
    out = {}
    for name, st in groups.items():
        if len(st) != 3:
            continue
        cov = [{s for s in H if comm.access_ok(H[s], (lon, lat, z))} for lon, lat, agl, z in st]
        best = max(itertools.permutations(range(3)),
                   key=lambda pm: sum(len(set(ROLE_SITES[r]) & cov[i]) for r, i in zip('WEN', pm)))
        score = sum(len(set(ROLE_SITES[r]) & cov[i]) for r, i in zip('WEN', best))
        out[name] = {r: list(st[i][:3]) for r, i in zip('WEN', best)}
        print(name, '角色覆盖', score, '/', sum(len(v) for v in ROLE_SITES.values()), out[name])
    (OUT / 'alt_stations.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    own = Path(__file__).resolve().parent / 'alt_stations.json'       # 程序包自带的冻结站址定义（Q3 以它为准）
    if own.exists():
        same = json.loads(own.read_text(encoding='utf-8')) == json.loads(json.dumps(out))
        print('与程序包自带 q3/alt_stations.json：', '一致' if same else '不一致（Q3 求解以程序包自带版本为准，请核对）')
    return out


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'alt':
        write_alt()
    else:
        main()
