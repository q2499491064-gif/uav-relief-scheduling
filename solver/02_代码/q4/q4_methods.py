# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题四：分区算法对比。所有方法输出分区（位掩码元组），统一用 q4_core.evaluate 评价。

  ★ 精确穷举：枚举全部集合划分，字典序（缺口→资源总量→CV→紧凑度）取最优
    CP-SAT 分区模型：原子单元→任务组指派 + 各组各类资源峰值的线性约束，字典序（缺口→资源总量→组工作量平方和，与 CV 同序）
    谱聚类：在"资源共享收益图"上做归一化谱聚类（Ng-Jordan-Weiss）
    k-medoids：按服务区地理位置聚类（传统"按片区划分"）
    贪心均衡（LPT）：按运输机占用时长降序，逐个放入当前负荷最小的组
"""
import itertools
import math
import time

import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'                    # 数值库单线程
import numpy as np

from q4_core import RES_TYPES, WORK_KEYS, iter_partitions, evaluate, compactness, lex_order


def canon(labels, K):
    """标签 → 规范位掩码元组（块按最低位升序）；空块返回 None"""
    masks = [0] * K
    for i, l in enumerate(labels):
        masks[l] |= (1 << i)
    if any(m == 0 for m in masks):
        return None
    return tuple(sorted(masks, key=lambda m: m & -m))


# ------------------------------------------------------------------ ★ 精确穷举
def exact(inst, K, chunk=200000, cv_max=None):
    """分块枚举全部集合划分，逐块取字典序最优（缺口 → 资源总量 → CV → 紧凑度），内存与分区总数无关。
    cv_max 给定时只在"运输机占用时长 CV ≤ cv_max"的分区中选（均衡约束，规则 B）"""
    t0 = time.perf_counter()
    best_key, best_part, count = None, None, 0
    for P in iter_partitions(inst.n, K, chunk):
        count += len(P)
        if cv_max is not None:
            ev0 = evaluate(inst, P, full=False)
            P = P[ev0['cv'] <= cv_max + 1e-12]
            if len(P) == 0:
                continue
        ev = evaluate(inst, P, full=False)
        comp = compactness(inst, P)
        i = lex_order(ev, comp)[0]
        key = (int(ev['gap_sum'][i]), int(ev['tot_sum'][i]), round(float(ev['cv'][i]), 9), float(comp[i]))
        if best_key is None or key < best_key:
            best_key, best_part = key, tuple(int(m) for m in P[i])
    return best_part, time.perf_counter() - t0, count


# ------------------------------------------------------------------ CP-SAT 分区模型
def cpsat(inst, K, time_limit=60.0, workers=8, cv_max=None):
    from ortools.sat.python import cp_model
    t0 = time.perf_counter()
    n = inst.n
    m = cp_model.CpModel()
    a = [[m.NewBoolVar(f'a{i}_{k}') for k in range(K)] for i in range(n)]
    for i in range(n):
        m.AddExactlyOne(a[i])
    for k in range(K):
        m.AddBoolOr([a[i][k] for i in range(n)])                    # 每组非空
    m.Add(a[0][0] == 1)                                             # 对称性破除
    for i in range(1, n):                                           # 单元 i 只能进入 0..i 号组
        for k in range(i + 1, K):
            m.Add(a[i][k] == 0)
    N = {}
    # 运输类：各组在各事件时刻的占用之和 ≤ 该组资源数
    for tj, t in enumerate(RES_TYPES[:6]):
        allv = [iv for u in range(n) for iv in inst.iv[t][u]]
        if not allv:
            for k in range(K):
                N[k, t] = m.NewConstant(0)
            continue
        grid = sorted({x for x, _ in allv})
        prof = [[sum(1 for (x, y) in inst.iv[t][u] if x <= g < y) for g in grid] for u in range(n)]
        for k in range(K):
            N[k, t] = m.NewIntVar(0, 50, f'N{k}{t}')
            for gi in range(len(grid)):
                m.Add(N[k, t] >= sum(prof[u][gi] * a[u][k] for u in range(n) if prof[u][gi]))
    # 中继类：组 k 需要中继架次 r（副本）当且仅当组内有单元用到 r
    R = len(inst.relay_ids)
    y = [[m.NewBoolVar(f'y{r}_{k}') for k in range(K)] for r in range(R)]
    for r in range(R):
        for k in range(K):
            users = [u for u in range(n) if inst.rmask[u] >> r & 1]
            for u in users:
                m.AddImplication(a[u][k], y[r][k])
            if not users:
                m.Add(y[r][k] == 0)
    for t, ivs in (('RU', inst.riv_u), ('RE', inst.riv_e)):
        grid = sorted({x for x, _ in ivs})
        for k in range(K):
            N[k, t] = m.NewIntVar(0, 50, f'N{k}{t}')
            for g in grid:
                act = [r for r in range(R) if ivs[r][0] <= g < ivs[r][1]]
                if act:
                    m.Add(N[k, t] >= sum(y[r][k] for r in act))
    G = {}
    for t in RES_TYPES:
        G[t] = m.NewIntVar(0, 200, f'G{t}')
        m.Add(G[t] >= sum(N[k, t] for k in range(K)) - int(inst.stock[RES_TYPES.index(t)]))
    gap_sum = sum(G.values())
    tot_sum = sum(N.values())
    wj = WORK_KEYS.index('uav_time')
    W = [int(round(inst.work[u, wj])) for u in range(n)]
    Wk = [m.NewIntVar(0, sum(W), f'W{k}') for k in range(K)]
    for k in range(K):
        m.Add(Wk[k] == sum(W[u] * a[u][k] for u in range(n)))
    sq = []                                                         # 组工作量平方和：K 固定时与 CV 同序
    for k in range(K):
        s2 = m.NewIntVar(0, sum(W) ** 2, f'sq{k}')
        m.AddMultiplicationEquality(s2, [Wk[k], Wk[k]])
        sq.append(s2)
    if cv_max is not None:                                          # CV ≤ c  ⇔  Σ W_k² ≤ (Σ W)²(1 + c²)/K
        m.Add(sum(sq) <= int(math.floor(sum(W) ** 2 * (1 + cv_max ** 2) / K)))
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = workers
    solver.parameters.max_time_in_seconds = time_limit
    status = []
    for obj in (gap_sum, tot_sum, sum(sq)):
        m.Minimize(obj)
        st = solver.Solve(m)
        status.append(solver.StatusName(st))
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):         # 例如均衡约束下无可行分区
            return None, time.perf_counter() - t0, '/'.join(status)
        val = int(round(solver.ObjectiveValue()))
        m.Add(obj <= val)
    labels = [next(k for k in range(K) if solver.Value(a[i][k])) for i in range(n)]
    return canon(labels, K), time.perf_counter() - t0, '/'.join(status)


# ------------------------------------------------------------------ 谱聚类（资源共享收益图）
def pooling_graph(inst):
    """边权 w_ij = sum_t [need_t(i) + need_t(j) - need_t(i∪j)] ≥ 0：两单元同组可共享的资源数"""
    n = inst.n
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = 1 << i, 1 << j
            W[i, j] = W[j, i] = float((inst.need[a] + inst.need[b] - inst.need[a | b]).sum())
    return W


def _kmeans(X, K, rng, iters=100):
    C = X[rng.choice(len(X), K, replace=False)]
    lab = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        new = d.argmin(1)
        if (new == lab).all() and _ > 0:
            break
        lab = new
        for k in range(K):
            if (lab == k).any():
                C[k] = X[lab == k].mean(0)
    return lab, ((X - C[lab]) ** 2).sum()


def spectral(inst, K, seeds=20, cv_max=None):
    t0 = time.perf_counter()
    W = pooling_graph(inst) + 1e-6                     # 微小正则，保证图连通
    np.fill_diagonal(W, 0.0)
    d = W.sum(1)
    Dm = np.diag(1 / np.sqrt(d))
    L = np.eye(inst.n) - Dm @ W @ Dm
    vals, vecs = np.linalg.eigh(L)
    X = vecs[:, :K]
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    best = None
    for sd in range(seeds):
        lab, sse = _kmeans(X, K, np.random.default_rng(sd))
        part = canon(lab, K)
        if part is not None and (best is None or sse < best[0]):
            best = (sse, part)
    return best[1], time.perf_counter() - t0, f'特征值 {np.round(vals[:K + 1], 3).tolist()}'


# ------------------------------------------------------------------ k-medoids（地理）
def kmedoids_geo(inst, K, cv_max=None):
    t0 = time.perf_counter()
    xy = inst.data['xy']
    lat0 = np.mean([v[1] for v in xy.values()])
    kx = 111.32 * math.cos(math.radians(lat0))
    P = np.array([[np.mean([xy[s][0] for s in u]) * kx, np.mean([xy[s][1] for s in u]) * 110.57] for u in inst.units])
    wts = np.array([len(u) for u in inst.units], float)
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    best = None
    for med in itertools.combinations(range(inst.n), K):          # 规模很小，穷举全部 medoid 组合，得到 k-medoids 目标的全局最优（PAM 只是其局部搜索）
        lab = D[:, list(med)].argmin(1)
        cost = float((wts * D[np.arange(inst.n), np.array(med)[lab]]).sum())
        part = canon(lab, K)
        if part is not None and (best is None or cost < best[0]):
            best = (cost, part)
    return best[1], time.perf_counter() - t0, f'加权距离和 {best[0]:.2f} km'


# ------------------------------------------------------------------ 贪心均衡（LPT）
def greedy_lpt(inst, K, cv_max=None):
    t0 = time.perf_counter()
    wj = WORK_KEYS.index('uav_time')
    order = np.argsort(-inst.work[:, wj])
    load = np.zeros(K)
    lab = np.zeros(inst.n, dtype=int)
    for u in order:
        k = int(load.argmin())
        lab[u] = k
        load[k] += inst.work[u, wj]
    return canon(lab, K), time.perf_counter() - t0, ''


METHODS = [('★精确穷举', exact), ('CP-SAT分区模型', cpsat), ('谱聚类(共享收益图)', spectral),
           ('k-medoids(地理)', kmedoids_geo), ('贪心均衡(LPT)', greedy_lpt)]
