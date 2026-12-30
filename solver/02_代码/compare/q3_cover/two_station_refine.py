# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题三"最少 3 站"的两站局部加密检验。

原结论：在候选网格（水平每 4 像元约 120 m，离地 50–300 m 每 50 m 一档，回传可用的 42264 个候选）上，
        两站对必要集合 Q^ESS（O01 往返航段上直连不可用的 2052 个需求点）最多覆盖 2050 点，所以 2 站不可行。
本检验：
  1. 原网格上列出覆盖必要集合 ≥ THR（2048）点的全部两站组合，取其中出现的全部站（按覆盖模式展开到原候选）；
  2. 在每个这样的站周围 ±2 个网格步长内加密：水平每 1 像元（约 30 m），离地高度在 [h−100, h+100] ∩ [50, 300] 内
     每 10 m 一档；筛掉回传不可用的点；
  3. 在"原网格 ∪ 加密候选"上重算必要集合覆盖（common.comm.link_bits，门限 L_TR，与 relay_cov.npz 同一口径；
     先对原网格抽样复算，逐位核对与 relay_cov.npz 一致），再求两站最大覆盖：
     - 覆盖模式去重，剔除被支配的模式（覆盖为另一模式的真子集），不影响最优值；
     - 按覆盖数降序枚举站对，cnt[a] + cnt[b] ≤ 当前最好值时剪枝，得到精确的两站最大覆盖及达到它的全部模式对；
     - 另用"最难覆盖点分支"独立判定是否存在覆盖全部 2052 点的站对（两法须一致）。
  4. 补充（第二轮）：最好站对总是漏同一处（S004 交接悬停点）。两站要全覆盖，必有一站覆盖这个瓶颈点，
     所以再对"含覆盖瓶颈点的站、覆盖 ≥ 该类最好值 − 2"的站对涉及的站同样加密，然后重算（第一轮的阈值也是最好值 − 2）。
判定规则：仍无两站组合覆盖 2052 点 → "加密到水平 30 m、离地 10 m 仍需 3 站"；
                         找到 → 只写进模型的不足与改进，正式结果不变。

用法：python two_station_refine.py [--thr 2048] [--threads 4]
输出：03_结果/compare/q3_cover/two_station_refine.json（汇总）、two_station_refine_pairs.csv（原网格与两轮加密后的最好站对）。
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--thr', type=int, default=2048)
ap.add_argument('--threads', type=int, default=4)
ARGS = ap.parse_args()
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'                                           # 数值库单线程
os.environ['NUMBA_NUM_THREADS'] = str(ARGS.threads)               # 线程数（命令行参数）
import csv                                                         # noqa: E402
import json                                                        # noqa: E402
import time                                                        # noqa: E402
from pathlib import Path                                           # noqa: E402

import numpy as np                                                 # noqa: E402
from numba import njit, prange                                     # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / '02_代码'))
from common import comm                                            # noqa: E402
from common import scenario as sc                                  # noqa: E402

OUT = ROOT / '03_结果' / 'compare' / 'q3_cover'
COV = ROOT / '03_结果' / 'q3' / 'relay_cov.npz'
STEP, AGL_STEP = 4, 50.0               # 原网格：水平 4 像元，离地 50 m 一档
FINE_H, FINE_Z = 1, 10.0               # 加密：水平 1 像元，离地 10 m 一档
REACH = 2                              # ±2 个网格步长
AGL_MIN, AGL_MAX = 50.0, float(sc.RELAY.h_max)
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


@njit(cache=True)
def _pc(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True)
def rowcnt(W):
    out = np.zeros(W.shape[0], np.int64)
    for i in range(W.shape[0]):
        s = 0
        for k in range(W.shape[1]):
            s += _pc(W[i, k])
        out[i] = s
    return out


@njit(cache=True, parallel=True)
def dominated(W, cnt):
    """W 已去重且按 cnt 降序：i 被支配 ⇔ 存在 j，cnt[j] > cnt[i] 且 覆盖(i) ⊆ 覆盖(j)。"""
    n, w = W.shape
    out = np.zeros(n, np.bool_)
    for i in prange(n):
        for j in range(n):
            if cnt[j] <= cnt[i]:
                break
            sub = True
            for k in range(w):
                if W[i, k] & ~W[j, k]:
                    sub = False
                    break
            if sub:
                out[i] = True
                break
    return out


@njit(cache=True, parallel=True)
def best_pair_counts(W, cnt, lb):
    """W 按 cnt 降序。对每个 a 求 max_b>a |W[a] ∪ W[b]|（只看 cnt[a]+cnt[b] > lb 的 b，否则记 lb）。"""
    K = W.shape[0]
    best = np.full(K, lb, np.int64)
    for a in prange(K):
        if cnt[a] + cnt[0] <= lb:
            continue
        cur = lb
        for b in range(a + 1, K):
            if cnt[a] + cnt[b] <= cur:
                break
            s = 0
            for k in range(W.shape[1]):
                s += _pc(W[a, k] | W[b, k])
            if s > cur:
                cur = s
        best[a] = cur
    return best


@njit(cache=True)
def pairs_at(W, cnt, a_list, target):
    """列出 a ∈ a_list 与其后 b 覆盖数 = target 的全部模式对。"""
    out = []
    for a in a_list:
        for b in range(a + 1, W.shape[0]):
            if cnt[a] + cnt[b] < target:
                break
            s = 0
            for k in range(W.shape[1]):
                s += _pc(W[a, k] | W[b, k])
            if s == target:
                out.append((a, b))
    return out


@njit(cache=True)
def full_cover_exists(W, npts):
    """最难覆盖点分支：是否存在两行 a、b 使 W[a] | W[b] 覆盖全部 npts 点。返回 (存在, a, b)。"""
    K, w = W.shape
    # 最难覆盖的点：被最少行覆盖
    cov = np.zeros(npts, np.int64)
    for i in range(K):
        for j in range(npts):
            if (W[i, j >> 6] >> np.uint64(j & 63)) & np.uint64(1):
                cov[j] += 1
    p = np.argmin(cov)
    full = np.zeros(w, np.uint64)
    for j in range(npts):
        full[j >> 6] |= np.uint64(1) << np.uint64(j & 63)
    for a in range(K):
        if not ((W[a, p >> 6] >> np.uint64(p & 63)) & np.uint64(1)):
            continue
        for b in range(K):
            ok = True
            for k in range(w):
                if (W[a, k] | W[b, k]) != full[k]:
                    ok = False
                    break
            if ok:
                return True, a, b
    return False, -1, -1


@njit(cache=True, parallel=True)
def best_with_point(W, j):
    """W 为非支配模式。在覆盖点 j 的行 a 中求 max_b |W[a] ∪ W[b]|（支配关系保证只看非支配模式不丢最优）。
    返回 (覆盖 j 的行数, 最好值)。"""
    K, w = W.shape
    word, bit = j >> 6, np.uint64(j & 63)
    hit = np.zeros(K, np.bool_)
    for a in range(K):
        hit[a] = ((W[a, word] >> bit) & np.uint64(1)) == np.uint64(1)
    best = np.zeros(K, np.int64)
    for a in prange(K):
        if not hit[a]:
            continue
        cur = 0
        for b in range(K):
            s = 0
            for k in range(w):
                s += _pc(W[a, k] | W[b, k])
            if s > cur:
                cur = s
        best[a] = cur
    return int(hit.sum()), int(best.max())


def ess_bits_from_cov(z, ie):
    bits, n = z['bits'], len(z['P'])
    nw = (len(ie) + 63) // 64
    E = np.zeros((len(bits), nw), np.uint64)
    for s in range(0, len(bits), 4000):
        blk = np.unpackbits(bits[s:s + 4000].view(np.uint8), axis=1, bitorder='little')[:, :n][:, ie]
        pad = np.zeros((blk.shape[0], nw * 64), np.uint8)
        pad[:, :blk.shape[1]] = blk
        E[s:s + 4000] = np.packbits(pad, axis=1, bitorder='little').view(np.uint64)
    return E


def max_pair(E, npts, tag):
    """精确的两站最大覆盖。返回 dict（最好值、达到它的模式对的候选下标样例、漏点、统计）。"""
    U, inv = np.unique(E, axis=0, return_inverse=True)
    inv = inv.ravel()
    cu = rowcnt(U)
    o = np.argsort(-cu, kind='stable')
    U, cu = np.ascontiguousarray(U[o]), cu[o]
    rank = np.empty(len(o), np.int64)
    rank[o] = np.arange(len(o))
    cand_rank = rank[inv]
    dom = dominated(U, cu)
    keep = np.flatnonzero(~dom)
    V, cv = np.ascontiguousarray(U[keep]), cu[keep]
    log(f'[{tag}] 候选 {len(E)} → 覆盖模式 {len(U)} → 非支配 {len(V)}；单站最多 {cv[0]}')
    top = min(300, len(V))                                          # 启发式下界：前 300 个模式两两组合
    lb0 = int(best_pair_counts(np.ascontiguousarray(V[:top]), cv[:top], 0).max())
    bp = best_pair_counts(V, cv, lb0 - 1)                           # 剪枝：只看 cnt[a]+cnt[b] ≥ lb0 的站对
    best = int(bp.max())
    assert best >= lb0
    a_list = np.flatnonzero(bp == best)
    prs = pairs_at(V, cv, a_list, best)
    ex, fa, fb = full_cover_exists(V, npts)
    log(f'[{tag}] 两站最大覆盖 {best}/{npts}，达到它的非支配模式对 {len(prs)} 个；全覆盖站对存在：{ex}')
    assert ex == (best == npts)
    # 模式对 → 候选下标（每个模式取全部候选）
    orig_of = {int(k): np.flatnonzero(cand_rank == keep[k]) for pr in prs for k in pr}
    return dict(best=best, pairs=[(orig_of[a], orig_of[b]) for a, b in prs], n_cand=int(len(E)), n_pat=int(len(U)),
                n_nondom=int(len(V)), single_max=int(cv[0]), V=V, cv=cv)


def patterns(E):
    """覆盖模式去重并按覆盖数降序。返回 (U, cnt, 每个候选的模式名次)。"""
    U, inv = np.unique(E, axis=0, return_inverse=True)
    inv = inv.ravel()
    cu = rowcnt(U)
    o = np.argsort(-cu, kind='stable')
    rank = np.empty(len(o), np.int64)
    rank[o] = np.arange(len(o))
    return np.ascontiguousarray(U[o]), cu[o], rank[inv]


class Universe:
    """候选全集（原网格 + 各轮加密），用 (行, 列, 离地档) 占用数组去重。"""

    def __init__(self, C0, E0, Pe):
        self.nh = int(round((AGL_MAX - AGL_MIN) / FINE_Z)) + 1
        self.have = np.zeros((sc.DEM.nr, sc.DEM.nc, self.nh), bool)
        self.Pe = Pe
        self.C, self.E = C0, E0
        self._mark(C0)

    def _k(self, h):
        return np.round((np.asarray(h) - AGL_MIN) / FINE_Z).astype(int)

    def _mark(self, C):
        self.have[C[:, 5].astype(int), C[:, 6].astype(int), self._k(C[:, 3])] = True

    def refine(self, S):
        """在候选 S（全集下标）周围 ±REACH 个网格步长内加密，返回 (标记位置数, 其中已在全集的, 新增回传可用数)。"""
        occ = np.zeros_like(self.have)
        d = REACH * STEP
        for i in S:
            r, c, h = int(self.C[i, 5]), int(self.C[i, 6]), float(self.C[i, 3])
            k0 = int(self._k(max(AGL_MIN, h - REACH * AGL_STEP)))
            k1 = int(self._k(min(AGL_MAX, h + REACH * AGL_STEP)))
            occ[max(0, r - d):r + d + 1:FINE_H, max(0, c - d):c + d + 1:FINE_H, k0:k1 + 1] = True
        n_mark = int(occ.sum())
        occ &= ~self.have
        RR, CC, KK = np.nonzero(occ)
        del occ
        HH = AGL_MIN + FINE_Z * KK
        lon, lat = sc.DEM.center(RR, CC)
        zg = sc.DEM.z[RR, CC]
        Cn = np.column_stack([lon, lat, zg + HH, HH, zg, RR, CC])
        self.have[RR, CC, KK] = True                      # 回传不可用的位置也记为已看过
        Cn = Cn[comm.backhaul_ok_many(Cn[:, :3])]
        En = np.zeros((len(Cn), self.E.shape[1]), np.uint64)
        for s in range(0, len(Cn), 20000):
            En[s:s + 20000] = comm.link_bits(Cn[s:s + 20000, :3], self.Pe, comm.L_TR)
        self.C = np.concatenate([self.C, Cn])
        self.E = np.concatenate([self.E, En])
        return n_mark, n_mark - len(RR), len(Cn)


def main():
    z = np.load(COV)
    C0, P = z['cand'], z['P']
    legs = [str(x) for x in z['legs']]
    leg_of = np.array([legs[i] for i in z['leg']])
    need = ~z['direct']
    ess = need & np.array([s.startswith('O01-') or s.endswith('-O01') for s in leg_of])
    ie = np.flatnonzero(ess)
    Pe = P[ie]
    npts = len(ie)
    log(f'必要集合 {npts} 点；原候选 {len(C0)}')
    E0 = ess_bits_from_cov(z, ie)
    # 复算核对：原网格抽样 3000 个候选
    rng = np.random.default_rng(20260924)
    smp = rng.choice(len(C0), 3000, replace=False)
    chk = comm.link_bits(C0[smp, :3], Pe, comm.L_TR)
    assert (chk == E0[smp]).all(), 'common.comm 与 relay_cov.npz 不一致'
    log('原网格抽样 3000 个候选复算，逐位与 relay_cov.npz 一致')
    uni = Universe(C0, E0, Pe)
    stages, rows = [], []

    def analyse(tag):
        R = max_pair(uni.E, npts, tag)
        miss_sets = set()
        for A_, B_ in R['pairs']:
            u = uni.E[A_[0]] | uni.E[B_[0]]
            miss_sets.add(tuple(np.flatnonzero(~np.unpackbits(u.view(np.uint8), bitorder='little')[:npts]
                                               .astype(bool)).tolist()))
        miss = sorted(set().union(*miss_sets))
        mp = [dict(航段=leg_of[ie[j]], 阶段=int(z['phase'][ie[j]]), 经度=round(float(Pe[j, 0]), 6),
                   纬度=round(float(Pe[j, 1]), 6), 海拔m=round(float(Pe[j, 2]), 1)) for j in miss]
        neck = []
        for j, info in zip(miss, mp):
            ncov = int(((uni.E[:, j >> 6] >> np.uint64(j & 63)) & np.uint64(1)).sum())
            nrow, bw = best_with_point(R['V'], int(j))
            neck.append(dict(info, 覆盖它的候选数=ncov, 覆盖它的非支配模式数=nrow, 含覆盖它的站的两站最多覆盖=bw))
        log(f'[{tag}] 瓶颈点：' + '；'.join(f"{x['航段']} 阶段{x['阶段']}：{x['覆盖它的候选数']} 个候选能覆盖，"
                                         f"含这类站的两站最多覆盖 {x['含覆盖它的站的两站最多覆盖']}" for x in neck))
        st = dict(候选集=tag, 候选数=R['n_cand'], 覆盖模式数=R['n_pat'], 非支配模式数=R['n_nondom'],
                  单站最多覆盖=R['single_max'], 两站最多覆盖=R['best'], 必要集合点数=npts,
                  达到最好值的非支配模式对数=len(R['pairs']), 各最好站对的漏点集合种数=len(miss_sets),
                  最好站对漏点=mp, 瓶颈点=neck)
        stages.append(st)
        for A_, B_ in R['pairs']:
            for a in A_[:3]:
                for b in B_[:3]:
                    rows.append([tag, R['best'], npts] + [round(float(uni.C[a, k]), 6) for k in (0, 1)] + [uni.C[a, 3]] +
                                [round(float(uni.C[b, k]), 6) for k in (0, 1)] + [uni.C[b, 3]] + [len(A_), len(B_)])
        return R, miss, neck

    # 0. 原网格
    R0, miss0, neck0 = analyse('原网格')
    # 1. 第一轮：原网格上覆盖 ≥ THR 的站对涉及的站
    Us, cus, crank = patterns(uni.E)
    pl = pairs_ge(Us, cus, ARGS.thr)
    S1 = np.flatnonzero(np.isin(crank, np.unique(pl[:, :2])))
    log(f'第一轮：原网格上覆盖 ≥ {ARGS.thr} 的站对（按覆盖模式）{len(pl)} 个，涉及候选 {len(S1)} 个')
    m1, o1, n1 = uni.refine(S1)
    log(f'第一轮加密：{m1} 个位置（{o1} 个已在全集），新增回传可用 {n1} 个')
    R1, miss1, neck1 = analyse('第一轮加密后')
    # 2. 第二轮（补充）：两站要全覆盖，必有一站覆盖瓶颈点 j*；对"含覆盖 j* 的站、覆盖 ≥ 该类最好值 − 2"的站对同样加密
    j = int(miss1[0])
    thr2 = neck1[0]['含覆盖它的站的两站最多覆盖'] - (R0['best'] - ARGS.thr)
    Us, cus, crank = patterns(uni.E)
    pl2 = pairs_with_point_ge(Us, cus, j, thr2)
    S2 = np.flatnonzero(np.isin(crank, np.unique(pl2[:, :2])))
    log(f'第二轮：含覆盖瓶颈点的站、覆盖 ≥ {thr2} 的站对（按覆盖模式）{len(pl2)} 个，涉及候选 {len(S2)} 个')
    m2, o2, n2 = uni.refine(S2)
    log(f'第二轮加密：{m2} 个位置（{o2} 个已在全集），新增回传可用 {n2} 个')
    R2, miss2, neck2 = analyse('第二轮加密后')
    summ = {st['候选集']: st for st in stages}
    summ['设置'] = dict(
        第一轮=dict(阈值=ARGS.thr, 站对数_按模式=int(len(pl)), 涉及候选=int(len(S1)), 加密位置数=m1, 其中已在全集=o1,
                 新增回传可用=n1),
        第二轮=dict(瓶颈点=f'{leg_of[ie[j]]} 阶段 {int(z["phase"][ie[j]])}', 阈值=int(thr2), 站对数_按模式=int(len(pl2)),
                 涉及候选=int(len(S2)), 加密位置数=m2, 其中已在全集=o2, 新增回传可用=n2),
        加密=f'各站周围 ±{REACH} 个网格步长；水平每 {FINE_H} 像元，离地 [{AGL_MIN:g}, {AGL_MAX:g}] m 内每 {FINE_Z:g} m',
        复核='原网格抽样 3000 个候选用 common.comm.link_bits 复算，逐位与 relay_cov.npz 一致；'
            '两站最大覆盖由剪枝枚举与最难覆盖点分支两法独立给出，结论一致',
        用时_s=round(time.time() - T0, 1))
    best = max(R1['best'], R2['best'])
    summ['结论'] = ('两轮加密后仍无两站组合覆盖全部必要集合：最少站数 3 在加密后仍成立' if best < npts
                  else '加密后存在两站组合覆盖全部必要集合（须先报总控，D-049）')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'two_station_refine.json').write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding='utf-8')
    with open(OUT / 'two_station_refine_pairs.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['候选集', '两站最多覆盖', '必要集合点数', '站a经度', '站a纬度', '站a离地m', '站b经度', '站b纬度', '站b离地m',
                    '同模式候选数a', '同模式候选数b'])
        w.writerows(rows)
    log(summ['结论'])
    log(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ('最好站对漏点', '瓶颈点')} if isinstance(v, dict) else v
                    for k, v in summ.items()}, ensure_ascii=False))


@njit(cache=True)
def pairs_with_point_ge(W, cnt, j, thr):
    """W 按 cnt 降序：列出 a 覆盖点 j、|W[a] ∪ W[b]| ≥ thr 的全部模式对 (a, b, 覆盖数)。"""
    cap = 2000000
    out = np.zeros((cap, 3), np.int64)
    m = 0
    K = W.shape[0]
    word, bit = j >> 6, np.uint64(j & 63)
    for a in range(K):
        if ((W[a, word] >> bit) & np.uint64(1)) == np.uint64(0):
            continue
        if cnt[a] + cnt[0] < thr:
            break
        for b in range(K):
            if cnt[a] + cnt[b] < thr:
                break
            if b == a:
                continue
            s = 0
            for k in range(W.shape[1]):
                s += _pc(W[a, k] | W[b, k])
            if s >= thr:
                if m >= cap:
                    raise ValueError('站对过多')
                out[m, 0] = a
                out[m, 1] = b
                out[m, 2] = s
                m += 1
    return out[:m].copy()


@njit(cache=True)
def pairs_ge(W, cnt, thr):
    """W 按 cnt 降序：列出覆盖 ≥ thr 的全部模式对 (a, b, 覆盖数)，最多 cap 个。"""
    cap = 2000000
    out = np.zeros((cap, 3), np.int64)
    m = 0
    K = W.shape[0]
    for a in range(K):
        if cnt[a] + cnt[0] < thr:
            break
        for b in range(a + 1, K):
            if cnt[a] + cnt[b] < thr:
                break
            s = 0
            for k in range(W.shape[1]):
                s += _pc(W[a, k] | W[b, k])
            if s >= thr:
                if m >= cap:
                    raise ValueError('站对过多')
                out[m, 0] = a
                out[m, 1] = b
                out[m, 2] = s
                m += 1
    return out[:m].copy()


if __name__ == '__main__':
    main()
