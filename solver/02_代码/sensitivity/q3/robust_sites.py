# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""余量 m dB 下的中继站址：最少站数集合覆盖（HiGHS）+ “P1 型”结构检验（精确枚举）。低内存版（全程位压缩）。

需求点（门限统一收紧 m dB 后直连不可用的航迹采样点；抽稀同 q3.coverage：巡航每 30 m、垂直每 10 m + 切换点两侧）：
    ALL = 全部 150 条航段（O01↔S 全部 + 站间 ≤ 6 km）；ESS = O01↔S 往返航段（30 条）。
    E_ALL / E_ESS = 其中不经过 S004 的航段；L_ALL / L_ESS = 其中经过 S004 的航段。
规模化简：
    ① 候选行去重：覆盖模式相同的候选只留 回传余量最大者，其次往返飞行能耗最低者（事先规定的优先规则）；
    ② 候选支配剔除：覆盖为他人子集、且回传余量不更大、能耗不更低（Pareto）者剔除；
    ③ 点等价类：覆盖该点的候选集合相同的点合并为一类；
    ④ 类支配剔除（每个问题单独做）：若类 k1 的覆盖候选集 ⊆ 类 k2 的，则覆盖 k1 必覆盖 k2，k2 可删；
       ②④ 交替迭代至不变（均保持最优值不变）。
集合覆盖（ALL / ESS，字典序逐级）：min Σx（HiGHS）→ 最少站数下 max 最小回传余量（二分 + 可行性 ILP）→ min ΣE_fly。
P1 型结构（R01 全程驻 W；R02 先驻 E、T1 后换驻 N）：选 w, e, n，要求 前段类 ⊆ 覆盖(w)∪覆盖(e)，后段类 ⊆ 覆盖(w)∪覆盖(n)；
    级别 A：前段 E_ALL，后段 L_ALL；级别 B：前段 E_ALL，后段 L_ESS（= 任务定义的 P1 结构；正式方案 W/E/N1 在 m=0 满足 B、
    不满足 A）；级别 C：前段 E_ESS，后段 L_ESS（只保证单站往返）。
    目标：max 最小回传余量 → min 三站往返飞行能耗之和；numba 精确枚举（对每个 w 找全部可行 e、n）。

    python robust_sites.py <m> [<m> ...] [--step 4]
输出 03_结果/sensitivity/q3/robust/sites/sites_m{m}_s{step}.json
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robust_common as rc  # noqa: E402

from common import scenario as sc  # noqa: E402
from q3.sites import mask_of  # noqa: E402

SITES_DIR = rc.OUT / 'sites'
TL = 300                 # 单个 MILP 限时 s
LEVELS = (('A', 'E_ALL', 'L_ALL'), ('B', 'E_ALL', 'L_ESS'), ('C', 'E_ESS', 'L_ESS'))
T0 = [time.time()]


def log(msg):
    mm = rc.mem_mb()
    ms = f' | 工作集 {mm[0]:.0f} MB 峰值 {mm[1]:.0f} MB 私有 {mm[2]:.0f} MB' if mm else ''
    print(f'   [{time.time() - T0[0]:6.1f}s{ms}] {msg}', flush=True)


# ----------------------------------------------------------------------------- 数据
def load_cov(m, step):
    z = np.load(rc.COV_DIR / f'cov_m{m:g}_s{step}.npz')
    return {k: z[k] for k in z.files}


def point_sets(d):
    legs = [str(x) for x in d['legs']]
    need = ~d['direct']
    isO = np.array([l.startswith('O01-') or l.endswith('-O01') for l in legs])[d['leg']]
    t4 = np.array(['S004' in l.split('-') for l in legs])[d['leg']]
    return {'ALL': need, 'ESS': need & isO, 'E_ALL': need & ~t4, 'L_ALL': need & t4,
            'E_ESS': need & isO & ~t4, 'L_ESS': need & isO & t4}


def dense(bits, n):
    return np.unpackbits(np.ascontiguousarray(bits).view(np.uint8), axis=1, bitorder='little')[:, :n].astype(bool)


def boolmask64(b):
    """bool 向量 → uint64 位掩码。"""
    n = len(b)
    pad = np.zeros(((n + 63) // 64) * 64, bool)
    pad[:n] = b
    return np.packbits(pad, bitorder='little').view(np.uint64).copy()


def bytes_to_u64(B):
    """uint8 (r, nb) → uint64 (r, ceil(nb/8))（右侧补零）。"""
    r, nb = B.shape
    out = np.zeros((r, ((nb + 7) // 8) * 8), np.uint8)
    out[:, :nb] = B
    return np.ascontiguousarray(out).view(np.uint64)


@njit(cache=True)
def _pc(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True, parallel=True)
def _masked_counts(bits, rows, mask):
    n = rows.shape[0]
    w = bits.shape[1]
    out = np.zeros(n, np.int64)
    for a in prange(n):
        i = rows[a]
        s = 0
        for k in range(w):
            s += _pc(bits[i, k] & mask[k])
        out[a] = s
    return out


@njit(cache=True, parallel=True)
def _row_dominated(bits, rows, mask, bm, E, cnt):
    """候选行支配（Pareto）：a 被删 ⇔ ∃b：覆盖(a) ⊆ 覆盖(b)（在 mask 上）、bm_b ≥ bm_a、E_b ≤ E_a，
    且（真子集 或 bm_b > bm_a 或 E_b < E_a 或 下标 b < a）。bm/E/cnt 按 rows 位置排列。"""
    n = rows.shape[0]
    w = bits.shape[1]
    out = np.zeros(n, np.bool_)
    for a in prange(n):
        i = rows[a]
        for b in range(n):
            if b == a or cnt[b] < cnt[a] or bm[b] < bm[a] or E[b] > E[a]:
                continue
            if cnt[b] == cnt[a] and bm[b] == bm[a] and E[b] == E[a] and b > a:
                continue
            j = rows[b]
            sub = True
            for k in range(w):
                if (bits[i, k] & mask[k]) & ~bits[j, k]:
                    sub = False
                    break
            if sub:
                out[a] = True
                break
    return out


@njit(cache=True, parallel=True)
def _col_dominated(CLS, sel, rowmask, cnt):
    """类支配：类 a 被删 ⇔ ∃b ≠ a：覆盖候选集(b) ⊆ 覆盖候选集(a)（在 rowmask 上），且（cnt_b < cnt_a 或 相等时 b < a）。"""
    n = sel.shape[0]
    w = CLS.shape[1]
    out = np.zeros(n, np.bool_)
    for ia in prange(n):
        a = sel[ia]
        for ib in range(n):
            if ib == ia:
                continue
            if cnt[ib] > cnt[ia] or (cnt[ib] == cnt[ia] and ib > ia):
                continue
            b = sel[ib]
            sub = True
            for k in range(w):
                if (CLS[b, k] & rowmask[k]) & ~CLS[a, k]:
                    sub = False
                    break
            if sub:
                out[ia] = True
                break
    return out


@njit(cache=True)
def _pairs(COV, rows, cls):
    """稀疏矩阵（类 × 候选）的非零位置。"""
    nnz = 0
    for jj in range(rows.shape[0]):
        j = rows[jj]
        for ii in range(cls.shape[0]):
            k = cls[ii]
            if (COV[j, k >> 6] >> np.uint64(k & 63)) & np.uint64(1):
                nnz += 1
    r = np.empty(nnz, np.int32)
    c = np.empty(nnz, np.int32)
    t = 0
    for jj in range(rows.shape[0]):
        j = rows[jj]
        for ii in range(cls.shape[0]):
            k = cls[ii]
            if (COV[j, k >> 6] >> np.uint64(k & 63)) & np.uint64(1):
                r[t] = ii
                c[t] = jj
                t += 1
    return r, c


# ----------------------------------------------------------------------------- 预处理（位压缩）
def prepare(d, sets):
    """① 去重 ② 点级 Pareto 支配 ③ 点等价类。返回 packed 结构（COV: 候选×类，CLS: 类×候选）。"""
    bits, n = d['bits'], len(d['P'])
    union = np.zeros(n, bool)
    for s in sets.values():
        union |= s
    mask = mask_of(union, bits.shape[1])
    bm_all, E_all = d['bm'].astype(np.float64), d['E_fly'].astype(np.float64)
    allrows = np.arange(bits.shape[0], dtype=np.int64)
    cnt = _masked_counts(bits, allrows, mask)
    order = np.lexsort((E_all, -bm_all))
    seen, keep = set(), []
    for i in order:
        if cnt[i] == 0:
            continue
        h = hashlib.blake2b((bits[i] & mask).tobytes(), digest_size=16).digest()
        if h not in seen:
            seen.add(h)
            keep.append(i)
    del seen
    keep = np.array(sorted(keep), np.int64)
    log(f'去重：候选 {bits.shape[0]} → {len(keep)}')
    dom = _row_dominated(bits, keep, mask, bm_all[keep], E_all[keep], cnt[keep])
    cidx = keep[~dom]
    K = len(cidx)
    log(f'点级 Pareto 支配剔除 → {K}')
    idx = np.nonzero(union)[0]
    PT = np.zeros((len(idx), (K + 7) // 8), np.uint8)
    for s in range(0, K, 1024):
        blk = dense(bits[cidx[s:s + 1024]], n)[:, idx]
        PT[:, s // 8: s // 8 + (blk.shape[0] + 7) // 8] |= np.packbits(blk.T, axis=1, bitorder='little')
        del blk
    uq, inv = np.unique(PT, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    del PT
    gc.collect()
    ncls = len(uq)
    CLS = bytes_to_u64(uq)                                       # 类 × 候选
    COVb = np.zeros((K, ((ncls + 63) // 64) * 8), np.uint8)       # 候选 × 类
    for s in range(0, ncls, 2048):
        blk = np.unpackbits(uq[s:s + 2048], axis=1, bitorder='little')[:, :K]
        COVb[:, s // 8: s // 8 + (blk.shape[0] + 7) // 8] = np.packbits(blk.T, axis=1, bitorder='little')
        del blk
    COV = np.ascontiguousarray(COVb).view(np.uint64)
    del uq, COVb
    member = {}
    for name, s in sets.items():
        mm = np.zeros(ncls, bool)
        mm[inv[s[idx]]] = True
        member[name] = mm
    log(f'点等价类 {ncls}（需求点 {len(idx)}）')
    return dict(COV=COV, CLS=CLS, member=member, cidx=cidx, bm=bm_all[cidx], E=E_all[cidx], K=K, ncls=ncls, inv=inv,
                idx=idx)


def reduce_problem(pk, early, late=None, rows=None, max_iter=10):
    """对给定问题（前段类集合 early，后段类集合 late）交替做类支配与候选支配。
    返回 (rows 候选局部下标, early_keep 类下标, late_keep 类下标) 或 None（有类无候选覆盖 → 不可行）。"""
    COV, CLS, bm, E = pk['COV'], pk['CLS'], pk['bm'], pk['E']
    rows = np.arange(pk['K'], dtype=np.int64) if rows is None else np.asarray(rows, np.int64)
    ek = np.nonzero(early)[0].astype(np.int64)
    lk = np.nonzero(late)[0].astype(np.int64) if late is not None else np.zeros(0, np.int64)
    for it in range(max_iter):
        rmask = boolmask64(np.isin(np.arange(pk['K']), rows))
        changed = False
        for name in ('e', 'l'):
            sel = ek if name == 'e' else lk
            if len(sel) == 0:
                continue
            c = _masked_counts(CLS, sel, rmask)
            if (c == 0).any():
                return None
            dom = _col_dominated(CLS, sel, rmask, c)
            if dom.any():
                changed = True
                if name == 'e':
                    ek = sel[~dom]
                else:
                    lk = sel[~dom]
        cm = np.zeros(pk['ncls'], bool)
        cm[ek] = True
        cm[lk] = True
        cmask = boolmask64(cm)
        cnt = _masked_counts(COV, rows, cmask)
        nz = cnt > 0
        rows, cnt = rows[nz], cnt[nz]
        dom = _row_dominated(COV, rows, cmask, bm[rows], E[rows], cnt)
        if dom.any() or not nz.all():
            changed = True
        rows = rows[~dom]
        if not changed:
            break
    return rows, ek, lk


# ----------------------------------------------------------------------------- 集合覆盖（HiGHS）
def _cover_min(M, ub, tl=TL):
    K = M.shape[1]
    if M.shape[0] and (np.asarray(M @ ub).ravel() < 0.5).any():
        return None, None
    r = milp(np.ones(K), constraints=[LinearConstraint(M, 1, np.inf)], integrality=np.ones(K), bounds=Bounds(0, ub),
             options={'time_limit': tl, 'disp': False})
    if r.x is None:
        return None, None
    return int(round(r.fun)), r.x


def cover_lex(pk, cls_mask):
    """集合覆盖：min Σx → max 最小回传余量 → min ΣE。返回 (候选局部下标列表, k*, t*, 信息)。"""
    red = reduce_problem(pk, cls_mask)
    if red is None:
        return None, None, None, dict(status='infeasible(有需求点无任何候选覆盖)')
    rows, ek, _ = red
    r, c = _pairs(pk['COV'], rows, ek)
    M = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(ek), len(rows)))
    info = dict(core_cand=int(len(rows)), core_classes=int(len(ek)), nnz=int(len(r)))
    log(f'   覆盖核：候选 {len(rows)} × 类 {len(ek)}（非零 {len(r)}）')
    bm, E = pk['bm'][rows], pk['E'][rows]
    K = len(rows)
    k, x = _cover_min(M, np.ones(K))
    if k is None:
        return None, None, None, dict(info, status='infeasible')
    vals = np.unique(bm)
    lo, hi = 0, len(vals) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        kk, _ = _cover_min(M, (bm >= vals[mid] - 1e-12).astype(float))
        if kk is not None and kk <= k:
            lo = mid
        else:
            hi = mid - 1
    t = float(vals[lo])
    ub = (bm >= t - 1e-12).astype(float)
    r3 = milp(E, constraints=[LinearConstraint(M, 1, np.inf), LinearConstraint(csr_matrix(np.ones((1, K))), k, k)],
              integrality=np.ones(K), bounds=Bounds(0, ub), options={'time_limit': TL, 'disp': False})
    xx = r3.x if r3.x is not None else x
    sel = [int(rows[i]) for i in np.nonzero(np.round(xx) > 0.5)[0]]
    return sel, k, t, dict(info, status=f'ok(E 阶段 status={r3.status})')


# ----------------------------------------------------------------------------- P1 型结构（精确枚举）
@njit(cache=True, parallel=True)
def _roles_pass1(COV, rows, early, late, bm):
    K = rows.shape[0]
    w = COV.shape[1]
    be = np.full(K, -1e18)
    bn = np.full(K, -1e18)
    ne = np.zeros(K, np.int64)
    nn = np.zeros(K, np.int64)
    for a in prange(K):
        ia = rows[a]
        UE = early & ~COV[ia]
        UL = late & ~COV[ia]
        for c in range(K):
            ic = rows[c]
            oke = True
            okn = True
            for k in range(w):
                if oke and (COV[ic, k] & UE[k]) != UE[k]:
                    oke = False
                if okn and (COV[ic, k] & UL[k]) != UL[k]:
                    okn = False
                if not oke and not okn:
                    break
            if oke:
                ne[a] += 1
                if bm[c] > be[a]:
                    be[a] = bm[c]
            if okn:
                nn[a] += 1
                if bm[c] > bn[a]:
                    bn[a] = bm[c]
    return be, bn, ne, nn


@njit(cache=True, parallel=True)
def _roles_pass2(COV, rows, early, late, bm, E, t):
    K = rows.shape[0]
    w = COV.shape[1]
    tot = np.full(K, 1e18)
    ae = np.full(K, -1, np.int64)
    an = np.full(K, -1, np.int64)
    for a in prange(K):
        if bm[a] < t:
            continue
        ia = rows[a]
        UE = early & ~COV[ia]
        UL = late & ~COV[ia]
        me = 1e18
        mn = 1e18
        for c in range(K):
            if bm[c] < t:
                continue
            ic = rows[c]
            oke = True
            okn = True
            for k in range(w):
                if oke and (COV[ic, k] & UE[k]) != UE[k]:
                    oke = False
                if okn and (COV[ic, k] & UL[k]) != UL[k]:
                    okn = False
                if not oke and not okn:
                    break
            if oke and E[c] < me:
                me = E[c]
                ae[a] = c
            if okn and E[c] < mn:
                mn = E[c]
                an[a] = c
        if ae[a] >= 0 and an[a] >= 0:
            tot[a] = E[a] + me + mn
    return tot, ae, an


def roles_lex(pk, early, late):
    """返回 ((w, e, n) 候选局部下标, t*, 信息)；不可行返回 (None, None, 信息)。"""
    red = reduce_problem(pk, early, late)
    if red is None:
        return None, None, dict(status='infeasible(有需求点无任何候选覆盖)')
    rows, ek, lk = red
    info = dict(core_cand=int(len(rows)), core_early=int(len(ek)), core_late=int(len(lk)))
    log(f'   P1 核：候选 {len(rows)}，前段类 {len(ek)}，后段类 {len(lk)}')
    em = np.zeros(pk['ncls'], bool)
    em[ek] = True
    lm = np.zeros(pk['ncls'], bool)
    lm[lk] = True
    em64 = boolmask64(em)[:pk['COV'].shape[1]]
    lm64 = boolmask64(lm)[:pk['COV'].shape[1]]
    bm, E = pk['bm'][rows], pk['E'][rows]
    be, bn, ne, nn = _roles_pass1(pk['COV'], rows, em64, lm64, bm)
    feas = (ne > 0) & (nn > 0)
    info['n_feasible_W'] = int(feas.sum())
    if not feas.any():
        return None, None, dict(info, status='infeasible')
    tw = np.minimum(np.minimum(bm, be), bn)
    tw[~feas] = -1e18
    t = float(tw.max())
    tot, ae, an = _roles_pass2(pk['COV'], rows, em64, lm64, bm, E, t - 1e-12)
    a = int(np.argmin(tot))
    assert tot[a] < 1e17
    return (int(rows[a]), int(rows[ae[a]]), int(rows[an[a]])), t, dict(info, status='ok')


# ----------------------------------------------------------------------------- P1 型结构：灵活性优先的选址（用于 Q3 求解）
@njit(cache=True, parallel=True)
def _wfeas(COV, early, late):
    """全部候选中可作 W 的：存在 e 使 前段 ⊆ W∪e，且存在 n 使 后段 ⊆ W∪n。"""
    K, w = COV.shape
    out = np.zeros(K, np.bool_)
    for a in prange(K):
        UE = early & ~COV[a]
        UL = late & ~COV[a]
        iE = np.nonzero(UE)[0]
        iL = np.nonzero(UL)[0]
        fe = iE.shape[0] == 0
        fn = iL.shape[0] == 0
        for c in range(K):
            if not fe:
                ok = True
                for t in range(iE.shape[0]):
                    k = iE[t]
                    if (COV[c, k] & UE[k]) != UE[k]:
                        ok = False
                        break
                if ok:
                    fe = True
            if not fn:
                ok = True
                for t in range(iL.shape[0]):
                    k = iL[t]
                    if (COV[c, k] & UL[k]) != UL[k]:
                        ok = False
                        break
                if ok:
                    fn = True
            if fe and fn:
                break
        out[a] = fe and fn
    return out


@njit(cache=True)
def _better(f, b, e, f0, b0, e0):
    return f > f0 or (f == f0 and (b > b0 or (b == b0 and e < e0)))


@njit(cache=True, parallel=True)
def _flex(COV, wl, early, late, LEG, legE, legL, bm, E):
    """对每个可行 W：在全部候选中找 e（前段可行，按 可用前段航段数→回传余量→能耗 取优）和 n（同理，后段）。"""
    K, w = COV.shape
    nW = wl.shape[0]
    be = np.full(nW, -1, np.int64)
    bn = np.full(nW, -1, np.int64)
    fe_ = np.zeros(nW, np.int64)
    fn_ = np.zeros(nW, np.int64)
    for a in prange(nW):
        iw = wl[a]
        UE = early & ~COV[iw]
        UL = late & ~COV[iw]
        iE = np.nonzero(UE)[0]
        iL = np.nonzero(UL)[0]
        for role in range(2):
            U = UE if role == 0 else UL
            iU = iE if role == 0 else iL
            legs = legE if role == 0 else legL
            # 残余航段（W 单独覆盖不了的）
            base = 0
            RL = np.zeros((legs.shape[0], w), np.uint64)
            nr = 0
            for t in range(legs.shape[0]):
                l = legs[t]
                allz = True
                for k in range(w):
                    x = LEG[l, k] & ~COV[iw, k]
                    RL[nr, k] = x
                    if x != 0:
                        allz = False
                if allz:
                    base += 1
                else:
                    nr += 1
            bf, bb, bE, bc = -1, -1e18, 1e18, -1
            for c in range(K):
                ok = True
                for t in range(iU.shape[0]):
                    k = iU[t]
                    if (COV[c, k] & U[k]) != U[k]:
                        ok = False
                        break
                if not ok:
                    continue
                f = base
                for r in range(nr):
                    sub = True
                    for k in range(w):
                        if (RL[r, k] & ~COV[c, k]) != 0:
                            sub = False
                            break
                    if sub:
                        f += 1
                if _better(f, bm[c], E[c], bf, bb, bE):
                    bf, bb, bE, bc = f, bm[c], E[c], c
            if role == 0:
                be[a] = bc
                fe_[a] = bf
            else:
                bn[a] = bc
                fn_[a] = bf
    return be, bn, fe_, fn_


def leg_class_masks(d, pk, sets):
    """各航段需求点所属点类的位集（航段 × 类字）。"""
    legs = [str(x) for x in d['legs']]
    union = np.zeros(len(d['P']), bool)
    for s in sets.values():
        union |= s
    idx = np.nonzero(union)[0]
    inv = pk['inv']
    W = pk['COV'].shape[1]
    LEG = np.zeros((len(legs), W), np.uint64)
    lg = d['leg'][idx]
    for li in range(len(legs)):
        cl = np.unique(inv[lg == li])
        if len(cl):
            b = np.zeros(pk['ncls'], bool)
            b[cl] = True
            LEG[li] = boolmask64(b)[:W]
    t4 = np.array(['S004' in l.split('-') for l in legs])
    return LEG, np.nonzero(~t4)[0].astype(np.int64), np.nonzero(t4)[0].astype(np.int64), legs


def roles_flex(d, pk, sets, early, late):
    """灵活性优先：可行（前段 ⊆ W∪E、后段 ⊆ W∪N）前提下，字典序 max 可用前段航段数 → 可用后段航段数 →
    最小回传余量 → min 三站往返能耗。返回 ((w, e, n) 候选局部下标, 信息)。"""
    COV, bm, E = pk['COV'], pk['bm'], pk['E']
    W = COV.shape[1]
    em = boolmask64(early)[:W]
    lm = boolmask64(late)[:W]
    wf = _wfeas(COV, em, lm)
    wl = np.nonzero(wf)[0].astype(np.int64)
    info = dict(n_feasible_W=int(len(wl)))
    log(f'   灵活性选址：可行 W 候选 {len(wl)} / {pk["K"]}')
    if len(wl) == 0:
        return None, dict(info, status='infeasible')
    LEG, legE, legL, legs = leg_class_masks(d, pk, sets)
    be, bn, fe, fn = _flex(COV, wl, em, lm, LEG, legE, legL, bm, E)
    best, key = None, None
    for a in range(len(wl)):
        if be[a] < 0 or bn[a] < 0:
            continue
        iw, ie, inn = int(wl[a]), int(be[a]), int(bn[a])
        k = (int(fe[a]), int(fn[a]), min(bm[iw], bm[ie], bm[inn]), -(E[iw] + E[ie] + E[inn]))
        if key is None or k > key:
            best, key = (iw, ie, inn), k
    info.update(status='ok', early_legs_usable=key[0], early_legs_total=int(len(legE)), late_legs_usable=key[1],
                late_legs_total=int(len(legL)), min_backhaul_margin=round(float(key[2]), 3),
                E_fly_sum=round(float(-key[3]), 4))
    # 不可用航段清单
    cw, ce, cn = (COV[i] for i in best)
    info['early_legs_unusable'] = [legs[l] for l in legE if np.any(LEG[l] & ~(cw | ce))]
    info['late_legs_unusable'] = [legs[l] for l in legL if np.any(LEG[l] & ~(cw | cn))]
    return best, info


# ----------------------------------------------------------------------------- P1 型结构 D 级（按时限分段）
H1 = ('S001', 'S002', 'S006', 'S007', 'S010', 'S012', 'S013', 'S014')     # 硬时限 3600 s：必须在前段（W∪E）保障


@njit(cache=True, parallel=True)
def _phased(COV, early, SITE, bm, E):
    """D 级：前段类 early（H1 各区 O01 往返）⊆ W∪E；其余各区（SITE 行）整区在 W∪E 或 W∪N 之一内。
    对每个 W：枚举 E（前段可行），其未覆盖的灵活区集合须由某个 N 覆盖（超集 DP）。
    键：(前段可覆盖的灵活区数, 最小回传余量, −能耗)。返回每个 W 的最优 (e, n, 键)。"""
    K, w = COV.shape
    nf = SITE.shape[0]
    NM = 1 << nf
    out_e = np.full(K, -1, np.int64)
    out_n = np.full(K, -1, np.int64)
    out_k0 = np.full(K, -1, np.int64)
    out_k1 = np.full(K, -1e18)
    out_k2 = np.full(K, -1e18)
    for a in prange(K):
        R = np.empty((nf, w), np.uint64)
        for f in range(nf):
            for k in range(w):
                R[f, k] = SITE[f, k] & ~COV[a, k]
        # 每个 N 的可覆盖灵活区掩码 → 超集最优（按 bm 大、E 小）
        bn = np.full(NM, -1, np.int64)
        for c in range(K):
            mk = 0
            for f in range(nf):
                sub = True
                for k in range(w):
                    if (R[f, k] & ~COV[c, k]) != 0:
                        sub = False
                        break
                if sub:
                    mk |= 1 << f
            j = bn[mk]
            if j < 0 or bm[c] > bm[j] or (bm[c] == bm[j] and E[c] < E[j]):
                bn[mk] = c
        for bit in range(nf):                       # 超集 DP：best[M] = 最优 over masks ⊇ M
            for M in range(NM - 1, -1, -1):
                if not (M >> bit) & 1:
                    j = bn[M | (1 << bit)]
                    i = bn[M]
                    if j >= 0 and (i < 0 or bm[j] > bm[i] or (bm[j] == bm[i] and E[j] < E[i])):
                        bn[M] = j
        UE = early & ~COV[a]
        iE = np.nonzero(UE)[0]
        for c in range(K):
            ok = True
            for t in range(iE.shape[0]):
                k = iE[t]
                if (COV[c, k] & UE[k]) != UE[k]:
                    ok = False
                    break
            if not ok:
                continue
            me = 0
            for f in range(nf):
                sub = True
                for k in range(w):
                    if (R[f, k] & ~COV[c, k]) != 0:
                        sub = False
                        break
                if sub:
                    me |= 1 << f
            req = (NM - 1) & ~me
            n = bn[req]
            if n < 0:
                continue
            cnt = 0
            for f in range(nf):
                cnt += (me >> f) & 1
            k1 = min(bm[a], bm[c], bm[n])
            k2 = -(E[a] + E[c] + E[n])
            if cnt > out_k0[a] or (cnt == out_k0[a] and (k1 > out_k1[a] or (k1 == out_k1[a] and k2 > out_k2[a]))):
                out_k0[a] = cnt
                out_k1[a] = k1
                out_k2[a] = k2
                out_e[a] = c
                out_n[a] = n
    return out_e, out_n, out_k0, out_k1, out_k2


def site_class_masks(d, pk, sites):
    legs = [str(x) for x in d['legs']]
    lg = d['leg'][pk['idx']]
    W = pk['COV'].shape[1]
    out = np.zeros((len(sites), W), np.uint64)
    for i, s in enumerate(sites):
        sel = (lg == legs.index(f'O01-{s}')) | (lg == legs.index(f'{s}-O01'))
        b = np.zeros(pk['ncls'], bool)
        b[np.unique(pk['inv'][sel])] = True
        out[i] = boolmask64(b)[:W]
    return out


def roles_phased(d, pk):
    """D 级（按时限分段的 P1）：H1 区前段 W∪E 保障；其余 7 区各自在前段（W∪E）或后段（W∪N）整区保障。"""
    flex = [s for s in sc.SITES if s not in H1]
    Hm = site_class_masks(d, pk, list(H1))
    early = np.zeros(pk['COV'].shape[1], np.uint64)
    for r in Hm:
        early |= r
    SITE = site_class_masks(d, pk, flex)
    oe, on, k0, k1, k2 = _phased(pk['COV'], early, SITE, pk['bm'], pk['E'])
    feas = oe >= 0
    info = dict(n_feasible_W=int(feas.sum()), flexible_sites=flex)
    log(f'   D 级（按时限分段）：可行 W 候选 {int(feas.sum())} / {pk["K"]}')
    if not feas.any():
        return None, dict(info, status='infeasible')
    keys = [(int(k0[a]), float(k1[a]), float(k2[a])) if feas[a] else (-1, -1e18, -1e18) for a in range(len(oe))]
    a = int(max(range(len(oe)), key=lambda i: keys[i]))
    w, e, n = a, int(oe[a]), int(on[a])
    cw, ce = pk['COV'][w], pk['COV'][e]
    early_sites = [s for s, r in zip(flex, SITE) if not np.any(r & ~(cw | ce))]
    info.update(status='ok', flexible_sites_early=early_sites,
                flexible_sites_late=[s for s in flex if s not in early_sites],
                min_backhaul_margin=round(keys[a][1], 3), E_fly_sum=round(-keys[a][2], 4))
    return (w, e, n), info


# ----------------------------------------------------------------------------- 报告
def station_info(d, ci, sets):
    """候选 ci（原下标）的信息 + 覆盖的服务区（该服务区 O01↔S 往返需求点中被此站覆盖的比例，≥ 5% 才列出）。"""
    C = d['cand'][ci]
    n = len(d['P'])
    cov = dense(d['bits'][[ci]], n)[0]
    legs = [str(x) for x in d['legs']]
    lg = np.array(legs)[d['leg']]
    need = ~d['direct']
    sites = {}
    for s in sc.SITES:
        sel = need & ((lg == f'O01-{s}') | (lg == f'{s}-O01'))
        if sel.any():
            f = (cov & sel).sum() / sel.sum()
            if f >= 0.05:
                sites[s] = round(float(f), 2)
    return dict(cand=int(ci), lon=round(float(C[0]), 6), lat=round(float(C[1]), 6), z_h=round(float(C[2]), 2),
                agl=float(C[3]), z_ground=round(float(C[4]), 2), backhaul_margin_dB=round(float(d['bm'][ci]), 3),
                E_fly_kWh=round(float(d['E_fly'][ci]), 4), sites_ESS_frac=sites,
                cover_ALL=int((cov & sets['ALL']).sum()), cover_ESS=int((cov & sets['ESS']).sum()))


def uncovered_report(d, sel, covmask):
    legs = [str(x) for x in d['legs']]
    miss = sel & ~covmask
    out = {}
    for li in np.unique(d['leg'][miss]):
        mm = miss & (d['leg'] == li)
        out[legs[li]] = dict(n=int(mm.sum()), phase=sorted(set(int(p) for p in d['phase'][mm])))
    return out


def col_counts(bits, n):
    tot = np.zeros(n, np.int64)
    for s in range(0, bits.shape[0], 1000):
        tot += np.unpackbits(bits[s:s + 1000].view(np.uint8), axis=1, bitorder='little')[:, :n].sum(0, dtype=np.int64)
    return tot


def _fmt(s):
    return (f'{s["lon"]:.5f},{s["lat"]:.5f} 离地 {s["agl"]:.0f} 回传余量 {s["backhaul_margin_dB"]:.2f} dB '
            f'E_fly {s["E_fly_kWh"]:.3f} 服务区 {s["sites_ESS_frac"]}')


def analyze(m, step, verbose=True, covers=('ALL', 'ESS')):
    T0[0] = time.time()
    d = load_cov(m, step)
    n = len(d['P'])
    sets = point_sets(d)
    cc = col_counts(d['bits'], n)
    res = dict(m=m, step=step, n_points=n, n_need_ALL=int(sets['ALL'].sum()), n_need_ESS=int(sets['ESS'].sum()),
               n_cand=int(len(d['cand'])), L=[float(x) for x in d['L']])
    for nm in ('ALL', 'ESS'):
        res[f'uncoverable_{nm}'] = uncovered_report(d, sets[nm], cc > 0)
    print(f'[m={m} step={step}] 采样点 {n}，需求点 ALL {res["n_need_ALL"]} / ESS {res["n_need_ESS"]}，'
          f'回传可用候选 {res["n_cand"]}；无任何候选可覆盖：ALL {sum(v["n"] for v in res["uncoverable_ALL"].values())} 点，'
          f'ESS {sum(v["n"] for v in res["uncoverable_ESS"].values())} 点', flush=True)
    pk = prepare(d, sets)
    res['reduced'] = dict(cand=int(pk['K']), classes=int(pk['ncls']))
    for nm in covers:
        t1 = time.time()
        sel, k, t, info = cover_lex(pk, pk['member'][nm])
        info.update(k_min=k, max_min_backhaul_margin=None if t is None else round(t, 3), time_s=round(time.time() - t1, 1))
        if sel is not None:
            info['stations'] = [station_info(d, int(pk['cidx'][i]), sets) for i in sel]
        res[f'cover_{nm}'] = info
        print(f'   集合覆盖[{nm}]：{info["status"]}，最少站数 {k}，最小回传余量 {info["max_min_backhaul_margin"]} dB，'
              f'{info["time_s"]}s', flush=True)
        for s_ in info.get('stations', []):
            print('      ' + _fmt(s_), flush=True)
    res['P1'] = {}
    best_level = None
    for lvl, ea, la in LEVELS:
        t1 = time.time()
        sel, t, info = roles_lex(pk, pk['member'][ea], pk['member'][la])
        info.update(level=lvl, early=ea, late=la, max_min_backhaul_margin=None if t is None else round(t, 3),
                    time_s=round(time.time() - t1, 1))
        if sel is not None:
            w, e, nn = [int(pk['cidx'][i]) for i in sel]
            info['roles'] = {'W': station_info(d, w, sets), 'E': station_info(d, e, sets), 'N': station_info(d, nn, sets)}
            cw, ce, cn = (dense(d['bits'][[i]], n)[0] for i in (w, e, nn))
            info['WE_uncovered_ALL'] = uncovered_report(d, sets['ALL'], cw | ce)
            info['WN_uncovered_ESS'] = uncovered_report(d, sets['ESS'], cw | cn)
            info['WEN_uncovered_ALL'] = uncovered_report(d, sets['ALL'], cw | ce | cn)
            best_level = best_level or lvl
        res['P1'][lvl] = info
        print(f'   P1 型[{lvl}] 前段 {ea} / 后段 {la}：{info["status"]}（可行 W 候选 {info.get("n_feasible_W")}），'
              f'最小回传余量 {info["max_min_backhaul_margin"]} dB，{info["time_s"]}s', flush=True)
        for r_, s_ in info.get('roles', {}).items():
            print(f'      {r_}: ' + _fmt(s_), flush=True)
    # D 级（按时限分段）：H1 区前段保障，其余区前段或后段整区保障
    t1 = time.time()
    sel, info = roles_phased(d, pk)
    info.update(level='D', time_s=round(time.time() - t1, 1))
    if sel is not None:
        w, e, nn = [int(pk['cidx'][i]) for i in sel]
        info['roles'] = {'W': station_info(d, w, sets), 'E': station_info(d, e, sets), 'N': station_info(d, nn, sets)}
        best_level = best_level or 'D'
    res['P1']['D'] = info
    print(f'   P1 型[D] 按时限分段（H1 前段；其余区前段或后段）：{info["status"]}（可行 W 候选 {info.get("n_feasible_W")}），'
          f'灵活区前段 {info.get("flexible_sites_early")} / 后段 {info.get("flexible_sites_late")}，'
          f'最小回传余量 {info.get("min_backhaul_margin")} dB，{info["time_s"]}s', flush=True)
    for r_, s_ in info.get('roles', {}).items():
        print(f'      {r_}: ' + _fmt(s_), flush=True)
    res['P1_best_level'] = best_level
    # 灵活性优先的 P1 选址（在 C 级可行域内：前段可用航段数 → 后段可用航段数 → 最小回传余量 → 能耗），用于 Q3 求解
    if best_level in ('A', 'B', 'C'):
        sel, info = roles_flex(d, pk, sets, pk['member']['E_ESS'], pk['member']['L_ESS'])
        if sel is not None:
            w, e, nn = [int(pk['cidx'][i]) for i in sel]
            info['roles'] = {'W': station_info(d, w, sets), 'E': station_info(d, e, sets), 'N': station_info(d, nn, sets)}
            cw, ce, cn = (dense(d['bits'][[i]], n)[0] for i in (w, e, nn))
            lv = []
            for lvl, ea, la in LEVELS:
                if not (sets[ea] & ~(cw | ce)).any() and not (sets[la] & ~(cw | cn)).any():
                    lv.append(lvl)
            info['levels_satisfied'] = lv
            print(f'   灵活性优先选址：前段可用航段 {info["early_legs_usable"]}/{info["early_legs_total"]}，后段 '
                  f'{info["late_legs_usable"]}/{info["late_legs_total"]}，最小回传余量 {info["min_backhaul_margin"]} dB，'
                  f'满足级别 {lv}', flush=True)
            for r_, s_ in info['roles'].items():
                print(f'      {r_}: ' + _fmt(s_), flush=True)
        res['flex'] = info
    res['time_s'] = round(time.time() - T0[0], 1)
    mm = rc.mem_mb()
    res['peak_working_set_MB'] = round(mm[1], 0) if mm else None
    log(f'完成 m={m}')
    SITES_DIR.mkdir(parents=True, exist_ok=True)
    fp = SITES_DIR / f'sites_m{m:g}_s{step}.json'
    if fp.exists():                                   # 跳过 ALL 覆盖重算时保留旧结果
        old = json.loads(fp.read_text(encoding='utf-8'))
        for k in ('cover_ALL',):
            if k not in res and k in old:
                res[k] = old[k]
    fp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    return res


def formal_check(m, step):
    """正式方案 W/E/N1 在该 m 下满足 P1 哪些级别（抽稀需求点）。"""
    from q3.commprof import Station
    from common import comm
    rc.set_margin(m)
    d = load_cov(m, step)
    sets = point_sets(d)
    P = d['P']
    st = {'W': Station('W', 109.20444, 23.04500, 250.0), 'E': Station('E', 109.27889, 23.03056, 300.0),
          'N': Station('N1', 109.24444, 23.06389, 200.0)}
    cov = {k: comm.access_ok_many(P, s.pos) for k, s in st.items()}
    bh = {k: bool(comm.backhaul_ok(s.pos)) for k, s in st.items()}
    out = dict(m=m, backhaul_ok=bh)
    for lvl, ea, la in LEVELS:
        ue = sets[ea] & ~(cov['W'] | cov['E'])
        ul = sets[la] & ~(cov['W'] | cov['N'])
        out[lvl] = dict(ok=bool(all(bh.values()) and not ue.any() and not ul.any()), early_miss=int(ue.sum()),
                        late_miss=int(ul.sum()))
    return out


def triple_check(m, step, stations):
    """任意三站（{名: (lon, lat, agl)}）在余量 m 下：各站回传余量；静态覆盖（三站同时）ALL/ESS 未覆盖点数；
    6 种角色排列（W 全程、E 前段、N 后段）各满足哪些 P1 级别及可用航段数（抽稀需求点）。"""
    import itertools
    from q3.commprof import Station
    from common import comm
    rc.set_margin(m)
    d = load_cov(m, step)
    sets = point_sets(d)
    P = d['P']
    legs = [str(x) for x in d['legs']]
    t4 = np.array(['S004' in l.split('-') for l in legs])
    st = {k: Station(k, *v) for k, v in stations.items()}
    bh = {k: round(rc.backhaul_margin(s.pos), 3) for k, s in st.items()}
    cov = {k: comm.access_ok_many(P, s.pos) & (bh[k] >= m - 1e-9) for k, s in st.items()}
    allc = np.zeros(len(P), bool)
    for c in cov.values():
        allc |= c
    out = dict(m=m, backhaul_margin=bh, static_uncovered_ALL=int((sets['ALL'] & ~allc).sum()),
               static_uncovered_ESS=int((sets['ESS'] & ~allc).sum()), roles=[])
    for w, e, nn in itertools.permutations(st, 3):
        ce, cl = cov[w] | cov[e], cov[w] | cov[nn]
        lv = [lvl for lvl, ea, la in LEVELS if not (sets[ea] & ~ce).any() and not (sets[la] & ~cl).any()]
        fe = sum(1 for li in np.nonzero(~t4)[0] if not (sets['ALL'] & (d['leg'] == li) & ~ce).any())
        fl = sum(1 for li in np.nonzero(t4)[0] if not (sets['ALL'] & (d['leg'] == li) & ~cl).any())
        out['roles'].append(dict(W=w, E=e, N=nn, levels=lv, early_legs_usable=fe, late_legs_usable=fl,
                                 early_miss_ESS=int((sets['E_ESS'] & ~ce).sum()), late_miss_ESS=int((sets['L_ESS'] & ~cl).sum())))
    out['roles'].sort(key=lambda r: (-len(r['levels']), -r['early_legs_usable'], -r['late_legs_usable']))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('m', type=float, nargs='+')
    ap.add_argument('--step', type=int, default=4)
    ap.add_argument('--formal', action='store_true', help='只检查正式方案 W/E/N1 在各 m 下的 P1 级别')
    ap.add_argument('--triple', nargs='*', default=None, help='名:经度,纬度,离地 ×3（任意三站的角色排列检查）')
    ap.add_argument('--tag', default='triple')
    ap.add_argument('--no-allcover', action='store_true', help='跳过 ALL 集合覆盖（二分时省时）')
    a = ap.parse_args()
    if a.triple:
        stn = {}
        for x in a.triple:
            k, v = x.split(':')
            stn[k] = tuple(float(u) for u in v.split(','))
        res = [triple_check(m, a.step, stn) for m in a.m]
        for r in res:
            print(f"m={r['m']}: 回传余量 {r['backhaul_margin']}；静态三站未覆盖 ALL {r['static_uncovered_ALL']} / ESS "
                  f"{r['static_uncovered_ESS']}", flush=True)
            for x in r['roles'][:3]:
                print('   ', x, flush=True)
        SITES_DIR.mkdir(parents=True, exist_ok=True)
        (SITES_DIR / f'{a.tag}_s{a.step}.json').write_text(json.dumps(dict(stations=stn, results=res), ensure_ascii=False,
                                                                     indent=1), encoding='utf-8')
        sys.exit(0)
    for m in a.m:
        if a.formal:
            print(formal_check(m, a.step), flush=True)
        else:
            rc.wait_mem(2500)
            analyze(m, a.step, covers=('ESS',) if a.no_allcover else ('ALL', 'ESS'))
            gc.collect()
