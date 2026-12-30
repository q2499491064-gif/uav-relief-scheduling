# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 中继站址分析：基于 relay_cov.npz 做单站 / 两站 / 三站最大覆盖与难点定位。"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402

COV = paths.RESULTS / 'q3' / 'relay_cov.npz'


@njit(cache=True)
def _pc(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True, parallel=True)
def count_rows(bits, mask):
    n, w = bits.shape
    out = np.zeros(n, np.int64)
    for i in prange(n):
        s = 0
        for k in range(w):
            s += _pc(bits[i, k] & mask[k])
        out[i] = s
    return out


@njit(cache=True, parallel=True)
def best_pairs(bits, idx, mask, base):
    """在候选子集 idx 中枚举两两组合，返回每个 i 的最佳搭档与覆盖数（叠加已覆盖 base）。"""
    K = idx.shape[0]
    w = bits.shape[1]
    best_j = np.full(K, -1, np.int64)
    best_c = np.zeros(K, np.int64)
    for a in prange(K):
        i = idx[a]
        for b in range(a + 1, K):
            j = idx[b]
            s = 0
            for k in range(w):
                s += _pc((bits[i, k] | bits[j, k] | base[k]) & mask[k])
            if s > best_c[a]:
                best_c[a] = s
                best_j[a] = j
    return best_j, best_c


def load():
    z = np.load(COV)
    return {k: z[k] for k in z.files}


def mask_of(sel: np.ndarray, nw: int) -> np.ndarray:
    """bool 选择向量 → 位掩码。"""
    pad = np.zeros(nw * 64, bool)
    pad[:len(sel)] = sel
    return np.packbits(pad, bitorder='little').view(np.uint64).copy()


def unpack(row, n):
    return np.unpackbits(row.view(np.uint8), bitorder='little')[:n].astype(bool)


def analyze(sel_name='O01', topk=4000):
    d = load()
    bits, C, n = d['bits'], d['cand'], len(d['P'])
    legs = [str(x) for x in d['legs']]
    need = ~d['direct']
    leg_of = np.array([legs[i] for i in d['leg']])
    if sel_name == 'O01':
        sel = need & np.array([s.startswith('O01-') or s.endswith('-O01') for s in leg_of])
    else:
        sel = need.copy()
    nw = bits.shape[1]
    m = mask_of(sel, nw)
    tot = int(sel.sum())
    cnt = count_rows(bits, m)
    order = np.argsort(-cnt)
    print(f'[{sel_name}] 需求点 {tot}；单站最多 {cnt[order[0]]}：{C[order[0], :4].round(5)}')
    idx = order[:topk].astype(np.int64)
    bj, bc = best_pairs(bits, idx, m, np.zeros(nw, np.uint64))
    a = int(np.argmax(bc))
    i, j = int(idx[a]), int(bj[a])
    print(f'两站最多 {bc[a]}/{tot}：{C[i, :4].round(5)} + {C[j, :4].round(5)}')
    cov2 = unpack(bits[i] | bits[j], n) & sel
    miss = sel & ~cov2
    for li in np.unique(d['leg'][miss]):
        mm = miss & (d['leg'] == li)
        print(f'   未覆盖 {legs[li]}: {mm.sum()} 点，阶段 {np.unique(d["phase"][mm])}，u={d["u"][mm].round(0)[:10]}')
    # 三站：以最佳两站为基，补第三站
    base = bits[i] | bits[j]
    cnt3 = count_rows(bits | base[None, :], m)
    k = int(np.argmax(cnt3))
    print(f'三站（两站+补站）{cnt3[k]}/{tot}：补站 {C[k, :4].round(5)}')
    return d, (i, j, k)



@njit(cache=True, parallel=True)
def best_partner_all(bits, ilist, mask):
    """对 ilist 中每个 i，在全部候选中找覆盖并集最大的搭档 j。"""
    n, w = bits.shape
    K = ilist.shape[0]
    bj = np.full(K, -1, np.int64)
    bc = np.zeros(K, np.int64)
    for a in prange(K):
        i = ilist[a]
        for j in range(n):
            s = 0
            for k in range(w):
                s += _pc((bits[i, k] | bits[j, k]) & mask[k])
            if s > bc[a]:
                bc[a] = s
                bj[a] = j
    return bj, bc


def col_counts(bits, n):
    """每个点被多少候选覆盖。"""
    tot = np.zeros(n, np.int64)
    for s in range(0, bits.shape[0], 4000):
        tot += np.unpackbits(bits[s:s + 4000].view(np.uint8), axis=1, bitorder='little')[:, :n].sum(0, dtype=np.int64)
    return tot


def pair_search(d, sel, n_seed=3000):
    bits, C, n = d['bits'], d['cand'], len(d['P'])
    nw = bits.shape[1]
    m = mask_of(sel, nw)
    cc = col_counts(bits, n)
    cc_sel = np.where(sel, cc, 10**9)
    h = int(np.argmin(cc_sel))
    colh = np.nonzero((bits[:, h >> 6] >> np.uint64(h & 63)) & np.uint64(1))[0]
    print(f'   最难点 {h}：被 {cc[h]} 个候选覆盖（leg={d["legs"][d["leg"][h]]}, phase={d["phase"][h]}, u={d["u"][h]:.0f}）')
    cnt = count_rows(bits, m)
    seeds = colh[np.argsort(-cnt[colh])][:n_seed].astype(np.int64)
    bj, bc = best_partner_all(bits, seeds, m)
    a = int(np.argmax(bc))
    return int(seeds[a]), int(bj[a]), int(bc[a]), int(sel.sum())


if __name__ == '__main__':
    analyze('O01')
    analyze('ALL')
