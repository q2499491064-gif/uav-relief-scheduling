# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""超体积 HV（跨算法多目标比较；最小化）。

    normalize(sets)            各方法非支配解之并做 min–max 归一化（返回同结构的归一化点集与 lo/hi）
    hv2(P, ref)                二维精确 HV（扫描线）
    hv_mc(P, ref, m=2**20)     任意维 HV：Sobol 拟随机点估计（固定种子，m=2^20 时相对误差约 1e-3 量级）
    report(sets, ref=1.1)      {方法: {'HV4': ..., 'HV_F2_Cmax': ..., 'HV_F2_E': ..., '点数': ...}}

点的分量顺序一律为 (F2, Cmax, N, E)；只应传入 pen = 0 且 F1 = 0 的解。
"""
from __future__ import annotations

import numpy as np


def nondominated(P):
    P = np.asarray(P, float)
    if len(P) == 0:
        return P
    keep = np.ones(len(P), bool)
    for i in range(len(P)):
        if keep[i]:
            dom = (P <= P[i]).all(1) & (P < P[i]).any(1)
            if dom.any():
                keep[i] = False
    return np.unique(P[keep], axis=0)


def normalize(sets: dict):
    """sets: {方法: [(F2, Cmax, N, E), ...]} → ({方法: 归一化非支配点}, lo, hi)。"""
    nd = {k: nondominated(v) for k, v in sets.items() if len(v)}
    U = nondominated(np.vstack(list(nd.values())))
    lo, hi = U.min(0), U.max(0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return {k: (v - lo) / span for k, v in nd.items()}, lo, hi


def hv2(P, ref):
    P = nondominated(np.asarray(P, float)[:, :2])
    P = P[(P < ref).all(1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 0])]
    v, y = 0.0, ref[1]
    for x, yy in P:
        if yy < y:
            v += (ref[0] - x) * (y - yy)
            y = yy
    return float(v)


def hv_mc(P, ref, m=2 ** 20, seed=0):
    from scipy.stats import qmc
    P = nondominated(np.asarray(P, float))
    ref = np.asarray(ref, float)
    P = P[(P < ref).all(1)]
    if len(P) == 0:
        return 0.0
    lo = P.min(0)
    box = float(np.prod(ref - lo))
    X = lo + qmc.Sobol(d=P.shape[1], scramble=True, seed=seed).random(m) * (ref - lo)
    hit = 0
    for s in range(0, m, 65536):
        blk = X[s:s + 65536]
        hit += int(((P[None, :, :] <= blk[:, None, :]).all(2)).any(1).sum())
    return box * hit / m


def report(sets: dict, ref=1.1):
    Z, lo, hi = normalize(sets)
    r4 = np.full(4, ref)
    out = {}
    for k, v in Z.items():
        out[k] = {'HV4': round(hv_mc(v, r4), 5), 'HV_F2_Cmax': round(hv2(v[:, [0, 1]], (ref, ref)), 5),
                  'HV_F2_E': round(hv2(v[:, [0, 3]], (ref, ref)), 5), '非支配点数': int(len(v))}
    return out, lo, hi
