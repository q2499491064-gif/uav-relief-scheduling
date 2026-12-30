# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""超体积 HV（最小化；Zitzler & Thiele 1999 的 S 度量），精确计算。

- hv2d / hv3d / hv4d：输入为已归一化的点与参考点 ref；只统计严格优于 ref 的点。
  hv3d：按第 3 维升序切片，片内二维扫描线，O(n² log n)；
  hv4d：按第 4 维（本题取架次数 N，只有少数几个取值）切片，每片调用 hv3d，精确且快。
- hv_fixed(points, lo, ref)：固定归一化 f' = (f − lo)/(ref − lo)，参考点变为 (1, …, 1)，结果 ∈ [0, 1]。
- hv_minmax(points, factor=1.1)：用点集自身的 min–max 归一化，参考点取 factor（跨算法比较协议：参考点 1.1）。
"""
from __future__ import annotations


def hv2d(pts, ref=(1.0, 1.0)):
    rx, ry = ref
    pts = sorted(p for p in pts if p[0] < rx and p[1] < ry)
    area, ymin = 0.0, ry
    n = len(pts)
    for i, (x, y) in enumerate(pts):
        if y < ymin:
            ymin = y
        xn = pts[i + 1][0] if i + 1 < n else rx
        area += (xn - x) * (ry - ymin)
    return area


def hv3d(pts, ref=(1.0, 1.0, 1.0)):
    P = sorted((p for p in pts if p[0] < ref[0] and p[1] < ref[1] and p[2] < ref[2]), key=lambda q: q[2])
    hv, xy = 0.0, []
    n = len(P)
    for i, q in enumerate(P):
        xy.append((q[0], q[1]))
        zn = P[i + 1][2] if i + 1 < n else ref[2]
        if zn > q[2]:
            hv += hv2d(xy, ref[:2]) * (zn - q[2])
    return hv


def hv4d(pts, ref=(1.0, 1.0, 1.0, 1.0)):
    P = sorted((p for p in pts if all(p[k] < ref[k] for k in range(4))), key=lambda q: q[3])
    hv = 0.0
    n = len(P)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and P[j + 1][3] == P[i][3]:
            j += 1
        wn = P[j + 1][3] if j + 1 < n else ref[3]
        hv += hv3d([q[:3] for q in P[:j + 1]], ref[:3]) * (wn - P[i][3])
        i = j + 1
    return hv


def _norm(points, lo, hi):
    out = []
    for p in points:
        out.append(tuple(max(0.0, (p[k] - lo[k]) / (hi[k] - lo[k])) if hi[k] > lo[k] else 0.0
                         for k in range(len(lo))))
    return out


def hv_fixed(points, lo, ref):
    """固定理想点 lo、参考点 ref 的归一化超体积（各维除以 ref − lo，参考点 → 1）。"""
    q = _norm(points, lo, ref)
    d = len(lo)
    return {2: hv2d, 3: hv3d, 4: hv4d}[d](q, (1.0,) * d)


def hv_minmax(points, factor=1.1):
    """用点集自身 min–max 归一化（某维无跨度时该维取 0），参考点 (factor, …)。"""
    if not points:
        return 0.0
    d = len(points[0])
    lo = [min(p[k] for p in points) for k in range(d)]
    hi = [max(p[k] for p in points) for k in range(d)]
    q = _norm(points, lo, hi)
    return {2: hv2d, 3: hv3d, 4: hv4d}[d](q, (factor,) * d)


def hv3d_norm(points, lo, ref):          # 兼容旧接口
    return hv_fixed(points, lo, ref)


if __name__ == '__main__':          # 自检：与蒙特卡洛估计对比
    import random
    rng = random.Random(0)
    for d, f in ((3, hv3d), (4, hv4d)):
        pts = [tuple(rng.random() for _ in range(d - 1)) + (rng.randrange(5) / 5,) for _ in range(40)]
        exact = f(pts)
        M, hit = 200_000, 0
        for _ in range(M):
            z = tuple(rng.random() for _ in range(d))
            hit += any(all(p[k] <= z[k] for k in range(d)) for p in pts)
        print(f'{d}D  exact {exact:.5f}  MonteCarlo {hit / M:.5f}')
