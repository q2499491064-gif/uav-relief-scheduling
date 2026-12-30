# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""推荐方案的排程子问题精确核验（只用动态规划，不跑 CP‑SAT）。

固定 03_结果/q2/sorties.csv 的架次集合（机型、路线、各站货箱不变），按机型用子集动态规划精确求解
"无人机 + 电池分配与开始时刻"（F1 = 0 时以期望时间为开始时刻上界），与列表调度解码器的结果比较。
- 动态规划与 compare/q2_cpsat/subcheck.py 的 dp_exact 完全相同（只读调用其 _data 等函数），
  区别只在于返回全部完整状态，以得到该机型在 F2 不劣于解码器范围内的 (F2, Cmax) 精确前沿；
- 剪枝以解码器的 F2 为上界，所以前沿只含 F2 不劣于解码器的排程。
全局 F2 = Σ_g F2_g，全局 Cmax = max_g Cmax_g，所以逐机型的前沿即可判断解码器结果在 (F2, Cmax) 上是否 Pareto 最优。

用法：python dp_check_rec.py [sorties.csv ...]      默认只核验 03_结果/q2/sorties.csv
输出：03_结果/compare/q2_lb/dp_check_rec.csv
"""
from __future__ import annotations

import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import csv
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from common import paths   # noqa: E402
from common import scenario as sc   # noqa: E402
from compare.q2_cpsat.subcheck import _data, load_sorties_csv, up10   # noqa: E402
from q2.core import TYPES, W_TOTAL, decode   # noqa: E402

OUT = CODE.parent / '03_结果' / 'compare' / 'q2_lb'


def dp_front(ps, H, ub_extra, incumbent):
    """单机型子集 DP（逻辑同 subcheck.dp_exact），返回 F2 ≤ incumbent 范围内的 (F2 模型值, Cmax) 前沿与状态数。"""
    T = sc.TYPES[ps[0].g]
    nu, nb = len(T.uavs), len(T.bats)
    D = [_data(p, H) for p in ps]
    n = len(ps)
    du, db, W = [d[0] for d in D], [d[1] for d in D], [d[5] for d in D]
    ub = [min(d[2], ub_extra[i] if ub_extra else d[2]) for i, d in enumerate(D)]
    K0 = sum(d[4] for d in D)
    layer = {0: [(0, (0,) * nu, (0,) * nb)]}
    nstates = 0
    for _ in range(n):
        nxt = {}
        for mask, states in layer.items():
            rem = [j for j in range(n) if not mask >> j & 1]
            for cost, U, B in states:
                t = U[0] if U[0] > B[0] else B[0]
                if any(ub[j] < t for j in rem):
                    continue
                for j in rem:
                    U2 = tuple(sorted([u if u > t else t for u in U[1:]] + [t + du[j]]))
                    B2 = tuple(sorted([b if b > t else t for b in B[1:]] + [t + db[j]]))
                    c2 = cost + W[j] * t
                    t2 = U2[0] if U2[0] > B2[0] else B2[0]
                    if c2 + t2 * sum(W[k] for k in rem if k != j) + K0 > incumbent:
                        continue
                    nxt.setdefault(mask | 1 << j, []).append((c2, U2, B2))
        layer = {}
        for mask, sts in nxt.items():
            sts.sort()
            keep = []
            for c, U, B in sts:
                if not any(all(a <= b for a, b in zip(U0, U)) and all(a <= b for a, b in zip(B0, B))
                           for c0, U0, B0 in keep):
                    keep.append((c, U, B))
            layer[mask] = keep
            nstates += len(keep)
    front = []
    for f, cm in sorted({(c + K0, max(U)) for c, U, B in layer.get((1 << n) - 1, [])}):
        if not front or cm < front[-1][1]:
            front.append((f, cm))
    return front, nstates


def check(path):
    seqs = load_sorties_csv(path)
    sch = decode(seqs)
    m = sch.metrics
    H = up10(1.5 * m.Cmax + 1000.0)
    S_of = {id(pl.sortie): int(round(pl.S * 10)) for pl in sch.placed}
    rows, fronts, t_all = [], {}, 0.0
    for g in TYPES:
        ps = seqs.get(g, [])
        if not ps:
            continue
        D = [_data(p, H) for p in ps]
        Sd = [S_of[id(p)] for p in ps]
        dec_F2 = sum(d[5] * s + d[4] for d, s in zip(D, Sd))
        dec_C = max(s + d[0] for d, s in zip(D, Sd))
        ub_due = [min((Dx - a for a, Dx, w in d[3]), default=H) for d in D] if m.F1 <= 1e-9 else None
        t0 = time.time()
        front, nst = dp_front(ps, H, ub_due, dec_F2)
        dt = time.time() - t0
        t_all += dt
        if not front:            # 解码器本身就是一个列表调度，DP 至少应找到它
            raise RuntimeError(f'{path} {g} 型：动态规划未返回解')
        fronts[g] = (dec_F2, dec_C, front)
        best = front[0]
        rows.append([paths.rel(path), g, len(ps), dec_F2, dec_C / 10, best[0], best[1] / 10,
                     round((dec_F2 - best[0]) / 10 / W_TOTAL, 3),
                     '; '.join(f'(ΔF2={(dec_F2 - f) / 10 / W_TOTAL:.3f} s, Cmax={c / 10:.1f})' for f, c in front),
                     int(any(f <= dec_F2 and c <= dec_C and (f < dec_F2 or c < dec_C) for f, c in front)),
                     nst, round(dt, 2)])
    # 全局：F2 求和、Cmax 取最大。检查是否存在全局 F2、Cmax 都不劣且至少一项更好的排程
    Cdec = max(v[1] for v in fronts.values())
    F2_best_under = sum(min(f for f, c in fr if c <= Cdec) for _, _, fr in fronts.values())
    F2_dec = sum(v[0] for v in fronts.values())
    F2_min = sum(fr[0][0] for _, _, fr in fronts.values())
    C_at_min = max(fr[0][1] for _, _, fr in fronts.values())
    dominated = F2_best_under < F2_dec
    rows.append([paths.rel(path), '全局', m.N, F2_dec, Cdec / 10, F2_min, C_at_min / 10,
                 round((F2_dec - F2_min) / 10 / W_TOTAL, 3),
                 f'Cmax ≤ 解码器时 F2 最多改进 {(F2_dec - F2_best_under) / 10 / W_TOTAL:.3f} s', int(dominated), '',
                 round(t_all, 2)])
    print(f'{path}: 解码器 F2={m.F2:.3f} Cmax={m.Cmax:.1f}；F2 精确最优改进 {(F2_dec - F2_min) / 10 / W_TOTAL:.3f} s'
          f'（此时 Cmax={C_at_min / 10:.1f}）；Cmax 不劣时 F2 改进 {(F2_dec - F2_best_under) / 10 / W_TOTAL:.3f} s；'
          f'解码器结果{"被支配" if dominated else "在 (F2, Cmax) 上 Pareto 最优"}')
    return rows


def main():
    files = [Path(p) for p in sys.argv[1:]] or [CODE.parent / '03_结果' / 'q2' / 'sorties.csv']
    rows = []
    for p in files:
        rows += check(p)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'dp_check_rec.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['方案文件', '机型', '架次数', '解码器F2_模型值', '解码器Cmax_s', '精确最优F2_模型值', '精确最优时Cmax_s',
                    'F2可改进_s', '(F2,Cmax)精确前沿（F2不劣于解码器的部分）', '解码器结果被支配', 'DP状态数', 'DP用时_s'])
        w.writerows(rows)


if __name__ == '__main__':
    main()
