# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""ρ 的解析阈值（不需要 ALNS）：各机型对各服务区的单点往返最大安全载荷 q_max(ρ)、空载可达的 ρ 上界，
以及"某箱无法由任何机型送达（Q2 不可行）"的临界 ρ（只调用 common.energy 的能耗公式，不打补丁）；
另给无噪声指标：M1 架次池与当前主方案在各 ρ 下仍可行的架次数（对 ρ 打补丁后用 q2.core.Sortie 判定）。

    python thresholds.py        → 03_结果/sensitivity/q2/rho_threshold.csv、rho_pool.csv
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):      # 数值库单线程
    os.environ.setdefault(_v, "1")

import csv  # noqa: E402
import math  # noqa: E402

import sens_patch as P  # noqa: E402

from common import scenario as sc  # noqa: E402
from common.energy import max_payload, roundtrip_energy  # noqa: E402

RHOS = (0.15, 0.20, 0.25, 0.30)


def box_rho_max(b: str) -> tuple:
    """货箱 b 单箱单点往返仍可行的最大 ρ（取各机型最大）及对应机型。"""
    bx = sc.BOXES[b]
    best, bg = -math.inf, ''
    for g in P.TYPES:
        T = sc.TYPES[g]
        if bx.w > T.Q + 1e-9 or bx.v > T.V + 1e-9:
            continue
        r = 1.0 - roundtrip_energy(g, bx.site, bx.w) / T.E
        if r > best:
            best, bg = r, g
    return best, bg


def pool_feasibility():
    """无噪声指标：M1 ALNS 架次池（compare/q2_alns/pool.json，只读）与正式主方案（03_结果/q2/solution.json，只读）中，
    在各 ρ 下仍可行的架次数。每个架次按补丁后的 ρ 用 q2.core.Sortie 重新判定（能耗 ≤ (1−ρ)E、载重、体积）。"""
    import json
    from q2.core import Sortie
    cmp_dir = P.CODE.parent / '03_结果' / 'compare' / 'q2_alns'
    pool = json.loads((cmp_dir / 'pool.json').read_text(encoding='utf-8'))
    main = json.loads((P.CODE.parent / '03_结果' / 'q2' / 'solution.json').read_text(encoding='utf-8'))
    main = main.get('sol', main)
    best = [x for g in P.TYPES for x in main.get(g, [])]
    rows = []
    for r in RHOS:
        P.apply(P.make_config('rho', 'ABC', r))
        for g in (*P.TYPES, '合计'):
            sel = [x for x in pool if g == '合计' or x['g'] == g]
            ok = [x for x in sel if Sortie(x['g'], x['route'], x['loads']).feasible]
            multi = [x for x in ok if len(x['route']) >= 2]
            bsel = [x for x in best if g == '合计' or x[0] == g]
            bbad = [x for x in bsel if not Sortie(x[0], x[1], x[2]).feasible]
            rows.append([r, g, len(sel), len(ok), round(100 * len(ok) / max(len(sel), 1), 2), len(multi),
                         len(bsel), len(bbad)])
    P.restore()
    return rows


def main():
    P.restore()
    prow = pool_feasibility()
    with open(P.RESULT_DIR / 'rho_pool.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['ρ', '机型', '架次池规模', '可行架次数', '可行比例%', '其中多站架次', '主方案架次数', '主方案中不可行架次数'])
        w.writerows(prow)
    for x in prow:
        if x[1] == '合计':
            print(f'ρ={x[0]:.2f}: 池内可行 {x[3]}/{x[2]}（{x[4]}%），多站 {x[5]}；主方案 {x[6]} 个架次中不可行 {x[7]} 个')
    rows = []
    for g in P.TYPES:
        T = sc.TYPES[g]
        for s in sc.SITES:
            e0 = roundtrip_energy(g, s, 0.0)
            qs = [max_payload(g, s, r) for r in RHOS]
            rows.append([g, s, round(e0, 4), round(100 * e0 / T.E, 2), round(1.0 - e0 / T.E, 4),
                         *[('' if math.isnan(q) else round(q, 2)) for q in qs]])
    crit = sorted((box_rho_max(b) + (b,) for b in sc.BOX_IDS), key=lambda x: x[0])
    rc, gc, bc = crit[0]
    out = P.RESULT_DIR / 'rho_threshold.csv'
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['机型', '服务区', '空载往返能耗_kWh', '空载往返能耗占E_use%', '空载可达ρ上界',
                    *[f'q_max_ρ={r:g}_kg' for r in RHOS]])
        w.writerows(rows)
        w.writerow([])
        w.writerow(['临界ρ（超过即有货箱无法由任何机型单点往返送达，Q2 不可行）', round(rc, 4), f'货箱 {bc}', f'最佳机型 {gc}'])
        for r, g, b in crit[:5]:
            w.writerow(['最紧货箱', b, sc.BOXES[b].site, f'{sc.BOXES[b].w} kg', f'ρ上界 {r:.4f}', f'机型 {g}'])
    # 控制台摘要
    for r in RHOS:
        lim = {g: sum(1 for x in rows if x[0] == g and x[5 + RHOS.index(r)] != '' and x[5 + RHOS.index(r)] < sc.TYPES[g].Q - 1e-6)
               for g in P.TYPES}
        mean = {g: sum(x[5 + RHOS.index(r)] for x in rows if x[0] == g) / 15 for g in P.TYPES}
        print(f'ρ={r:.2f}: 能量受限站数 {lim}；平均 q_max ' + ' '.join(f'{g}={mean[g]:.1f}' for g in P.TYPES))
    print(f'临界 ρ = {rc:.4f}（{bc}，{sc.BOXES[bc].w} kg，最佳机型 {gc}）；前 5 紧：',
          [(b, round(r, 4), g) for r, g, b in crit[:5]])
    print('→', out)


if __name__ == '__main__':
    main()
