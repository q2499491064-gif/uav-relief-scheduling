# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""资源松弛下界 (2-17) 是否等于"资源不受限时的最优 F2"。

(2-17) 对每箱取 min_g a_{g,s(b)}，min 只过滤了质量与容积（与 slot_lb.build 的 σ≡0 情形相同），没有检查能量与硬时限。
资源不受限（无人机、电池不限；工位、起降、充电设备不限；接收点无容量约束）时，每箱可由一架无人机从 t=0
单独直飞，且任何可行方案中 C_b ≥ min_g a_{g,s(b)}（准备 + 至少装 1 箱 + 最短飞行 + 至少交接 1 箱）。所以：
    若每箱的 argmin 机型的单箱往返满足返航余量 E_out(q_b)+E_back(0) ≤ (1−ρ_g)E_use 与硬时限，
    则 (2-17) 可以取到，等于资源不受限时的最优 F2；否则 (2-17) 只是它的下界。
本脚本逐箱核对，并给出"只用满足能量与硬时限的机型"时的值（即资源不受限的最优 F2）。

输出：03_结果/compare/q2_lb/rr_lb_check.csv（逐箱）；终端打印汇总。
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / '02_代码'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import scenario as sc              # noqa: E402
from common.energy import leg_energy           # noqa: E402
from slot_lb import params, BOX, G, W_TOTAL    # noqa: E402

OUT = ROOT / '03_结果' / 'compare' / 'q2_lb'
P = params('none')

rows, lb, opt, n_bad = [], 0.0, 0.0, 0
min_dl_slack = math.inf
for b in BOX:
    s = b.site
    cand = []
    for g in G:
        T = sc.TYPES[g]
        if b.w > T.Q + 1e-9 or b.v > T.V + 1e-9:
            continue
        a = P[g]['a'][s]
        e = leg_energy(g, 'O01', s, b.w) + leg_energy(g, s, 'O01', 0.0)
        cand.append(dict(g=g, a=a, direct=P[g]['direct'][s], e=e, cap=T.cap, e_ok=e <= T.cap + 1e-12,
                         dl_ok=(not math.isfinite(b.hard_dl)) or P[g]['direct'][s] <= b.hard_dl + 1e-9))
    best = min(cand, key=lambda c: c['a'])                              # (2-17) 的取法
    feas = [c for c in cand if c['e_ok'] and c['dl_ok']]
    bestf = min(feas, key=lambda c: c['direct']) if feas else None       # 单箱直飞且满足能量与时限
    ok = bestf is not None and abs(bestf['direct'] - best['a']) < 1e-9
    n_bad += (not ok)
    lb += b.pri * best['a']
    opt += b.pri * (bestf['direct'] if bestf else math.inf)
    if math.isfinite(b.hard_dl) and bestf:
        min_dl_slack = min(min_dl_slack, b.hard_dl - bestf['direct'])
    rows.append([b.id, s, b.w, b.v, b.pri, '' if not math.isfinite(b.hard_dl) else b.hard_dl,
                 best['g'], f"{best['a']:.2f}", f"{best['e']:.4f}", f"{best['cap']:.2f}", '是' if best['e_ok'] else '否',
                 '是' if best['dl_ok'] else '否', bestf['g'] if bestf else '无', f"{bestf['direct']:.2f}" if bestf else '',
                 '是' if ok else '否'])

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / 'rr_lb_check.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['货箱', '服务区', '质量kg', '体积m3', '权重', '硬时限_s', '(2-17)取的机型', 'a_s', '该机型单箱往返能耗kWh',
                '可用上限(1-ρ)E_kWh', '能量可行', '硬时限可行', '满足能量与时限的最快机型', '其单箱直飞交付时刻_s', '两者一致'])
    w.writerows(rows)
print(f'(2-17) = {lb / W_TOTAL:.2f} s；资源不受限最优 F2（只用满足能量与硬时限的机型单箱直飞）= {opt / W_TOTAL:.2f} s；'
      f'不一致的箱 {n_bad} / {len(BOX)}；有硬时限的箱单箱直飞的最小余量 {min_dl_slack:.1f} s')
print('写出', OUT / 'rr_lb_check.csv')
