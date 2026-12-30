# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题四：分区算法的命中率与规模测试（虚拟算例）。

正式实例只有 6 个原子单元（S(6,2)=31、S(6,3)=90 种分区），各方法差别不明显，因此另造虚拟算例：
  - 保留问题三正式方案的全部运输架次（时长、机型、电池周转）与中继使用关系；
  - 把 15 个服务区随机划成 n 个原子单元（n = 6, 8, 10, 12, 15），架次按首站归入单元；
  - 各单元的全部架次整体平移 U(−600, 600) s，制造不同的错峰结构。
每个 (n, K) 生成 R 个算例，以精确穷举为基准，分别按规则 A（纯字典序）与规则 B（CV ≤ 0.5 下字典序）
统计各方法命中最优的比例、缺口与资源总量的超出量、用时。启发式不区分规则，按同一输出分别评判。

    python q4_benchmark.py [--reps 20] [--cv-max 0.5] [--q3 <问题三结果目录>] [--out <输出目录>]
输出：03_结果/compare/q4_benchmark.csv（汇总）、q4_benchmark_runs.csv（逐算例）、q4_scaling.csv（用时随 n 的变化）
"""
import argparse
import csv
import time

import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'                    # 数值库单线程
import numpy as np

from q4_core import ROOT, load_q3, Q4Instance, evaluate
from q4_methods import METHODS

CMP = ROOT / '03_结果' / 'compare'
NS = (6, 8, 10, 12, 15)
EXACT, CPSAT = METHODS[0][0], METHODS[1][0]


def make_virtual(data, n, rng, jitter=600.0):
    sites = list(data['sites'])
    perm = rng.permutation(len(sites))
    lab = np.empty(len(sites), dtype=int)
    lab[perm[:n]] = np.arange(n)
    lab[perm[n:]] = rng.integers(0, n, len(sites) - n)
    units = [[s for s, l in zip(sites, lab) if l == k] for k in range(n)]
    units.sort(key=lambda u: sites.index(u[0]))
    unit_of = {s: i for i, u in enumerate(units) for s in u}
    shift = rng.uniform(-jitter, jitter, n)
    tr = []
    for p in data['transport']:
        d = shift[unit_of[p['route'][0]]]
        tr.append(dict(p, route=[p['route'][0]], S=p['S'] + d, R=p['R'] + d, full=p['full'] + d))
    return dict(data, transport=tr), units


def key_of(inst, part):
    ev = evaluate(inst, [part], full=False)
    return int(ev['gap_sum'][0]), int(ev['tot_sum'][0]), float(ev['cv'][0])


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--cv-max', type=float, default=0.5)
    ap.add_argument('--q3', default=str(ROOT / '03_结果' / 'q3'))
    ap.add_argument('--out', default=None, help='输出目录（默认 03_结果/compare；预演时指定临时目录，避免覆盖正式结果）')
    a = ap.parse_args()
    out = CMP if a.out is None else __import__('pathlib').Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_q3(a.q3)
    runs = []                   # [n, K, rep, 规则, 方法, 缺口, 总量, CV, 缺口超出, 总量超出, 命中前两级, 命中全部, 可行, 用时, 说明]
    t_start = time.time()
    for n in NS:
        for rep in range(a.reps):
            rng = np.random.default_rng(10007 * n + rep)
            d2, units = make_virtual(data, n, rng)
            inst = Q4Instance(d2, units=units)
            for K in (2, 3):
                outs = {}
                for name, fn in METHODS:
                    for rule, c in (('A', None), ('B', a.cv_max)):
                        if name not in (EXACT, CPSAT) and rule == 'B':
                            outs[name, 'B'] = outs[name, 'A']       # 启发式不区分规则
                            continue
                        t0 = time.perf_counter()
                        res = fn(inst, K, cv_max=c)
                        outs[name, rule] = (res[0], time.perf_counter() - t0, res[2])
                for rule, c in (('A', None), ('B', a.cv_max)):
                    ref_part = outs[EXACT, rule][0]
                    if ref_part is None:                            # 规则 B 下无满足均衡约束的分区
                        runs.append([n, K, rep, rule, EXACT, '', '', '', '', '', '', '', 0, '', '无可行分区'])
                        continue
                    ref = key_of(inst, ref_part)
                    for name, _ in METHODS:
                        part, dt, info = outs[name, rule]
                        if part is None:
                            runs.append([n, K, rep, rule, name, '', '', '', '', '', 0, 0, 0, round(dt, 4), str(info)])
                            continue
                        g, tt, cv = key_of(inst, part)
                        feas = c is None or cv <= c + 1e-12
                        hit12 = feas and (g, tt) == ref[:2]
                        hit123 = hit12 and abs(cv - ref[2]) < 1e-6
                        runs.append([n, K, rep, rule, name, g, tt, round(cv, 4), g - ref[0], tt - ref[1],
                                     int(hit12), int(hit123), int(feas), round(dt, 4),
                                     info if isinstance(info, str) else int(info)])
            print(f'n={n} rep={rep} done  {time.time() - t_start:.0f}s', flush=True)
    write_csv(out / 'q4_benchmark_runs.csv',
              ['单元数n', 'K', '算例', '规则', '方法', '缺口总量', '资源总量', 'CV', '缺口超出', '资源总量超出',
               '命中前两级', '命中全部', '满足规则', '用时_s', '说明'], runs)
    summ, scal = [], []
    names = [m for m, _ in METHODS]
    for rule in ('A', 'B'):
        for n in NS:
            for K in (2, 3):
                sel = [r for r in runs if r[0] == n and r[1] == K and r[3] == rule and r[5] != '']
                n_inst = len({r[2] for r in sel})
                for name in names:
                    rr = [r for r in sel if r[4] == name]
                    if not rr:
                        continue
                    fe = [r for r in rr if r[12]]
                    summ.append([rule, n, K, name, n_inst, round(np.mean([r[10] for r in rr]), 3),
                                 round(np.mean([r[11] for r in rr]), 3), round(np.mean([r[12] for r in rr]), 3),
                                 round(np.mean([r[8] for r in fe]), 3) if fe else '',
                                 max(r[8] for r in fe) if fe else '',
                                 round(np.mean([r[9] for r in fe]), 3) if fe else '',
                                 round(np.mean([r[13] for r in rr]), 4), round(max(r[13] for r in rr), 4)])
    for n in NS:
        for K in (2, 3):
            ex = [r for r in runs if r[0] == n and r[1] == K and r[3] == 'A' and r[4] == EXACT]
            cp = [r for r in runs if r[0] == n and r[1] == K and r[3] == 'A' and r[4] == CPSAT]
            scal.append([n, K, ex[0][14], round(np.mean([r[13] for r in ex]), 3), round(max(r[13] for r in ex), 3),
                         round(np.mean([r[13] for r in cp]), 3), round(max(r[13] for r in cp), 3),
                         sum(1 for r in cp if 'FEASIBLE' in str(r[14]) and 'OPTIMAL/OPTIMAL/OPTIMAL' != r[14]),
                         round(np.mean([r[11] for r in cp]), 3)])
    write_csv(out / 'q4_benchmark.csv',
              ['规则', '单元数n', 'K', '方法', '有可行解的算例数', '命中率_缺口与总量', '命中率_含CV', '满足规则比例',
               '平均缺口超出(满足规则者)', '最大缺口超出', '平均资源总量超出', '平均用时_s', '最大用时_s'], summ)
    write_csv(out / 'q4_scaling.csv',
              ['单元数n', 'K', '分区总数', '穷举平均用时_s', '穷举最大用时_s', 'CP-SAT平均用时_s', 'CP-SAT最大用时_s',
               'CP-SAT未证最优次数', 'CP-SAT与穷举完全一致率'], scal)
    for r in summ:
        print(r)
    for r in scal:
        print(r)


if __name__ == '__main__':
    main()
