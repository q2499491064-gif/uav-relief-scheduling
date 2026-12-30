# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 跨算法对比汇总（跨算法比较协议，逐层容差规则）：M0 构造基线、M1 ALNS、M2 NSGA-II、M3 集合划分 + CP-SAT。

等预算比较集 = 各方法 10 个种子 × 180 s 的逐种子存档（只收 pen = 0 且 F1 = 0 的解）：
  M0  03_结果/compare/q2_m0/seeds.csv            （确定性构造，1 次）
  M1  03_结果/compare/q2_alns/archive_points.csv  + seeds.csv（E0 补跑）
  M2  03_结果/compare/q2_nsga2/archive_points.csv + seeds.csv
  M3  03_结果/compare/q2_cpsat/runs/A_seed*/archive.csv + seeds_A.csv（角色 A）
归一化：各方法非支配解之并做 min–max，参考点 1.1；HV4 在 (F2, Cmax, N, E) 上精确计算（hv.py，按 N 切片）。
逐种子"选中解"按逐层容差规则（δ = 1%）在该种子存档内选出。
统计检验：Mann–Whitney U（双侧）+ Vargha–Delaney A12，三组两两比较做 Holm 校正。
M1 最终长跑（4 × 900 s）与主方案只作参考，不进入归一化与检验。

用法：python q2_summary.py        输出 03_结果/compare/q2_summary.json、q2_summary_seeds.csv、q2_summary_front.csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv
import json
import re
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent / 'q2_nsga2'))
from hv import hv2d, hv4d  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # 项目根（相对路径）
CMP = ROOT / '03_结果' / 'compare'
DELTA = 0.01
REF = 1.1
NAMES = {'M0': '构造基线（贪心 + 解码）', 'M1': 'ALNS（自适应大邻域搜索）',
         'M2': 'NSGA-II（多目标遗传）', 'M3': '集合划分 + CP-SAT 数学启发式'}


def rd(p):                                    # 去重口径与 pareto.csv 一致：4/2/0/5 位小数
    return (round(p[0], 4), round(p[1], 2), int(round(p[2])), round(p[3], 5))


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def pts_of(rows):
    return sorted({rd((float(r['F2']), float(r['Cmax']), float(r['N']), float(r['E']))) for r in rows})


def load():
    M = {}
    r0 = read_csv(CMP / 'q2_m0' / 'seeds.csv')
    M['M0'] = {int(r['seed']): dict(pts=pts_of([r]), wall=float(r['time_s']), cpu=float(r['cpu_s']),
                                     evals=int(r['n_decode'])) for r in r0}
    arch = {}
    for r in read_csv(CMP / 'q2_alns' / 'archive_points.csv'):
        arch.setdefault(int(r['seed']), []).append(r)
    M['M1'] = {int(r['seed']): dict(pts=pts_of(arch.get(int(r['seed']), [r])), wall=float(r['time_s']),
                                     cpu=float(r['cpu_s']), evals=int(r['n_decode']))
               for r in read_csv(CMP / 'q2_alns' / 'seeds.csv')}
    arch = {}
    for r in read_csv(CMP / 'q2_nsga2' / 'archive_points.csv'):
        arch.setdefault(int(r['seed']), []).append(r)
    M['M2'] = {int(r['seed']): dict(pts=pts_of(arch[int(r['seed'])]), wall=float(r['wall_s']),
                                     cpu=float(r['cpu_s']), evals=int(r['n_decode']))
               for r in read_csv(CMP / 'q2_nsga2' / 'seeds.csv')}
    M['M3'] = {}
    meta = {int(r['seed']): r for r in read_csv(CMP / 'q2_cpsat' / 'seeds_A.csv')} \
        if (CMP / 'q2_cpsat' / 'seeds_A.csv').exists() else {}
    for d in sorted((CMP / 'q2_cpsat' / 'runs').glob('A_seed*')):
        f = d / 'archive.csv'
        m = re.search(r'A_seed(\d+)', d.name)
        if not f.exists() or not m or int(m.group(1)) not in meta:
            continue                          # 只收已完成（seeds_A.csv 已登记）的种子
        s = int(m.group(1))
        rows = [r for r in read_csv(f) if r.get('F2')]
        if not rows:
            continue
        M['M3'][s] = dict(pts=pts_of(rows), wall=float(meta[s]['wall_s']), cpu=float(meta[s]['cpu_s']),
                          evals=None, violations=int(meta[s].get('violations', 0) or 0))
    return M


def nd_mask(P):
    P = np.asarray(P, float)
    keep = np.ones(len(P), bool)
    for i in range(len(P)):
        le = np.all(P <= P[i], axis=1) & np.any(P < P[i], axis=1)
        keep[i] = not le.any()
    return keep


def nd(pts):
    if not pts:
        return []
    m = nd_mask(pts)
    return [p for p, k in zip(pts, m) if k]


def select(pts, delta=DELTA):                 # 逐层容差规则
    f2s = min(p[0] for p in pts)
    s1 = [p for p in pts if p[0] <= (1 + delta) * f2s + 1e-9]
    cs = min(p[1] for p in s1)
    s2 = [p for p in s1 if p[1] <= (1 + delta) * cs + 1e-9]
    return min(s2, key=lambda p: (p[2], p[3], p[0], p[1]))


class Norm:
    def __init__(self, union_nd):
        a = np.asarray(union_nd, float)
        self.lo, self.hi = a.min(0), a.max(0)

    def __call__(self, pts):
        a = (np.asarray(pts, float) - self.lo) / np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        return a

    def hv4(self, pts):
        if not pts:
            return 0.0
        a = self(nd(pts))
        return hv4d([(x[0], x[1], x[3], x[2]) for x in a], (REF,) * 4)   # N 放第 4 维切片

    def hv2(self, pts, j):
        if not pts:
            return 0.0
        a = self(pts)
        return hv2d([(x[0], x[j]) for x in a], (REF, REF))


def dstats(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    a = np.asarray(v, float)
    return dict(n=len(a), mean=float(a.mean()), std=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                min=float(a.min()), q1=float(np.percentile(a, 25)), median=float(np.median(a)),
                q3=float(np.percentile(a, 75)), max=float(a.max()), values=[float(x) for x in v])


def a12(x, y, minimize=True):                 # P(X 优于 Y) + 0.5 P(相等)
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = (y[None, :] - x[:, None]) if minimize else (x[:, None] - y[None, :])
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / (len(x) * len(y)))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def coverage(A, B):                           # C(A,B)：B 中被 A 弱支配的比例
    if not B:
        return None
    Aa = np.asarray(A, float)
    cnt = 0
    for b in B:
        if np.any(np.all(Aa <= np.asarray(b, float), axis=1)):
            cnt += 1
    return cnt / len(B)


def main():
    t0 = time.time()
    M = load()
    allpts = [p for m in M.values() for s in m.values() for p in s['pts']]
    U = nd(sorted(set(allpts)))
    N = Norm(U)
    seeds_rows, out_m = [], {}
    for k, runs in M.items():
        merged = sorted({p for s in runs.values() for p in s['pts']})
        for s, r in sorted(runs.items()):
            sel = select(r['pts'])
            r.update(sel=sel, minF2=min(p[0] for p in r['pts']), n_nd=len(nd(r['pts'])),
                     HV4=N.hv4(r['pts']), HV2_F2Cmax=N.hv2(r['pts'], 1), HV2_F2E=N.hv2(r['pts'], 3))
            seeds_rows.append([k, s, r['wall'], r['cpu'], r['evals'], len(r['pts']), r['n_nd'], *sel,
                               r['minF2'], round(r['HV4'], 6), round(r['HV2_F2Cmax'], 6), round(r['HV2_F2E'], 6)])
        mnd = nd(merged)
        contrib = sum(1 for p in set(U) if p in set(mnd))
        out_m[k] = dict(
            名称=NAMES[k], 种子数=len(runs), 种子=sorted(runs),
            墙钟_s=dstats([r['wall'] for r in runs.values()]), CPU_s=dstats([r['cpu'] for r in runs.values()]),
            解码评价次数=dstats([r['evals'] for r in runs.values()]),
            选中解F2=dstats([r['sel'][0] for r in runs.values()]),
            选中解Cmax=dstats([r['sel'][1] for r in runs.values()]),
            选中解N=dstats([r['sel'][2] for r in runs.values()]),
            选中解E=dstats([r['sel'][3] for r in runs.values()]),
            最小F2=dstats([r['minF2'] for r in runs.values()]),
            HV4=dstats([r['HV4'] for r in runs.values()]),
            HV2_F2Cmax=dstats([r['HV2_F2Cmax'] for r in runs.values()]),
            HV2_F2E=dstats([r['HV2_F2E'] for r in runs.values()]),
            合并存档解数=len(merged), 合并非支配解数=len(mnd),
            合并HV4=N.hv4(merged), 合并HV2_F2Cmax=N.hv2(merged, 1), 合并HV2_F2E=N.hv2(merged, 3),
            并集前沿贡献=dict(个数=contrib, 占比=contrib / len(U)),
            合并存档选中解=dict(zip(['F2', 'Cmax', 'N', 'E'], select(merged))),
        )
        out_m[k]['_mnd'] = mnd
    tests = {}
    cands = [k for k in ('M1', 'M2', 'M3') if len(M[k]) >= 3]
    for metric, key, mini in (('选中解F2', 'sel0', True), ('最小F2', 'minF2', True), ('HV4', 'HV4', False)):
        pairs, ps = [], []
        for a, b in combinations(cands, 2):
            get = (lambda r: r['sel'][0]) if key == 'sel0' else (lambda r, kk=key: r[kk])
            x = [get(r) for r in M[a].values()]
            y = [get(r) for r in M[b].values()]
            u = stats.mannwhitneyu(x, y, alternative='two-sided')
            pairs.append(dict(对比=f'{a} vs {b}', U=float(u.statistic), p=float(u.pvalue),
                              A12=a12(x, y, mini), 含义=f'A12 = P({a} 优于 {b})'))
            ps.append(float(u.pvalue))
        for d, pa in zip(pairs, holm(ps)):
            d['p_Holm'] = pa
        tests[metric] = pairs
    cov = {f'C({a},{b})': coverage(out_m[a]['_mnd'], out_m[b]['_mnd'])
           for a in out_m for b in out_m if a != b and out_m[a]['_mnd'] and out_m[b]['_mnd']}
    cov_pairs = {}
    for a in ('M1', 'M2', 'M3'):
        for b in ('M1', 'M2', 'M3'):
            if a == b or not M[a] or not M[b]:
                continue
            v = [coverage(nd(ra['pts']), nd(rb['pts'])) for ra in M[a].values() for rb in M[b].values()]
            cov_pairs[f'C({a},{b})'] = dstats(v)
    for k in out_m:
        out_m[k].pop('_mnd')
    # 参考：M1 最终长跑与主方案（不进入归一化与检验）
    ref = {}
    par = read_csv(ROOT / '03_结果' / 'q2' / 'pareto.csv')
    fin = {}
    for r in par:
        m = re.match(r'M1-ALNS/(FINAL_s\d+)', r['来源运行'])
        if m:
            fin.setdefault(m.group(1), []).append(r)
    if fin:
        ref['M1最终长跑'] = dict(说明='4 个种子 × 900 s，非等预算，仅作参考',
                             各种子最小F2={s: min(float(r['F2']) for r in v) for s, v in sorted(fin.items())},
                             合并选中解=dict(zip(['F2', 'Cmax', 'N', 'E'],
                                            select(pts_of([r for v in fin.values() for r in v])))))
    mj = json.load(open(ROOT / '03_结果' / 'q2' / 'metrics.json', encoding='utf-8'))
    ref['主方案'] = dict(来源=mj.get('方案来源'), F2=mj.get('F2_加权平均送达时刻_s'), Cmax=mj.get('Cmax_s'),
                      N=mj.get('架次数'), E=mj.get('总能耗_kWh'), F2_star=mj.get('F2_star_s'),
                      Cmax_star=mj.get('Cmax_star_s'))
    ref['主方案_归一化坐标'] = [round(float(x), 4) for x in N([(ref['主方案']['F2'], ref['主方案']['Cmax'],
                                                          ref['主方案']['N'], ref['主方案']['E'])])[0]]
    res = dict(
        生成时间=time.strftime('%Y-%m-%d %H:%M:%S'), 口径='统一计算口径 v1.6，8.1 逐层容差 δ = 1%，8.2 比较协议',
        归一化=dict(方法='各方法非支配解之并做 min–max', 参考点=REF, 维度=['F2', 'Cmax', 'N', 'E'],
                 lo=[float(x) for x in N.lo], hi=[float(x) for x in N.hi], 并集非支配解数=len(U),
                 HV上界=REF ** 4),
        方法=out_m, 检验=tests, 覆盖率=cov, 覆盖率_逐种子两两=cov_pairs,
        覆盖率说明=['覆盖率 C(A,B) = B 中被 A 弱支配的解所占比例（Zitzler & Thiele 1999）',
               '"覆盖率"：各方法 10 个种子合并后的非支配集之间比较（主口径）',
               '"覆盖率_逐种子两两"：A 的每个种子非支配集对 B 的每个种子非支配集（10 × 10 对）的分布',
               '旧文件 compare_m0_m1_m2.json 中 C(M2,M1) = 62% 用的是 M1 未做非支配筛选的 229 个存档点，'
               '而 C(M1,M2) 用的是 M2 的非支配集，两者口径不对称，已由本文件取代'],
        参考=ref,
        公平性说明=['M1、M2 为单线程；M3 的 CP-SAT 用 8 个工作线程，墙钟相同但 CPU 时间约为 3–5 倍，报告时须注明',
                'M0 为确定性构造，只有 1 次运行，不参加检验',
                '解码评价次数：M1 含大量局部重解码（n_decode 远大于完整解码当量），M3 无可比的评价次数'],
        完成度=dict(M3=f"{len(M['M3'])}/10"),
        用时_s=round(time.time() - t0, 1),
    )
    CMP.mkdir(parents=True, exist_ok=True)
    with open(CMP / 'q2_summary.json', 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    with open(CMP / 'q2_summary_seeds.csv', 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['方法', '种子', '墙钟_s', 'CPU_s', '解码评价次数', '存档解数', '种子内非支配解数',
                    '选中F2', '选中Cmax', '选中N', '选中E', '最小F2', 'HV4', 'HV2_F2Cmax', 'HV2_F2E'])
        w.writerows(seeds_rows)
    Uset = set(U)
    with open(CMP / 'q2_summary_front.csv', 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['方法', '种子', 'F2', 'Cmax', 'N', 'E', '属于并集非支配'])
        for k, runs in M.items():
            for s, r in sorted(runs.items()):
                for p in r['pts']:
                    w.writerow([k, s, *p, int(p in Uset)])
    print(f"并集非支配 {len(U)}；lo {np.round(N.lo, 3).tolist()} hi {np.round(N.hi, 3).tolist()}")
    for k, m in out_m.items():
        h = m['HV4']
        f = m['选中解F2']
        print(f"{k} 种子 {m['种子数']:>2}  选中F2 中位 {f['median']:.1f} 最好 {f['min']:.1f}  "
              f"HV4 中位 {h['median']:.4f}  合并HV4 {m['合并HV4']:.4f}  前沿贡献 {m['并集前沿贡献']['占比']:.1%}")
    for metric, pairs in tests.items():
        for d in pairs:
            print(f"  {metric} {d['对比']}: p = {d['p']:.4g}（Holm {d['p_Holm']:.4g}），A12 = {d['A12']:.2f}")
    print('覆盖率', {k: round(v, 3) for k, v in cov.items()})
    print(f"用时 {res['用时_s']} s")


if __name__ == '__main__':
    main()
