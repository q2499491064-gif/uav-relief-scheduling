# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 对比方法 M2（NSGA-II）一键运行入口。

    cd 02_代码\\compare\\q2_nsga2
    python run.py                                  # 正式实验：种子 1–10，每次 180 s，最多 4 进程
    python run.py --seeds 1-2 --time 60 --out <目录>   # 冒烟实验
    python run.py --seeds 3 --gens 1234            # 按记录的代数精确复现某个种子（与机器负载无关）

输出（默认 03_结果/compare/q2_nsga2/，CSV 均为 UTF-8-BOM）：
    runs.csv            每个种子的纯字典序最优解（罚→F1→F2→Cmax→N→E）+ 代数、评价次数、墙钟/CPU 时间、HV
    seeds.csv           每个种子的容差字典序代表解（δ = 1%）与纯字典序（δ = 0）最优解、预算、HV
    archive_seed{k}.csv 每个种子的合格解（pen = 0 且 F1 = 0）非支配档案 (F2, Cmax, N, E) + 染色体 + 方案 JSON
    convergence.csv     每个种子每代：评价次数、墙钟/CPU 时间、最小 F2、HV3/HV4（固定参考点）、字典序最优个体指标
    pareto.csv          全部种子档案合并后的非支配解集
    pool.json           运行中出现过的优质架次（与 ALNS pool.json 同格式，供 CP-SAT 数学启发式使用）
    best/               全局代表解（容差字典序）结果表 + 校验报告（validate.check_all q2dir）
    best_lex/           全局纯字典序最优解（若与 best 不同）
    summary.json        汇总统计（README 用）
"""
from __future__ import annotations

import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):     # 数值库单线程：必须在 import numpy 之前
    os.environ.setdefault(_v, '1')

import argparse  # noqa: E402
import csv  # noqa: E402
import ctypes  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import statistics as st  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
for _p in (str(CODE), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import paths  # noqa: E402

RES = CODE.parent / '03_结果' / 'compare' / 'q2_nsga2'
BASELINE = dict(F1=15170.162, F2=2841.314, Cmax=8294.5, N=28, E=81.8879)      # 03_结果/q2/metrics.json
DELTA = 0.01                                                                    # 容差字典序的 F2 容差
DEFAULT = dict(pop=80, pm_perm=1.0)                                             # 预试验选定（见 README）


def free_mem_gb():
    class MS(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(m)
    try:
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2 ** 30
    except Exception:
        return float('nan')


def parse_seeds(s):
    out = []
    for part in s.split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def representative(arch, delta=DELTA):
    """容差字典序：F2* = 最小 F2；在 F2 ≤ (1+δ)F2* 的解中按 Cmax → N → E 字典序取最优。"""
    if not arch:
        return None
    f2s = min(a['F2'] for a in arch)
    return min((a for a in arch if a['F2'] <= (1 + delta) * f2s + 1e-9), key=lambda a: (a['Cmax'], a['N'], a['E']))


def pure_lex(arch):
    return min(arch, key=lambda a: (a['F2'], a['Cmax'], a['N'], a['E'])) if arch else None


def nondominated(rows, keys=('F2', 'Cmax', 'N', 'E')):
    import numpy as np
    from nsga2 import dominance_matrix
    if not rows:
        return []
    F = np.array([[r[k] for k in keys] for r in rows], dtype=float)
    _, first = np.unique(np.round(F, 6), axis=0, return_index=True)
    first = np.sort(first)
    F = F[first]
    rows = [rows[i] for i in first]
    dom = dominance_matrix(F)
    return [rows[i] for i in np.flatnonzero(~dom.any(axis=0))]


def stats(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return {}
    return dict(mean=st.mean(v), std=st.stdev(v) if len(v) > 1 else 0.0, min=min(v), median=st.median(v), max=max(v),
                n=len(v))


def export_solution(plan, out_dir: Path, extra: dict):
    """解 JSON → q2.core.decode → q2.output.write_transport，再用 validate.check_all 的目录模式校验。"""
    from nsga2 import seqs_from_json
    from q2.core import decode
    from q2.output import write_transport
    sch = decode(seqs_from_json(plan))
    m = write_transport(sch, out_dir, 'Q2-T', extra)
    env = dict(os.environ, PYTHONIOENCODING='utf-8')          # 校验器会打印 ✅/❌，GBK 管道下须指定 UTF-8
    r = subprocess.run([sys.executable, '-m', 'validate.check_all', 'q2dir', str(out_dir)], cwd=str(CODE), env=env,
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    rep = (out_dir / '校验报告.md').read_text(encoding='utf-8') if (out_dir / '校验报告.md').exists() else r.stdout
    n_ok, n_bad = rep.count('- ✅'), rep.count('- ❌')
    return m, dict(returncode=r.returncode, n_pass=n_ok, n_fail=n_bad, report=rep.strip().replace(str(out_dir), paths.rel(out_dir)).replace(Path(out_dir).as_posix(), paths.rel(out_dir)))


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def postprocess(out: Path):
    """幂等后处理：① seeds.csv 增加与 ALNS 同名的预算列 n_decode（decode_type 调用数 = 3×评价数，
    每次评价对 A/B/C 三个机型各调用一次）与 n_full_eq（完整解评价数 = 染色体解码次数）；
    ② 合并各种子档案为 archive_points.csv（seed, F2, Cmax, N, E，与 ALNS 同格式）。"""
    p = out / 'seeds.csv'
    if p.exists():
        rows = read_csv(p)
        if rows and 'n_decode' not in rows[0]:
            hdr = list(rows[0].keys())
            i = hdr.index('evals') + 1
            hdr = hdr[:i] + ['n_decode', 'n_full_eq'] + hdr[i:]
            for r in rows:
                r['n_decode'] = 3 * int(r['evals'])
                r['n_full_eq'] = int(r['evals'])
            write_csv(p, hdr, [[r[h] for h in hdr] for r in rows])
    pts = []
    for f in sorted(out.glob('archive_seed*.csv'), key=lambda x: int(x.stem.replace('archive_seed', ''))):
        seed = int(f.stem.replace('archive_seed', ''))
        pts += [[seed, r['F2'], r['Cmax'], r['N'], r['E']] for r in read_csv(f)]
    if pts:
        write_csv(out / 'archive_points.csv', ['seed', 'F2', 'Cmax', 'N', 'E'], pts)


def main():
    ap = argparse.ArgumentParser(description='Q2 NSGA-II 对比实验')
    ap.add_argument('--seeds', default='1-10')
    ap.add_argument('--time', type=float, default=180.0, help='每个种子的墙钟时间上限 s')
    ap.add_argument('--gens', type=int, default=None, help='改为固定代数（精确复现用；给定后忽略 --time）')
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--pop', type=int, default=DEFAULT['pop'])
    ap.add_argument('--pm-perm', type=float, default=DEFAULT['pm_perm'])
    ap.add_argument('--out', default=str(RES))
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()

    import nsga2 as N
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = parse_seeds(a.seeds)
    procs = max(1, min(a.procs, 4, len(seeds)))
    mem = free_mem_gb()
    if mem < 0.8:
        procs = 1
    elif mem < 1.5:
        procs = min(procs, 2)
    kw = dict(pm_perm=a.pm_perm)
    print(f'种子 {seeds}；每种子 {a.time:.0f} s（gens={a.gens}）；pop={a.pop}；进程 {procs}（空闲内存 {mem:.2f} GB）',
          flush=True)
    jobs = [(s, a.time, a.pop, a.gens, kw, a.verbose) for s in seeds]
    t0 = time.time()
    res = []
    if procs == 1:
        for j in jobs:
            res.append(N.run_seed(j))
            print(f'  种子 {j[0]} 完成（{time.time() - t0:.0f} s）', flush=True)
    else:
        with mp.get_context('spawn').Pool(procs, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(N.run_seed, jobs, chunksize=1):
                lx = r['lex']
                print(f'  种子 {r["seed"]} 完成：代数 {r["gens"]} 评价 {r["evals"]} 墙钟 {r["wall_s"]} s CPU {r["cpu_s"]} s'
                      f' | F1={lx["F1"]:.0f} F2={lx["F2"]:.1f} Cmax={lx["Cmax"]:.1f} N={lx["N"]} E={lx["E"]:.3f}'
                      f'（{time.time() - t0:.0f} s）', flush=True)
                res.append(r)
    res.sort(key=lambda r: r['seed'])

    # ------------------------------------------------------------------ 逐种子结果
    rows_runs, rows_seeds, all_arch, conv = [], [], [], []
    for r in res:
        lx, hv, arch = r['lex'], r['hv'], r['archive']
        rows_runs.append([r['seed'], lx['pen'], round(lx['F1'], 3), round(lx['F2'], 3), round(lx['Cmax'], 1), lx['N'],
                          round(lx['E'], 4), r['gens'], r['evals'], r['wall_s'], r['cpu_s'],
                          round(float(hv['HV3_fixed']), 6), round(float(hv['HV4_fixed']), 6)])
        rep, lex = representative(arch), pure_lex(arch)
        r['rep'], r['lexq'] = rep, lex
        blank = ['', '', '', '', '']
        rows_seeds.append([r['seed'], r['wall_s'], r['cpu_s'], r['evals'], r['gens'], len(arch)]
                          + ([rep['id'], round(rep['F2'], 3), round(rep['Cmax'], 1), rep['N'], round(rep['E'], 4)]
                             if rep else blank)
                          + ([lex['id'], round(lex['F2'], 3), round(lex['Cmax'], 1), lex['N'], round(lex['E'], 4)]
                             if lex else blank)
                          + [round(float(hv['HV4_self']), 6), round(float(hv['HV4_fixed']), 6),
                             round(float(hv['HV3_fixed']), 6)])
        arch_sorted = sorted(arch, key=lambda x: (x['F2'], x['Cmax'], x['N'], x['E']))
        write_csv(out / f'archive_seed{r["seed"]}.csv',
                  ['id', 'F2', 'Cmax', 'N', 'E', 'F1', 'pen', 'is_rep', 'is_lex', 'genome', 'plan_json'],
                  [[x['id'], round(x['F2'], 3), round(x['Cmax'], 1), x['N'], round(x['E'], 4), round(x['F1'], 3),
                    x['pen'], int(rep is not None and x['id'] == rep['id']), int(lex is not None and x['id'] == lex['id']),
                    x['genome'], json.dumps(x['plan'], ensure_ascii=False, separators=(',', ':'))]
                   for x in arch_sorted])
        all_arch += arch
        for h in r['history']:
            conv.append([h['seed'], h['gen'], h['evals'], h['wall_s'], h['cpu_s'],
                         '' if math.isnan(h['min_F2']) else round(h['min_F2'], 3),
                         round(float(h['HV3_fixed']), 6), round(float(h['HV4_fixed']), 6),
                         h['best_pen'], round(h['best_F1'], 3), round(h['best_F2'], 3), round(h['best_Cmax'], 1),
                         h['best_N'], round(h['best_E'], 4), h['n_qualified'], h['n_front1'], h['archive']])
    write_csv(out / 'runs.csv', ['seed', 'pen', 'F1', 'F2', 'Cmax', 'N', 'E', 'gens', 'evals', 'wall_s', 'cpu_s',
                                 'HV3_fixed', 'HV4_fixed'], rows_runs)
    write_csv(out / 'seeds.csv', ['seed', 'wall_s', 'cpu_s', 'evals', 'gens', 'archive_size',
                                  'rep_id', 'rep_F2', 'rep_Cmax', 'rep_N', 'rep_E',
                                  'lex_id', 'lex_F2', 'lex_Cmax', 'lex_N', 'lex_E',
                                  'HV4_self', 'HV4_fixed', 'HV3_fixed'], rows_seeds)
    write_csv(out / 'convergence.csv', ['seed', 'gen', 'evals', 'wall_s', 'cpu_s', 'min_F2', 'HV3_fixed', 'HV4_fixed',
                                        'best_pen', 'best_F1', 'best_F2', 'best_Cmax', 'best_N', 'best_E',
                                        'n_qualified', 'n_front1', 'archive_size'], conv)

    # ------------------------------------------------------------------ 合并前沿、全局代表解
    front = sorted(nondominated(all_arch), key=lambda x: (x['F2'], x['Cmax'], x['N'], x['E']))
    g_rep, g_lex = representative(all_arch), pure_lex(all_arch)
    write_csv(out / 'pareto.csv', ['id', 'seed', 'F1', 'F2', 'Cmax', 'N', 'E', 'is_global_rep', 'is_global_lex'],
              [[x['id'], x['seed'], round(x['F1'], 3), round(x['F2'], 3), round(x['Cmax'], 1), x['N'],
                round(x['E'], 4), int(g_rep is not None and x['id'] == g_rep['id']),
                int(g_lex is not None and x['id'] == g_lex['id'])] for x in front])

    # 架次池：各种子并集（按 g/route/loads 去重）
    pool = {}
    for r in res:
        for p in r['pool']:
            k = (p['g'], tuple(p['route']), tuple(tuple(p['loads'][s]) for s in p['route']))
            pool.setdefault(k, p)
    (out / 'pool.json').write_text(json.dumps(list(pool.values()), ensure_ascii=False), encoding='utf-8')

    # 每个种子的纯字典序最优染色体与方案（可复现）
    (out / 'solutions.json').write_text(json.dumps(
        {str(r['seed']): dict(lex=r['lex'], lex_genome=r['lex_genome'], lex_plan=r['lex_plan'],
                              rep_id=r['rep']['id'] if r['rep'] else None, gens=r['gens'], evals=r['evals'])
         for r in res}, ensure_ascii=False), encoding='utf-8')

    # ------------------------------------------------------------------ 导出与校验
    valid = {}
    if g_rep is not None:
        by_id = {r['seed']: r for r in res}
        info = {'求解器': 'NSGA-II（M2，对比方法）', '随机种子': g_rep['seed'], '档案解编号': g_rep['id'],
                '选解规则': f'容差字典序：F2 ≤ (1+{DELTA:g})·F2* 中按 Cmax→N→E', '评价次数': by_id[g_rep['seed']]['evals'],
                '墙钟时间_s': by_id[g_rep['seed']]['wall_s'], '染色体': g_rep['genome']}
        _, valid['best'] = export_solution(g_rep['plan'], out / 'best', info)
        (out / 'best' / 'solution.json').write_text(json.dumps(dict(id=g_rep['id'], seed=g_rep['seed'],
                                                                    genome=g_rep['genome'], plan=g_rep['plan']),
                                                               ensure_ascii=False, indent=1), encoding='utf-8')
        if g_lex is not None and g_lex['id'] != g_rep['id']:
            info = dict(info, **{'随机种子': g_lex['seed'], '档案解编号': g_lex['id'], '选解规则': '纯字典序（δ = 0）',
                                 '评价次数': by_id[g_lex['seed']]['evals'], '墙钟时间_s': by_id[g_lex['seed']]['wall_s'],
                                 '染色体': g_lex['genome']})
            _, valid['best_lex'] = export_solution(g_lex['plan'], out / 'best_lex', info)
            (out / 'best_lex' / 'solution.json').write_text(json.dumps(dict(id=g_lex['id'], seed=g_lex['seed'],
                                                                            genome=g_lex['genome'], plan=g_lex['plan']),
                                                                       ensure_ascii=False, indent=1), encoding='utf-8')

    # ------------------------------------------------------------------ 汇总
    keys = ('F2', 'Cmax', 'N', 'E')
    summ = dict(
        config=dict(seeds=seeds, time_limit_s=a.time, gens=a.gens, procs=procs, pop=a.pop, pm_perm=a.pm_perm,
                    other=dict(pc=0.9, pm_typ='2/80', pm_stop='1/80', inv_max=10, frac_heur=0.5, cv_mode='pen_f1',
                               decoder='leader-type + fill-max + energy-min route', near_m=N.NEAR,
                               max_stops=N.MAX_STOPS),
                    hv3=dict(keys=['F2', 'Cmax', 'E'], lo=N.HV3_LO, ref=N.HV3_REF),
                    hv4=dict(keys=['F2', 'Cmax', 'N', 'E'], lo=N.HV4_LO, ref=N.HV4_REF), delta=DELTA),
        budget=dict(wall_s=stats([r['wall_s'] for r in res]), cpu_s=stats([r['cpu_s'] for r in res]),
                    evals=stats([r['evals'] for r in res]), gens=stats([r['gens'] for r in res])),
        rep={k: stats([r['rep'][k] for r in res if r['rep']]) for k in keys},
        lex={k: stats([r['lexq'][k] for r in res if r['lexq']]) for k in keys},
        n_qualified_seeds=sum(1 for r in res if r['lexq']),
        hv={k: stats([float(r['hv'][k]) for r in res]) for k in ('HV4_self', 'HV4_fixed', 'HV3_fixed')},
        archive_size=stats([len(r['archive']) for r in res]),
        pareto_size=len(front), pool_size=len(pool),
        global_rep={k: g_rep[k] for k in ('id', 'seed', 'F1', 'F2', 'Cmax', 'N', 'E')} if g_rep else None,
        global_lex={k: g_lex[k] for k in ('id', 'seed', 'F1', 'F2', 'Cmax', 'N', 'E')} if g_lex else None,
        baseline=BASELINE,
        validation={k: {kk: vv for kk, vv in v.items() if kk != 'report'} for k, v in valid.items()},
        total_time_s=round(time.time() - t0, 1),
        generated=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding='utf-8')
    for k, v in valid.items():
        (out / f'校验_{k}.md').write_text(v['report'] + '\n', encoding='utf-8')
    postprocess(out)

    print(f'完成，总用时 {time.time() - t0:.0f} s；输出目录 {paths.rel(out)}')
    for name, d in (('代表解(δ=1%)', summ['rep']), ('纯字典序', summ['lex'])):
        print(f'  {name}：' + '；'.join(f'{k} {v["mean"]:.2f}±{v["std"]:.2f}（最优 {v["min"]:.2f}）'
                                      for k, v in d.items() if v))
    print('  全局代表解：', summ['global_rep'])
    print('  全局纯字典序：', summ['global_lex'])
    print('  校验：', summ['validation'])
    return 0 if all(v['returncode'] == 0 and v['n_fail'] == 0 for v in valid.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
