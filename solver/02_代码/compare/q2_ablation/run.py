# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题二 ALNS 逐项去除分析与参数稳健性。

协议同 q2/compare_alns.py：纯字典序目标（F1 → F2 → Cmax → N → E）、构造初解、每组 10 个种子（1–10）× 运行时间 180 s，
T0 = 0.3、p_local = 0.35、seg = 50（与 compare_alns 相同的默认值）。
各变体只在 ALNS 实例或 run() 的参数上改动，不改 q2/ 下的冻结代码：
    基准            同 compare_alns（同批重跑，保证机器负载相同）
    去局部搜索      p_local = 0
    冻结权重        seg = 10**9（算子权重始终相等）
    只留随机算子    destroys = [d_random]，repairs = [r_greedy_rand]（局部算子保留）
    随机初解        初解改为随机指派（见 random_init），其余同基准
    T0 两档         0.1、1.0
    p_local 两档    0.15、0.6
    seg 两档        20、200
判定规则（开跑前写定）：各变体与基准比较 10 个种子的 F2 中位数，并做 Mann–Whitney 检验（双侧）。
    10 个对比（4 种逐项去除、6 档参数）各报原始 p 值与 Holm 校正后的 p 值，结论以校正后 α = 0.05 为准；
    同时报效应量 A12 = P(变体优于基准) + 0.5·P(相等)（F2 越小越好；写法同 compare/q2_summary.py 与图 6）。
    若某变体更好（中位数更低且校正后 p < 0.05），只写"参数仍有改进空间"，不换推荐方案，也不重跑主流程。

    python compare/q2_ablation/run.py                      # 全部 11 组 × 10 种子 × 180 s，进程数自动（≤ 10）
    python compare/q2_ablation/run.py --only 基准,随机初解 --seeds 3 --tlim 60
    python compare/q2_ablation/run.py --smoke --out <临时目录>   # 冒烟：每组 1 个种子 × 5 s，单进程
输出（默认 03_结果/compare/q2_ablation/）：
    runs.csv      逐运行：配置、种子、迭代数、运行时间与 CPU 时间、解码评价次数、初解指标、最终 pen、F1、F2、Cmax、N、E
    summary.csv   逐配置：F2 中位数、四分位距、最好、最差、与基准中位数之差、Mann–Whitney U、原始 p、Holm 校正 p、A12、
                  按判定规则的结论、迭代数中位数、不可行种子数
    config.json   配置与判定规则、运行时间、进程数、可用内存记录
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import multiprocessing as mp
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import paths  # noqa: E402

OUT = paths.RESULTS / 'compare' / 'q2_ablation'
ORDER = ('F1', 'F2', 'Cmax', 'N', 'E')
BASE = dict(T0=0.3, p_local=0.35, seg=50, ops='all', init='construct')
CONFIGS = [
    dict(name='基准', note='同 compare_alns（T0 = 0.3，p_local = 0.35，seg = 50，全部算子，构造初解）'),
    dict(name='去局部搜索', note='p_local = 0', p_local=0.0),
    dict(name='冻结权重', note='seg = 10^9，算子权重始终相等', seg=10 ** 9),
    dict(name='只留随机算子', note='破坏只留 d_random，修复只留 r_greedy_rand；局部算子保留', ops='random'),
    dict(name='随机初解', note='初解为随机指派（每箱随机选可承运机型，同站同机型随机拼箱，顺序随机）', init='random'),
    dict(name='T0=0.1', note='初温 0.1', T0=0.1),
    dict(name='T0=1.0', note='初温 1.0', T0=1.0),
    dict(name='p_local=0.15', note='局部搜索概率 0.15', p_local=0.15),
    dict(name='p_local=0.6', note='局部搜索概率 0.6', p_local=0.6),
    dict(name='seg=20', note='每 20 次迭代更新权重', seg=20),
    dict(name='seg=200', note='每 200 次迭代更新权重', seg=200),
]
for _c in CONFIGS:
    for _k, _v in BASE.items():
        _c.setdefault(_k, _v)
RULE = ('各变体与"基准"比较 10 个种子的 F2 中位数，并做 Mann–Whitney 检验（双侧）；'
        '10 个对比各报原始 p 值与 Holm 校正后的 p 值，结论以校正后 α = 0.05 为准；同时报效应量 '
        'A12 = P(变体优于基准) + 0.5·P(相等)（F2 越小越好）。'
        '若某变体更好（中位数更低且校正后 p < 0.05），只写"参数仍有改进空间"，不换主答案，也不重跑主流程。')
MB_PER_PROC = 350          # 每个 ALNS 进程约 270 MB，留余量
MEM_RESERVE = 1500         # 开跑后仍要留给系统与其他任务的可用内存（MB）


def avail_mb():
    """可用物理内存（MB）；非 Windows 返回 None。"""
    if os.name != 'nt':
        return None
    import ctypes

    class MEMSTAT(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
    m = MEMSTAT()
    m.dwLength = ctypes.sizeof(MEMSTAT)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2 ** 20


def random_init(seed):
    """随机指派初解：货箱随机排序，每箱在能单独承运它的机型中随机选一个；
    与同站、同机型的已开架次随机拼箱（仍可行才拼），否则新开单站架次；各机型的架次顺序随机。"""
    from common import scenario as sc
    from common.energy import max_payload
    from q2.core import TYPES, Sortie
    rng = random.Random(10_000 + seed)
    boxes = list(sc.BOX_IDS)
    rng.shuffle(boxes)
    open_ = {g: [] for g in TYPES}                      # g → [(站, 货箱元组)]
    for b in boxes:
        bx = sc.BOXES[b]
        s = bx.site
        gs = [g for g in TYPES if max_payload(g, s) >= bx.w and bx.v <= sc.TYPES[g].V + 1e-9
              and Sortie(g, (s,), {s: (b,)}).feasible]
        if not gs:
            raise RuntimeError(f'货箱 {b} 没有机型能单独承运')
        g = rng.choice(gs)
        fit = [i for i, (site, lb) in enumerate(open_[g]) if site == s and Sortie(g, (s,), {s: lb + (b,)}).feasible]
        if fit:
            i = rng.choice(fit)
            open_[g][i] = (s, open_[g][i][1] + (b,))
        else:
            open_[g].append((s, (b,)))
    seqs = {g: [Sortie(g, (s,), {s: lb}) for s, lb in open_[g]] for g in TYPES}
    for g in TYPES:
        rng.shuffle(seqs[g])
    return seqs


def _job(args):
    cfg, seed, tlim = args
    from q2.alns import ALNS
    from q2.construct import construct
    from q2.core import decode
    from q2.objective import Objective
    obj = Objective(mode='lex', order=ORDER, name='main')
    seqs = random_init(seed) if cfg['init'] == 'random' else construct()
    s0 = decode(seqs)
    a = ALNS(obj, seed=seed)
    if cfg['ops'] == 'random':
        a.destroys, a.w_d = [a.d_random], [1.0]
        a.repairs, a.w_r = [a.r_greedy_rand], [1.0]
    t0 = time.time()
    best = a.run(seqs, iters=10 ** 9, time_limit=tlim, T0=cfg['T0'], p_local=cfg['p_local'], seg=cfg['seg'],
                 verbose=False)
    m = best.metrics
    return dict(config=cfg['name'], seed=seed, iters=a.iters_done, time=round(time.time() - t0, 1), cpu=round(a.cpu, 1),
                n_dec=a.n_dec, init_pen=round(s0.pen, 3), init_F2=round(s0.F2, 3), init_N=s0.N,
                pen=round(m.pen, 3), F1=round(m.F1, 3), F2=round(m.F2, 3), Cmax=round(m.Cmax, 1), N=m.N, E=round(m.E, 4),
                end=time.strftime('%H:%M:%S'))


def mannwhitney(x, y):
    """双侧 Mann–Whitney U 检验（scipy）；返回 (U, p)。"""
    from scipy.stats import mannwhitneyu
    r = mannwhitneyu(x, y, alternative='two-sided')
    return float(r.statistic), float(r.pvalue)


def a12(x, y, minimize=True):
    """Vargha–Delaney A12 = P(X 优于 Y) + 0.5·P(相等)；与 compare/q2_summary.py 的 a12 相同。"""
    n = 0.0
    for xi in x:
        for yi in y:
            d = (yi - xi) if minimize else (xi - yi)
            n += 1.0 if d > 0 else 0.5 if d == 0 else 0.0
    return n / (len(x) * len(y))


def holm(ps):
    """Holm 逐步校正；与 compare/q2_summary.py 的 holm 相同。"""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def summarize(rows):
    by = {}
    for r in rows:
        by.setdefault(r['config'], []).append(r)
    base = [r['F2'] for r in by.get('基准', []) if r['pen'] == 0]
    out = []
    for c in CONFIGS:
        rs = by.get(c['name'])
        if not rs:
            continue
        ok = [r for r in rs if r['pen'] == 0]
        f2 = sorted(r['F2'] for r in ok)
        q = statistics.quantiles(f2, n=4) if len(f2) >= 2 else [None, None, None]
        row = {'配置': c['name'], '说明': c['note'], '种子数': len(rs), '不可行种子数': len(rs) - len(ok),
               'F2中位数': round(statistics.median(f2), 3) if f2 else '',
               'F2四分位距': round(q[2] - q[0], 3) if f2 and q[0] is not None else '',
               'F2最好': round(f2[0], 3) if f2 else '', 'F2最差': round(f2[-1], 3) if f2 else '',
               '与基准中位数之差': '', 'Mann-Whitney_U': '', 'p值_原始': '', 'p值_Holm': '', 'A12_变体优于基准': '',
               '事先规则判定': '', '迭代数中位数': int(statistics.median(r['iters'] for r in rs))}
        if c['name'] != '基准' and base and f2:
            u, p = mannwhitney(f2, base)
            row.update({'与基准中位数之差': round(statistics.median(f2) - statistics.median(base), 3),
                        'Mann-Whitney_U': round(u, 1), 'p值_原始': p, 'A12_变体优于基准': round(a12(f2, base), 3)})
        out.append(row)
    cmp_ = [r for r in out if r['p值_原始'] != '']
    for r, ph in zip(cmp_, holm([r['p值_原始'] for r in cmp_])):          # 在实际比较的各变体之间做 Holm 校正
        d = r['与基准中位数之差']
        r['p值_原始'], r['p值_Holm'] = round(r['p值_原始'], 4), round(ph, 4)
        r['事先规则判定'] = ('更好（参数仍有改进空间）' if d < 0 and ph < 0.05 else
                         '更差' if d > 0 and ph < 0.05 else '无显著差异')
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description='问题二 ALNS 逐项去除分析与参数稳健性')
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--tlim', type=float, default=180)
    ap.add_argument('--procs', type=int, default=0, help='进程数（默认按可用内存自动取，≤ 10）')
    ap.add_argument('--only', default='', help='只跑这些配置（逗号分隔的配置名）')
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--smoke', action='store_true', help='冒烟测试：每组 1 个种子 × 5 s，单进程')
    a = ap.parse_args(argv)
    if a.smoke:
        a.seeds, a.tlim, a.procs = 1, 5.0, 1
    cfgs = [c for c in CONFIGS if not a.only or c['name'] in a.only.split(',')]
    if a.only and len(cfgs) != len(a.only.split(',')):
        sys.exit(f'--only 里有未知配置名；可选：{"、".join(c["name"] for c in CONFIGS)}')
    jobs = [(c, s, a.tlim) for s in range(1, a.seeds + 1) for c in cfgs]     # 种子在外层：每轮并行的是不同配置
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mem0 = avail_mb()
    procs = a.procs or max(1, min(10, len(jobs), int(((mem0 or 5000) - MEM_RESERVE) // MB_PER_PROC)))
    procs = min(procs, 10, len(jobs))
    print(f'{time.strftime("%H:%M:%S")} 逐项去除分析：{len(cfgs)} 组 × {a.seeds} 种子 × {a.tlim:g} s，共 {len(jobs)} 次运行，'
          f'{procs} 进程；可用内存 {mem0:.0f} MB' if mem0 else f'{len(jobs)} 次运行，{procs} 进程', flush=True)
    t0 = time.time()
    rows, memlog = [], [(time.strftime('%H:%M:%S'), round(mem0) if mem0 else None)]
    if procs == 1:
        it = map(_job, jobs)
        pool = None
    else:
        pool = mp.get_context('spawn').Pool(procs)
        it = pool.imap_unordered(_job, jobs)
    try:
        for r in it:
            rows.append(r)
            m = avail_mb()
            memlog.append((time.strftime('%H:%M:%S'), round(m) if m else None))
            print(f'  [{len(rows)}/{len(jobs)}] {r["config"]} 种子 {r["seed"]}：迭代 {r["iters"]}，pen={r["pen"]:g} '
                  f'F2={r["F2"]:.1f} Cmax={r["Cmax"]:.0f} N={r["N"]}（可用内存 {m:.0f} MB）' if m else '', flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    order = {c['name']: i for i, c in enumerate(CONFIGS)}
    rows.sort(key=lambda r: (order[r['config']], r['seed']))
    write_csv(out / 'runs.csv', [{'配置': r['config'], '种子': r['seed'], '迭代数': r['iters'], '墙钟s': r['time'],
                                  'CPU_s': r['cpu'], '解码评价次数': r['n_dec'], '初解pen': r['init_pen'],
                                  '初解F2': r['init_F2'], '初解架次数': r['init_N'], 'pen': r['pen'], 'F1': r['F1'],
                                  'F2': r['F2'], 'Cmax': r['Cmax'], 'N': r['N'], 'E': r['E'], '结束时刻': r['end']}
                                 for r in rows])
    summ = summarize(rows)
    write_csv(out / 'summary.csv', summ)
    (out / 'config.json').write_text(json.dumps(dict(
        协议='同 q2/compare_alns.py：纯字典序（F1→F2→Cmax→N→E）、墙钟限时、种子 1..n', 种子数=a.seeds, 限时_s=a.tlim,
        进程数=procs, 配置=cfgs, 事先规则=RULE, 开始=time.strftime('%m-%d %H:%M:%S', time.localtime(t0)),
        结束=time.strftime('%m-%d %H:%M:%S'), 总墙钟_s=round(time.time() - t0, 1), 可用内存MB=memlog,
        冒烟测试=a.smoke), ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    for s in summ:
        print(f'{s["配置"]:<10} F2 中位数 {s["F2中位数"]}（IQR {s["F2四分位距"]}）差 {s["与基准中位数之差"]} '
              f'p={s["p值_原始"]}（Holm {s["p值_Holm"]}）A12={s["A12_变体优于基准"]} {s["事先规则判定"]}  '
              f'迭代 {s["迭代数中位数"]}  不可行 {s["不可行种子数"]}')
    print(f'{time.strftime("%H:%M:%S")} 完成，用时 {time.time() - t0:.0f} s → {out}', flush=True)


if __name__ == '__main__':
    main()
