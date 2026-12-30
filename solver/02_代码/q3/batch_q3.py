# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 中继计划扫描与并行求解（进程池 ≤ 8）。

计划族（换站时刻 T1 为参数）：
    P1：R01 全程 W；R02 先 E（服务到 T1）→ N1
    P2：R01 先 N'（服务到 T1）→ W；R02 全程 E
    P3：R01 先 W（服务到 T1）→ N1；R02 全程 E
    P4：R01 全程 W；R02 先 N1（服务到 T1）→ E
    P5：R01 先 N1（服务到 T1）→ W；R02 全程 E
每个计划跑通信感知 ALNS，再压缩服务窗，按联合字典序（罚→F1→F2→联合Cmax→总架次→总能耗）比较。
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


DS_OPT, DZ_OPT = 1.5, 1.0     # 优化用航迹采样步长（m）：约 0.1 s 航程，对应通信精细复核（发现微缝隙后启用）


def model_tag():
    from q3.run_q3 import STATIONS
    return f"W{STATIONS['W'].agl:g}-ds{DS_OPT:g}"


def alt_stations():
    """替代站址集 {名: {角色 W/E/N: [lon, lat, 离地高度 m]}}。Q3 冻结方案的 ALL 组站址即取自此处。
    优先读程序包自带的冻结定义 02_代码/q3/alt_stations.json（程序包自给自足）；缺失时读选址模型的输出
    03_结果/compare/q3_sites/alt_stations.json（python -m q3.site_select alt 生成，生成时会与程序包版本比对）。"""
    import json
    from pathlib import Path
    from common import paths
    own = Path(__file__).resolve().parent / 'alt_stations.json'
    f = own if own.exists() else paths.RESULTS / 'compare' / 'q3_sites' / 'alt_stations.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else {}


_SS = {}
WORKER_NUMBA_THREADS = 2        # 并行工作进程内 numba 线程上限（8 进程 × 2 = 16）


def build(spec):
    """spec = (family, T1) → (StationSet, RelayPlan)。"""
    from common import scenario as sc
    from common.relay import eval_relay
    from q2.core import ceil01
    from q3.commprof import StationSet
    from q3.joint import RelayPlan, RelaySortie
    from q3.run_q3 import STATIONS
    fam, T1 = spec
    fam, _, alt = fam.partition('@')          # 'P1@<名>'：用 compare/q3_sites/alt_stations.json 中的替代站址（角色 W/E/N）
    names = {'P1': ['W', 'E', 'N1'], 'P2': ['W', 'E', 'Np'], 'P3': ['W', 'E', 'N1'], 'P4': ['W', 'E', 'N1'],
             'P5': ['W', 'E', 'N1'], 'P6': ['W', 'E', 'N1'], 'P7': ['W', 'E', 'N1']}[fam]
    if alt:
        from q3.commprof import Station
        st = {role: Station(f'{alt}-{role}', lon, lat, agl) for role, (lon, lat, agl) in alt_stations()[alt].items()}
        stations = [st['W'], st['E'], st['N']]
    else:
        stations = [STATIONS[n] for n in names]
    key = tuple(stations)
    if key not in _SS:                       # 同一站址集共用航段掩码缓存（掩码只取决于站址与采样步长）
        _SS[key] = StationSet(stations, DS_OPT, DZ_OPT)
    ss = _SS[key]
    W, E, N = 0, 1, 2

    def nxt(st, start, end):
        s = ss.st[st]
        return ceil01(eval_relay(s.lon, s.lat, s.agl, start, end).ret + sc.RELAY.turn)
    if fam == 'P1':
        rs = [RelaySortie('R01', W, 0.0), RelaySortie('R02', E, 0.0, T1), RelaySortie('R02', N, nxt(E, 0.0, T1))]
    elif fam == 'P2':
        rs = [RelaySortie('R01', N, 0.0, T1), RelaySortie('R01', W, nxt(N, 0.0, T1)), RelaySortie('R02', E, 0.0)]
    elif fam == 'P3':
        rs = [RelaySortie('R01', W, 0.0, T1), RelaySortie('R01', N, nxt(W, 0.0, T1)), RelaySortie('R02', E, 0.0)]
    elif fam == 'P4':
        rs = [RelaySortie('R01', W, 0.0), RelaySortie('R02', N, 0.0, T1), RelaySortie('R02', E, nxt(N, 0.0, T1))]
    elif fam == 'P6':          # N 站全程在岗（补充的计划族：替代站组的难点是 N 站须早到），R02 先 W 后 E
        rs = [RelaySortie('R01', N, 0.0), RelaySortie('R02', W, 0.0, T1), RelaySortie('R02', E, nxt(W, 0.0, T1))]
    elif fam == 'P7':          # N 站全程在岗，R02 先 E 后 W
        rs = [RelaySortie('R01', N, 0.0), RelaySortie('R02', E, 0.0, T1), RelaySortie('R02', W, nxt(E, 0.0, T1))]
    else:
        rs = [RelaySortie('R01', N, 0.0, T1), RelaySortie('R01', W, nxt(N, 0.0, T1)), RelaySortie('R02', E, 0.0)]
    return ss, RelayPlan(rs)


ARCH_MAX = 200          # 每次运行最多精确评价的存档解数（按 F2 升序；每个约 0.25 s）


def eval_archive(pe, archive, cap=ARCH_MAX):
    """ALNS 存档 → 精确联合指标（压缩中继窗）后的非支配存档 [([F2, 联合Cmax, 总架次, 总能耗], sol)]，只收 pen=0 且 F1=0。"""
    from q2.experiments_v2 import nondominated
    from q3.methods import joint_eval
    out = []
    for v, sq in sorted(archive, key=lambda x: x[0][0])[:cap]:
        key, m, _, _ = joint_eval(pe, sq)
        if key[0] == 0 and m['F1'] <= 1e-9:
            out.append(([m['F2'], m['Cmax'], m['N'] + m['N_relay'], m['E']],
                        {g: [(p.g, p.route, p.loads) for p in sq[g]] for g in sq}))
    if not out:
        return out
    nd = nondominated([v for v, _ in out])
    return [x for x, f in zip(out, nd) if f]


def job(args):
    """args = (spec, seed, tlim, T0, init[, opts])；opts: obj（Objective 参数，缺省 lex(F1,F2,Cmax,N,E)）、
    joint（True=用联合 Cmax 代理解码，第二阶段 ε 约束用）、name（运行名）。"""
    spec, seed, tlim, T0, init = args[:5]
    opts = args[5] if len(args) > 5 else {}
    import numba
    numba.set_num_threads(min(WORKER_NUMBA_THREADS, numba.config.NUMBA_NUM_THREADS))   # 各进程线程合计 ≤ 30
    from q2.construct import construct
    from q2.core import Sortie
    from q2.objective import Objective
    from q3.joint import Q3Problem, make_alns
    from q3.methods import joint_eval
    ss, plan = build(spec)
    prob = Q3Problem(ss, plan, joint=opts.get('joint', False))
    obj = Objective(**opts['obj']) if opts.get('obj') else         Objective(mode='lex', order=('F1', 'F2', 'Cmax', 'N', 'E'), name=f'{spec}')
    a = make_alns(prob, obj, seed)
    seqs = construct() if init is None else {g: [Sortie(*x) for x in lst] for g, lst in init.items()}
    t0 = time.time()
    best = a.run(seqs, iters=10 ** 9, time_limit=tlim, T0=T0, verbose=False)
    wall = time.time() - t0
    pe = Q3Problem(ss, plan)                                  # 精确评价（不用代理）
    key, metrics, plan2, _ = joint_eval(pe, best.seqs)
    res = dict(spec=spec, seed=seed, name=opts.get('name'), obj=opts.get('obj'), T0=T0, model=model_tag(),
               iters=a.iters_done, time=round(wall, 1), cpu=round(a.cpu, 1), n_dec=a.n_dec, history=a.history,
               sol={g: [(p.g, p.route, p.loads) for p in best.seqs[g]] for g in best.seqs},
               pool=[(p.g, p.route, p.loads) for p in a.pool.values()],
               ok=key[0] == 0, key=key, metrics=metrics,
               plan=[(r.rid, r.st, r.start, r.end_req) for r in plan2.sorties] if plan2 else None)
    res['archive'] = eval_archive(pe, a.archive) if res['ok'] else []
    return res


def run_many(jobs, procs=8):
    procs = min(procs, len(jobs), 8)
    with mp.get_context('spawn').Pool(procs) as pool:
        return pool.map(job, jobs)


def scan(tlim=120, seed=1, specs=None, procs=8):
    specs = specs or ([('P1', t) for t in (3000.0, 3500.0, 4000.0, 4500.0, 5000.0, 5500.0)] +
                      [('P2', t) for t in (2000.0, 2500.0, 3000.0, 3500.0)] +
                      [('P3', t) for t in (4000.0, 4500.0, 5000.0, 5500.0)])
    t0 = time.time()
    res = run_many([(s, seed, tlim, 0.3, None) for s in specs], procs)
    res.sort(key=lambda r: r['key'])
    for r in res:
        m = r['metrics']
        if r['ok']:
            print(f"{r['spec']}: F1={m['F1']:.0f} F2={m['F2']:.1f} Cmax={m['Cmax']:.0f}(T {m['Cmax_T']:.0f}/R {m['R_relay']:.0f}) "
                  f"N={m['N']}+{m['N_relay']} E={m['E']:.3f}(R {m['E_relay']:.3f}) it={r['iters']}")
        else:
            print(f"{r['spec']}: 不可行 pen={m['pen']:.0f}")
    print('用时', round(time.time() - t0))
    return res


def main_run(specs, seeds=(1, 2, 3, 4), tlim=600, T0=0.3, out_name='q3'):
    """正式长跑：specs × seeds 并行（≤8 进程），取联合字典序最优 → 压缩中继窗 → 写 03_结果/<out_name>/。"""
    import json
    from common import paths
    from q2.core import Sortie
    from q3.joint import Q3Problem, RelayPlan, RelaySortie
    from q3.run_q3 import finalize
    jobs = [(s, sd, tlim, T0, None) for s in specs for sd in seeds]
    t0 = time.time()
    res = run_many(jobs)
    res = [r for r in res if r.get('ok')]
    res.sort(key=lambda r: r['key'])
    runs = paths.RESULTS / 'q3' / 'runs'
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f'{out_name}_main.json').write_text(json.dumps([{k: v for k, v in r.items() if k not in ('pool',)}
                                                            for r in res], ensure_ascii=False, default=list),
                                                encoding='utf-8')
    for r in res[:10]:
        m = r['metrics']
        print(f"{r['spec']} seed={r['seed']}: F2={m['F2']:.1f} Cmax={m['Cmax']:.0f} N={m['N']}+{m['N_relay']} "
              f"E={m['E']:.3f} it={r['iters']}", flush=True)
    best = res[0]
    ss, plan = build(tuple(best['spec']))
    prob = Q3Problem(ss, plan)
    seqs = {g: [Sortie(*x) for x in lst] for g, lst in best['sol'].items()}

    class _B:
        pass
    b = _B()
    b.seqs = seqs
    meta = {'方法': '通信感知 ALNS（中继计划族 %s, T1=%.0f）' % tuple(best['spec']),
            '种子': best['seed'], '限时_s': tlim, '迭代数': best['iters']}
    mm, prob2, sch2 = finalize(prob, b, paths.RESULTS / out_name, meta)
    sol = {g: [[p[0], list(p[1]), {s: list(v) for s, v in p[2].items()}] for p in lst] for g, lst in best['sol'].items()}
    (paths.RESULTS / out_name / 'solution.json').write_text(json.dumps(
        {'spec': list(best['spec']), 'meta': meta, 'sol': sol}, ensure_ascii=False), encoding='utf-8')
    print('写入', paths.RESULTS / out_name, {k: mm[k] for k in ('F2_加权平均送达时刻_s', 'Cmax_s', '总能耗_kWh',
                                                               '运输架次数', '中继架次数', '通信中断总时长_s')},
          f'总用时 {time.time() - t0:.0f}s')
    return res


def run_dir(name, seed):
    from common import paths
    return paths.RESULTS / 'q3' / 'runs' / name / f'seed{seed}'


def spec_name(prefix, spec):
    return f'{prefix}_{spec[0]}_T{float(spec[1]):.0f}'


def save_seed_q3(out_dir, r, meta=None):
    """单个种子的完整留档：solution.json（spec+meta+sol，可被 q3.rebuild 读取）、完整 Q3 结果表（可行时）、
    archive.csv（精确联合指标的非支配存档：F2、联合Cmax、总架次、总能耗 + 方案JSON；只收 pen=0 且 F1=0）。"""
    import csv
    import json
    from q2.core import Sortie
    from q2.output import sol_json
    from q3.joint import Q3Problem
    from q3.run_q3 import finalize
    meta = dict(meta or {})
    meta.update({'中继计划': '%s, T1=%.0f' % tuple(r['spec']), '种子': r['seed'], '限时_s': r.get('tlim'),
                 '迭代数': r.get('iters'), '墙钟_s': r.get('time'), 'CPU_s': r.get('cpu'),
                 '解码评价次数': r.get('n_dec')})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'solution.json').write_text(json.dumps({'spec': list(r['spec']), 'meta': meta, 'sol': sol_json(r['sol'])},
                                                      ensure_ascii=False), encoding='utf-8')
    if r.get('ok'):
        ss, plan = build(tuple(r['spec']))

        class _B:
            pass
        b = _B()
        b.seqs = {g: [Sortie(*x) for x in lst] for g, lst in r['sol'].items()}
        finalize(Q3Problem(ss, plan), b, out_dir, meta)
    else:
        (out_dir / 'metrics.json').write_text(json.dumps(dict(meta, 可行=False, **(r.get('metrics') or {})),
                                                         ensure_ascii=False, indent=2), encoding='utf-8')
    with open(out_dir / 'archive.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['idx', 'F2', 'Cmax', 'N', 'E', '方案JSON'])
        for k, (v, sq) in enumerate(r.get('archive') or []):
            w.writerow([k, round(v[0], 4), round(v[1], 2), v[2], round(v[3], 5),
                        json.dumps(sol_json(sq), ensure_ascii=False, separators=(',', ':'))])


def save_runs(prefix, res, tlim=None):
    """逐运行逐种子留档到 03_结果/q3/runs/<prefix>_<族>_T<T1>/seed<k>/，另存汇总 JSON（不含架次池）。"""
    import json
    from common import paths
    for r in res:
        r.setdefault('tlim', tlim)
        name = r.get('name') or spec_name(prefix, r['spec'])
        save_seed_q3(run_dir(name, r['seed']), r, {'运行': name})
    out = paths.RESULTS / 'q3' / 'runs'
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{prefix}.json').write_text(json.dumps([{k: v for k, v in r.items() if k not in ('pool',)} for r in res],
                                                   ensure_ascii=False, default=list), encoding='utf-8')


def _load(name):
    import json
    from common import paths
    f = paths.RESULTS / 'q3' / 'runs' / f'{name}.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else []


def diagnose(spec, sol):
    """不可行原因：最优解中的硬时限违约（按服务区）、单站直达最早可交付时刻与硬时限对比、通信不可行架次。"""
    import math
    from common import scenario as sc
    from q2.core import Sortie
    from q3.joint import Q3Problem
    ss, plan = build(tuple(spec))
    prob = Q3Problem(ss, plan)
    sch = prob.decode({g: [Sortie(*x) for x in lst] for g, lst in sol.items()})
    viol = {}
    for b, C in sch.deliver.items():
        bx = sc.BOXES[b]
        if C > bx.hard_dl + 1e-6:
            viol.setdefault(bx.site, []).append(C - bx.hard_dl)
    out = []
    for s in sorted(viol):
        hb = [b for b in sc.BOXES_BY_SITE[s] if sc.BOXES[b].hard_dl < math.inf]
        b0 = min(hb, key=lambda b: sc.BOXES[b].hard_dl)
        H = sc.BOXES[b0].hard_dl
        cbest = math.inf
        for g in sc.TYPES:
            q = Sortie(g, (s,), {s: (b0,)})
            if q.feasible and prob.ok(q):
                S = prob.earliest(q, 0.0)
                if S is not None:
                    cbest = min(cbest, S + q.offs[0])
        txt = f'{s} 硬时限 {H:.0f} s：{len(viol[s])} 箱超时（最多 {max(viol[s]):.0f} s）'
        if cbest > H + 1e-6:
            txt += f'；单站直达最早可交付 {cbest:.0f} s，结构性不可行'
        else:
            txt += f'；单站直达最早可交付 {cbest:.0f} s，限时内未排开（资源冲突）'
        out.append(txt)
    if sch.metrics.ninf:
        out.append(f'{sch.metrics.ninf} 个架次无通信可行开始时刻')
    return '；'.join(out) or '未知'


def plan_scan():
    """03_结果/q3/plan_scan.csv：计划族扫描（每计划一行；120 s × 种子 1；联合指标按服务时段压缩规则重算）。"""
    import csv
    from common import paths
    from q2.core import Sortie
    from q3.joint import Q3Problem
    from q3.methods import joint_eval
    rows = []
    seen = set()
    for r in _load('scan') + _load('scan2') + _load('scan3') + _load('scan4'):
        spec = (r['spec'][0], float(r['spec'][1]))
        if spec in seen:
            continue
        seen.add(spec)
        base = [spec[0], int(spec[1])]
        tail = [r.get('tlim') or 120, r['seed'], r.get('iters')]
        if r.get('ok'):
            ss, plan = build(spec)
            key, m, _, _ = joint_eval(Q3Problem(ss, plan), {g: [Sortie(*x) for x in lst] for g, lst in r['sol'].items()})
            rows.append(base + [1, '', round(m['F2'], 3), round(m['Cmax'], 1), round(m['Cmax_T'], 1), round(m['R_relay'], 1),
                                m['N'], m['N_relay'], round(m['E'], 4), round(m['E_relay'], 4)] + tail)
        else:
            rows.append(base + [0, diagnose(spec, r['sol'])] + [''] * 8 + tail)
    rows.sort(key=lambda x: (x[0], x[1]))
    hdr = ['方案族', 'T1_s', '是否可行', '不可行原因', 'F2_s', '联合Cmax_s', '运输Cmax_s', '中继最晚返回_s', '运输架次',
           '中继架次', '总能耗_kWh', '中继能耗_kWh', '限时_s', '种子', '迭代数']
    with open(paths.RESULTS / 'q3' / 'plan_scan.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)
    for x in rows:
        print(x[:12])
    return rows


SOURCES = ('q3_main', 'stage2', 'final', 'final2', 'final3', 'commcost', 'scan', 'scan2', 'scan3', 'scan4', 'confirm1',
           'confirm2')   # 不含 altsites（替代站址组只进同预算站址对比，见 site_decide）
GROUP_ALL = 'ALL-cover3_min_energy'
# 站址验证实验选定所选站组后：问题三的推荐方案只从所选站组、所选换站方案的运行中选（select(group=GROUP_ALL)）
SOURCES_ALL = ('confirm1', 'confirm2', 'altsites2', 'feasv', 'scanA', 'fineA', 'fineA13', 'finalA', 'finalA2',
               'commcostA')   # 冻结时曾预列 finalA3，该轮没有运行，已删


def select(delta=0.01, sources=SOURCES, out_name='q3', force=False, group=''):
    """逐层容差字典序：从各运行最终解 + 存档之并中选 Q3 主方案。F1=0 的解中求 F2*，在 F2 ≤ (1+δ)F2* 内按
    联合 Cmax → 总架次（运输+中继）→ 总能耗（含中继）取最优；写 03_结果/<out_name>/（结果表、solution.json、candidates.csv）。"""
    import csv
    import json
    from common import paths
    from q2.core import Sortie
    from q2.experiments_v2 import nondominated
    from q2.objective import select_tol
    from q2.output import sol_json
    from q3.joint import Q3Problem
    from q3.methods import joint_eval
    from q3.run_q3 import finalize
    lock = paths.RESULTS / out_name / 'FROZEN.json'
    if lock.exists() and not force:            # 冻结后不再重选
        print(f'Q3 主方案已冻结（{lock}），select 不运行；确需重选请用 select --force（三方法来源读冻结快照）')
        return None, None
    cands = []
    runs = [(src, r) for src in sources for r in _load(src)]
    cmp_ = paths.RESULTS / 'compare' / 'q3_joint' / 'runs.json'
    if lock.exists():                          # 冻结后三方法重跑只用于论文对比：cmp 来源固定为冻结时的快照
        cmp_ = paths.RESULTS / out_name / 'frozen_cmp_runs.json'
    if cmp_.exists():                          # 三方法对比（W 站精修为 270 m 后以当前模型求得）
        runs += [('cmp', dict(r, name=r['method'], model=model_tag())) for r in json.loads(cmp_.read_text(encoding='utf-8'))]
    for src, r in runs:
        if not r.get('ok'):
            continue
        if r['spec'][0].partition('@')[2] != group:      # 只收同一站址组（缺省 '' = 采用站址 W/E/N1）
            continue
        spec = (r['spec'][0], float(r['spec'][1]))
        tag = r.get('name') or spec_name(src, spec)
        ss, plan = build(spec)
        pe = Q3Problem(ss, plan)
        key, m, _, _ = joint_eval(pe, {g: [Sortie(*x) for x in lst] for g, lst in r['sol'].items()})
        if key[0] == 0:
            cands.append(dict(src=f"{tag}:seed{r['seed']}", spec=spec, seed=r['seed'], sol=r['sol'], pen=0.0, F1=m['F1'],
                              F2=m['F2'], Cmax=m['Cmax'], N=m['N'] + m['N_relay'], E=m['E'], run=r))
        if r.get('model') != model_tag():         # 旧模型（站址/采样步长不同）的存档向量不可直接用
            continue
        for k, (v, sq) in enumerate(r.get('archive') or []):        # 存档向量已是精确联合指标
            if src == 'cmp':       # 对比方法的存档来自多个 T1（PlanALNS/迭代协调），须按本运行的最终计划重新精确评价
                key, m, _, _ = joint_eval(pe, {g: [Sortie(*x) for x in lst] for g, lst in sq.items()})
                if key[0] != 0 or m['F1'] > 1e-9:
                    continue
                v = [m['F2'], m['Cmax'], m['N'] + m['N_relay'], m['E']]
            cands.append(dict(src=f"{tag}:seed{r['seed']}:archive{k}", spec=spec, seed=r['seed'], sol=sq, pen=0.0,
                              F1=0.0, F2=v[0], Cmax=v[1], N=v[2], E=v[3], run=r))
    ib, f2s = select_tol(cands, delta)
    best = cands[ib]
    from q2.experiments_v2 import dedupe, dkey
    n_raw = len(cands)
    cands = dedupe([c for c in cands if c['F1'] <= 1e-9], best)      # 与 Q2 同一计数口径：先去重，再判非支配
    nd = nondominated([dkey(c) for c in cands])
    out = paths.RESULTS / out_name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'candidates.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['来源', '方案族', 'T1_s', '种子', 'F2_s', '联合Cmax_s', '总架次', '总能耗_kWh', '是否非支配',
                    'δ带内', '是否入选'])
        for c, flag in sorted(zip(cands, nd), key=lambda x: (x[0]['F2'], x[0]['Cmax'])):
            w.writerow([c['src'], c['spec'][0], int(c['spec'][1]), c['seed'], round(c['F2'], 3), round(c['Cmax'], 1),
                        c['N'], round(c['E'], 4), int(flag), int(c['F2'] <= (1 + delta) * f2s + 1e-9), int(c is best)])
    r = best['run']
    ss, plan = build(best['spec'])

    class _B:
        pass
    b = _B()
    b.seqs = {g: [Sortie(*x) for x in lst] for g, lst in best['sol'].items()}
    meta = {'方法': '通信感知 ALNS（中继计划族 %s, T1=%.0f）' % best['spec'], '选择规则':
            f'逐层容差（口径 v1.6，D-030）：F1=0；F2 ≤ (1+δ)·F2*；其中联合 Cmax ≤ (1+δ)·Cmax*；再按总架次 → 总能耗，δ={delta:g}',
            'F2_star_s': round(f2s, 3), 'delta': delta, '方案来源': best['src'], '候选解数': len(cands),
            '非支配解数': int(sum(nd)), '候选解数_去重前': n_raw,
            '种子': best['seed'], '限时_s': r.get('tlim'), '迭代数': r.get('iters'), '模型': model_tag()}
    from q2.experiments_v2 import robustness
    meta.update(robustness(cands, f2s, delta, best))
    mm, _, _ = finalize(Q3Problem(ss, plan), b, out, meta)
    fbest = min((c for c in cands if c['F1'] <= 1e-9), key=lambda c: (c['F2'], c['Cmax']))
    (out / 'f2star.json').write_text(json.dumps({'src': fbest['src'], 'spec': list(fbest['spec']), 'F2': fbest['F2'],
                                                 'sol': sol_json(fbest['sol'])}, ensure_ascii=False), encoding='utf-8')
    (out / 'solution.json').write_text(json.dumps({'spec': list(best['spec']), 'meta': meta, 'sol': sol_json(best['sol'])},
                                                  ensure_ascii=False), encoding='utf-8')
    print(f"候选 {len(cands)}，非支配 {sum(nd)}，F2*={f2s:.3f}；入选 {best['src']}：F2={best['F2']:.2f} "
          f"联合Cmax={best['Cmax']:.1f} N={best['N']} E={best['E']:.4f}")
    print({k: mm[k] for k in ('F2_加权平均送达时刻_s', 'Cmax_s', '运输Cmax_s', '中继最晚返回_s', '总能耗_kWh', '中继能耗_kWh',
                              '运输架次数', '中继架次数', '通信中断总时长_s')})
    return best, mm


def freeze(out_name='q3', note=''):
    """冻结 Q3 主方案：写 03_结果/<out_name>/FROZEN.json（入选源、指标、F2*、时间、候选来源），并把当时的
    三方法对比 runs.json 快照为 frozen_cmp_runs.json。此后 select 拒绝运行（--force 时 cmp 来源读快照）。"""
    import hashlib
    import json
    import shutil
    from common import paths
    d = paths.RESULTS / out_name
    js = json.loads((d / 'solution.json').read_text(encoding='utf-8'))
    m = json.loads((d / 'metrics.json').read_text(encoding='utf-8'))
    cmp_ = paths.RESULTS / 'compare' / 'q3_joint' / 'runs.json'
    if cmp_.exists():
        shutil.copy2(cmp_, d / 'frozen_cmp_runs.json')
    info = {'冻结时间': time.strftime('%Y-%m-%d %H:%M:%S'), '依据': 'D-033（总控 18:18）', '说明': note,
            '方案来源': js['meta'].get('方案来源'), '中继计划': js['spec'],
            '指标': {k: m.get(k) for k in ('F2_加权平均送达时刻_s', 'Cmax_s', '运输Cmax_s', '中继最晚返回_s', '运输架次数',
                                          '中继架次数', '总能耗_kWh', '中继能耗_kWh', '通信中断总时长_s')},
            'F2_star_s': js['meta'].get('F2_star_s'), 'Cmax_star_s': js['meta'].get('Cmax_star_s'),
            '候选来源': (list(SOURCES_ALL) if GROUP_ALL in json.dumps(js['spec']) else list(SOURCES)) +
                    ['cmp（冻结快照 frozen_cmp_runs.json）'], '模型': model_tag(),
            'SHA256': {f: hashlib.sha256((d / f).read_bytes()).hexdigest()
                       for f in ('solution.json', 'metrics.json', 'sorties.csv', 'relay_sorties.csv', 'comm_phases.csv',
                                 'deliveries.csv', 'candidates.csv') if (d / f).exists()}}
    (d / 'FROZEN.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
    print('已冻结：', json.dumps(info, ensure_ascii=False))
    return info


def backfill():
    """为已完成的运行（q3_main、scan、scan2）补写逐种子留档目录（这些运行未保存存档，archive.csv 为空）。"""
    for src, tl in (('q3_main', 600), ('scan', 120), ('scan2', 120)):
        for r in _load(src):
            r.setdefault('tlim', tl)
            name = spec_name(src, (r['spec'][0], float(r['spec'][1])))
            save_seed_q3(run_dir(name, r['seed']), r, {'运行': name, '备注': '补写留档（该轮未保存存档）'})


def stage2(tlim=300, delta=0.01, T0=0.3, procs=8, njobs=8):
    """选择规则第二阶段（ε 约束）：F1 = 0、F2 ≤ (1+δ)·F2*（F2* 取第一阶段各运行最优），目标 联合 Cmax（解码代理）→ N → E。
    热启动：δ 带内按 (联合Cmax, N, E) 排序的前几个解 + 带外（≤ 2δ）联合 Cmax 最小的解。"""
    from q2.core import Sortie
    from q2.objective import select_tol
    from q3.joint import Q3Problem
    from q3.methods import joint_eval
    ms = []
    for src in ('q3_main', 'scan', 'scan2', 'scan3'):
        for r in _load(src):
            if not r.get('ok'):
                continue
            spec = (r['spec'][0], float(r['spec'][1]))
            ss, plan = build(spec)
            key, m, _, _ = joint_eval(Q3Problem(ss, plan), {g: [Sortie(*x) for x in lst] for g, lst in r['sol'].items()})
            if key[0] == 0:
                ms.append(dict(pen=0.0, F1=m['F1'], F2=m['F2'], Cmax=m['Cmax'], N=m['N'] + m['N_relay'], E=m['E'], r=r,
                               spec=spec, tag=f"{src}-s{r['seed']}"))
    _, f2s = select_tol(ms, delta)
    eps = (1 + delta) * f2s
    band = sorted([x for x in ms if x['F2'] <= eps + 1e-9], key=lambda x: (x['Cmax'], x['N'], x['E']))
    near = sorted([x for x in ms if eps < x['F2'] <= (1 + 2 * delta) * f2s], key=lambda x: x['Cmax'])
    plan_ = [(band[0], (1, 2)), ((near or band[2:])[0], (1, 2)), (band[1], (1, 2))] + [(x, (1,)) for x in band[2:4]]
    jobs = []
    for x, seeds in plan_:
        name = f"stage2_{x['spec'][0]}_T{x['spec'][1]:.0f}_from-{x['tag']}"
        obj = dict(mode='eps', eps={'F1': 0.0, 'F2': eps}, target='Cmax', order=('N', 'E', 'F2', 'F1'), name=name)
        for sd in seeds:
            jobs.append((x['spec'], sd, tlim, T0, x['r']['sol'], dict(obj=obj, joint=True, name=name)))
    print(f'F2*={f2s:.3f}，ε={eps:.3f}；热启动：', [(j[5]['name'], j[1]) for j in jobs], flush=True)
    t0 = time.time()
    res = run_many(jobs[:njobs], procs)
    for r in res:
        m = r['metrics']
        print(f"{r['name']} seed={r['seed']}: ok={r['ok']} F2={m.get('F2', 0):.2f} 联合Cmax={m.get('Cmax', 0):.1f} "
              f"N={m.get('N')}+{m.get('N_relay')} E={m.get('E', 0):.4f} it={r['iters']} 存档={len(r['archive'])}", flush=True)
    save_runs('stage2', res, tlim)
    print('用时', round(time.time() - t0))
    return res


def commcost(spec=('P1', 3000.0), seeds=range(1, 11), tlim=180, procs=8, prefix='commcost'):
    """通信代价：与 Q2 E0 同算法（ALNS，同一组算子与参数）、同预算（10 种子 × 180 s）、同初始解
    （构造基线）、同目标（lex F1→F2→Cmax→N→E），只把解码器换成通信感知版本（固定中继计划 spec）；两边都按逐层容差字典序选。"""
    t0 = time.time()
    res = run_many([(spec, sd, tlim, 0.3, None, dict(name=spec_name(prefix, spec))) for sd in seeds], procs)
    save_runs(prefix, res, tlim)
    commcost_report(spec, prefix)
    print('用时', round(time.time() - t0))
    return res


def commcost_report(spec=('P1', 3000.0), prefix='commcost'):
    """03_结果/compare/comm_cost.csv：Q2（E0）与 Q3（同预算）逐种子指标、δ 规则入选解与差值。"""
    import csv
    import json
    import statistics as stt
    from common import paths
    from q2.objective import select_tol
    e0 = json.loads((paths.RESULTS / 'compare' / 'q2_alns' / 'solutions.json').read_text(encoding='utf-8'))
    with open(paths.RESULTS / 'compare' / 'q2_alns' / 'seeds.csv', encoding='utf-8-sig') as f:
        e0rows = {int(r['seed']): r for r in csv.DictReader(f)}
    q2 = [dict(r['metrics'], seed=r['seed'], Cmax_T=r['metrics']['Cmax'], N_T=r['metrics']['N'], E_T=r['metrics']['E'],
               E_relay=0.0, N_relay=0, n_dec=int(e0rows[r['seed']]['n_decode'])) for r in e0]
    q3 = []
    for r in _load(prefix):
        m = r['metrics']
        if r.get('ok'):
            q3.append(dict(pen=0.0, F1=m['F1'], F2=m['F2'], Cmax=m['Cmax'], N=m['N'] + m['N_relay'], E=m['E'],
                           seed=r['seed'], Cmax_T=m['Cmax_T'], N_T=m['N'], E_T=m['E_T'], E_relay=m['E_relay'],
                           N_relay=m['N_relay'], n_dec=r['n_dec']))
        else:
            q3.append(dict(pen=m.get('pen', 1e9), F1=0, F2=float('nan'), Cmax=float('nan'), N=0, E=float('nan'),
                           seed=r['seed'], Cmax_T=None, N_T=None, E_T=None, E_relay=None, N_relay=None, n_dec=r['n_dec']))
    i2, f2a = select_tol(q2)
    i3, f2b = select_tol(q3)
    b2, b3 = q2[i2], q3[i3]
    out = paths.RESULTS / 'compare' / 'comm_cost.csv'
    keys = ('F2', 'Cmax', 'N', 'E')
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['问题', '种子', 'pen', 'F1', 'F2', 'Cmax(Q3为联合)', 'N(Q3含中继)', 'E(Q3含中继)', '运输Cmax', '运输N',
                    '运输E', '中继E', '中继N', '解码评价次数', 'δ规则入选'])
        for tag, rows, ib in (('Q2', q2, i2), ('Q3', q3, i3)):
            for k, r in enumerate(rows):
                w.writerow([tag, r['seed'], r['pen'], r['F1'], r['F2'], r['Cmax'], r['N'], r['E'], r['Cmax_T'], r['N_T'],
                            r['E_T'], r['E_relay'], r['N_relay'], r['n_dec'], int(k == ib)])
        w.writerow([])
        w.writerow(['对比', '口径', 'F2', 'Cmax', 'N', 'E', '说明'])
        w.writerow(['Q2 入选', 'δ=1%', *(b2[k] for k in keys), f"种子 {b2['seed']}，F2*={f2a:.3f}"])
        w.writerow(['Q3 入选', 'δ=1%', *(b3[k] for k in keys), f"种子 {b3['seed']}，F2*={f2b:.3f}，中继计划 {spec}"])
        w.writerow(['差值 Q3−Q2', 'δ=1%', *(round(b3[k] - b2[k], 4) for k in keys),
                    f"相对 F2 {100 * (b3['F2'] / b2['F2'] - 1):+.2f}%；其中中继能耗 {b3['E_relay']:.4f} kWh、中继架次 {b3['N_relay']}"])
        ok2 = [r for r in q2 if r['pen'] <= 1e-9]
        ok3 = [r for r in q3 if r['pen'] <= 1e-9]
        w.writerow(['F* 差值（纯 F2 最优）', 'δ=0', round(f2b - f2a, 3), '', '', '', f'相对 {100 * (f2b / f2a - 1):+.2f}%'])
        for k in keys:
            w.writerow([f'中位数 {k}', '10 种子', round(stt.median(r[k] for r in ok2), 4), round(stt.median(r[k] for r in ok3), 4),
                        round(stt.median(r[k] for r in ok3) - stt.median(r[k] for r in ok2), 4), '', 'Q2, Q3, 差值'])
    print('Q2 入选', {k: b2[k] for k in keys}, '\nQ3 入选', {k: b3[k] for k in keys},
          '\n差值', {k: round(b3[k] - b2[k], 3) for k in keys}, '\n写入', out)


def final_long(tlim=900, seeds=(1, 2, 3, 4), delta=0.01, T0=0.3, procs=4, prefix='final'):
    """最终长跑：以当前按逐层容差字典序选出的 Q3 主方案热启动，第二阶段 ε 约束（F2 ≤ (1+δ)F2*，
    F2* = 全部候选最优）压联合 Cmax → N → E；各种子留档 runs/final_*/seed<k>/，再并入 select() 的候选集。"""
    import json
    from common import paths
    js = json.loads((paths.RESULTS / 'q3' / 'solution.json').read_text(encoding='utf-8'))
    f2s = js['meta']['F2_star_s']
    eps = (1 + delta) * f2s
    starts = [(tuple(js['spec']), js['sol'], js['meta']['方案来源'])]
    fs = paths.RESULTS / 'q3' / 'f2star.json'          # select() 写出的 F2 最优解（与主方案不同时作第二个热启动）
    if fs.exists():
        j2 = json.loads(fs.read_text(encoding='utf-8'))
        if j2['src'] != js['meta']['方案来源']:
            starts.append((tuple(j2['spec']), j2['sol'], j2['src']))
    jobs = []
    for k, sd in enumerate(seeds):
        spec, sol_js, src = starts[k * len(starts) // len(seeds)]
        spec = (spec[0], float(spec[1]))
        name = spec_name(prefix, spec) + ('' if src == js['meta']['方案来源'] else '_fromF2star')
        obj = dict(mode='eps', eps={'F1': 0.0, 'F2': eps}, target='Cmax', order=('N', 'E', 'F2', 'F1'), name=name)
        sol = {g: [(p[0], tuple(p[1]), {q: tuple(v) for q, v in p[2].items()}) for p in lst] for g, lst in sol_js.items()}
        jobs.append((spec, sd, tlim, T0, sol, dict(obj=obj, joint=True, name=name)))
    print(f'最终长跑：F2*={f2s}，ε={eps:.3f}，热启动', [(j[5]['name'], j[1]) for j in jobs], flush=True)
    t0 = time.time()
    res = run_many(jobs, procs)
    for r in res:
        m = r['metrics']
        print(f"{r['name']} seed={r['seed']}: ok={r['ok']} F2={m.get('F2', 0):.2f} 联合Cmax={m.get('Cmax', 0):.1f} "
              f"N={m.get('N')}+{m.get('N_relay')} E={m.get('E', 0):.4f} it={r['iters']} 存档={len(r['archive'])}", flush=True)
    save_runs(prefix, res, tlim)
    print('用时', round(time.time() - t0))
    return res


def altsites(T1=3000.0, seeds=(1, 2), tlim=300, procs=6, specs=None, prefix='altsites'):
    """站址对比 (b)：选址模型第 3 层（最小往返能耗）的替代三站组合 vs 采用站址 W/E/N1，
    同一 P1 计划、同预算（2 种子 × 300 s，构造解出发，lex 目标）；按逐层容差字典序在各站址集内选优并比较。
    specs 给定时（筛选级比较，prefix='altsites2'）在各组最好可行点 (计划族@组, T1) 上按同预算重跑。"""
    names = [n for n in alt_stations() if n.endswith('cover3_min_energy')]
    specs = specs or [('P1', T1)] + [(f'P1@{n}', T1) for n in names]
    jobs = [(sp, sd, tlim, 0.3, None, dict(name=spec_name(prefix, sp))) for sp in specs for sd in seeds]
    t0 = time.time()
    res = run_many(jobs, procs)
    save_runs(prefix, res, tlim)
    from q2.objective import select_tol
    for sp in specs:
        rs = [r for r in res if tuple(r['spec']) == sp and r['ok']]
        if not rs:
            print(sp, '全部不可行', [r['metrics'] for r in res if tuple(r['spec']) == sp])
            continue
        ms = [dict(r['metrics'], N=r['metrics']['N'] + r['metrics']['N_relay']) for r in rs]
        ib, f2s = select_tol(ms)
        m = ms[ib]
        print(f"{sp}: δ入选 种子{rs[ib]['seed']} F2={m['F2']:.2f} 联合Cmax={m['Cmax']:.1f} N={m['N']} E={m['E']:.4f} "
              f"(中继 {m['E_relay']:.4f})；各种子 F2={[round(x['F2'], 1) for x in ms]}", flush=True)
    print('用时', round(time.time() - t0))
    return res


FAMS_ALL = ('P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7')


def feas_scan(groups=None, fams=FAMS_ALL, grid=None):
    """可行性筛查第 1 步：站址组 × 计划族 × T1 的可行性判定（只判必要条件，不做优化；单进程）。
    对每个含硬时限货箱的服务区 s（H_s = 其硬时限最小值）：
      (a) 严格条件（与路径无关）：交接悬停点 hover_pos(s) 若不能与 G01 直连，则须有某个能覆盖它的站在 H_s 之前
          已在岗（服务窗起点 ≤ H_s）；否则任何方案都不能在 H_s 前于 s 完成交接 ⇒ 不可行；
      (b) 单站直达条件（plan_scan 同一判据）：各机型单站直达架次在可行起飞集 F_p 中的最早可交付时刻 ≤ H_s。
    写 03_结果/compare/q3_sites/plan_feas.csv，返回行列表。"""
    import csv
    import math
    from common import comm, paths
    from common import scenario as sc
    from q2.core import Sortie
    from q3.joint import Q3Problem
    groups = groups if groups is not None else ['', *[n for n in alt_stations() if n.endswith('cover3_min_energy')]]
    grid = grid or [float(t) for t in range(500, 7001, 100)]
    H = {}
    for b, bx in sc.BOXES.items():
        if bx.hard_dl < math.inf:
            H[bx.site] = min(H.get(bx.site, math.inf), bx.hard_dl)
    b0 = {s: min((b for b in sc.BOXES_BY_SITE[s] if sc.BOXES[b].hard_dl < math.inf), key=lambda b: sc.BOXES[b].hard_dl)
          for s in H}
    rows = []
    hp = {s: comm.hover_pos(s) for s in H}
    direct = {s: comm.direct_ok(hp[s]) for s in H}
    for g in groups:
        for fam in fams:
            ss, _ = build((fam + (f'@{g}' if g else ''), 3000.0))      # 站址集随计划族（采用站址的 P2 用 Np）
            cov = {s: [k for k, st in enumerate(ss.st) if comm.access_ok(hp[s], st.pos)] for s in H}
            for T1 in grid:
                spec = (fam + (f'@{g}' if g else ''), T1)
                ss, plan = build(spec)
                prob = Q3Problem(ss, plan)
                va, vb = [], []
                for s in sorted(H):
                    if not direct[s]:
                        wins = [(lo, hi) for k in cov[s] for lo, hi in prob.windows.get(k, []) if lo <= hi]
                        if not any(lo <= H[s] + 1e-9 for lo, hi in wins):
                            va.append(s)
                    c1 = math.inf
                    for t in sc.TYPES:
                        q = Sortie(t, (s,), {s: (b0[s],)})
                        if q.feasible and prob.ok(q):
                            S = prob.earliest(q, 0.0)
                            if S is not None:
                                c1 = min(c1, S + q.offs[0])
                    if c1 > H[s] + 1e-6:
                        vb.append(f'{s}({c1:.0f}>{H[s]:.0f})' if c1 < math.inf else f'{s}(无可行起飞)')
                verdict = ('中继计划不可行' if prob.relay_bad else '不可行(严格)' if va else '不可行(单站直达)' if vb
                           else '通过必要条件')
                rows.append(dict(站址组=g or 'W/E/N1（采用）', 方案族=fam, T1_s=int(T1), 中继计划可行=int(not prob.relay_bad),
                                 中继计划问题='；'.join(prob.relay_bad),
                                 各站服务窗='；'.join(f"{ss.st[k].name.split('-')[-1]}:" + ','.join(f'[{lo:.0f},{hi:.0f}]' for lo, hi in w)
                                                  for k, w in sorted(prob.windows.items())),
                                 严格条件违例=' '.join(va), 单站直达违例=' '.join(vb), 判定=verdict))
    out = paths.RESULTS / 'compare' / 'q3_sites'
    with open(out / 'plan_feas.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for r in rows:
        summ.setdefault((r['站址组'], r['方案族']), []).append(r)
    for (g, fam), rs in summ.items():
        ok = [r['T1_s'] for r in rs if r['判定'] == '通过必要条件']
        from collections import Counter
        why = Counter(r['判定'] for r in rs)
        va = Counter(x for r in rs for x in r['严格条件违例'].split())
        vb = Counter(x.split('(')[0] for r in rs for x in r['单站直达违例'].split())
        print(f"{g} {fam}: 通过 {len(ok)}/{len(rs)}" + (f"（T1 ∈ [{min(ok)}, {max(ok)}]）" if ok else '') +
              f"；{dict(why)}；严格违例服务区 {dict(va)}；单站直达违例 {dict(vb)}", flush=True)
    return rows



def feas_verify(tlim=60, procs=4, per=3):
    """可行性筛查第 2 步：对 plan_feas.csv 中“通过必要条件”的 (站址组, 计划族, T1)，每组每族取至多 per 个 T1
    （通过集合的最小/中位/最大），用 ALNS（lex，构造解出发，种子 1，tlim 秒）验证能否排出可行解。
    采用站址只验 P6/P7（P1–P5 已由 plan_scan 验过）；替代站组的 P5 与 P2 计划完全相同，跳过。
    写 03_结果/compare/q3_sites/plan_feas_verify.csv 与 q3/runs/feasv_*。"""
    import csv
    from common import paths
    out = paths.RESULTS / 'compare' / 'q3_sites'
    with open(out / 'plan_feas.csv', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    pts = {}
    for r in rows:
        if r['判定'] != '通过必要条件':
            continue
        base = r['站址组'].startswith('W/E/N1')
        if (base and r['方案族'] not in ('P6', 'P7')) or (not base and r['方案族'] == 'P5'):
            continue
        pts.setdefault((r['站址组'], r['方案族']), []).append(int(r['T1_s']))
    specs = []
    for (g, fam), ts in pts.items():
        ts = sorted(ts)
        pick = sorted({ts[0], ts[len(ts) // 2], ts[-1]})[:per]
        for t in pick:
            specs.append((fam if g.startswith('W/E/N1') else f'{fam}@{g}', float(t)))
    jobs = [(sp, 1, tlim, 0.3, None, dict(name=spec_name('feasv', sp))) for sp in specs]
    t0 = time.time()
    print(f'{len(jobs)} 个验证点，{tlim} s × 种子 1，{procs} 进程', flush=True)
    res = run_many(jobs, procs)
    save_runs('feasv', res, tlim)
    hdr = ['站址组', '方案族', 'T1_s', '是否排出可行解', '罚', 'F2_s', '联合Cmax_s', '总架次', '总能耗_kWh', '不可行原因']
    rows_out = []
    for r in res:
        fam, _, g = r['spec'][0].partition('@')
        m = r['metrics']
        rows_out.append([g or 'W/E/N1（采用）', fam, int(r['spec'][1]), int(bool(r['ok'])), round(m['pen'], 1),
                         *( [round(m['F2'], 3), round(m['Cmax'], 1), m['N'] + m['N_relay'], round(m['E'], 4), '']
                            if r['ok'] else ['', '', '', '', diagnose(r['spec'], r['sol'])])])
    with open(out / 'plan_feas_verify.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(sorted(rows_out, key=lambda x: (x[0], x[1], x[2])))
    for x in sorted(rows_out, key=lambda x: (x[0], x[1], x[2])):
        print(x, flush=True)
    print('用时', round(time.time() - t0))
    return res



CONFIRM_SPECS = (('P1', 3000.0), ('P7@ALL-cover3_min_energy', 1700.0))


def _cands_of(res, tag):
    """运行结果 → 候选（最终解 + 精确联合指标存档），只收 pen=0 且 F1=0。"""
    out = []
    for r in res:
        if not r.get('ok'):
            continue
        m = r['metrics']
        g = r['spec'][0].partition('@')[2] or 'W/E/N1（采用）'
        base = dict(g=g, spec=tuple(r['spec']), seed=r['seed'], stage=tag, run=r)
        if m['F1'] <= 1e-9:
            out.append(dict(base, src=f"{tag}:{r['spec'][0].partition('@')[0]},T1={r['spec'][1]:.0f}:seed{r['seed']}", pen=0.0,
                            F1=0.0, F2=m['F2'], Cmax=m['Cmax'], N=m['N'] + m['N_relay'], E=m['E'], sol=r['sol']))
        for k, (v, sq) in enumerate(r.get('archive') or []):
            out.append(dict(base, src=f"{tag}:{r['spec'][0].partition('@')[0]},T1={r['spec'][1]:.0f}:seed{r['seed']}:archive{k}",
                            pen=0.0, F1=0.0, F2=v[0], Cmax=v[1], N=v[2], E=v[3], sol=sq))
    return out


def confirm(specs=CONFIRM_SPECS, seeds=(1, 2, 3, 4), tlim=450, delta=0.01, T0=0.3, procs=8):
    """站址确认实验：采用组 P1 T1=3000 对 ALL 组 P7 T1=1700，两组都按主方案两阶段流程、同种子、同时并发：
      阶段 1：lex（F1→F2→Cmax→N→E），len(seeds) 种子 × tlim 秒，构造解出发；
      阶段 2：ε 约束（F1=0，F2 ≤ (1+δ)·本组阶段 1 的 F2*），目标联合 Cmax（代理）→ N → E，len(seeds) 种子 × tlim 秒，
             热启动与主方案 stage2 同一规则：本组阶段 1 候选中 δ 带内按 (联合Cmax, N, E) 排序的第 1 个、带外（≤2δ）
             联合 Cmax 最小者、带内第 2、3 个，依次分给种子 1–4。
    裁决：两组两阶段全部候选并池按逐层容差字典序选 1 个解，属于哪组哪组胜；仅完全平局时取最小回传余量更大者；
    备选站组既有的前期正式解等候选不并入（等时长）。写 03_结果/compare/q3_sites/site_confirm.json。"""
    import json
    from common import comm, paths
    from q2.objective import select_tol
    t0 = time.time()
    jobs = [(sp, sd, tlim, T0, None, dict(name=spec_name('confirm1', sp))) for sd in seeds for sp in specs]
    r1 = run_many(jobs, procs)
    save_runs('confirm1', r1, tlim)
    print(f'阶段 1 完成（{time.time() - t0:.0f} s）', flush=True)
    jobs2, info = [], {}
    for sp in specs:
        c1 = [c for c in _cands_of([r for r in r1 if tuple(r['spec']) == tuple(sp)], 'S1')]
        if not c1:
            info[sp] = {'阶段1': '无可行解'}
            continue
        _, f2s = select_tol(c1, delta)
        eps = (1 + delta) * f2s
        band = sorted([c for c in c1 if c['F2'] <= eps + 1e-9], key=lambda c: (c['Cmax'], c['N'], c['E']))
        near = sorted([c for c in c1 if eps < c['F2'] <= (1 + 2 * delta) * f2s], key=lambda c: c['Cmax'])
        starts = [band[0], (near or band[1:] or band)[0], (band[1:] or band)[0], (band[2:] or band)[0]]
        name = spec_name('confirm2', sp)
        obj = dict(mode='eps', eps={'F1': 0.0, 'F2': eps}, target='Cmax', order=('N', 'E', 'F2', 'F1'), name=name)
        for sd, c in zip(seeds, starts * 2):
            jobs2.append((sp, sd, tlim, T0, c['sol'], dict(obj=obj, joint=True, name=name)))
        info[sp] = {'阶段1_F2_star_s': round(f2s, 3), 'ε_s': round(eps, 3), '阶段2热启动': [c['src'] for c in starts[:len(seeds)]]}
        print(sp, info[sp], flush=True)
    r2 = run_many(jobs2, procs)
    save_runs('confirm2', r2, tlim)
    print(f'阶段 2 完成（{time.time() - t0:.0f} s）', flush=True)
    pool = _cands_of(r1, 'S1') + _cands_of(r2, 'S2')
    ib, f2s = select_tol(pool, delta)
    win = pool[ib]
    b1 = [c for c in pool if c['F2'] <= (1 + delta) * f2s + 1e-9]
    cs = min(c['Cmax'] for c in b1)
    b2 = [c for c in b1 if c['Cmax'] <= (1 + delta) * cs + 1e-9]
    key = lambda c: (round(c['N'], 0), round(c['E'], 6))
    tie = [c for c in b2 if key(c) == key(win) and c['g'] != win['g']]
    marg = {}
    for sp in specs:
        ss, _ = build(tuple(sp))
        g = sp[0].partition('@')[2] or 'W/E/N1（采用）'
        marg[g] = {st.name.split('-')[-1]: round(comm.L_RG - comm.path_loss(st.pos, comm.G01)[0], 2) for st in ss.st}
    winner = win['g']
    if tie:                                   # 完全平局：取最小回传余量更大者
        winner = max({win['g'], *(c['g'] for c in tie)}, key=lambda g: min(marg[g].values()))
    brief = lambda c: {'来源': c['src'], 'F2_s': round(c['F2'], 3), '联合Cmax_s': round(c['Cmax'], 1), 'N': c['N'], 'E_kWh': round(c['E'], 4)}
    runs_tab = []
    for tag, rs in (('阶段1', r1), ('阶段2', r2)):
        for r in rs:
            m = r['metrics']
            runs_tab.append({'阶段': tag, '站址组': r['spec'][0].partition('@')[2] or 'W/E/N1（采用）', '计划': f"{r['spec'][0].partition('@')[0]}, T1={r['spec'][1]:.0f}",
                             '种子': r['seed'], '可行': int(bool(r['ok'])), '墙钟_s': r.get('time'), 'CPU_s': r.get('cpu'),
                             '解码评价次数': r.get('n_dec'), '迭代数': r.get('iters'), '存档解数': len(r.get('archive') or []),
                             **({'F2_s': round(m['F2'], 3), '联合Cmax_s': round(m['Cmax'], 1), 'N': m['N'] + m['N_relay'],
                                 'E_kWh': round(m['E'], 4)} if r['ok'] else {'罚': round(m['pen'], 1)})})
    groups = {}
    for c in pool:
        groups.setdefault(c['g'], []).append(c)
    js = {'规则': 'D-034（总控 18:48）：两组按主方案两阶段流程（阶段 1 lex %d 种子 × %g s，构造解出发；阶段 2 ε 约束 F2 ≤ (1+δ)·本组阶段 1 F2*，'
                  '%d 种子 × %g s，由阶段 1 解热启动），同种子同时并发；两组两阶段全部候选并池按口径 8.1（v1.6，δ=%g）选 1 个解，'
                  '属于哪组哪组胜；仅完全平局取最小回传余量更大者；采用组既有 v7 等候选不并入' % (len(seeds), tlim, len(seeds), tlim, delta),
          '对象': [f'{sp[0]}, T1={sp[1]:.0f}' for sp in specs],
          '各组': {g: {'回传余量_dB': marg[g], '最小回传余量_dB': min(marg[g].values()),
                     **info.get(next(sp for sp in specs if (sp[0].partition('@')[2] or 'W/E/N1（采用）') == g), {}),
                     '候选数': len(cl), '组内入选': brief(cl[select_tol(cl, delta)[0]]),
                     '并池F2容差带内候选数': sum(c['g'] == g for c in b1), '并池两层容差带内候选数': sum(c['g'] == g for c in b2)}
                 for g, cl in groups.items()},
          '并池': {'F2_star_s': round(f2s, 3), 'Cmax_star_s': round(cs, 1), 'F2带上限_s': round((1 + delta) * f2s, 3),
                 'Cmax带上限_s': round((1 + delta) * cs, 1), '入选': brief(win), '入选组': win['g'],
                 '两层带内候选': [dict(brief(c), 组=c['g']) for c in sorted(b2, key=lambda c: (c['N'], c['E']))]},
          '完全平局': bool(tie), '胜者': winner,
          '执行': '维持 v7，scan4 与 select 确认后 freeze（D-033）' if winner.startswith('W/E/N1') else
                  '执行 A：ALL 组 + P7 的离地高度精修、7.8 检查、final 流程，冻结顺延（硬上限 9/24 12:00）',
          '运行明细': runs_tab, '总用时_s': round(time.time() - t0)}
    out = paths.RESULTS / 'compare' / 'q3_sites' / 'site_confirm.json'
    out.write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: js[k] for k in ('各组', '并池', '完全平局', '胜者', '执行')}, ensure_ascii=False, indent=1))
    return js



def t1_decide(prefix=('fineA', 'fineA13'), delta=0.01):
    """ALL 组 P7 的 T1 精扫（粗扫前几名 + 1700，每个 2 种子 × 600 s，与采用组精扫同预算）候选并池按逐层容差字典序
    选 1 个解，其 T1 即选定值；写 03_结果/compare/q3_sites/t1_fine_ALL.json（各 T1 候选数、组内入选、并池入选）。"""
    import json
    from common import paths
    from q2.experiments_v2 import dedupe
    from q2.objective import select_tol
    res = [r for pf in prefix for r in _load(pf)]
    pool = _cands_of(res, 'fineA')
    ib, f2s = select_tol(pool, delta)
    win = pool[ib]
    b1 = [c for c in pool if c['F2'] <= (1 + delta) * f2s + 1e-9]
    cs = min(c['Cmax'] for c in b1)
    b2 = [c for c in b1 if c['Cmax'] <= (1 + delta) * cs + 1e-9]
    brief = lambda c: {'来源': c['src'], 'F2_s': round(c['F2'], 3), '联合Cmax_s': round(c['Cmax'], 1), 'N': c['N'], 'E_kWh': round(c['E'], 4)}
    per = {}
    for T1 in sorted({c['spec'][1] for c in pool}):
        cl = [c for c in pool if c['spec'][1] == T1]
        per[f'{T1:.0f}'] = {'候选数': len(dedupe(cl)), '组内入选': brief(cl[select_tol(cl, delta)[0]]),
                            '各种子最终解': [brief(c) for c in cl if ':archive' not in c['src']],
                            '并池F2容差带内候选数': sum(c['spec'][1] == T1 for c in b1),
                            '并池两层容差带内候选数': sum(c['spec'][1] == T1 for c in b2)}
    js = {'规则': 'D-036：ALL 组 P7 的 T1 精扫（每个 T1 2 种子 × 600 s，lex，构造解出发）候选并池按口径 8.1（v1.6，δ=%g）选 1 个解，'
                  '其 T1 即选定值；1700 的确认实验运行预算不同，不进本池（但进最后的并集 select）' % delta,
          '各T1': per, '并池': {'F2_star_s': round(f2s, 3), 'Cmax_star_s': round(cs, 1), '入选': brief(win)},
          '选定T1_s': win['spec'][1],
          '补测': {'T1_s': 1300, '时间': '09-23 19:22–19:33', '预算': '2 种子 × 600 s（与精扫相同）',
                 '原因': '粗扫第 4 名（120 s：2658.5）未进精扫，而精扫胜者 1400 紧邻可行窗口下沿（1200 在 60/120 s 下均不可行）；'
                         '按 D-035 的思路补测相邻点，防止漏掉更优的 T1（总控 19:25 事先定规则：并池入选来自 1300 则改 T1）',
                 '结论': '并入同一精扫池后两层带内 0 个 → 维持 1400'} if _load('fineA13') else None,
          '运行明细': [{'T1_s': r['spec'][1], '种子': r['seed'], '墙钟_s': r.get('time'), 'CPU_s': r.get('cpu'),
                    '解码评价次数': r.get('n_dec'), '可行': int(bool(r.get('ok')))} for r in res]}
    (paths.RESULTS / 'compare' / 'q3_sites' / 't1_fine_ALL.json').write_text(json.dumps(js, ensure_ascii=False, indent=1),
                                                                            encoding='utf-8')
    print(json.dumps({k: js[k] for k in ('各T1', '并池', '选定T1_s')}, ensure_ascii=False, indent=1))
    return win['spec'][1]


def site_decide(delta=0.01, prefixes=('altsites', 'altsites2')):
    """站址裁决：各站址组在同预算（每个比较点 2 种子 × 300 s，构造解出发，lex 目标）下的
    全部候选（各种子最终解 ∪ 精确联合指标存档）并成一个候选池，按逐层容差字典序取优；若多组都有候选落在
    两层容差带内（F2 ≤ (1+δ)F2*，其中联合 Cmax ≤ (1+δ)Cmax*），即“各层容差内不可区分”，取最小回传余量更大的一组。
    比较点：altsites = 各组 P1、T1=3000；altsites2 = 各组经可行性扫描（feas_scan/feas_verify）找到的最好可行点。
    写 compare/q3_sites/altsites_compare.csv 与 site_decide.json（含每组可行 T1 区间、验证结果与不可行原因）。"""
    import csv
    import json
    import math
    from common import comm, paths
    from common import scenario as sc
    from q2.experiments_v2 import dedupe, dkey
    from q2.objective import select_tol
    from q3.joint import Q3Problem
    BASE = 'W/E/N1（采用）'
    gname = lambda fam: fam.partition('@')[2] or BASE
    out = paths.RESULTS / 'compare' / 'q3_sites'
    allruns = [r for pf in prefixes for r in _load(pf)]
    groups = {}
    for r in allruns:
        if not r.get('ok'):
            continue
        fam = r['spec'][0]
        g = gname(fam)
        m = r['metrics']
        tag = f"{fam.partition('@')[0]}, T1={r['spec'][1]:.0f}:seed{r['seed']}"
        if m['F1'] <= 1e-9:
            groups.setdefault(g, []).append(dict(src=tag, g=g, pen=0.0, F1=0.0, F2=m['F2'],
                                                 Cmax=m['Cmax'], N=m['N'] + m['N_relay'], E=m['E'], spec=r['spec']))
        for k, (v, _) in enumerate(r.get('archive') or []):
            groups.setdefault(g, []).append(dict(src=f'{tag}:archive{k}', g=g, pen=0.0, F1=0.0,
                                                 F2=v[0], Cmax=v[1], N=v[2], E=v[3], spec=r['spec']))
    pool = [c for cs in groups.values() for c in cs]
    ib, f2s = select_tol(pool, delta)
    win = pool[ib]
    b1 = [c for c in pool if c['F2'] <= (1 + delta) * f2s + 1e-9]
    cs = min(c['Cmax'] for c in b1)
    b2 = [c for c in b1 if c['Cmax'] <= (1 + delta) * cs + 1e-9]
    allg = list(dict.fromkeys([BASE, *(gname(r['spec'][0]) for r in allruns)]))
    marg = {}
    for g in allg:                                # 各站回传余量 L_RG − L_path(站, G01)
        ss, _ = build(('P1' if g == BASE else f'P1@{g}', 3000.0))
        marg[g] = {st.name.split('-')[-1]: round(comm.L_RG - comm.path_loss(st.pos, comm.G01)[0], 2) for st in ss.st}
    rows = []
    for g, cl in groups.items():
        jb, gf2 = select_tol(cl, delta)
        gb = cl[jb]
        rows.append(dict(站址组=g, 站点=' / '.join(f'{k}:{v}' for k, v in marg[g].items()), 最小回传余量_dB=min(marg[g].values()),
                         候选数=len(dedupe(cl)), 组内F2最优_s=round(min(c['F2'] for c in cl), 3),
                         组内联合Cmax最优_s=round(min(c['Cmax'] for c in cl), 1),
                         组内入选=gb['src'], 入选F2_s=round(gb['F2'], 3), 入选联合Cmax_s=round(gb['Cmax'], 1), 入选总架次=gb['N'],
                         入选总能耗_kWh=round(gb['E'], 4),
                         F2容差带内候选数=len({dkey(c) for c in b1 if c['g'] == g}),
                         两层容差带内候选数=len({dkey(c) for c in b2 if c['g'] == g}),
                         是否并池入选=int(g == win['g'])))
    with open(out / 'altsites_compare.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tied = [r for r in rows if r['两层容差带内候选数'] > 0]
    pick = max(tied, key=lambda r: r['最小回传余量_dB'])['站址组'] if len(tied) > 1 else win['g']
    band_txt = f"F2 ≤ {(1 + delta) * f2s:.2f} s（(1+δ)F2*，F2*={f2s:.2f}），联合 Cmax ≤ {(1 + delta) * cs:.1f} s（(1+δ)Cmax*，Cmax*={cs:.1f}）"
    if len(tied) > 1:
        why = (f"{'、'.join(r['站址组'] for r in tied)} 均有候选落在并池两层容差带内（{band_txt}），即各层容差内不可区分；"
               f"按 D-031 取最小回传余量更大的一组：{pick}（" +
               '，'.join(f"{r['站址组']} {r['最小回传余量_dB']} dB" for r in tied) + f"）。8.1 第 3 层（N→E）并池入选为 {win['g']}。")
    else:
        why = f"只有 {pick} 有候选落在并池两层容差带内（{band_txt}），按口径 8.1 直接取该组；其余组在前两层即被区分。"
    # —— 可行性扫描与不可行原因（严格判据与路径无关：硬时限服务区的交接悬停点只能由某些站覆盖，而这些站上岗均晚于硬时限）
    H = {}
    for b, bx in sc.BOXES.items():
        if bx.hard_dl < math.inf:
            H[bx.site] = min(H.get(bx.site, math.inf), bx.hard_dl)

    def strict_reason(spec):
        ss, plan = build(tuple(spec))
        prob = Q3Problem(ss, plan)
        txt = []
        for s_ in sorted(H):
            hp = comm.hover_pos(s_)
            if comm.direct_ok(hp):
                continue
            ks = [k for k, st in enumerate(ss.st) if comm.access_ok(hp, st.pos)]
            t0 = min((lo for k in ks for lo, hi in prob.windows.get(k, []) if lo <= hi), default=math.inf)
            if t0 > H[s_] + 1e-9:
                nm = '/'.join(ss.st[k].name.split('-')[-1] for k in ks) or '无'
                txt.append(f"{s_} 的交接悬停点只能由 {nm} 站覆盖，而该站 {t0:.0f} s 才上岗，晚于该区硬时限 {H[s_]:.0f} s")
        return txt

    def read(fn):
        f = out / fn
        if not f.exists():
            return []
        with open(f, encoding='utf-8-sig') as fh:
            return list(csv.DictReader(fh))
    pf, pv = read('plan_feas.csv'), read('plan_feas_verify.csv')
    js = {'规则': 'D-031（总控 17:40，18:10 补充）：各站址组先做计划族（P1–P7）× T1（500–7000 s，步长 100）的可行性扫描'
                  '（必要条件：严格判据 + 单站直达判据；通过者用 ALNS 60 s 验证），再在各组的比较点上按同预算'
                  '（每点 2 种子 × 300 s，构造解出发，lex 目标）求解；全部候选并池按口径 8.1（v1.6 逐层容差，δ=%g）取优；'
                  '若多组在两层容差内不可区分，取最小回传余量更大的一组' % delta,
          '并池': {'F2_star_s': round(f2s, 3), 'Cmax_star_s': round(cs, 1), '入选': win['src'], '入选组': win['g'],
                 'F2_s': round(win['F2'], 3), '联合Cmax_s': round(win['Cmax'], 1), '总架次': win['N'], '总能耗_kWh': round(win['E'], 4)},
          '各组': {}, '裁决': pick, '理由': why}
    byg = {r['站址组']: r for r in rows}
    for g in allg:
        e = {'站点回传余量_dB': marg[g], '最小回传余量_dB': min(marg[g].values())}
        fams = {}
        for r in pf:
            if r['站址组'] == g:
                fams.setdefault(r['方案族'], []).append((int(r['T1_s']), r['判定']))
        e['必要条件通过的T1'] = {}
        for fam, xs in fams.items():
            ok = [t for t, v in xs if v == '通过必要条件']
            e['必要条件通过的T1'][fam] = (f'[{min(ok)}, {max(ok)}] s，共 {len(ok)} 个网格点' if ok
                                        else '无（全部 T1 均违反必要条件）')
        e['ALNS验证'] = []
        for r in pv:
            if r['站址组'] != g:
                continue
            d = {'计划': f"{r['方案族']}, T1={r['T1_s']}", '可行': int(r['是否排出可行解'])}
            if r['是否排出可行解'] == '1':
                d.update({'F2_s': float(r['F2_s']), '联合Cmax_s': float(r['联合Cmax_s']), 'N': int(r['总架次']),
                          'E_kWh': float(r['总能耗_kWh'])})
            else:
                d['原因'] = r['不可行原因']
            e['ALNS验证'].append(d)
        pts = {}
        for r in allruns:
            if gname(r['spec'][0]) == g:
                pts.setdefault((r['spec'][0].partition('@')[0], float(r['spec'][1])), []).append(r)
        e['同预算比较点'] = []
        for (fam, T1), rs in pts.items():
            d = {'计划': f'{fam}, T1={T1:.0f}', '种子': [r['seed'] for r in rs], '可行种子数': sum(bool(r['ok']) for r in rs)}
            if not any(r['ok'] for r in rs):
                r0 = rs[0]
                d['罚'] = [round(r['metrics']['pen'], 1) for r in rs]
                sr = strict_reason(r0['spec'])
                d['原因'] = ('；'.join(sr) + '（与路径无关的严格不可行）') if sr else diagnose(r0['spec'], r0['sol'])
                d['诊断'] = diagnose(r0['spec'], r0['sol'])
            e['同预算比较点'].append(d)
        if g in byg:
            r = byg[g]
            cl = groups[g]
            gf2 = min(c['F2'] for c in cl)
            e.update({'组内F2_star_s': round(gf2, 3),
                      '组内Cmax_star_s': round(min(c['Cmax'] for c in cl if c['F2'] <= (1 + delta) * gf2 + 1e-9), 1),
                      '候选数': r['候选数'], '并池F2容差带内候选数': r['F2容差带内候选数'], '并池两层容差带内候选数': r['两层容差带内候选数'],
                      '组内最优': {'来源': r['组内入选'], 'F2_s': r['入选F2_s'], '联合Cmax_s': r['入选联合Cmax_s'],
                               'N': r['入选总架次'], 'E_kWh': r['入选总能耗_kWh']}})
        else:
            e['组内最优'] = '无可行解（见 同预算比较点 的原因）'
        js['各组'][g] = e
    (out / 'site_decide.json').write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding='utf-8')
    print(why)
    print(f"并池 F2*={f2s:.3f}，联合Cmax*={cs:.1f}；并池入选：{win['src']}（组 {win['g']}）F2={win['F2']:.2f} "
          f"联合Cmax={win['Cmax']:.1f} N={win['N']} E={win['E']:.4f}")
    for r in rows:
        print(r)
    for g in allg:
        print(g, json.dumps(js['各组'][g]['同预算比较点'], ensure_ascii=False))
    print('两层容差带内有候选的组：', [r['站址组'] for r in tied], '→ 裁决：', pick)
    return rows, win, pick

if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else 'scan'
    if tag == 'main':
        main_run([('P1', 3000.0), ('P1', 3500.0), ('P1', 4000.0), ('P1', 4500.0)], seeds=(1, 2), tlim=600)
        sys.exit(0)
    specs = None
    if tag == 'scan2':
        specs = [('P4', t) for t in (1400.0, 1700.0, 2000.0, 2300.0)] + [('P5', t) for t in (1400.0, 1700.0, 2000.0, 2300.0)]
    elif tag == 'scan3':            # T1 细扫：3700–4300，步长 100（4000 已在 scan 中）
        specs = [('P1', t) for t in (3700.0, 3800.0, 3900.0, 4100.0, 4200.0, 4300.0)]
    elif tag == 'scan4':            # 冻结前补扫：补齐采用站址各计划族必要条件窗口内未测的 T1（feas_scan 给出窗口），P6/P7 新族
        specs = ([('P1', t) for t in (1500.0, 2000.0, 2500.0)] + [('P2', 1500.0)] +
                 [('P3', t) for t in (2000.0, 2500.0, 3000.0, 3500.0)] + [('P6', 1600.0)] +
                 [('P7', t) for t in (1400.0, 1500.0, 1600.0, 1700.0)])
    if tag == 'altsites':
        altsites(procs=int(sys.argv[2]) if len(sys.argv) > 2 else 6)
        sys.exit(0)
    if tag == 'altsites2':          # python -m q3.batch_q3 altsites2 <procs> P7@ESS-cover3_min_energy:1600 ...
        altsites(procs=int(sys.argv[2]), prefix='altsites2',
                 specs=[(a.split(':')[0], float(a.split(':')[1])) for a in sys.argv[3:]])
        sys.exit(0)
    if tag == 'site_decide':
        site_decide()
        sys.exit(0)
    if tag == 'feas_scan':
        feas_scan()
        sys.exit(0)
    if tag == 'runspecs':           # python -m q3.batch_q3 runspecs <前缀> <进程> <限时s> <种子数> 族[@组]:T1 ...
        altsites(procs=int(sys.argv[3]), prefix=sys.argv[2], tlim=float(sys.argv[4]),
                 seeds=tuple(range(1, int(sys.argv[5]) + 1)),
                 specs=[(a.split(':')[0], float(a.split(':')[1])) for a in sys.argv[6:]])
        sys.exit(0)
    if tag == 'commcostA':          # ALL 组 + P7 的固定计划 ALNS（M-FIX / 通信代价）：commcostA <进程> <T1>
        commcost(spec=('P7@' + GROUP_ALL, float(sys.argv[3])), procs=int(sys.argv[2]), prefix='commcostA')
        sys.exit(0)
    if tag == 'commcostW':          # 第 3 版表 7-1 的 M-FIX：W/E/N1 组、P1、T1 = 3000，单线程重跑（不并入候选池）：commcostW <进程>
        commcost(spec=('P1', 3000.0), procs=int(sys.argv[2]) if len(sys.argv) > 2 else 2, prefix='commcostW')
        sys.exit(0)
    if tag == 't1_decide':
        t1_decide()
        sys.exit(0)
    if tag == 'confirm':            # 站址确认实验
        confirm(procs=int(sys.argv[2]) if len(sys.argv) > 2 else 8)
        sys.exit(0)
    if tag == 'feas_verify':
        feas_verify(procs=int(sys.argv[2]) if len(sys.argv) > 2 else 4)
        sys.exit(0)
    if tag == 'freeze':
        freeze(note=' '.join(sys.argv[2:]))
        sys.exit(0)
    if tag == 'select' and '--force' in sys.argv:
        select(force=True)
        sys.exit(0)
    if tag == 'selectA':            # 所选站组的推荐方案（站址验证实验选定所选站组后）
        select(sources=SOURCES_ALL, group=GROUP_ALL, force='--force' in sys.argv)
        sys.exit(0)
    if tag in ('plan_scan', 'select', 'backfill', 'stage2', 'commcost', 'commcost_report', 'final'):
        kw = {}
        if tag in ('stage2', 'commcost', 'final') and len(sys.argv) > 2:
            kw['procs'] = int(sys.argv[2])
        if tag == 'final' and len(sys.argv) > 3:
            kw['prefix'] = sys.argv[3]
        if tag == 'stage2' and len(sys.argv) > 3:
            kw['njobs'] = int(sys.argv[3])
        {'plan_scan': plan_scan, 'select': select, 'backfill': backfill, 'stage2': stage2, 'commcost': commcost,
         'commcost_report': commcost_report, 'final': final_long}[tag](**kw)
        sys.exit(0)
    res = scan(specs=specs, procs=int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    save_runs(tag, res, 120)
