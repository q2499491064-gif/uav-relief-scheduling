# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""余量 m dB 下用 Q3 主流水线实际求解（P1 计划族 × T1 扫描 × 通信感知 ALNS），并做独立验证。

做法（不修改主流程任何文件）：
    - 父进程与每个子进程（Pool initializer）都调用 robust_common.set_margin(m)：三条门限统一减 m；
    - 用自选站点替换 q3.run_q3.STATIONS 中 'W' / 'E' / 'N1' 三项（batch_q3.build 在调用时按名查表）；
    - 子进程调用 q3.batch_q3.job（ALNS），父进程用 q3.run_q3.finalize → q3.output_q3.write_q3 写结果；
    - 验证：validate.check_all.check_q3 分别在“收紧 m dB 门限”和“原门限”下运行；link_margin.py 独立逐秒余量。

    python robust_q3.py <m> --sites <sites json 或 formal> [--level A] [--T1 3000 3500 4000 4500] [--tlim 300]
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robust_common as rc  # noqa: E402

LINK_MARGIN = Path(__file__).resolve().parent / 'link_margin.py'
FORMAL = {'W': ('W', 109.20444, 23.04500, 250.0), 'E': ('E', 109.27889, 23.03056, 300.0),
          'N1': ('N1', 109.24444, 23.06389, 200.0)}


def patch_stations(stations):
    from q3 import run_q3
    from q3.commprof import Station
    for role, (name, lon, lat, agl) in stations.items():
        run_q3.STATIONS[role] = Station(name, float(lon), float(lat), float(agl))


def _init(m, stations, nthreads=2):
    rc.set_margin(m)
    patch_stations(stations)
    try:
        import numba
        numba.set_num_threads(nthreads)
    except Exception:
        pass


def _job(args):
    from common import comm
    from q3.batch_q3 import job
    from q3.run_q3 import STATIONS
    r = job(args)
    r['thr'] = [comm.L_TG, comm.L_TR, comm.L_RG]
    r['stations_used'] = {k: [STATIONS[k].name, STATIONS[k].lon, STATIONS[k].lat, STATIONS[k].agl] for k in ('W', 'E', 'N1')}
    mm = rc.mem_mb()
    r['worker_peak_MB'] = round(mm[1]) if mm else None
    r.pop('pool', None)
    r.pop('history', None)
    return r


def stations_from_sites(m, step, choice='flex', level=None):
    """choice='flex'：灵活性优先选址（默认，用于 F2）；choice='bm'：P1 级别 level（缺省取最高可行级别）的回传余量优先选址。"""
    js = json.loads((rc.OUT / 'sites' / f'sites_m{m:g}_s{step}.json').read_text(encoding='utf-8'))
    if choice == 'flex':
        roles = js.get('flex', {}).get('roles')
        assert roles, f'm={m} 无灵活性优先的 P1 型解'
    elif choice == 'D':
        roles = js.get('P1', {}).get('D', {}).get('roles')
        assert roles, f'm={m} 无 D 级（按时限分段）P1 型解'
    else:
        level = level or js.get('P1_best_level')
        p1 = js['P1'].get(level) if level else None
        assert p1 and 'roles' in p1, f'm={m} 级别 {level} 无 P1 型解'
        roles = p1['roles']
    tag = f'm{m:g}'
    out = {}
    for role, key in (('W', 'W'), ('E', 'E'), ('N1', 'N')):
        s = roles[key]
        out[role] = (f'{key}-{tag}', s['lon'], s['lat'], s['agl'])
    return out


def leg_audit(stations):
    """全分辨率（commprof：10 m / 5 m 采样 + 二分细化）检查 240 条有向航段在各站组合下是否可保障。"""
    from common import scenario as sc
    from q3.commprof import Station, StationSet
    st = {r: Station(*v) for r, v in stations.items()}
    nodes = ['O01'] + sc.SITES
    legs = [(a, b) for a in nodes for b in nodes if a != b]
    out = {}
    for name, keys in (('WEN', ('W', 'E', 'N1')), ('WE', ('W', 'E')), ('WN', ('W', 'N1'))):
        ss = StationSet([st[k] for k in keys])
        bad = [f'{a}-{b}' for a, b in legs if not ss.leg_ok(a, b)]
        badO = [x for x in bad if x.startswith('O01-') or x.endswith('-O01')]
        out[name] = dict(n_bad=len(bad), n_bad_O01=len(badO), bad_O01=badO, bad=bad)
    return out


def run(m, stations, T1s=(3000.0, 3500.0, 4000.0, 4500.0), seed=1, tlim=300, procs=4, fam='P1', tag=None):
    from q2.core import Sortie
    from q3.batch_q3 import build
    from q3.joint import Q3Problem
    from q3.run_q3 import finalize
    tag = tag or f'm{m:g}'
    out_dir = rc.OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rc.set_margin(m)
    chk = rc.selfcheck()
    patch_stations(stations)
    t0 = time.time()
    audit = leg_audit(stations)
    print(f'[{tag}] 航段审计（全分辨率，240 条有向航段）：' +
          '；'.join(f'{k} 不可保障 {v["n_bad"]} 条（O01 往返 {v["n_bad_O01"]}）' for k, v in audit.items()) +
          f'；{time.time() - t0:.0f}s', flush=True)
    if audit['WEN']['bad_O01']:
        print('   WEN 下不可保障的 O01 往返航段：', audit['WEN']['bad_O01'], flush=True)
    rc.wait_cpu()
    av = rc.wait_mem(2500)
    if av < 3200 and procs > 2:
        procs = 2
    jobs = [((fam, float(T1)), seed, tlim, 0.3, None) for T1 in T1s]
    t1 = time.time()
    mm = rc.mem_mb()
    print(f'[{tag}] 启动 {min(procs, len(jobs), 4)} 个工作进程（可用内存 {av:.0f} MB；父进程工作集 {mm[0]:.0f} MB）', flush=True)
    with mp.get_context('spawn').Pool(min(procs, len(jobs), 4), initializer=_init, initargs=(m, stations, 2)) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    print(f'[{tag}] ALNS {len(jobs)} 个作业完成，用时 {time.time() - t1:.0f}s；工作进程峰值工作集 '
          f'{[r.get("worker_peak_MB") for r in res]} MB', flush=True)
    runs = []
    for r in sorted(res, key=lambda r: r['key']):
        mt = r['metrics']
        assert abs(r['thr'][1] - (rc.BASE[1] - m)) < 1e-9, f'子进程门限未修补：{r["thr"]}'
        line = dict(spec=list(r['spec']), seed=r['seed'], ok=bool(r['ok']), key=list(r['key']), iters=r['iters'],
                    time=r['time'], thr=r['thr'], metrics=mt, plan=r['plan'])
        runs.append(line)
        if r['ok']:
            print(f"   {r['spec']}: F2={mt['F2']:.2f} Cmax={mt['Cmax']:.1f} N={mt['N']}+{mt['N_relay']} E={mt['E']:.3f}"
                  f"(R {mt['E_relay']:.3f}) it={r['iters']} 子进程门限={r['thr']}", flush=True)
        else:
            print(f"   {r['spec']}: 不可行 pen={mt.get('pen')} 子进程门限={r['thr']}", flush=True)
    (out_dir / 'runs.json').write_text(json.dumps(dict(m=m, stations=stations, audit=audit, selfcheck=chk, runs=runs),
                                                  ensure_ascii=False, indent=1, default=list), encoding='utf-8')
    ok = [r for r in res if r['ok']]
    if not ok:
        print(f'[{tag}] 全部 T1 不可行', flush=True)
        return dict(m=m, feasible=False, audit=audit)
    best = sorted(ok, key=lambda r: r['key'])[0]
    ss, plan = build(tuple(best['spec']))
    prob = Q3Problem(ss, plan)

    class _B:
        pass
    b = _B()
    b.seqs = {g: [Sortie(*x) for x in lst] for g, lst in best['sol'].items()}
    meta = {'方法': '通信感知 ALNS（中继计划族 %s, T1=%.0f）' % tuple(best['spec']), '种子': best['seed'], '限时_s': tlim,
            '迭代数': best['iters'], '链路余量_dB': m, '门限_L_TG_L_TR_L_RG': [rc.BASE[0] - m, rc.BASE[1] - m, rc.BASE[2] - m],
            '选择规则': '纯字典序（罚→F1→F2→联合Cmax→总架次→总能耗），4 个 T1 × 1 种子中取最优',
            '站点': {k: list(v) for k, v in stations.items()}}
    mm, prob2, sch2 = finalize(prob, b, out_dir, meta)
    sol = {g: [[p[0], list(p[1]), {s: list(v) for s, v in p[2].items()}] for p in lst] for g, lst in best['sol'].items()}
    (out_dir / 'solution.json').write_text(json.dumps({'spec': list(best['spec']), 'meta': meta, 'sol': sol,
                                                       'stations': {k: list(v) for k, v in stations.items()}},
                                                      ensure_ascii=False), encoding='utf-8')
    print(f'[{tag}] 写入 {out_dir}：' + str({k: mm[k] for k in ('F2_加权平均送达时刻_s', 'Cmax_s', '总能耗_kWh', '中继能耗_kWh',
                                                             '运输架次数', '中继架次数', '通信中断总时长_s')}), flush=True)
    val = validate(m, out_dir)
    return dict(m=m, feasible=True, metrics=mm, validation=val, audit=audit)


def validate(m, out_dir):
    """① check_all.check_q3：收紧 m dB 门限下、原门限下各跑一次；② link_margin.py 独立逐秒余量。"""
    from validate import check_all
    out = {}
    for lab, mm in (('收紧门限', m), ('原门限', 0.0)):
        rc.set_margin(mm)
        rep = check_all.check_q3(out_dir, f'Q3 鲁棒方案 {out_dir.name}（{lab}：L_TG/L_TR/L_RG = '
                                          f'{rc.BASE[0] - mm:g}/{rc.BASE[1] - mm:g}/{rc.BASE[2] - mm:g} dB）')
        (out_dir / f'校验报告_{lab}.md').write_text('# 校验报告\n\n' + rep.md(), encoding='utf-8')
        out[f'check_all_{lab}'] = dict(n_checks=len(rep.items), n_errors=len(rep.errors), errors=rep.errors[:20])
        print(f'   check_all（{lab}，m={mm:g}）：{len(rep.items)} 项检查，违例 {len(rep.errors)}', flush=True)
    rc.set_margin(m)
    mc = out_dir / 'margin_check'
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    r = subprocess.run([sys.executable, str(LINK_MARGIN), str(out_dir), str(mc)], capture_output=True, text=True,
                       encoding='utf-8', env=env)
    if r.returncode != 0:
        print(r.stderr[-2000:], flush=True)
    out['link_margin'] = margin_stats(mc, m)
    print(f"   link_margin：逐秒最小余量 {out['link_margin']['min_margin']:.3f} dB；低于 m−0.01 的秒数 "
          f"{out['link_margin']['n_below']}（其中孤立单秒视线闪断 {out['link_margin']['n_flicker']}）", flush=True)
    # 通信精细复核（0.1 s、0.1 像元）：原门限一次；收紧门限按允许的 0.01 dB 数值误差取 m−0.01
    # （两套独立实现在“贴着门限”的航段上可能相差千分之几 dB，m1.4 实例：严格 m 时 1.6 s、m−0.01 时 0）
    for mm in sorted({0.0, round(max(0.0, float(m) - 0.01), 4)}):
        out[f'microgap_m{mm:g}'] = microgap(out_dir, mm)
    (out_dir / 'robust_validation.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    return out


def microgap(out_dir, mm):
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'robust_microgap.py'), str(out_dir), str(mm)],
                       capture_output=True, text=True, encoding='utf-8', env=env)
    if r.returncode != 0:
        print(r.stderr[-2000:], flush=True)
        return dict(error=r.stderr[-500:])
    js = json.loads((out_dir / f'microgap_m{mm:g}.json').read_text(encoding='utf-8'))
    dt = float(js['dt'])
    nbad = int(round(sum(g['时长约'] for g in js['区段']) / dt))
    res = dict(threshold_margin=mm, samples=js['采样点'], n_unprotected=nbad, seconds=js['无保障秒数约'],
               segments=js['区段'][:10])
    print(f"   microgap（门限 −{mm:g} dB，dt={dt}s）：采样点 {js['采样点']}，无保障采样点 {nbad}（约 {js['无保障秒数约']} s，"
          f"区段 {len(js['区段'])}）", flush=True)
    return res


def margin_stats(mc, m, tol=0.01):
    """解析 link_margin_1s.csv：最小余量；低于 m−tol 的秒数；其中“孤立单秒”（前后两秒同架次余量均 ≥ m）的个数。"""
    import csv
    rows = list(csv.reader(open(mc / 'link_margin_1s.csv', encoding='utf-8-sig')))[1:]
    by = {}
    for sid, t, best, dm, st, who in rows:
        by.setdefault(sid, {})[int(float(t))] = float(best)
    mins, below, flick, detail = [], 0, 0, []
    for sid, d in by.items():
        for t, v in d.items():
            mins.append(v)
            if v < m - tol:
                below += 1
                a, b = d.get(t - 1), d.get(t + 1)
                iso = a is not None and b is not None and a >= m - tol and b >= m - tol
                flick += iso
                if len(detail) < 20:
                    detail.append(dict(sortie=sid, t=t, margin=round(v, 3), prev=a, next=b, isolated=bool(iso)))
    js = json.loads((mc / 'summary.json').read_text(encoding='utf-8'))
    robust_min = min((v for sid, d in by.items() for t, v in d.items()
                      if not (v < m - tol and d.get(t - 1) is not None and d.get(t + 1) is not None
                              and d[t - 1] >= m - tol and d[t + 1] >= m - tol)), default=float('nan'))
    return dict(min_margin=float(min(mins)), min_margin_excl_isolated=float(robust_min), n_seconds=len(mins),
                n_below=int(below), n_flicker=int(flick), detail=detail, backhaul=js.get('中继回传余量_dB'),
                base_gap=js.get('基准中断秒数'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('m', type=float)
    ap.add_argument('--sites', default='flex', help="'formal' = 前期正式站址 W/E/N1（W 离地 250 m）；'flex' = 灵活性优先选址；'bm' = 回传余量优先选址；"
                                                   "或 JSON：{\"W\":[名,经,纬,离地],...}")
    ap.add_argument('--step', type=int, default=4)
    ap.add_argument('--level', default=None)
    ap.add_argument('--T1', type=float, nargs='+', default=[3000.0, 3500.0, 4000.0, 4500.0])
    ap.add_argument('--tlim', type=float, default=300)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--validate-only', action='store_true')
    a = ap.parse_args()
    if a.validate_only:
        rc.set_margin(a.m)
        validate(a.m, rc.OUT / (a.tag or f'm{a.m:g}'))
        sys.exit(0)
    if a.sites == 'formal':
        st = FORMAL
    elif a.sites in ('flex', 'bm', 'D'):
        st = stations_from_sites(a.m, a.step, a.sites, a.level)
    else:
        st = {k: tuple(v) for k, v in json.loads(a.sites).items()}
    print('站点：', st, flush=True)
    rc.wait_mem(2500)
    run(a.m, st, a.T1, a.seed, a.tlim, a.procs, tag=a.tag)
