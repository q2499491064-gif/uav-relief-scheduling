# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 实验（目标体系实验与推荐方案选择）：

主方案 = 容差字典序：阶段 1 lexmin(F1,F2) 得 F2*；阶段 2 在 F1≤0、F2≤(1+δ)F2*（δ=1%）下 lexmin(Cmax,N,E)。
13 次 ALNS（种子 1、180 s、热启动 = E0 中 F2 最好的解）：
    P 组（支付表）：P1 lex(Cmax,F1,F2,N,E)；P2 lex(N,E,F1,F2,Cmax)；P3 lex(E,N,F1,F2,Cmax)
    T 组：ε={F1:0, F2:(1+δ)F2*}，target=Cmax，order=(N,E,F2,F1)，δ∈{0.5%,1%,2%,5%}
    Q 组：ε={F1:0, F2:(1+δ)F2*}，target=E，order=(N,Cmax,F2,F1)，δ∈{2%,5%,10%}
    W 组：weighted，权重顺序 (F1,F2,Cmax,N,E)，ideal/nadir 取 E0+P 组：W1=(.2,.2,.2,.2,.2) W2=(.3,.4,.1,.1,.1) W3=(.1,.1,.2,.3,.3)
每次运行保存：最终解、指标、收敛曲线、外部非支配存档（(F2,Cmax,N,E)，pen=0 且 F1=0）。
汇总：03_结果/q2/pareto.csv；最终方案按阶段 2（δ=1%）从全部运行（含 E0 与其他方法提交的解）中选出，写 03_结果/q2/。

    python -m q2.experiments_v2 runs      # 13 次运行
    python -m q2.experiments_v2 final     # 汇总 + 选最终方案 + 导出 + 校验
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402

from q2.batch import run_many  # noqa: E402

RUNS = paths.RESULTS / 'q2' / 'runs'
E0 = paths.RESULTS / 'compare' / 'q2_alns'
ORD5 = ('F1', 'F2', 'Cmax', 'N', 'E')
DELTA_MAIN = 0.01


def _sol_json(sol):
    return {g: [[p[0], list(p[1]), {s: list(v) for s, v in p[2].items()}] for p in lst] for g, lst in sol.items()}


def _sol_init(js):
    return {g: [(p[0], tuple(p[1]), {s: tuple(v) for s, v in p[2].items()}) for p in lst] for g, lst in js.items()}


OLD_E0 = paths.RESULTS / '_backup' / 'q2_alns_E0_1545' / 'best' / 'solution.json'   # 上一轮 E0 最优（种子 9）


def _load_sol(f):
    js = json.loads(f.read_text(encoding='utf-8'))
    return js.get('sol', js) if isinstance(js, dict) and 'sol' in js else js


def warm():
    """热启动解与 F2*：本轮 E0 各种子最终解 + 上一轮 E0 最优解中 F2 最好者（pen=0、F1=0）。返回 (F2, sol_json)。"""
    from q2.core import Sortie, decode
    cands = []
    if (E0 / 'solutions.json').exists():
        for r in json.loads((E0 / 'solutions.json').read_text(encoding='utf-8')):
            m = r['metrics']
            if m['pen'] <= 1e-9 and m['F1'] <= 1e-9:
                cands.append((m['F2'], r['sol']))
    for f in (OLD_E0, E0 / 'best' / 'solution.json'):
        if f.exists():
            js = _load_sol(f)
            sch = decode({g: [Sortie(p[0], tuple(p[1]), {k: tuple(v) for k, v in p[2].items()}) for p in lst]
                          for g, lst in js.items()})
            if sch.pen <= 1e-9 and sch.F1 <= 1e-9:
                cands.append((sch.F2, js))
    return min(cands, key=lambda x: x[0])


def e0_best():
    """热启动解 = 已知 F2 最好的解（E0 的 best/ 已按 δ 规则选，不一定是 F2 最好的）。"""
    return _sol_init(warm()[1])


def e0_rows():
    with open(E0 / 'seeds.csv', encoding='utf-8-sig') as f:
        return [dict(pen=float(r['pen']), F1=float(r['F1']), F2=float(r['F2']), Cmax=float(r['Cmax']), N=int(r['N']),
                     E=float(r['E'])) for r in csv.DictReader(f)]


def f2_star():
    return warm()[0]


def save_run(name, r, json_name=None):
    RUNS.mkdir(parents=True, exist_ok=True)
    out = dict(name=name, obj=r['obj'], seed=r['seed'], iters=r['iters'], time=r['time'], cpu=r.get('cpu'),
               n_decode=r.get('n_dec'), metrics=r['metrics'],
               levels=list(r['levels']), sol=_sol_json(r['sol']), history=r['history'],
               archive=[[v, _sol_json(s)] for v, s in r['archive']])
    (RUNS / f'{json_name or name}.json').write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    from q2.core import Sortie, decode
    from q2.output import save_seed
    sch = decode({g: [Sortie(*x) for x in lst] for g, lst in r['sol'].items()})
    save_seed(RUNS / name / f"seed{r['seed']}", sch, r['sol'],
              {'运行': name, '目标': r['obj'], '种子': r['seed'], '迭代数': r['iters'], '墙钟_s': r['time'],
               'CPU_s': r.get('cpu'), '解码评价次数': r.get('n_dec')}, r['archive'])


def run_groups(tlim=180, seed=1):
    F2s = f2_star()
    init = e0_best()
    eps = lambda d: {'F1': 0.0, 'F2': (1 + d) * F2s}
    specs = {
        'P1': dict(mode='lex', order=('Cmax', 'F1', 'F2', 'N', 'E'), name='P1'),
        'P2': dict(mode='lex', order=('N', 'E', 'F1', 'F2', 'Cmax'), name='P2'),
        'P3': dict(mode='lex', order=('E', 'N', 'F1', 'F2', 'Cmax'), name='P3'),
    }
    for d in (0.005, 0.01, 0.02, 0.05):
        specs[f'T{d * 100:g}'] = dict(mode='eps', eps=eps(d), target='Cmax', order=('N', 'E', 'F2', 'F1'), name=f'T{d * 100:g}')
    for d in (0.02, 0.05, 0.10):
        specs[f'Q{d * 100:g}'] = dict(mode='eps', eps=eps(d), target='E', order=('N', 'Cmax', 'F2', 'F1'), name=f'Q{d * 100:g}')
    t0 = time.time()
    # 第 1 批：P 组 + T 组 + Q2%（8 个，正好一轮 8 进程）；第 2 批：Q5%、Q10% + W 组（W 需要 P 组的支付表）
    names1 = ['P1', 'P2', 'P3', 'T0.5', 'T1', 'T2', 'T5', 'Q2']
    res = run_many([(specs[n], seed, 10 ** 9, tlim, 0.3, init) for n in names1], procs=8)
    for n, r in zip(names1, res):
        save_run(n, r)
    pts = e0_rows() + [r['metrics'] for n, r in zip(names1, res) if n.startswith('P')]
    ideal = {k: min(p[k] for p in pts) for k in ORD5}
    nadir = {k: max(p[k] for p in pts) for k in ORD5}
    nadir['F1'] = max(nadir['F1'], ideal['F1'] + 1.0)          # F1 全为 0 时避免零尺度
    for wn, w in (('W1', (.2, .2, .2, .2, .2)), ('W2', (.3, .4, .1, .1, .1)), ('W3', (.1, .1, .2, .3, .3))):
        specs[wn] = dict(mode='weighted', weights=dict(zip(ORD5, w)), ideal=ideal, nadir=nadir, order=ORD5, name=wn)
    names2 = ['Q5', 'Q10', 'W1', 'W2', 'W3']
    res2 = run_many([(specs[n], seed, 10 ** 9, tlim, 0.3, init) for n in names2], procs=8)
    for n, r in zip(names2, res2):
        save_run(n, r)
    names, wspec = names1, names2
    (RUNS / '_design.json').write_text(json.dumps(dict(F2_star=F2s, ideal=ideal, nadir=nadir, tlim=tlim, seed=seed),
                                                  ensure_ascii=False, indent=1), encoding='utf-8')
    for n, r in list(zip(names1, res)) + list(zip(names2, res2)):
        m = r['metrics']
        print(f"{n:6s} F1={m['F1']:.0f} F2={m['F2']:.1f} Cmax={m['Cmax']:.0f} N={m['N']} E={m['E']:.3f} 存档={len(r['archive'])}")
    print('用时', round(time.time() - t0))


# ----------------------------------------------------------------------------- 汇总与最终方案
def dkey(c):
    return (round(c['F2'], 4), round(c['Cmax'], 2), c['N'], round(c['E'], 5))


def dedupe(cs, keep=None):
    """按 dkey 去重（同键保留 keep，否则保留首个）。"""
    out = {}
    for c in cs:
        k = dkey(c)
        if k not in out or c is keep:
            out[k] = c
    return list(out.values())


def nondominated(vs):
    """最小化意义下的非支配标记（numpy 分块向量化）。"""
    import numpy as np
    V = np.asarray(vs, float)
    out = np.ones(len(V), bool)
    for s in range(0, len(V), 512):
        blk = V[s:s + 512]
        le = (V[None, :, :] <= blk[:, None, :]).all(2)
        lt = (V[None, :, :] < blk[:, None, :]).any(2)
        out[s:s + 512] = ~(le & lt).any(1)
    return list(out)


METHOD = {'q2_nsga2': 'M2-NSGA2', 'q2_cpsat': 'M3-CPSAT'}
SKIP = ('smoke', 'pilot', 'test')          # 试验目录不收


def collect():
    """收集全部候选解（来源带方法前缀，便于按方法着色）：
        M0-构造/baseline；M1-ALNS/E0:*（10 种子最终解与存档）、M1-ALNS/E0旧:seed9、M1-ALNS/<目标实验或 FINAL>:*；
        其他方法 compare/q2_*/**/solution*.json（M2-NSGA2、M3-CPSAT；跳过 smoke/pilot/test 试验目录）。"""
    from q2.construct import construct
    from q2.core import Sortie, decode
    cands = []

    def add(src, sol_js):
        seqs = {g: [Sortie(p[0], tuple(p[1]), {s: tuple(v) for s, v in p[2].items()}) for p in lst]
                for g, lst in sol_js.items()}
        sch = decode(seqs)
        m = sch.metrics
        cands.append(dict(src=src, pen=m.pen, F1=m.F1, F2=m.F2, Cmax=m.Cmax, N=m.N, E=m.E, sol=sol_js))
    base = construct()
    add('M0-构造/baseline', {g: [[p.g, list(p.route), {s: list(v) for s, v in p.loads.items()}] for p in base[g]]
                             for g in base})
    for p in sorted(RUNS.glob('*.json')):
        if p.name.startswith('_'):
            continue
        r = json.loads(p.read_text(encoding='utf-8'))
        if 'sol' not in r:
            continue
        add(f'M1-ALNS/{p.stem}:final', r['sol'])
        for k, (v, s) in enumerate(r.get('archive', [])):
            add(f'M1-ALNS/{p.stem}:archive{k}', s)
    add('M1-ALNS/E0:best', _load_sol(E0 / 'best' / 'solution.json'))
    if OLD_E0.exists():
        add('M1-ALNS/E0旧:seed9', _load_sol(OLD_E0))
    if (E0 / 'solutions.json').exists():
        for r in json.loads((E0 / 'solutions.json').read_text(encoding='utf-8')):
            add(f'M1-ALNS/E0:seed{r["seed"]}', r['sol'])
    if (E0 / 'archives.json').exists():
        for r in json.loads((E0 / 'archives.json').read_text(encoding='utf-8')):
            for k, (v, s) in enumerate(r['archive']):
                add(f'M1-ALNS/E0:seed{r["seed"]}:archive{k}', s)
    cmp_root = paths.RESULTS / 'compare'
    for p in sorted(cmp_root.glob('q2_*/**/solution*.json')):
        rel = p.relative_to(cmp_root)
        top = rel.parts[0]
        if top in ('q2_alns', 'q2_m0') or any(x in part.lower() for part in rel.parts[1:] for x in SKIP):
            continue
        label = f"{METHOD.get(top, top)}/{'/'.join(rel.parts[1:-1] + (p.stem,))}"
        try:
            for k, js in enumerate(_extract(json.loads(p.read_text(encoding='utf-8')))):
                add(label + (f'#{k}' if k else ''), js)
        except Exception as e:          # noqa: BLE001
            print('跳过', p, e)
    # 其他方法的完整外部存档（archive_seed<k>.csv，含 plan_json 列，可还原方案）
    for p in sorted(cmp_root.glob('q2_*/archive_seed*.csv')):
        top = p.parent.name
        if top in ('q2_alns', 'q2_m0'):
            continue
        with open(p, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r.get('plan_json'):
                    add(f"{METHOD.get(top, top)}/{p.stem}:{r.get('id', '')}", json.loads(r['plan_json']))
    # 其他方法的逐运行存档 runs/<运行>/archive.csv（方案JSON 列；M3-CPSAT 的 A_seed*、B_v16、B_d0 等；推荐方案从各方法候选解的并集中选取）
    for p in sorted(cmp_root.glob('q2_*/runs/*/archive.csv')):
        top, run = p.relative_to(cmp_root).parts[0], p.parent.name
        if top in ('q2_alns', 'q2_m0') or any(x in run.lower() for x in SKIP):
            continue
        with open(p, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r.get('方案JSON'):
                    for k, js in enumerate(_extract(json.loads(r['方案JSON']))):
                        add(f"{METHOD.get(top, top)}/{run}:archive{r.get('idx', '')}" + (f'#{k}' if k else ''), js)
    return cands


def _extract(js, depth=0):
    """从其他方法的解文件中取出方案 {g: [[g, route, {站: [箱]}], ...]}：兼容 sol / plan 字段、列表与按种子分组的字典。"""
    if depth > 3:
        return []
    if isinstance(js, list):
        return [x for it in js for x in _extract(it, depth + 1)]
    if not isinstance(js, dict):
        return []
    if js and set(js) <= set('ABC') and all(isinstance(v, list) for v in js.values()):
        return [js]
    for key in ('sol', 'plan'):
        if key in js:
            return _extract(js[key], depth + 1)
    return [x for v in js.values() if isinstance(v, (dict, list)) for x in _extract(v, depth + 1)]


def robustness(ok, F2s, delta, best):
    """选择规则（逐层容差）的附加字段：
        Cmax_star_s          第 2 层最优值：F2 ≤ (1+δ)F2* 范围内的最小 Cmax（Q3 为联合 Cmax）
        δ灵敏度              两层同取 δ ∈ {0, 0.5, 1, 2, 3, 5}% 时选中的方案（δ=0 即纯字典序）
        单层容差对照          旧规则（只对 F2 设容差，再 lexmin(Cmax, N, E)）选中的方案
        次序稳健性_Cmax→E→N   第 3 层把 N→E 换成 E→N 后选中的是否相同
    δ灵敏度每档另含 F2层容差内候选数、该档 Cmax_star_s、Cmax层容差内候选数（按 dkey 去重后计数）。"""
    from q2.objective import select_tol
    brief = lambda c: {'来源': c['src'], 'F2': round(c['F2'], 3), 'Cmax': round(c['Cmax'], 1), 'N': c['N'], 'E': round(c['E'], 4)}
    band = [c for c in ok if c['F2'] <= (1 + delta) * F2s + 1e-9]
    alt = ok[select_tol(ok, delta, key=('Cmax', 'E', 'N'))[0]]

    def tier(d):                                # 每档补各层容差内的候选数（去重后计数，与 候选解数 同口径）
        i, f2s = select_tol(ok, d)
        b1 = [c for c in ok if c['F2'] <= (1 + d) * f2s + 1e-9]
        cs = min(c['Cmax'] for c in b1)
        b2 = [c for c in b1 if c['Cmax'] <= (1 + d) * cs + 1e-9]
        return dict(brief(ok[i]), **{'F2层容差内候选数': len({dkey(c) for c in b1}), 'Cmax_star_s': round(cs, 1),
                                     'Cmax层容差内候选数': len({dkey(c) for c in b2})})
    # 刀刃说明：刚落在某层带外（超出带上限 ≤ 0.2%）、但若放宽该层就会因 N→E 更优而改变入选的候选
    lim1 = (1 + delta) * F2s
    cs1 = min(c['Cmax'] for c in band)
    lim2 = (1 + delta) * cs1
    better = lambda c: (c['N'], round(c['E'], 6)) < (best['N'], round(best['E'], 6))

    def knife(cs, key, lim):
        out, seen = [], set()
        for c in sorted(cs, key=lambda c: (c['N'], c['E'])):
            if dkey(c) in seen:
                continue
            seen.add(dkey(c))
            out.append(dict(brief(c), **{f'超出{key}带上限_s': round(c[key] - lim, 3)}))
        return out[:3]
    k1 = knife([c for c in ok if lim1 < c['F2'] <= 1.002 * lim1 and c['Cmax'] <= lim2 + 1e-9 and better(c)], 'F2', lim1)
    k2 = knife([c for c in band if lim2 < c['Cmax'] <= 1.002 * lim2 and better(c)], 'Cmax', lim2)
    return {'Cmax_star_s': round(min(c['Cmax'] for c in band), 1),
            '刀刃说明': {'F2带上限_s': round(lim1, 3), 'Cmax带上限_s': round(lim2, 1),
                     'F2层刀刃（带外 ≤0.2%、N→E 更优）': k1 or '无', 'Cmax层刀刃（带外 ≤0.2%、N→E 更优）': k2 or '无'},
            'δ灵敏度': {f'{d * 100:g}%': tier(d) for d in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)},
            '单层容差对照': brief(ok[select_tol(ok, delta, delta_c=0.0)[0]]),
            '次序稳健性_Cmax→E→N': '相同' if alt is best else brief(alt)}


def freeze(note=''):
    """冻结 Q2 主方案：写 03_结果/q2/FROZEN.json（冻结时间、主方案来源与四项指标、
    metrics.json / pareto.csv / sorties.csv 的 SHA-256）。此后 final 见锁拒跑（--force 仅在发现错误时使用）。"""
    import hashlib
    d = paths.RESULTS / 'q2'
    m = json.loads((d / 'metrics.json').read_text(encoding='utf-8'))
    info = {'冻结时间': time.strftime('%Y-%m-%d %H:%M:%S'), '依据': 'D-039（总控 19:48）', '说明': note,
            '方案来源': m.get('方案来源'),
            '指标': {'F2_s': m.get('F2_加权平均送达时刻_s'), 'Cmax_s': m.get('Cmax_s'), 'N': m.get('架次数'),
                   'E_kWh': m.get('总能耗_kWh')},
            'F2_star_s': m.get('F2_star_s'), 'Cmax_star_s': m.get('Cmax_star_s'), '候选解数': m.get('候选解数'),
            '非支配解数': m.get('非支配解数'),
            'SHA256': {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in ('metrics.json', 'pareto.csv', 'sorties.csv')}}
    (d / 'FROZEN.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
    print('Q2 已冻结：', json.dumps(info, ensure_ascii=False))
    return info


def final(delta=DELTA_MAIN, force=False):
    from q2.core import Sortie, decode
    from q2.output import write_transport
    if (paths.RESULTS / 'q2' / 'FROZEN.json').exists() and not force:      # 冻结后不再重选
        print('Q2 主方案已冻结（03_结果/q2/FROZEN.json），final 不运行；确需重选（仅限发现错误时）用 final --force')
        return None
    t0 = time.time()
    cands = collect()
    from q2.objective import select_tol
    ok0 = [c for c in cands if c['pen'] <= 1e-9 and c['F1'] <= 1e-9]
    ib, F2s = select_tol(ok0, delta)             # 逐层容差：F2 → Cmax（各 δ）→ N → E
    best = ok0[ib]
    ok = dedupe(ok0, best)                      # 先按 (F2, Cmax, N, E) 去重，再判非支配；计数与 pareto.csv 同一集合
    nd = nondominated([dkey(c) for c in ok])
    with open(paths.RESULTS / 'q2' / 'pareto.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['来源运行', 'pen', 'F1', 'F2', 'Cmax', 'N', 'E', '是否非支配', '是否推荐', '方法'])
        for c, flag in sorted(zip(ok, nd), key=lambda x: (x[0]['F2'], x[0]['Cmax'])):
            w.writerow([c['src'], c['pen'], round(c['F1'], 3), round(c['F2'], 3), round(c['Cmax'], 1), c['N'],
                        round(c['E'], 4), int(flag), int(c is best), c['src'].split('/')[0]])
    seqs = {g: [Sortie(p[0], tuple(p[1]), {s: tuple(v) for s, v in p[2].items()}) for p in lst]
            for g, lst in best['sol'].items()}
    sch = decode(seqs)
    meta = {'选择规则': f'逐层容差（口径 v1.6，D-030）：F1=0；F2 ≤ (1+δ)·F2*；其中 Cmax ≤ (1+δ)·Cmax*；再按 N → E 字典序，δ={delta:g}',
            'F2_star_s': round(F2s, 3), 'delta': delta, '方案来源': best['src'], 'F2下界_资源无关_s': 1000.5,   # 式 (2-17) 的值，由 compare/q2_lb/rr_lb_check.py 逐箱重算核对
            '候选解数': len(ok), '非支配解数': int(sum(nd)), '候选解数_去重前': len(ok0),
            '计数口径': '候选按 (F2, Cmax, N, E)（分别保留 4/2/0/5 位小数）去重后计数，非支配在去重集合上判定，与 pareto.csv 一致'}
    meta.update(robustness(ok0, F2s, delta, best))
    m = write_transport(sch, paths.RESULTS / 'q2', 'Q2-T', meta)
    (paths.RESULTS / 'q2' / 'solution.json').write_text(json.dumps({'meta': meta, 'sol': best['sol']},
                                                                   ensure_ascii=False), encoding='utf-8')
    print(f'候选 {len(ok)}，非支配 {sum(nd)}，F2*={F2s:.3f}；最终方案来自 {best["src"]}：F2={best["F2"]:.1f} '
          f'Cmax={best["Cmax"]:.1f} N={best["N"]} E={best["E"]:.4f}（{time.time() - t0:.0f}s）')
    return m


def final_long(tlim=900, seeds=(1, 2, 3, 4), delta=DELTA_MAIN, T0=0.3, procs=4):
    """最终长跑：以当前最终方案（03_结果/q2/solution.json，按逐层容差字典序选出）热启动，
    第二阶段 ε 约束（F1=0、F2 ≤ (1+δ)F2*）压 Cmax → N → E；每个种子存 runs/FINAL_s<k>.json 与 runs/FINAL/seed<k>/，
    随后再运行 final 即从全部候选（含本批）中重选。"""
    js = json.loads((paths.RESULTS / 'q2' / 'solution.json').read_text(encoding='utf-8'))
    F2s = js['meta']['F2_star_s']
    obj = dict(mode='eps', eps={'F1': 0.0, 'F2': (1 + delta) * F2s}, target='Cmax', order=('N', 'E', 'F2', 'F1'),
               name='FINAL')
    t0 = time.time()
    res = run_many([(obj, sd, 10 ** 9, tlim, T0, _sol_init(js['sol'])) for sd in seeds], procs=procs)
    for r in res:
        save_run('FINAL', r, json_name=f"FINAL_s{r['seed']}")
        m = r['metrics']
        print(f"FINAL seed={r['seed']} F1={m['F1']:.0f} F2={m['F2']:.1f} Cmax={m['Cmax']:.1f} N={m['N']} E={m['E']:.4f} "
              f"存档={len(r['archive'])}", flush=True)
    print('用时', round(time.time() - t0))


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'runs'
    if what == 'freeze':
        freeze(' '.join(sys.argv[2:]))
    elif what == 'final' and '--force' in sys.argv:
        final(force=True)
    else:
        {'runs': run_groups, 'final': final, 'final_long': final_long}[what]()
