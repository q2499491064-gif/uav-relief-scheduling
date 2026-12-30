# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题三合并候选池选解：两组候选站组（W/E/N1 与 ALL）正式求解流程的全部解并成一个候选池，
每个解都用现行代码（Q3Problem + methods.joint_eval，含服务时段压缩）重新精确评价，再按 7.6 节规则
（q2.objective.select_tol：F2 带 → 联合 Cmax 带 → 总架次 → 总能耗，两层 δ 相同）选出主方案。

候选的收录与 batch_q3.select() 相同（各组当时的来源清单与站组过滤；旧模型标签的存档不收），区别只在于
存档解也逐个重新评价，不用运行时记下的指标向量：
    W/E/N1 组：来源 batch_q3.SOURCES，另加当时的三方法对比快照 03_结果/q3/frozen_cmp_runs.json
    ALL 组   ：来源 batch_q3.SOURCES_ALL，另加 03_结果/_backup/q3_ALL_P7_T1400/frozen_cmp_runs.json
逐运行存档在 03_结果/q3/runs/（不随提交包；本脚本属完整流程，不属快速复现）。

    python -m q3.select_merged [--procs 3]            汇总 → 03_结果/q3/pool_summary.json（不改主方案文件）
    python -m q3.select_merged --write [--procs 3]    另按入选解写出 03_结果/q3 的结果表、candidates.csv、f2star.json、solution.json
    python -m q3.select_merged --validate [--procs 3] 另对 δ = 1% 的 F2 带内候选与各档入选解逐个写出结果表（临时目录）并跑 check_all 的问题三各项
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402

R = paths.RESULTS
DELTA = 0.01
DELTAS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)
CMP = {'WEN1': R / 'q3' / 'frozen_cmp_runs.json', 'ALL': R / '_backup' / 'q3_ALL_P7_T1400' / 'frozen_cmp_runs.json'}


def items():
    from q3 import batch_q3 as bq
    out = []
    for gname, group, sources in (('WEN1', '', bq.SOURCES), ('ALL', bq.GROUP_ALL, bq.SOURCES_ALL)):
        runs = [(src, r) for src in sources for r in bq._load(src)]
        runs += [('cmp', dict(r, name=r['method'], model=bq.model_tag())) for r in json.loads(CMP[gname].read_text(encoding='utf-8'))]
        for src, r in runs:
            if not r.get('ok') or r['spec'][0].partition('@')[2] != group:
                continue
            spec = (r['spec'][0], float(r['spec'][1]))
            base = f"{r.get('name') or bq.spec_name(src, spec)}:seed{r['seed']}"
            run = dict(tlim=r.get('tlim'), iters=r.get('iters'))
            out.append(dict(group=gname, kind=src, src=base, spec=spec, seed=r['seed'], sol=r['sol'], stored=None, run=run))
            if r.get('model') != bq.model_tag():
                continue
            for k, (v, sq) in enumerate(r.get('archive') or []):
                out.append(dict(group=gname, kind=src, src=f'{base}:archive{k}', spec=spec, seed=r['seed'], sol=sq,
                                stored=list(v), run=run))
    return out


def _work(batch):
    from q2.core import Sortie
    from q3.batch_q3 import build
    from q3.joint import Q3Problem
    from q3.methods import joint_eval
    spec, lst = batch
    ss, plan = build(spec)
    pe = Q3Problem(ss, plan)
    res = []
    for it in lst:
        key, m, _, _ = joint_eval(pe, {g: [Sortie(*x) for x in s] for g, s in it['sol'].items()})
        if key[0] != 0:
            res.append(dict(it, ok=False))
            continue
        res.append(dict(it, ok=True, pen=0.0, F1=m['F1'], F2=m['F2'], Cmax=m['Cmax'], N=m['N'] + m['N_relay'], E=m['E']))
    return res


def evaluate(nproc):
    by = defaultdict(list)
    its = items()
    for it in its:
        by[it['spec']].append(it)
    batches = [(spec, lst[i:i + 60]) for spec, lst in by.items() for i in range(0, len(lst), 60)]
    with get_context('spawn').Pool(nproc) as pool:
        res = [x for part in pool.map(_work, batches, chunksize=1) for x in part]
    return its, res


def _check_one(job):
    from q2.core import Sortie
    from q3.batch_q3 import build
    from q3.joint import Q3Problem
    from q3.run_q3 import finalize
    from validate.check_all import check_q3
    root, k, c = job
    d = Path(root) / f'c{k:04d}'
    d.mkdir(parents=True)
    ss, plan = build(tuple(c['spec']))

    class _B:
        seqs = {g: [Sortie(*x) for x in lst] for g, lst in c['sol'].items()}
    finalize(Q3Problem(ss, plan), _B(), d, {'方案来源': c['src']})
    rep = check_q3(d, c['src'])
    shutil.rmtree(d, ignore_errors=True)
    return dict(src=c['src'], group=c['group'], ok=all(ok for ok, _ in rep.items), bad=[t for ok, t in rep.items if not ok])


def main():
    args = sys.argv[1:]
    nproc = int(args[args.index('--procs') + 1]) if '--procs' in args else 3
    t0 = time.time()
    from q2.experiments_v2 import dedupe, dkey, nondominated, robustness
    from q2.objective import select_tol
    its, res = evaluate(nproc)
    cands = [x for x in res if x['ok']]
    bad = [x for x in res if not x['ok']]
    ib, f2s = select_tol(cands, DELTA)
    best = cands[ib]
    dd = dedupe([c for c in cands if c['F1'] <= 1e-9], best)
    nd = nondominated([dkey(c) for c in dd])
    rb = robustness(dd, f2s, DELTA, best)
    core = [x for x in cands if x['kind'] not in ('cmp', 'commcost', 'commcostA')]
    same_core = all(core[select_tol(core, d)[0]]['src'] == cands[select_tol(cands, d)[0]]['src'] for d in DELTAS)
    diff = [abs(x['F2'] - x['stored'][0]) for x in cands if x['stored'] and x['kind'] != 'cmp']
    summ = {'说明': '问题三合并候选池（D-080）：两组正式求解流程的全部解按现行代码重新精确评价后，按 7.6 节规则（δ = 1%）选主方案',
            '生成时间': time.strftime('%Y-%m-%d %H:%M:%S'),
            '候选数_重新评价前': {'W/E/N1': sum(x['group'] == 'WEN1' for x in its), 'ALL': sum(x['group'] == 'ALL' for x in its), '合计': len(its)},
            '重新评价后不可行': {'个数': len(bad), '来源类别': dict(Counter(f"{x['group']}:{x['kind']}{':存档' if x['stored'] else ''}" for x in bad))},
            '可行_去重前': len(cands), '去重后': len(dd), '非支配': int(sum(nd)),
            'F2_star_s': round(f2s, 3), 'Cmax_star_s': rb.get('Cmax_star_s'),
            '入选': {'来源': best['src'], '站组': best['group'], '换站方案': list(best['spec']), 'F2_s': round(best['F2'], 3),
                   '联合Cmax_s': round(best['Cmax'], 1), '总架次': best['N'], '总能耗_kWh': round(best['E'], 4)},
            'δ灵敏度': rb.get('δ灵敏度'), '只含扫描、ε阶段、长跑时各档入选相同': same_core,
            '非方法对比存档的记录指标与重新评价之差_F2最大_s': max(diff, default=0.0)}
    if '--validate' in args:
        band = [x for x in cands if x['F2'] <= (1 + DELTA) * f2s + 1e-9]
        picks = [cands[select_tol(cands, d)[0]] for d in DELTAS]
        todo = dedupe(band + [p for p in picks if p not in band], best)
        tmp = tempfile.mkdtemp(prefix='q3_band_')
        with get_context('spawn').Pool(nproc) as pool:
            outs = pool.map(_check_one, [(tmp, k, c) for k, c in enumerate(todo)], chunksize=1)
        shutil.rmtree(tmp, ignore_errors=True)
        summ['带内逐个校验'] = {'候选数': len(outs), '通过': sum(o['ok'] for o in outs),
                          '各组': dict(Counter(o['group'] for o in outs)), '未通过': [o for o in outs if not o['ok']]}
    summ['用时_s'] = round(time.time() - t0, 1)
    (R / 'q3' / 'pool_summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: summ[k] for k in ('候选数_重新评价前', '重新评价后不可行', '可行_去重前', '去重后', '非支配', '入选')},
                     ensure_ascii=False))
    if '--write' in args:
        _write(cands, dd, nd, best, f2s, rb)


def _write(cands, dd, nd, best, f2s, rb):
    from q2.core import Sortie
    from q2.output import sol_json
    from q3.batch_q3 import build, model_tag
    from q3.joint import Q3Problem
    from q3.run_q3 import finalize
    out = R / 'q3'
    with open(out / 'candidates.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['来源', '方案族', 'T1_s', '种子', 'F2_s', '联合Cmax_s', '总架次', '总能耗_kWh', '是否非支配', 'δ带内', '是否入选'])
        for c, flag in sorted(zip(dd, nd), key=lambda x: (x[0]['F2'], x[0]['Cmax'])):
            w.writerow([c['src'], c['spec'][0], int(c['spec'][1]), c['seed'], round(c['F2'], 3), round(c['Cmax'], 1), c['N'],
                        round(c['E'], 4), int(flag), int(c['F2'] <= (1 + DELTA) * f2s + 1e-9), int(c is best)])
    ss, plan = build(best['spec'])

    class _B:
        seqs = {g: [Sortie(*x) for x in lst] for g, lst in best['sol'].items()}
    meta = {'方法': '通信感知 ALNS（中继计划族 %s, T1=%.0f）' % best['spec'], '选择规则':
            f'逐层容差（口径 v1.6，D-030）：F1=0；F2 ≤ (1+δ)·F2*；其中联合 Cmax ≤ (1+δ)·Cmax*；再按总架次 → 总能耗，δ={DELTA:g}',
            '候选池': '合并池（D-080）：ALL 组与 WEN1 组正式求解流程（T1 扫描、ε 阶段、长跑、同预算方法对比）的全部可行解，'
                     '按现行公共模块重新精确评价后按同一规则选择',
            'F2_star_s': round(f2s, 3), 'delta': DELTA, '方案来源': best['src'], '候选解数': len(dd), '非支配解数': int(sum(nd)),
            '候选解数_去重前': len(cands), '种子': best['seed'], '限时_s': best['run'].get('tlim'), '迭代数': best['run'].get('iters'),
            '模型': model_tag(), **rb}
    finalize(Q3Problem(ss, plan), _B(), out, meta)
    fbest = min((c for c in dd if c['F1'] <= 1e-9), key=lambda c: (c['F2'], c['Cmax']))
    (out / 'f2star.json').write_text(json.dumps({'src': fbest['src'], 'spec': list(fbest['spec']), 'F2': fbest['F2'],
                                                 'sol': sol_json(fbest['sol'])}, ensure_ascii=False), encoding='utf-8')
    (out / 'solution.json').write_text(json.dumps({'spec': list(best['spec']), 'meta': meta, 'sol': sol_json(best['sol'])},
                                                  ensure_ascii=False), encoding='utf-8')
    print('已写出', out)


if __name__ == '__main__':
    main()
