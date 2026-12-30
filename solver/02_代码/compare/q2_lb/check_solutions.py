# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""时间槽下界的经验核验 (ii)：逐一检查已有的全部问题二方案，是否都满足下界用到的每一条不等式。

检查项（任一违反都说明下界推导有错）：
  1. 同型架次按开始时刻排序后，第 k 个的开始时刻 S_(k) ≥ σ_{g,k}；
  2. 每个架次的无人机占用 R_p − S_p ≥ τ_g；
  3. 每个架次的电池周转（充满时刻 − S_p）≥ τ_g + c_g；
  4. 每个架次的能耗占比 E_p / E_use ≥ e_min；
  5. 每个货箱 C_b − S_p ≥ a_{g,s(b)}；
  6. 方案的 F2 ≥ 下界。
数据来源：
  - 文件型方案：03_结果/q2 与 03_结果/compare/q2_* 下所有 sorties.csv + deliveries.csv；
  - 存档解码方案：各 archive*.csv 中的方案 JSON，用 q2.core.decode 解码（只读调用 q2 的解码器）。
输出：03_结果/compare/q2_lb/lb_check.csv、lb_check_summary.json
"""
from __future__ import annotations

import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slot_lb import OUT, ROOT, G, W_TOTAL, params, sigma   # noqa: E402

from common import scenario as sc      # noqa: E402  (slot_lb 已加入路径)
from q2.core import Sortie, decode     # noqa: E402

csv.field_size_limit(1 << 30)
TOL_FILE = 0.051        # 文件中时刻保留 0.1 s，允许 ±0.05 s 的舍入
TOL_DEC = 1e-6
P = params('none')


def check(label, kind, sorties, deliver, F2, tol):
    """sorties: list of dict(g, S, R, ready, E, boxes{box: site})；deliver: {box: C}"""
    s = dict(start=math.inf, dur=math.inf, bat=math.inf, energy=math.inf, arr=math.inf)
    arg = dict.fromkeys(s, '')
    nviol = 0
    for g in G:
        p = P[g]
        seq = sorted((x for x in sorties if x['g'] == g), key=lambda x: x['S'])
        for k, x in enumerate(seq, 1):
            items = [('start', x['S'] - sigma(p, k), f'{g}{k}'),
                     ('dur', x['R'] - x['S'] - p['tau'], f'{g}{k}'),
                     ('bat', x['ready'] - x['S'] - p['tau'] - p['cmin'], f'{g}{k}'),
                     ('energy', x['E'] / sc.TYPES[g].E - p['emin'], f'{g}{k}')]
            for b, site in x['boxes'].items():
                items.append(('arr', deliver[b] - x['S'] - p['a'][site], b))
            for key, v, a in items:
                t = tol if key != 'energy' else 1e-9 + 0.0005 / sc.TYPES[g].E   # 能耗文件保留 4 位小数
                if v < -t:
                    nviol += 1
                if v < s[key]:
                    s[key], arg[key] = v, a
    return [label, kind, len(sorties), round(F2, 3)] + [round(s[k], 3) for k in s] + [arg[k] for k in s] + [nviol]


def from_files(d):
    srt = list(csv.DictReader(open(d / 'sorties.csv', encoding='utf-8-sig')))
    dlv = list(csv.DictReader(open(d / 'deliveries.csv', encoding='utf-8-sig')))
    deliver = {r['货箱编号']: float(r['交付完成时刻（s）']) for r in dlv}
    site = {r['货箱编号']: r['服务区编号'] for r in dlv}
    sorties = []
    for r in srt:
        boxes = [b for b in r['货箱编号列表'].split(',') if b]
        sorties.append(dict(g=r['机型编号'], S=float(r['开始时刻（s）']), R=float(r['返回O01时刻（s）']),
                            ready=float(r['电池充满时刻（s）']), E=float(r['架次能耗（kWh）']),
                            boxes={b: site[b] for b in boxes}))
    F2 = sum(sc.BOXES[b].pri * c for b, c in deliver.items()) / W_TOTAL
    complete = len(deliver) == len(sc.BOXES)
    return sorties, deliver, F2, complete


def from_plan(js):
    seqs = {g: [Sortie(p[0], tuple(p[1]), {s: tuple(v) for s, v in p[2].items()}) for p in lst]
            for g, lst in js.items()}
    sch = decode(seqs)
    sorties = [dict(g=pl.g, S=pl.S, R=pl.R, ready=pl.ready, E=pl.sortie.E,
                    boxes={b: s for s in pl.sortie.route for b in pl.sortie.loads[s]}) for pl in sch.placed]
    ok = sch.pen == 0 and sch.ninf == 0 and len(sch.deliver) == len(sc.BOXES)
    return sorties, sch.deliver, sch.F2, ok


def main():
    res = ROOT / '03_结果'
    roots = [res / 'q2'] + sorted(p for p in (res / 'compare').glob('q2_*') if p.is_dir() and p.name != 'q2_lb')
    rows, skipped = [], []
    for base in roots:
        for f in sorted(base.rglob('sorties.csv')):
            d = f.parent
            if not (d / 'deliveries.csv').exists():
                continue
            sorties, deliver, F2, complete = from_files(d)
            if not complete:
                skipped.append([str(d.relative_to(res)), '文件', '货箱不全'])
                continue
            rows.append(check(str(d.relative_to(res)), '文件', sorties, deliver, F2, TOL_FILE))
        for f in sorted(base.rglob('archive*.csv')):
            if f.name == 'archive_points.csv':
                continue
            for r in csv.DictReader(open(f, encoding='utf-8-sig')):
                txt = (r.get('方案JSON') or r.get('plan_json') or '').strip()
                tag = r.get('idx') or r.get('id') or ''
                if not txt:
                    continue
                sorties, deliver, F2, ok = from_plan(json.loads(txt))
                if not ok:
                    skipped.append([f'{f.relative_to(res)}#{tag}', '存档解码', '解码后不可行'])
                    continue
                rows.append(check(f'{f.relative_to(res)}#{tag}', '存档解码', sorties, deliver, F2, TOL_DEC))
    hdr = ['方案', '来源类型', '架次数', 'F2_s',
           '最小余量_开始时刻-σ_s', '最小余量_占用-τ_s', '最小余量_电池周转-(τ+c)_s', '最小余量_能耗占比-e_min',
           '最小余量_交付-开始-a_s',
           '取到处_开始', '取到处_占用', '取到处_电池', '取到处_能耗', '取到处_交付', '违反数']
    with open(OUT / 'lb_check.csv', 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)
    lbf = OUT / 'lb_result.json'
    lb = json.loads(lbf.read_text(encoding='utf-8')).get('LB_F2') if lbf.exists() else None
    summ = dict(n_checked=len(rows), n_file=sum(r[1] == '文件' for r in rows),
                n_decoded=sum(r[1] == '存档解码' for r in rows), n_skipped=len(skipped), skipped=skipped[:50],
                total_violations=sum(r[-1] for r in rows),
                min_slack={h: min(r[4 + i] for r in rows) for i, h in enumerate(hdr[4:9])},
                min_F2=min(r[3] for r in rows), LB_F2=lb,
                all_F2_ge_LB=(all(r[3] >= lb - 1e-6 for r in rows) if lb is not None else None))
    (OUT / 'lb_check_summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in summ.items() if k != 'skipped'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
