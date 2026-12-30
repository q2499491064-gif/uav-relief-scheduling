# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""从某次 M3 运行的存档（archive.csv）中取出指定方案，用统一解码器重算并导出四张表，再用 check_all 校验。

    cd 02_代码
    python compare/q2_cpsat/export_pick.py --run B_v16 --pick minF2 [--out best_F2]
    python compare/q2_cpsat/export_pick.py --run B_v16 --idx 7 --out pick7

--pick minF2：存档中 F2 最小（按 F2→Cmax→N→E）的非支配解；--idx：指定存档行号（该行须带方案 JSON，即非支配解）。
输出：03_结果/compare/q2_cpsat/runs/<run>/<out>/（sorties.csv、deliveries.csv、battery_usage.csv、metrics.json、
solution.json、校验报告.md）。
"""
from __future__ import annotations

import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from common import paths  # noqa: E402
from compare.q2_cpsat import pool as P  # noqa: E402
from q2.core import decode  # noqa: E402
from q2.output import write_transport  # noqa: E402
from validate.check_all import check_q2  # noqa: E402

OUT = CODE.parent / '03_结果' / 'compare' / 'q2_cpsat'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--pick', default='minF2', choices=['minF2'])
    ap.add_argument('--idx', type=int, default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    run_dir = OUT / 'runs' / a.run
    with open(run_dir / 'archive.csv', encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if (r.get('方案JSON') or '').strip()]
    if a.idx is not None:
        row = next(r for r in rows if int(r['idx']) == a.idx)
    else:
        row = min(rows, key=lambda r: (float(r['F2']), float(r['Cmax']), int(r['N']), float(r['E'])))
    seqs = P.seqs_from_json(json.loads(row['方案JSON']))
    sch = decode(seqs)
    name = a.out or (f'best_F2' if a.idx is None else f'pick{a.idx}')
    out = run_dir / name
    if out.exists():
        shutil.rmtree(out)
    info = {'方法': 'M3 集合划分数学启发式（存档方案导出）', '运行名': a.run, '存档行': int(row['idx']), '存档阶段': row['阶段'],
            '存档记录值': {k: row[k] for k in ('F2', 'Cmax', 'N', 'E')}}
    write_transport(sch, out, 'Q2-T', info)
    (out / 'solution.json').write_text(json.dumps(
        {g: [[p.g, list(p.route), {s: list(v) for s, v in p.loads.items()}] for p in lst] for g, lst in seqs.items()},
        ensure_ascii=False), encoding='utf-8')
    rep = check_q2(out, f'Q2 格式结果：{paths.rel(out)}')
    (out / '校验报告.md').write_text('# 校验报告\n\n' + rep.md(), encoding='utf-8')
    m = sch.metrics
    print(f'{a.run} 存档行 {row["idx"]}（{row["阶段"]}）-> {out}')
    print(f'  N={m.N} F1={m.F1:.3f} F2={m.F2:.3f} Cmax={m.Cmax:.1f} E={m.E:.4f} pen={m.pen} '
          f'校验{"通过（0 违例）" if rep.ok else "失败：" + "；".join(rep.errors[:3])}')


if __name__ == '__main__':
    main()
