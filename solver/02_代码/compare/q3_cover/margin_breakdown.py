# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题三冻结方案：门限统一收紧 m dB 时中断秒的分项。

只读复用 02_代码/sensitivity/q3/link_margin.py（其输出写到临时目录，不动 03_结果/sensitivity），
取全精度逐秒最优余量 best0（link_margin_1s.csv 只保留两位小数，直接按文件计数会在 m 附近差几秒），
按与 margin_curve.csv 相同的逐秒口径（best0 < m 记为中断秒）分项，分项之和等于 margin_curve 的中断秒数。

类别：
  中继接入段        该秒直连不可用，由余量最大的在服务中继保障，但余量 < m；
  服务窗端点（直连） 该秒直连可用但余量 < m，且这段连续的秒紧挨某个中继服务窗的建链时刻之前或撤离时刻之后（相距 ≤ 1 s）；
  直连其他          其余直连可用但余量 < m 的秒。

用法：python margin_breakdown.py [m1 m2 ...]      默认 m = 0.5 1.0
输出：03_结果/compare/q3_cover/margin_breakdown.csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import contextlib
import csv
import io
import runpy
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / '02_代码' / 'sensitivity' / 'q3' / 'link_margin.py'
Q3 = ROOT / '03_结果' / 'q3'
OUT = ROOT / '03_结果' / 'compare' / 'q3_cover'
MS = [float(x) for x in sys.argv[1:]] or [0.5, 1.0]

with tempfile.TemporaryDirectory() as tmp:
    argv0 = sys.argv
    sys.argv = [str(SCRIPT), str(Q3), tmp]
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(str(SCRIPT), run_name='__main__')
    sys.argv = argv0
best0, sid, tt, who0, state, relays = g['best0'], g['sid'], g['tt'], g['who0'], g['state'], g['relays']
curve = {float(r['m']): int(r['中断秒数']) for r in
         csv.DictReader(open(ROOT / '03_结果' / 'sensitivity' / 'q3' / 'margin_curve.csv', encoding='utf-8-sig'))}
route = {r['架次编号']: r['访问服务区顺序'] for r in csv.DictReader(open(Q3 / 'sorties.csv', encoding='utf-8-sig'))}
disp = {r['中继架次编号']: r.get('显示名', '') for r in csv.DictReader(open(Q3 / 'relay_sorties.csv', encoding='utf-8-sig'))}
edges = [(rl['a'], 'start', rl['id']) for rl in relays] + [(rl['e'], 'end', rl['id']) for rl in relays]


def runs(ts):
    """把排好序的整数秒分成连续段。"""
    out, cur = [], [ts[0]]
    for t in ts[1:]:
        if t == cur[-1] + 1:
            cur.append(t)
        else:
            out.append(cur); cur = [t]
    out.append(cur)
    return out


def edge_of(seg):
    for x, kind, rid in edges:
        if kind == 'start' and 0 <= x - seg[-1] <= 1.0:
            return f'{disp.get(rid, rid)} 建链（{x:.1f} s）之前'
        if kind == 'end' and 0 <= seg[0] - x <= 1.0:
            return f'{disp.get(rid, rid)} 撤离（{x:.1f} s）之后'
    return ''


rows = []
for m in MS:
    bad = best0 < m
    total = int(bad.sum())
    if m in curve:
        assert total == curve[m], (m, total, curve[m])
    groups = defaultdict(list)
    for i in np.flatnonzero(bad):
        g_ = 'G01' if who0[i] < 0 else relays[int(who0[i])]['id']
        groups[(str(sid[i]), str(state[i]), g_)].append(int(tt[i]))
    for (s_, st, g_), ts in sorted(groups.items(), key=lambda x: (x[0][1], -len(x[1]))):
        for seg in runs(sorted(ts)):
            if st == '中继':
                cat, note = '中继接入段', f'经 {disp.get(g_, g_)}'
            else:
                note = edge_of(seg)
                cat = '服务窗端点（直连）' if note else '直连其他'
                if not note and g_ != 'G01':
                    note = f'直连可用，但 {disp.get(g_, g_)} 余量更大'
            rows.append(dict(m_dB=m, 类别=cat, 运输架次编号=s_, 访问服务区顺序=route.get(s_, ''), 状态=st,
                             最优保障者=g_, 中断秒数=len(seg), 起始时刻_s=seg[0], 结束时刻_s=seg[-1], 说明=note))
    by = defaultdict(int)
    for r in rows:
        if r['m_dB'] == m:
            by[r['类别']] += r['中断秒数']
    print(f'm = {m} dB：中断 {total} 秒（margin_curve {curve.get(m)}），占 {total / len(best0) * 100:.1f}%；'
          + '，'.join(f'{k} {v} 秒' for k, v in sorted(by.items(), key=lambda x: -x[1])))

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / 'margin_breakdown.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print('写出', OUT / 'margin_breakdown.csv', len(rows), '行')
