# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""汇总 → 03_结果/sensitivity/q3/robust/summary.csv

每行 = 一个余量 m（及其求解方案，若有）。列：13 个基本列 + 补充列。
    python robust_report.py
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robust_common as rc  # noqa: E402

HDR = ['m', '需求点数', '候选数', '最少站数', '是否可构成P1结构', '站点(名称:经度,纬度,离地,回传余量)', 'F2', '联合Cmax',
       '运输/中继架次', '总能耗', '中继能耗', '独立验证最小余量', 'check_all违例数',
       '方案目录', '换站时刻T1', 'ΔF2(相对m=0同预算)', '需求点数_ESS', '最少站数_ESS', 'P1级别(T1∈3000–4500)',
       '早换站动态筛查(T1∈1200–2100)', 'check_all违例数(原门限)', '精细复核无保障点(收紧/原门限)',
       '逐秒低于m的秒数(孤立单秒闪断)', '说明']

# (m, 结果目录名或 None, 说明)
ROWS = [
    (0, 'm0_formal', 'v2 正式站址 W/E/N1（W 离地 250；该站组自身为 B 级）同预算对照'),
    (0, 'm0_ALLgroup', '冻结方案的 ALL 组站址（P7：N 全程、E 至 T1、W 其后；T1∈1400–1700）同预算对照；该站组静态仅可承受 0.08 dB'),
    (0, 'm0', '本研究 m=0 灵活性优先选址（A 级）'),
    (1, 'm1', '灵活性优先（A 级：E 仍为原 E 站，回传余量 1.10 dB）'),
    (1, 'm1_formal', 'v2 站址不动、只收紧 1 dB（该站组此时为 C 级）'),
    (1.1, None, '二分点'),
    (1.25, None, '二分点'),
    (1.4, 'm1.4', '网格上 P1（T1∈3000–4500）可行的最大 m'),
    (1.5, 'm1.5_early', 'P1 A–D 级不可行；早换站方案'),
    (2, 'm2_early', 'P1 A–D 级不可行；早换站方案'),
    (2.5, 'm2.5_early', 'P1 A–D 级不可行；早换站方案'),
    (3, None, '三站不能覆盖全部单站往返航段（静态需 4 站）'),
    (4, None, '同上'),
    (6, None, '同上'),
]


def _j(p):
    p = Path(p)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def p1_text(s, ex):
    if not s:
        return '', '', ''
    lv = [k for k in ('A', 'B', 'C', 'D') if s.get('P1', {}).get(k, {}).get('status') == 'ok']
    txt = {'A': 'A级(S004多点航段后段也可飞)', 'B': 'B级(=正式方案结构)', 'C': 'C级(仅保证单站往返)',
           'D': 'D级(按时限分段)'}
    main = ('是：' + txt[lv[0]]) if lv else '否(A–D级均无解)'
    early = ''
    if ex:
        ok = [r for r in ex['results'] if r['pass_T1']]
        early = (f"通过（{len(ok)}/6 种角色排列，T1∈{sorted({t.split('.')[0] for r in ok for t in r['pass_T1']})}）"
                 if ok else '不通过')
    return main, early, ''.join(lv) or '无'


def row_for(m, tag, note, base_F2=None):
    s = _j(rc.OUT / 'sites' / f'sites_m{m:g}_s4.json')
    ex = _j(rc.OUT / 'sites' / f'explore_m{m:g}.json')
    d = rc.OUT / tag if tag else None
    met = _j(d / 'metrics.json') if d else None
    val = _j(d / 'robust_validation.json') if d else None
    sol = _j(d / 'solution.json') if d else None
    r = {k: '' for k in HDR}
    r['m'] = m
    r['说明'] = note
    if s:
        r['需求点数'] = s['n_need_ALL']
        r['需求点数_ESS'] = s['n_need_ESS']
        r['候选数'] = s['n_cand']
        ca = s.get('cover_ALL', {}).get('k_min')
        ce = s.get('cover_ESS', {}).get('k_min')
        r['最少站数'] = ca if ca is not None else f'{ce}(ESS)'
        r['最少站数_ESS'] = ce
        main, early, lv = p1_text(s, ex)
        r['是否可构成P1结构'] = main + (f'；早换站：{early}' if early and not main.startswith('是') else '')
        r['P1级别(T1∈3000–4500)'] = lv
        r['早换站动态筛查(T1∈1200–2100)'] = early
    st = sol.get('stations') if sol else None
    if st is None and s:
        roles = (s.get('flex') or {}).get('roles') or (s.get('P1', {}).get('D', {}) or {}).get('roles')
        if roles:
            rn = {'W': 'W', 'E': 'E', 'N': 'N1'}
            st = {rn[k]: [f'{k}-m{m:g}', v['lon'], v['lat'], v['agl']] for k, v in roles.items()}
    if st:
        from q3.commprof import Station
        parts = []
        for role in ('W', 'E', 'N1'):
            v = st[role]
            S = Station(v[0], float(v[1]), float(v[2]), float(v[3]))
            parts.append(f'{v[0]}:{float(v[1]):.5f},{float(v[2]):.5f},{float(v[3]):g}m,{rc.backhaul_margin(S.pos):.2f}dB')
        r['站点(名称:经度,纬度,离地,回传余量)'] = '; '.join(parts)
    if met:
        r['F2'] = met['F2_加权平均送达时刻_s']
        r['联合Cmax'] = met['Cmax_s']
        r['运输/中继架次'] = f"{met['运输架次数']}/{met['中继架次数']}"
        r['总能耗'] = met['总能耗_kWh']
        r['中继能耗'] = met['中继能耗_kWh']
        r['方案目录'] = str(d.relative_to(rc.ROOT))
        r['换站时刻T1'] = met.get('方法', '').split('T1=')[-1].rstrip('）') if 'T1=' in met.get('方法', '') else ''
        if base_F2:
            r['ΔF2(相对m=0同预算)'] = f"{met['F2_加权平均送达时刻_s'] - base_F2:+.1f} s ({(met['F2_加权平均送达时刻_s'] / base_F2 - 1) * 100:+.2f}%)"
    elif tag and d and (d / 'runs.json').exists():
        runs = _j(d / 'runs.json')
        r['F2'] = '全部 T1 不可行（pen>0）'
        pens = [x['metrics'].get('pen') for x in runs['runs']]
        r['说明'] = note + f'；ALNS 罚值 {pens}'
    if val:
        lm = val['link_margin']
        r['独立验证最小余量'] = round(lm['min_margin'], 3)
        r['逐秒低于m的秒数(孤立单秒闪断)'] = f"{lm['n_below']}({lm['n_flicker']})"
        r['check_all违例数'] = val['check_all_收紧门限']['n_errors']
        r['check_all违例数(原门限)'] = val['check_all_原门限']['n_errors']
        tight = val.get(f'microgap_m{round(m - 0.01, 4):g}') if m > 0 else None
        strict = val.get(f'microgap_m{m:g}', {})
        mg0 = val.get('microgap_m0', {}).get('n_unprotected', '')
        if tight:
            txt = f"{tight['n_unprotected']}(m−0.01)"
            if strict and strict.get('n_unprotected'):
                txt += f"；严格 m 时 {strict['n_unprotected']}（贴门限数值误差）"
        else:
            txt = f"{strict.get('n_unprotected', '')}"
        r['精细复核无保障点(收紧/原门限)'] = f'{txt} / {mg0}'
    return r


if __name__ == '__main__':
    cands = [x['F2_加权平均送达时刻_s'] for x in (_j(rc.OUT / t / 'metrics.json') for t in ('m0_formal', 'm0', 'm0_ALLgroup'))
             if x]
    base_F2 = min(cands) if cands else None
    rows = [row_for(m, t, n, base_F2) for m, t, n in ROWS]
    with open(rc.OUT / 'summary.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=HDR)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: r[k] for k in ('m', '最少站数', '是否可构成P1结构', 'F2', '联合Cmax', '独立验证最小余量', 'check_all违例数')})
    print('写出', rc.OUT / 'summary.csv')
