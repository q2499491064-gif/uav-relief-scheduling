# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""“余量–可行性”权衡表 → 03_结果/sensitivity/q3/robust/tradeoff.csv（只汇总已算结果，不重算）。

每个站组一行：角色结构 / 站点 / 各站回传余量 / 静态可承受统一收紧量（site_margins.json：三站同时在岗时各服务区单站往返
链路余量的最小值）/ 最弱服务区 / 接入冗余与单站失效（redundancy.json，m=0）/ 动态筛查（robust_screen 或 robust_explore）/
最好可行点（本研究 ALNS 实测；采用组另列主流程正式解）。
    python robust_tradeoff.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robust_common as rc  # noqa: E402

S = rc.OUT / 'sites'


def _j(p):
    p = Path(p)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def run_txt(tag):
    mt = _j(rc.OUT / tag / 'metrics.json')
    val = _j(rc.OUT / tag / 'robust_validation.json')
    if not mt:
        runs = _j(rc.OUT / tag / 'runs.json')
        if runs:
            return '全部 T1 不可行（ALNS 罚值 ' + ','.join(str(round(x['metrics'].get('pen', 0))) for x in runs['runs']) + '）'
        return ''
    s = (f"{tag}：F2={mt['F2_加权平均送达时刻_s']} Cmax={mt['Cmax_s']} 架次={mt['运输架次数']}+{mt['中继架次数']} "
         f"E={mt['总能耗_kWh']}")
    if val:
        s += f"；逐秒最小余量 {val['link_margin']['min_margin']:.3f} dB"
    return s


def explore_txt(name):
    ex = _j(S / name)
    if not ex:
        return ''
    ok = [r for r in ex['results'] if r['pass_T1']]
    if not ok:
        return f"m={ex['m']:g} 不通过（6 种角色排列 × T1 1000–4500 均有服务区赶不上时限）"
    return f"m={ex['m']:g} 通过（{len(ok)}/6 种角色排列；T1≈{sorted({t.split('.')[0] for r in ok for t in r['pass_T1']})}）"


def screen_txt(name):
    sc_ = _j(S / name)
    if not sc_:
        return ''
    ok = [t.split('.')[0] for t, v in sc_.get('T1', {}).items() if v['pass_']]
    bad = sorted({s for v in sc_.get('T1', {}).values() for s in v['bad_sites']})
    return (f"m={sc_['m']:g} P1 T1∈{{3000..4500}}：" + (f"通过（T1={ok}）" if ok else f"不通过（{','.join(bad)} 赶不上时限）"))


GROUPS = [
    # 名称, site_margins 键, redundancy 键, 结构, 动态筛查说明来源, 本研究 ALNS 目录, 备注
    ('W/E/N1（所选站组）', 'W/E/N1（v2 原采用组）', 'W/E/N1（v2 原采用组）', 'P1：W 全程；E 至 T1；N1 其后',
     ['screen_formal_m0.json', 'screen_formal_m1.json'], ['m0_formal', 'm1_formal'],
     '所选站组早期正式解：F2=2599.95（F2*=2595.19）Cmax=7041.7 架次 24+3 E=76.49'),
    ('ALL 组（备选站组）', 'ALL 组（现采用组）', 'ALL 组（现采用组）', 'P7：N 全程；E 至 T1；W 其后',
     ['screen_altALL_m0.json', 'explore_m0_ALLgroup.json', 'explore_m1_ALLgroup.json', 'explore_m1.5_ALLgroup.json'],
     ['m0_ALLgroup'],
     '备选站组早期采用解：F2=2619.12 Cmax=6311.8 架次 27 E=74.40'),
    ('W′/E′/N1（ESS 能耗最优）', 'W′/E′/N1（ESS能耗最优）', None, '任意排列',
     ['screen_altESS_m0.json', 'explore_m0_WpEpN1.json', 'explore_m1_WpEpN1.json'], [],
     '同预算 P1、T1=3000：不可行（pen=2243）'),
    ('本研究 m=0（灵活性优先）', '本研究m0灵活', None, 'P1', [], ['m0'], ''),
    ('本研究 m=1（灵活性优先）', '本研究m1灵活', None, 'P1', [], ['m1'], ''),
    ('本研究 m=1.4（灵活性优先）', '本研究m1.4灵活', None, 'P1', [], ['m1.4'], ''),
    ('本研究 m=2（早换站）', '本研究m2早换站', None, 'P1 早换站＝P7 型：北站全程；东站至 T1；西站其后',
     ['explore_m2.json'], ['m2_early'], ''),
    ('本研究 m=2.5（早换站）', '本研究m2.5早换站', None, '同上', ['explore_m2.5.json'], ['m2.5_early'], ''),
]


def main():
    sm = _j(rc.OUT / 'site_margins.json') or {}
    rd = (_j(rc.OUT / 'redundancy.json') or {}).get('0', {})
    rows = []
    for name, smk, rdk, struct, scr, tags, note in GROUPS:
        g = sm.get(smk, {})
        bh = g.get('backhaul', {})
        r = {'站组': name, '角色结构/计划族': struct,
             '各站回传余量dB': '/'.join(f'{k}:{v:.2f}' for k, v in bh.items()),
             '最小回传余量dB': round(min(bh.values()), 3) if bh else '',
             '静态可承受统一收紧量dB': g.get('m_static', ''),
             '最弱服务区(单站往返余量dB)': '，'.join(f"{s}:{g['sites'][s]['route_margin']:.2f}" for s in g.get('weakest', [])[:3]),
             '悬停点≥2站覆盖的服务区(m=0)': (f"{rd[rdk]['hover_multi_covered']}/{len(rd[rdk]['need_relay_sites'])}"
                                         if rdk and rdk in rd else ''),
             '单站失效后可保障服务区(m=0)': (json.dumps(rd[rdk]['single_failure'], ensure_ascii=False)
                                        if rdk and rdk in rd else ''),
             '动态可行性筛查': '；'.join(x for x in (screen_txt(n) if n.startswith('screen') else explore_txt(n)
                                                   for n in scr) if x),
             '本研究ALNS实测(同预算:4×T1×300s×1种子)': '；'.join(x for x in (run_txt(t) for t in tags) if x),
             '备注': note}
        rows.append(r)
    with open(rc.OUT / 'tradeoff.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r['站组'], '|', r['最小回传余量dB'], '|', r['静态可承受统一收紧量dB'], '|', r['本研究ALNS实测(同预算:4×T1×300s×1种子)'][:90])
    print('写出', rc.OUT / 'tradeoff.csv')


if __name__ == '__main__':
    main()
