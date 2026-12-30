# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""关键链（供作图）：从已冻结方案中找出决定运输层完成时间 C_max 的架次链。只读结果表，不改方案。

    python -m export.critical_chain          # 问题二、问题三都做
    python -m export.critical_chain q3

输入：03_结果/<q>/sorties.csv（问题三另读 metrics.json，用于说明总 C_max 与运输层 C_max 的关系）。
输出：03_结果/<q>/critical_chain.csv（从链首到链尾）与 critical_chain.json（判据与汇总）。

判据（与解码器 q2/core.py、q3/joint.py 的开始时刻规则一致）：
  架次 p 的开始时刻 S_p = ceil0.1(max(B_u, B_b))，问题三还须落在通信可行窗口内（窗口由中继计划决定）。
  - B_u = 同一无人机上一架次的返回时刻（无人机 [S, R) 占用，返回后即可开始下一架次，准备时间已含换电）；
  - B_b = 同一电池上一架次的充满时刻（电池 [S, R + t_chg) 占用）；
  没有上一架次时取 0。
  前驱 = 取值较大的那一个（零松弛）；两者相等时记"同机周转、同电池充电"，沿无人机回溯。
  架次表的时刻保留 1 位小数（充满时刻 = 返回 + 充电时长，舍入后可差 0.05 s），再加上开始时刻向上取整的 0.1 s，
  所以 S_p − max(B_u, B_b) ≤ 0.15 s 即认为零松弛。
  若 S_p 比 max(B_u, B_b) 晚 0.15 s 以上，说明开始时刻由通信窗口决定（问题三：须等中继覆盖），运输层的链到此为止。
  从返回时刻等于运输层 C_max 的架次出发逆向回溯，直到链首（0 时刻开始，或由通信窗口决定开始）。
链长 = 链尾返回时刻 = 链首开始时刻 + Σ往返时间 + Σ充电时间（电池前驱）+ Σ等待。
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402

EPS = 1e-6
TOL = 0.15                   # 零松弛的容差：开始时刻向上取整 0.1 s + 架次表 1 位小数的舍入 0.05 s
UAV, BAT, BOTH, WIN, HEAD = '同机周转', '同电池充电', '同机周转、同电池充电', '通信窗口（等中继覆盖）', '链首（0 时刻开始）'


def ceil01(t):
    return math.ceil(t * 10.0 - 1e-6) / 10.0


def load(q):
    with open(paths.RESULTS / q / 'sorties.csv', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    return [dict(id=r['架次编号'], uav=r['无人机编号'], g=r['机型编号'], bat=r['电池编号'],
                 S=float(r['开始时刻（s）']), R=float(r['返回O01时刻（s）']), full=float(r['电池充满时刻（s）']),
                 chg=float(r['充电时长（s）']), route=r['访问服务区顺序']) for r in rows]


def predecessors(rows):
    """每个架次的开始时刻由谁决定：返回 {架次编号: dict(type, pred, bound, wait)}"""
    prev_u, prev_b = {}, {}
    for key, d in (('uav', prev_u), ('bat', prev_b)):
        last = {}
        for r in sorted(rows, key=lambda x: (x['S'], x['id'])):
            d[r['id']] = last.get(r[key])
            last[r[key]] = r
    out, bad = {}, []
    for r in rows:
        pu, pb = prev_u[r['id']], prev_b[r['id']]
        bu = pu['R'] if pu else 0.0
        bb = pb['full'] if pb else 0.0
        if pu and pu['R'] > r['S'] + EPS or pb and pb['full'] > r['S'] + EPS:
            bad.append(r['id'])                              # 资源占用重叠：方案本身不可行（不应出现）
        s0 = ceil01(max(bu, bb))
        if r['S'] > max(bu, bb) + TOL + EPS:
            t, pred, bound = WIN, None, max(bu, bb)
        elif not pu and not pb:
            t, pred, bound = HEAD, None, 0.0
        elif abs(bu - bb) <= EPS and pu and pb:
            t, pred, bound = BOTH, pu, bu
        elif bu > bb:
            t, pred, bound = UAV, pu, bu
        else:
            t, pred, bound = BAT, pb, bb
        out[r['id']] = dict(type=t, pred=pred, bound=bound, wait=round(r['S'] - bound, 3), s0=s0)
    return out, bad


def chain(q):
    rows = load(q)
    info, bad = predecessors(rows)
    if bad:
        raise SystemExit(f'{q}：资源占用重叠 {bad}，方案与开始时刻规则不符，停止')
    cmax = max(r['R'] for r in rows)
    tails = sorted((r for r in rows if abs(r['R'] - cmax) <= EPS), key=lambda r: r['id'])
    seq, cur = [], tails[0]
    while cur is not None:
        seq.append(cur)
        cur = info[cur['id']]['pred']
    seq.reverse()
    out = []
    for k, r in enumerate(seq, 1):
        it = info[r['id']]
        out.append({'序号': k, '架次编号': r['id'], '无人机编号': r['uav'], '电池编号': r['bat'],
                    '开始（s）': r['S'], '结束（s）': r['R'],
                    '与前驱之间的等待（s）': it['wait'], '前驱约束类型': it['type'],
                    '前驱架次编号': it['pred']['id'] if it['pred'] else '',
                    '前驱约束时刻（s）': round(it['bound'], 3),
                    '机型编号': r['g'], '电池充满时刻（s）': r['full'], '访问服务区顺序': r['route']})
    head = seq[0]
    fly = sum(r['R'] - r['S'] for r in seq)
    charge = sum(info[r['id']]['pred']['chg'] for r in seq[1:] if info[r['id']]['type'] == BAT)
    wait = sum(info[r['id']]['wait'] for r in seq[1:]) + (head['S'] - info[head['id']]['bound'])
    # 链首之前：0 时刻开始为 0；由通信窗口决定时，链首开始时刻 = 资源就绪时刻 + 等待
    lead = info[head['id']]['bound'] if info[head['id']]['type'] == WIN else 0.0
    L = seq[-1]['R']
    summ = {
        '问题': q, '运输层C_max_s': cmax, '链尾架次': seq[-1]['id'],
        '返回时刻等于C_max的架次': [r['id'] for r in tails],
        '链首架次': head['id'], '链首开始时刻_s': head['S'], '链首约束': info[head['id']]['type'],
        '链长_s': L, '链上架次数': len(seq),
        '链上无人机': sorted({r['uav'] for r in seq}), '链上电池': sorted({r['bat'] for r in seq}),
        '往返时间合计_s': round(fly, 3), '充电时间合计_s': round(charge, 3), '等待合计_s': round(wait, 3),
        '链首之前_资源就绪时刻_s': round(lead, 3), '等待占比': round(wait / L, 6) if L else 0.0,
        '各类前驱个数': {t: sum(1 for r in seq if info[r['id']]['type'] == t) for t in (HEAD, UAV, BAT, BOTH, WIN)},
        '分解核对': f'{lead:.1f} + {fly:.1f} + {charge:.1f} + {wait:.1f} = {lead + fly + charge + wait:.1f}（链长 {L:.1f}）',
        '全体架次的前驱类型统计': {t: sum(1 for v in info.values() if v['type'] == t) for t in (HEAD, UAV, BAT, BOTH, WIN)},
        '判据': ('开始时刻 S_p = ceil0.1(max(B_u, B_b))（问题三另须落在通信可行窗口内）；B_u 为同一无人机上一架次的返回时刻，'
                 'B_b 为同一电池上一架次的充满时刻，没有则取 0。前驱取较大者，相等时沿无人机回溯；'
                 'S_p − max(B_u, B_b) ≤ 0.15 s 即为零松弛（开始时刻向上取整 0.1 s，架次表时刻保留 1 位小数另有 0.05 s 舍入）；'
                 '晚 0.15 s 以上记为通信窗口，运输层的链到此为止。从返回时刻等于运输层 C_max 的架次逆向回溯到链首。'
                 '"等待"= 开始时刻 − 前驱约束时刻（含向上取整与通信窗口等待）；电池前驱的充电时间单列，不算等待。'),
        '数据来源': f'03_结果/{q}/sorties.csv（冻结方案导出的架次表，只读）',
    }
    assert abs(lead + fly + charge + wait - L) < 0.05 + 0.1 * len(seq), summ['分解核对']
    if q == 'q3':
        m = json.loads((paths.RESULTS / q / 'metrics.json').read_text(encoding='utf-8'))
        with open(paths.RESULTS / q / 'relay_sorties.csv', encoding='utf-8-sig', newline='') as f:
            rl = max(csv.DictReader(f), key=lambda r: float(r['返回O01时刻（s）']))
        summ['说明'] = (f'问题三的 C_max = {m["Cmax_s"]} s，取运输层最晚返回 {m["运输Cmax_s"]} s 与中继最晚返回 '
                       f'{m["中继最晚返回_s"]} s（中继架次 {rl["中继架次编号"]}，服务到 {rl["服务结束时刻（s）"]} s 后返回 O01）'
                       f'中的较大者；本表只取运输层。')
    return out, summ


def main(qs):
    for q in qs:
        rows, summ = chain(q)
        d = paths.RESULTS / q
        with open(d / 'critical_chain.csv', 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (d / 'critical_chain.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'{q}：关键链 {summ["链上架次数"]} 个架次，{summ["链首架次"]} → {summ["链尾架次"]}，链长 {summ["链长_s"]} s；'
              f'往返 {summ["往返时间合计_s"]} s，充电 {summ["充电时间合计_s"]} s，等待 {summ["等待合计_s"]} s'
              f'（占 {summ["等待占比"]:.2%}）→ {d / "critical_chain.csv"}')


if __name__ == '__main__':
    main(sys.argv[1:] or ['q2', 'q3'])
