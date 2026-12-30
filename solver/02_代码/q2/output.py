# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""运输调度结果输出（Q2 / Q3 共用）：sorties.csv、deliveries.csv、battery_usage.csv、metrics.json。
CSV 用 UTF-8-BOM；时刻保留 0.1 s，能耗 4 位小数，SOC 2 位小数（%）。"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from common import scenario as sc
from common.metrics import delivery_metrics

SORTIE_HDR = ['架次编号', '无人机编号', '机型编号', '电池编号', '开始时刻（s）', '访问服务区顺序', '返回O01时刻（s）',
              '架次能耗（kWh）', '起飞时刻（s）', '各站到达时刻（s）', '各站离开时刻（s）', '货箱编号列表', '箱数',
              '总质量（kg）', '总体积（m³）', '往返时间（s）', '返航SOC（%）', '充电时长（s）', '电池充满时刻（s）']
DELIV_HDR = ['货箱编号', '架次编号', '服务区编号', '交付完成时刻（s）', '物资类型', '应急优先系数', '期望送达时间（s）',
             '硬时限（s）', '延迟（s）', '是否准时', '机型编号', '无人机编号']
BAT_HDR = ['电池编号', '机型编号', '架次编号', '无人机编号', '占用开始（s）', '返回时刻（s）', '返航SOC（%）',
           '充电时长（s）', '充满时刻（s）']


def r1(x):
    return round(float(x) + 1e-9, 1)


def sortie_ids(sch, prefix='Q2-T'):
    return [f'{prefix}{i + 1:03d}' for i in range(len(sch.placed))]


def write_transport(sch, out_dir: Path, prefix='Q2-T', extra_metrics: dict | None = None):
    """写运输架次、逐箱交付、电池占用与指标。sch.placed 已按开始时刻排序。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = sortie_ids(sch, prefix)
    rows_s, rows_b = [], []
    for sid, pl in zip(ids, sch.placed):
        p = pl.sortie
        T = sc.TYPES[p.g]
        takeoff = pl.S + T.prep + T.load * p.n
        arr, dep = [], []
        t = takeoff
        # 由剖面偏移还原各站到达/离开时刻
        for k, s in enumerate(p.route):
            dep_t = pl.S + p.offs[k]
            arr_t = dep_t - (T.hb + T.hk * len(p.loads[s]))
            arr.append(f'{s}:{r1(arr_t)}')
            dep.append(f'{s}:{r1(dep_t)}')
        rows_s.append([sid, pl.uav, p.g, pl.bat, r1(pl.S), '-'.join(['O01', *p.route, 'O01']), r1(pl.R),
                       round(p.E, 4), r1(takeoff), ';'.join(arr), ';'.join(dep), ','.join(p.boxes()), p.n,
                       round(p.mass, 3), round(p.vol, 4), r1(pl.R - pl.S), round(100 * p.soc, 2), r1(p.chg),
                       r1(pl.ready)])
        rows_b.append([pl.bat, p.g, sid, pl.uav, r1(pl.S), r1(pl.R), round(100 * p.soc, 2), r1(p.chg), r1(pl.ready)])
    rows_d = []
    sid_of = {}
    for sid, pl in zip(ids, sch.placed):
        for b in pl.sortie.boxes():
            sid_of[b] = (sid, pl)
    for b in sc.BOX_IDS:
        sid, pl = sid_of[b]
        bx = sc.BOXES[b]
        C = sch.deliver[b]
        late = max(0.0, C - bx.due)
        rows_d.append([b, sid, bx.site, r1(C), sc.CAT_NAME[bx.cat], bx.pri, bx.due,
                       '' if bx.hard_dl == float('inf') else bx.hard_dl, r1(late), int(late <= 1e-6), pl.g, pl.uav])
    rows_b.sort(key=lambda r: (r[0], r[4]))
    for name, hdr, rows in (('sorties.csv', SORTIE_HDR, rows_s), ('deliveries.csv', DELIV_HDR, rows_d),
                            ('battery_usage.csv', BAT_HDR, rows_b)):
        with open(out_dir / name, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(rows)
    m = metrics_dict(sch)
    if extra_metrics:
        m.update(extra_metrics)
    (out_dir / 'metrics.json').write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding='utf-8')
    return m


def metrics_dict(sch) -> dict:
    dm = delivery_metrics(sch.deliver)
    by = {g: [pl for pl in sch.placed if pl.g == g] for g in 'ABC'}
    return {
        'F1_加权延迟': round(dm['F1'], 3),
        'F2_加权平均送达时刻_s': round(dm['F2'], 3),
        'F1prime_加权送达时刻和': round(dm['F1_prime'], 1),
        '准时率': round(dm['on_time_rate'], 4),
        '延迟箱数': dm['n_late'],
        '最大延迟_s': round(dm['max_late'], 1),
        '硬时限违约': [list(x) for x in dm['hard_violations']],
        'Cmax_s': r1(sch.Cmax),
        '总能耗_kWh': round(sch.E, 4),
        '架次数': sch.N,
        '分机型架次数': {g: len(v) for g, v in by.items()},
        '分机型能耗_kWh': {g: round(sum(pl.sortie.E for pl in v), 4) for g, v in by.items()},
        '最后交付时刻_s': r1(dm['last_delivery']),
        '生成时间': time.strftime('%Y-%m-%d %H:%M:%S'),
    }


def sol_json(sol):
    """{g: [(g, route, loads)]} → 可 JSON 序列化的形式（route 为列表，loads 为 {站: [箱]}）。"""
    return {g: [[p[0], list(p[1]), {s: list(v) for s, v in p[2].items()}] for p in lst] for g, lst in sol.items()}


def save_seed(out_dir: Path, sch, sol, meta: dict, archive=(), prefix='Q2-T', writer=None):
    """单个种子的完整留档：
        solution.json（meta + sol）、sorties/deliveries/battery_usage/metrics（writer 缺省为 write_transport）、
        archive.csv（外部非支配存档：idx, F2, Cmax, N, E, 方案JSON；只含 pen=0 且 F1=0 的解）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'solution.json').write_text(json.dumps({'meta': meta, 'sol': sol_json(sol)}, ensure_ascii=False),
                                           encoding='utf-8')
    m = (writer or (lambda d, e: write_transport(sch, d, prefix, e)))(out_dir, meta)
    with open(out_dir / 'archive.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['idx', 'F2', 'Cmax', 'N', 'E', '方案JSON'])
        for k, (v, sq) in enumerate(archive):
            w.writerow([k, round(v[0], 4), round(v[1], 2), v[2], round(v[3], 5),
                        json.dumps(sol_json(sq), ensure_ascii=False, separators=(',', ':'))])
    return m
