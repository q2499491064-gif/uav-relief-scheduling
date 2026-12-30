# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 结果输出：运输（sorties/deliveries/battery_usage）、中继架次、通信保障、站址、联合指标。

总量只舍入一次：总能耗 = round(运输原值 + 中继原值, 4)，不用已舍入的运输能耗再相加。"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from common import scenario as sc
from common.charge import t_chg
from common.commcheck import RelayWin, comm_timeline
from common.relay import eval_relay
from common.sortie import eval_sortie

from q2.output import r1, sortie_ids, write_transport

RELAY_HDR = ['中继架次编号', '中继无人机编号', '能源组件编号', '开始时刻（s）', '悬停经度（°）', '悬停纬度（°）', '悬停海拔（m）',
             '建链完成时刻（s）', '服务结束时刻（s）', '返回O01时刻（s）', '架次能耗（kWh）', '站名', '悬停离地高度（m）',
             '悬停点地面DEM（m）', '巡航海拔（m）', '起飞时刻（s）', '到达悬停点时刻（s）', '服务时长（s）', '返航SOC（%）',
             '充电时长（s）', '组件充满时刻（s）', '下一架次最早开始（s）', '显示名']
COMM_HDR = ['运输架次编号', '通信阶段', '开始时刻（s）', '结束时刻（s）', '保障方式', '中继架次编号']


def _csv(path, hdr, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)


def relay_table(ss, plan):
    """评估中继计划、编号并分配能源组件。返回 [(rid, rs, ev, pack)]。"""
    items = []
    for rs in plan.sorties:
        s = ss.st[rs.st]
        items.append((rs, eval_relay(s.lon, s.lat, s.agl, rs.start, rs.end_req)))
    items.sort(key=lambda x: (x[0].start, x[0].rid))
    pack_ready = {p: 0.0 for p in sc.RELAY.packs}
    out = []
    for i, (rs, ev) in enumerate(items):
        pk = min(pack_ready, key=lambda k: (pack_ready[k] > rs.start + 1e-9, pack_ready[k], k))
        if pack_ready[pk] > rs.start + 1e-9:
            raise RuntimeError('能源组件不足')
        pack_ready[pk] = ev.ret + ev.t_chg
        out.append((f'Q3-R{i + 1:03d}', rs, ev, pk))
    return out


def display_name(name):
    """站的显示名（论文图表统一读此列）：ALL 组三站 → W″/E″/N″；ESS 组 → W′/E′/N1（与 N1 同址）；
    采用站址（W/E/N1/Np）不变。"""
    grp, _, role = name.rpartition('-')
    if grp.startswith('ALL'):
        return {'W': 'W″', 'E': 'E″', 'N': 'N″'}.get(role, name)
    if grp.startswith('ESS'):
        return {'W': 'W′', 'E': 'E′', 'N': 'N1'}.get(role, name)
    return name


def floor4(z):
    """悬停海拔向下取 4 位小数：四舍五入可能使读表复算的离地高度超过 300 m 上限。"""
    return math.floor(z * 1e4 + 1e-9) / 1e4


def write_q3(prob, plan, sch, out_dir: Path, extra: dict | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    ss = prob.ss
    rel = relay_table(ss, plan)
    rows = []
    for rid, rs, ev, pk in rel:
        P, s = ev.path, ss.st[rs.st]
        rows.append([rid, rs.rid, pk, r1(ev.start), round(P.lon, 7), round(P.lat, 7), floor4(P.z_h), r1(ev.ready),
                     r1(ev.serve_end), r1(ev.ret), round(ev.E, 4), s.name, P.h_agl, round(P.z_ground, 2),
                     round(P.H_r, 2), r1(ev.takeoff), r1(ev.arrive), r1(ev.T_serve), round(100 * ev.soc_end, 2),
                     r1(ev.t_chg), r1(ev.ret + ev.t_chg), r1(ev.ret + sc.RELAY.turn), display_name(s.name)])
    _csv(out_dir / 'relay_sorties.csv', RELAY_HDR, rows)
    wins = [RelayWin(rid, ev.path.lon, ev.path.lat, ev.path.z_h, ev.ready, ev.serve_end) for rid, rs, ev, pk in rel]
    # 通信保障：逐运输架次精确时间轴
    ids = sortie_ids(sch, 'Q3-T')
    crow, gap_total, n_sw, sec_rows = [], 0.0, 0, []
    for sid, pl in zip(ids, sch.placed):
        p = pl.sortie
        ev = eval_sortie(p.g, p.route, p.loads, start=pl.S)
        tl = comm_timeline(ev, wins)
        gap_total += tl.gap
        for t0, t1, stage, mode, rid in tl.segments:
            crow.append([sid, stage, r1(t0), r1(t1), mode, rid])
        # 逐秒状态（作图用）：取包含该整秒时刻的分段
        segs = tl.segments
        j = 0
        for t in range(math.ceil(ev.takeoff), math.floor(ev.ret) + 1):
            while j + 1 < len(segs) and segs[j][1] < t:
                j += 1
            s0 = segs[j]
            sec_rows.append([sid, t, s0[3], s0[4], s0[2]])
        n_sw += sum(1 for a, b in zip(tl.segments, tl.segments[1:]) if (a[3], a[4]) != (b[3], b[4]))
    _csv(out_dir / 'comm_phases.csv', COMM_HDR, crow)
    _csv(out_dir / 'comm_status_1s.csv', ['运输架次编号', '时刻（s）', '保障方式', '中继架次编号', '通信阶段'], sec_rows)
    g_rows = []
    for rid, rs, ev, pk in rel:
        for name, a, b in (('准备', ev.start, ev.takeoff), ('去程', ev.takeoff, ev.arrive), ('建链', ev.arrive, ev.ready),
                           ('服务', ev.ready, ev.serve_end), ('回程', ev.serve_end, ev.ret),
                           ('周转', ev.ret, ev.ret + sc.RELAY.turn)):
            g_rows.append([rid, rs.rid, pk, ss.st[rs.st].name, name, r1(a), r1(b), display_name(ss.st[rs.st].name)])
        g_rows.append([rid, 'O01', pk, ss.st[rs.st].name, '组件充电', r1(ev.ret), r1(ev.ret + ev.t_chg),
                       display_name(ss.st[rs.st].name)])
    _csv(out_dir / 'relay_gantt.csv', ['中继架次编号', '中继无人机编号', '能源组件编号', '站名', '阶段', '开始（s）', '结束（s）',
                                       '显示名'], g_rows)
    _csv(out_dir / 'stations.csv', ['站名', '经度', '纬度', '离地高度m', '悬停海拔m', '地面DEMm', '显示名'],
         [[s.name, s.lon, s.lat, s.agl, round(s.z, 2), round(s.z - s.agl, 2), display_name(s.name)] for s in ss.st])
    Er = sum(ev.E for _, _, ev, _ in rel)
    Rr = max((ev.ret for _, _, ev, _ in rel), default=0.0)
    m = write_transport(sch, out_dir, 'Q3-T', extra)
    m.update({
        '运输Cmax_s': m['Cmax_s'],
        '中继最晚返回_s': r1(Rr),
        'Cmax_s': r1(max(sch.Cmax, Rr)),
        '运输能耗_kWh': m['总能耗_kWh'],
        '中继能耗_kWh': round(Er, 4),
        '总能耗_kWh': round(sch.E + Er, 4),        # 原值求和后只舍入一次
        '运输架次数': m['架次数'],
        '中继架次数': len(rel),
        '通信中断总时长_s': round(gap_total, 3),
        '保障者切换次数': n_sw,
    })
    (out_dir / 'metrics.json').write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding='utf-8')
    return m
