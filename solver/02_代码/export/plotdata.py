# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""作图数据（供论文作图）：由结果表生成（运输路线、调度时序、资源占用、通信保障、任务分区五类图的数据导全）
    soc_timeline.csv        各电池 SOC 随时间（任务中按航段累计能耗折线下降；返航后按两段式充电折线回升）   资源占用
    routes_geo.csv          各架次访问节点序列及经纬度（路线图）                                           运输路线
    uav_gantt.csv           各无人机架次区间（甘特图）                                                     调度时序
    resource_occupancy.csv  每 10 s：各机型执行架次的无人机数、使用中/充电中/满电待用电池数（Q3 另含中继机与能源组件） 资源占用
    leg_profile.csv         方案用到的各航段三维航迹剖面（每 100 m/20 m 一点：经纬度、飞行海拔、地面 DEM、G01 直连可用） 运输路线/通信保障
  仅 Q3：
    comm_share_timeline.csv 每秒：在空运输架次数、直连数、中继数、各中继架次保障数                          通信保障
    site_assurance.csv      各服务区交接时段的保障来源（直连/各站中继时长）与能覆盖交接悬停点的站              任务分区
    relay_geo.csv           中继架次路线（O01 → 悬停点 → O01）的经纬度与巡航/悬停海拔                        运输路线

    python -m export.plotdata q2       # 或 q3
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402
from common import scenario as sc  # noqa: E402
from common.sortie import eval_sortie, parse_route  # noqa: E402


def read_csv(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def _w(p, hdr, rows):
    with open(p, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)


def main(q='q2'):
    d = paths.RESULTS / q
    rows = read_csv(d / 'sorties.csv')
    soc, geo, gantt = [], [], []
    for r in rows:
        sid, g, bat, uav = r['架次编号'], r['机型编号'], r['电池编号'], r['无人机编号']
        route = parse_route(r['访问服务区顺序'])
        ev = eval_sortie(g, route, r['货箱编号列表'].split(','), float(r['开始时刻（s）']))
        T = sc.TYPES[g]
        # 放电：各航段结束时刻的累计 SOC（地面准备、交接不耗能）
        s = 1.0
        soc.append([bat, g, sid, round(ev.start, 1), 100.0, '出发准备'])
        soc.append([bat, g, sid, round(ev.takeoff, 1), 100.0, '起飞'])
        for lg in ev.legs:
            s -= lg.E / T.E
            soc.append([bat, g, sid, round(lg.t_arr, 1), round(100 * s, 3), f'{lg.frm}-{lg.to}到达'])
            if lg.to != 'O01':
                soc.append([bat, g, sid, round(ev.depart[lg.to], 1), round(100 * s, 3), f'{lg.to}交接结束'])
        # 充电：快速段到 90%，慢速段到 100%
        t = ev.ret
        if s < 0.9:
            t += T.T_full * 0.65 * (0.9 - s) / 0.9
            soc.append([bat, g, sid, round(t, 1), 90.0, '快充结束'])
            s = 0.9
        t += T.T_full * 0.35 * (1 - s) / 0.1
        soc.append([bat, g, sid, round(t, 1), 100.0, '充满'])
        for k, node in enumerate(['O01', *route, 'O01']):
            n = sc.NODES[node]
            geo.append([sid, g, uav, k, node, n.lon, n.lat])
        gantt.append([uav, g, sid, bat, r['开始时刻（s）'], r['起飞时刻（s）'], r['返回O01时刻（s）'], r['访问服务区顺序']])
    _w(d / 'soc_timeline.csv', ['电池编号', '机型', '架次编号', '时刻（s）', 'SOC（%）', '事件'], soc)
    _w(d / 'routes_geo.csv', ['架次编号', '机型', '无人机编号', '序号', '节点', '经度', '纬度'], geo)
    _w(d / 'uav_gantt.csv', ['无人机编号', '机型', '架次编号', '电池编号', '开始（s）', '起飞（s）', '返回（s）', '路线'], gantt)
    print(q, '作图数据：soc_timeline / routes_geo / uav_gantt', len(soc), len(geo), len(gantt))
    extra(q, d, rows)


def _cnt(iv, ts):
    return [sum(a <= t < b for a, b in iv) for t in ts]


def extra(q, d, rows):
    """补充的作图数据（见模块说明）。"""
    import math
    import numpy as np
    from common import comm
    f = lambda x: float(x)
    bats = read_csv(d / 'battery_usage.csv')
    relay = read_csv(d / 'relay_sorties.csv') if (d / 'relay_sorties.csv').exists() else []
    T_end = max([f(r['充满时刻（s）']) for r in bats] + [f(r['组件充满时刻（s）']) for r in relay])
    ts = np.arange(0.0, math.ceil(T_end / 10.0) * 10.0 + 1.0, 10.0)
    hdr, cols = ['时刻（s）'], []
    for g in sorted(sc.TYPES):
        T = sc.TYPES[g]
        us = [(f(r['开始时刻（s）']), f(r['返回O01时刻（s）'])) for r in rows if r['机型编号'] == g]
        bu = [(f(r['占用开始（s）']), f(r['返回时刻（s）'])) for r in bats if r['机型编号'] == g]
        bc = [(f(r['返回时刻（s）']), f(r['充满时刻（s）'])) for r in bats if r['机型编号'] == g]
        u, b1, b2 = _cnt(us, ts), _cnt(bu, ts), _cnt(bc, ts)
        hdr += [f'{g}型执行架次无人机数（共{len(T.uavs)}）', f'{g}型使用中电池数', f'{g}型充电中电池数',
                f'{g}型满电待用电池数（共{len(T.bats)}）']
        cols += [u, b1, b2, [len(T.bats) - x - y for x, y in zip(b1, b2)]]
    if relay:
        hdr += ['执行架次的中继机数', '在站服务的中继机数', '充电中能源组件数']
        cols += [_cnt([(f(r['开始时刻（s）']), f(r['返回O01时刻（s）'])) for r in relay], ts),
                 _cnt([(f(r['建链完成时刻（s）']), f(r['服务结束时刻（s）'])) for r in relay], ts),
                 _cnt([(f(r['返回O01时刻（s）']), f(r['组件充满时刻（s）'])) for r in relay], ts)]
    _w(d / 'resource_occupancy.csv', hdr, [[int(t), *[c[i] for c in cols]] for i, t in enumerate(ts)])
    # 航段三维剖面
    legs = sorted({(a, b) for r in rows for a, b in zip(['O01', *parse_route(r['访问服务区顺序'])],
                                                          [*parse_route(r['访问服务区顺序']), 'O01'])})
    prof = []
    ph = {0: '爬升', 1: '巡航', 2: '下降'}
    for a, b in legs:
        tr = comm.leg_track(a, b, 100.0, 20.0)
        P = np.column_stack([tr.lon, tr.lat, tr.alt])
        ok = comm.direct_ok_many(P)
        for k in range(len(tr.u)):
            prof.append([f'{a}-{b}', k, ph[int(tr.phase[k])], round(float(tr.u[k]), 1), round(float(tr.lon[k]), 6),
                         round(float(tr.lat[k]), 6), round(float(tr.alt[k]), 2),
                         round(float(sc.DEM.elev(float(tr.lon[k]), float(tr.lat[k]))), 2), int(ok[k])])
    _w(d / 'leg_profile.csv', ['航段', '序号', '阶段', '段内里程（m）', '经度', '纬度', '飞行海拔（m）', '地面DEM（m）',
                               'G01直连可用'], prof)
    out = ['resource_occupancy', 'leg_profile']
    if relay:
        st = read_csv(d / 'comm_status_1s.csv')
        rids = sorted({r['中继架次编号'] for r in st if r['中继架次编号']})
        by = {}
        for r in st:
            c = by.setdefault(int(r['时刻（s）']), {'n': 0, '直连': 0, '中继': 0, **{x: 0 for x in rids}})
            c['n'] += 1
            c[r['保障方式']] += 1
            if r['中继架次编号']:
                c[r['中继架次编号']] += 1
        _w(d / 'comm_share_timeline.csv', ['时刻（s）', '在空运输架次数', '直连保障数', '中继保障数', *[f'{x}保障数' for x in rids]],
           [[t, c['n'], c['直连'], c['中继'], *[c[x] for x in rids]] for t, c in sorted(by.items())])
        dn = lambda r: r.get('显示名') or r['站名'].split('-')[-1]          # 显示名列（W″/E″/N″ 等）
        stn = {r['中继架次编号']: dn(r) for r in relay}
        stations = read_csv(d / 'stations.csv')
        cover = {}
        for s_ in sc.SITES:
            hp = comm.hover_pos(s_)
            cover[s_] = ' '.join((['G01直连'] if comm.direct_ok(hp) else []) + [
                dn(x) for x in stations
                if comm.access_ok(hp, (f(x['经度']), f(x['纬度']), f(x['悬停海拔m'])))])
        ph_rows = read_csv(d / 'comm_phases.csv')
        acc = {}
        for r in ph_rows:
            if not r['通信阶段'].endswith('交接'):
                continue
            s_ = r['通信阶段'][:-2]
            dt = f(r['结束时刻（s）']) - f(r['开始时刻（s）'])
            key = '直连' if r['保障方式'] == '直连' else f"{stn.get(r['中继架次编号'], '?')}站中继"
            acc.setdefault(s_, {}).setdefault(key, 0.0)
            acc[s_][key] += dt
        keys = sorted({k for v in acc.values() for k in v})
        _w(d / 'site_assurance.csv', ['服务区', '交接总时长（s）', *[f'{k}（s）' for k in keys], '主要保障来源',
                                      '能覆盖交接悬停点的站（含 G01 直连）'],
           [[s_, round(sum(acc.get(s_, {}).values()), 1), *[round(acc.get(s_, {}).get(k, 0.0), 1) for k in keys],
             max(acc[s_], key=acc[s_].get) if acc.get(s_) else '', cover[s_]] for s_ in sc.SITES])
        o = sc.NODES['O01']
        rg = []
        for r in relay:
            for k, (nm, lon, lat, z) in enumerate([('O01', o.lon, o.lat, ''), ('悬停点', f(r['悬停经度（°）']), f(r['悬停纬度（°）']),
                                                    f(r['悬停海拔（m）'])), ('O01', o.lon, o.lat, '')]):
                rg.append([r['中继架次编号'], r['中继无人机编号'], dn(r), k, nm, lon, lat, r['巡航海拔（m）'], z])
        _w(d / 'relay_geo.csv', ['中继架次编号', '中继无人机编号', '站', '序号', '节点', '经度', '纬度', '巡航海拔（m）', '悬停海拔（m）'], rg)
        out += ['comm_share_timeline', 'site_assurance', 'relay_geo']
    print(q, '补充作图数据：', ' / '.join(out))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'q2')
