# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题四主程序：基于问题三方案的任务分区与资源配置。

    python run_q4.py [--q3 <问题三结果目录>] [--cv-max 0.5] [--no-compare]
    默认 03_结果/q3（正式版），不存在时用 03_结果/q3/test

选择规则（规则 B）：在 CV(运输机占用时长) ≤ 0.5 的分区中，按 缺口总量 → 资源总量 → CV → 紧凑度 字典序取优。
同时报告两个端点：资源最省端点（规则 A，纯字典序）与最均衡端点，以及 CV 上限的灵敏度。

输出（03_结果/q4/，CSV 为 UTF-8-BOM）：
    q4_partition.csv        主方案（列同模板 Q4_分区配置；K=2、K=3 各一套）
    partition_K2.csv / partition_K3.csv   全部分区的评价（按字典序排序，含两种 Pareto 标记与选中方案）
    q4_group_detail.csv     主方案 / 资源最省端点 / 最均衡端点 各组的资源需求、工作量、峰值时段
    q4_gap_reasons.csv      缺口分解（冗余来源：错峰不可共享 / 中继副本）
    q4_cv_sensitivity.csv   CV 上限取 0.2–∞ 时的选择结果
    q4_profiles.csv         主方案与资源最省端点各组各类资源的占用剖面（作图）；q4_profiles_K1.csv 为不分组剖面
    q4_map_data.csv         分区地图数据（服务区坐标、原子单元、任务组）
    q4_units.csv            原子单元
    q4_metrics.json         汇总
    03_结果/compare/q4_methods.csv   正式实例上的 5 种方法对比（命中率与规模测试见 q4_benchmark.py）
"""
import argparse
import csv
import json
import time
from pathlib import Path

import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'                    # 数值库单线程
import numpy as np

from q4_core import (ROOT, RES_TYPES, RES_CN, STOCK, WORK_KEYS, WORK_CN, load_q3, Q4Instance,
                     enumerate_partitions, evaluate, compactness, lex_order, pareto_mask, max_overlap)
from q4_methods import METHODS

OUT = ROOT / '03_结果' / 'q4'
CMP = ROOT / '03_结果' / 'compare'
PLAN_CN = {'main': '主方案(均衡约束下缺口最小)', 'minres': '资源最省端点(纯字典序)', 'balanced': '最均衡端点'}
CV_GRID = (0.2, 0.3, 0.5, 0.7, 1.0, None)


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def peak_info(intervals):
    """最大重叠数及其首次出现的时段 [t0, t1)"""
    if not intervals:
        return 0, None
    pts = sorted({a for a, _ in intervals})
    best, when = 0, None
    for t in pts:
        c = sum(1 for a, b in intervals if a <= t < b)
        if c > best:
            ends = [b for a, b in intervals if a <= t < b]
            nxt = [a for a in pts if a > t]
            best, when = c, (t, min(min(ends), nxt[0] if nxt else np.inf))
    return best, when


def group_intervals(inst, mask, t):
    if t in ('RU', 'RE'):
        return inst.relay_iv(mask, t)
    return [iv for u in range(inst.n) if mask >> u & 1 for iv in inst.iv[t][u]]


def profile(intervals, grid):
    return [sum(1 for a, b in intervals if a <= g < b) for g in grid]


def pick(order, ev, cv_max):
    """字典序（缺口 → 总量 → CV → 紧凑度）中第一个满足 CV ≤ cv_max 的分区"""
    for i in order:
        if cv_max is None or ev['cv'][i] <= cv_max + 1e-12:
            return int(i)
    return None


def front_2d(ev):
    """(缺口总量, CV) 二维非支配标记"""
    F = np.stack([ev['gap_sum'].astype(float), np.round(ev['cv'], 9)], axis=1)
    return np.array([not np.any(np.all(F <= F[i], 1) & np.any(F < F[i], 1)) for i in range(len(F))])


def knee(ev, nd2, metric='l2'):
    """min–max 归一化后的前沿拐点。
    l2：离理想点欧氏距离最近（主报告定义，折中解）；
    nbi：Das (1999) 法向边界交点定义，二维时两端点归一化为 (0,1)、(1,0)，
         离两端点连线最远 ⇔ gn + cn 最小（与 l2 可能不同，作定义敏感性对照）"""
    idx = np.where(nd2)[0]
    g, c = ev['gap_sum'][idx].astype(float), ev['cv'][idx]
    gn = (g - g.min()) / max(g.max() - g.min(), 1e-12)
    cn = (c - c.min()) / max(c.max() - c.min(), 1e-12)
    d = np.hypot(gn, cn) if metric == 'l2' else gn + cn
    return int(idx[np.argmin(d)])


def plan_info(inst, ev, comp, share, i):
    P = [int(m) for m in ev['parts'][i]]
    return dict(groups=[inst.sites_of(m) for m in P],
                need={t: int(x) for t, x in zip(RES_TYPES, ev['tot'][i])},
                gap={t: int(x) for t, x in zip(RES_TYPES, ev['gap'][i])},
                redundancy={t: int(x) for t, x in zip(RES_TYPES, ev['red'][i])},
                gap_sum=int(ev['gap_sum'][i]), total=int(ev['tot_sum'][i]), redundancy_sum=int(ev['red_sum'][i]),
                cv_uav_time=round(float(ev['cv'][i]), 12), max_share=round(float(share[i]), 12),
                cv_all={k: round(float(ev['allcv'][k][i]), 12) for k in WORK_KEYS},
                compactness_km=round(float(comp[i]), 12))


def gap_cause(inst, P, t, red):
    """缺口/冗余原因：运输类看各组峰值是否错时（峰值时段内其余组的闲置单元不能调入）；中继类看副本"""
    if t in ('RU', 'RE'):
        used = int(inst.sub_rmask[inst.full])
        copies = sum(bin(int(inst.sub_rmask[m])).count('1') for m in P) - bin(used).count('1')
        dup = []
        for k, rid in enumerate(inst.relay_ids):
            gs = [f'G{gi}' for gi, m in enumerate(P, 1) if int(inst.sub_rmask[m]) >> k & 1]
            if len(gs) > 1:
                dup.append(f'{rid} 同时保障 {"、".join(gs)}')
        if copies == 0:
            return '无中继副本'
        if inst.relay_mode == 'shrink':
            return f'中继副本 {copies} 个（D-013：{"；".join(dup)}，各组副本只覆盖本组需求时段）'
        return f'中继副本 {copies} 个（D-007：{"；".join(dup)}，各组各配一份同位置同时段的副本）'
    pk_all, w_all = peak_info(group_intervals(inst, inst.full, t))
    parts = [f'不分组峰值 {pk_all}' + (f' 于 [{w_all[0]:.0f},{w_all[1]:.0f})' if w_all else '')]
    for gi, m in enumerate(P, 1):
        ivs = group_intervals(inst, m, t)
        pk, w = peak_info(ivs)
        if not w:
            continue
        idle = 0
        for gj, m2 in enumerate(P, 1):
            if gj == gi:
                continue
            iv2 = group_intervals(inst, m2, t)
            need2, _ = peak_info(iv2)
            idle += need2 - sum(1 for a, b in iv2 if a <= w[0] < b)
        parts.append(f'G{gi} 峰值 {pk} 于 [{w[0]:.0f},{w[1]:.0f})（此时其余组闲置 {idle} 个同类单元，不能跨组调入）')
    tail = '→ 各组峰值错时，原本错峰共享的单元被拆到不同组' if red > 0 else '→ 无冗余'
    return '；'.join(parts) + tail


def red_decomp(inst, P, t):
    """冗余分解（命题 4-2）：冗余 = 错峰损失 + 副本损失。
    错峰损失 = Σ_m ω(组 m) − max_τ Σ_m f_m(τ)；副本损失 = max_τ Σ_m f_m(τ) − ω(不分组)，只有中继类可能非零"""
    allv = [iv for m in P for iv in group_intervals(inst, m, t)]      # 各组区间并列（副本重复计入）
    peak_sum = max_overlap(allv) if allv else 0
    tot = sum(max_overlap(group_intervals(inst, m, t)) for m in P)
    base = max_overlap(group_intervals(inst, inst.full, t))
    return tot - peak_sum, peak_sum - base


def run(q3dir, cv_max=0.5, relay_mode='copy'):
    t0 = time.time()
    data = load_q3(q3dir)
    inst = Q4Instance(data, relay_mode=relay_mode)
    OUT.mkdir(parents=True, exist_ok=True)
    base = inst.need[inst.full]
    # 原子单元
    write_csv(OUT / 'q4_units.csv', ['单元', '服务区', '所需中继架次'] + [RES_CN[t] + '(单独)' for t in RES_TYPES]
              + [WORK_CN[k] for k in WORK_KEYS],
              [[i + 1, ','.join(u),
                ','.join(inst.relay_ids[k] for k in range(len(inst.relay_ids)) if inst.rmask[i] >> k & 1)]
               + [int(x) for x in inst.need[1 << i]] + [round(float(x), 2) for x in inst.work[i]]
               for i, u in enumerate(inst.units)])
    import sys
    sys.path.insert(0, str(ROOT / '02_代码'))
    from common.paths import rel                 # 输入目录记相对项目根的路径，不写本机绝对路径
    summary = dict(q3_source=rel(q3dir), rule=f'D-024 规则 B：CV(运输机占用时长) ≤ {cv_max} 下按 缺口→总量→CV→紧凑度 字典序',
                   n_units=inst.n, units=inst.units, relay_sorties=inst.relay_ids,
                   stock=STOCK, need_K1={t: int(x) for t, x in zip(RES_TYPES, base)},
                   utilization_K1={t: round(int(x) / STOCK[t], 3) for t, x in zip(RES_TYPES, base)}, K={})
    sel_rows, detail_rows, reason_rows, prof_rows, sens_rows, map_rows = [], [], [], [], [], []
    xy = data['xy']
    unit_id = {s: i + 1 for i, u in enumerate(inst.units) for s in u}
    wj = WORK_KEYS.index('uav_time')
    for K in (2, 3):
        parts = enumerate_partitions(inst.n, K)
        ev = evaluate(inst, parts)
        comp = compactness(inst, parts)
        order = lex_order(ev, comp)
        nd = pareto_mask(ev)
        nd2 = front_2d(ev)
        W = inst.sub_work[ev['parts']][:, :, wj]
        share = W.max(axis=1) / W.sum(axis=1)
        plans = {'main': pick(order, ev, cv_max), 'minres': int(order[0]),
                 'balanced': int(min(np.where(nd2)[0], key=lambda i: (round(float(ev['cv'][i]), 9), int(ev['gap_sum'][i]))))}
        if plans['main'] is None:                                   # 均衡约束无解时退到最均衡端点（并在汇总中注明）
            plans['main'] = plans['balanced']
            summary.setdefault('notes', []).append(f'K={K}：没有 CV ≤ {cv_max} 的分区，主方案取最均衡端点')
        kn = knee(ev, nd2)
        rows = []
        for rank, i in enumerate(order, 1):
            P = ev['parts'][i]
            tag = '、'.join(PLAN_CN[k] for k, v in plans.items() if v == i)
            rows.append([rank, ' | '.join(','.join(inst.sites_of(int(m))) for m in P), int(ev['gap_sum'][i]),
                         int(ev['tot_sum'][i]), int(ev['red_sum'][i]), round(float(ev['cv'][i]), 12),
                         round(float(share[i]), 12), round(float(comp[i]), 12), '是' if nd[i] else '',
                         '是' if nd2[i] else '', '是' if ev['cv'][i] <= cv_max + 1e-12 else '',
                         '是' if i == kn else '', tag]
                        + [int(x) for x in ev['tot'][i]] + [int(x) for x in ev['gap'][i]]
                        + [round(float(ev['allcv'][k][i]), 12) for k in WORK_KEYS])
        write_csv(OUT / f'partition_K{K}.csv',
                  ['字典序名次', '分区(组间用|分隔)', '缺口总量', '资源总量', '冗余总量', '运输机占用时长CV', '最大组占比',
                   '紧凑度_km', 'Pareto(缺口,总量,CV)', 'Pareto(缺口,CV)', f'满足CV≤{cv_max}', '前沿拐点', '选中方案']
                  + [RES_CN[t] + '需求' for t in RES_TYPES] + [RES_CN[t] + '缺口' for t in RES_TYPES]
                  + ['CV_' + WORK_CN[k] for k in WORK_KEYS], rows)
        for c in CV_GRID:                                           # CV 上限灵敏度
            i = pick(order, ev, c)
            if i is None:
                sens_rows.append([K, c, '', '', '', '', '', '无满足该 CV 上限的分区'])
                continue
            sens_rows.append([K, '∞' if c is None else c, int(ev['gap_sum'][i]), int(ev['tot_sum'][i]),
                              int(ev['red_sum'][i]), round(float(ev['cv'][i]), 12), round(float(share[i]), 12),
                              ' | '.join(','.join(inst.sites_of(int(m))) for m in ev['parts'][i])])
        kn_nbi = knee(ev, nd2, 'nbi')
        info = dict(n_partitions=len(parts), n_pareto=int(nd.sum()), n_front_gap_cv=int(nd2.sum()),
                    main_equals_knee=bool(plans['main'] == kn), knee=plan_info(inst, ev, comp, share, kn),
                    main_equals_knee_nbi=bool(plans['main'] == kn_nbi), knee_nbi=plan_info(inst, ev, comp, share, kn_nbi),
                    min_gap_any=int(ev['gap_sum'].min()), min_cv_any=round(float(ev['cv'].min()), 12))
        for key, i in plans.items():
            info[key] = plan_info(inst, ev, comp, share, i)
        summary['K'][str(K)] = info
        for key, i in plans.items():
            P = [int(m) for m in ev['parts'][i]]
            for gi, m in enumerate(P, 1):
                nd_m = inst.need[m]
                if key == 'main':                                   # 模板行只放主方案
                    sel_rows.append([K, f'G{gi}', ','.join(inst.sites_of(m))] + [int(x) for x in nd_m])
                row = [K, PLAN_CN[key], f'G{gi}', ','.join(inst.sites_of(m))] + [int(x) for x in nd_m] \
                    + [round(float(x), 2) for x in inst.sub_work[m]]
                rm = int(inst.sub_rmask[m])
                row.append(','.join(inst.relay_ids[k] for k in range(len(inst.relay_ids)) if rm >> k & 1))
                for t in RES_TYPES:
                    pk, when = peak_info(group_intervals(inst, m, t))
                    row.append('' if when is None else f'[{when[0]:.1f},{when[1]:.1f})')
                detail_rows.append(row)
                for s in inst.sites_of(m):
                    map_rows.append([K, PLAN_CN[key], s, xy[s][0], xy[s][1], unit_id[s], f'G{gi}'])
            for tj, t in enumerate(RES_TYPES):                      # 缺口原因分解
                tot, gp, red = int(ev['tot'][i][tj]), int(ev['gap'][i][tj]), int(ev['red'][i][tj])
                if tot == 0:
                    continue
                stag, cop = red_decomp(inst, P, t)
                assert stag + cop == red, (K, key, t)
                reason_rows.append([K, PLAN_CN[key], RES_CN[t], int(base[tj]), STOCK[t], tot, red, stag, cop, gp,
                                    gap_cause(inst, P, t, red)])
            if key in ('main', 'minres'):                           # 占用剖面（作图）
                for gi, m in enumerate(P, 1):
                    for t in RES_TYPES:
                        ivs = group_intervals(inst, m, t)
                        if not ivs:
                            continue
                        grid = sorted({x for iv in ivs for x in iv})
                        for g, c in zip(grid, profile(ivs, grid)):
                            prof_rows.append([K, PLAN_CN[key], f'G{gi}', RES_CN[t], round(g, 1), c])
    write_csv(OUT / 'q4_partition.csv', ['K（2或3）', '任务组编号', '服务区列表', 'A型运输无人机数', 'B型运输无人机数',
                                         'C型运输无人机数', 'A型电池组数', 'B型电池组数', 'C型电池组数', '中继无人机数',
                                         '中继能源组件数'], sel_rows)
    write_csv(OUT / 'q4_group_detail.csv', ['K', '方案', '任务组', '服务区'] + [RES_CN[t] for t in RES_TYPES]
              + [WORK_CN[k] for k in WORK_KEYS] + ['所需中继架次'] + [RES_CN[t] + '峰值时段' for t in RES_TYPES],
              detail_rows)
    write_csv(OUT / 'q4_gap_reasons.csv', ['K', '方案', '资源类型', '不分组需求', '库存', '分组需求之和', '冗余',
                                           '其中错峰损失', '其中副本损失', '缺口', '原因分解'], reason_rows)
    write_csv(OUT / 'q4_profiles.csv', ['K', '方案', '任务组', '资源类型', '时刻_s', '占用数(自该时刻起)'], prof_rows)
    write_csv(OUT / 'q4_cv_sensitivity.csv', ['K', 'CV上限', '缺口总量', '资源总量', '冗余总量', 'CV', '最大组占比', '分区'],
              sens_rows)
    write_csv(OUT / 'q4_map_data.csv', ['K', '方案', '服务区', '经度', '纬度', '原子单元', '任务组'], map_rows)
    base_rows = []                                                  # 不分组剖面（作图对照）
    for t in RES_TYPES:
        ivs = group_intervals(inst, inst.full, t)
        grid = sorted({x for iv in ivs for x in iv})
        for g, c in zip(grid, profile(ivs, grid)):
            base_rows.append([RES_CN[t], round(g, 1), c])
    write_csv(OUT / 'q4_profiles_K1.csv', ['资源类型', '时刻_s', '占用数(自该时刻起)'], base_rows)
    summary['runtime_s'] = round(time.time() - t0, 2)
    return inst, summary


def compare_methods(inst, cv_max=0.5):
    """正式实例上 5 种方法的对比：同时按规则 A（纯字典序）与规则 B（CV ≤ cv_max）判断是否命中精确最优"""
    rows, out = [], {}
    exact_name, cpsat_name = METHODS[0][0], METHODS[1][0]
    for K in (2, 3):
        refs = {}
        for rule, c in (('A', None), ('B', cv_max)):
            part = METHODS[0][1](inst, K, cv_max=c)[0]
            e = evaluate(inst, [part], full=False)
            refs[rule] = (int(e['gap_sum'][0]), int(e['tot_sum'][0]), float(e['cv'][0]))
        for name, fn in METHODS:
            for rule, c in (('A', None), ('B', cv_max)):
                if name not in (exact_name, cpsat_name) and rule == 'B':
                    continue                                    # 启发式不区分规则，只算一次
                res = fn(inst, K, cv_max=c)
                part, sec, note = res[0], res[1], res[2]
                ev = evaluate(inst, [part], full=False)
                comp = compactness(inst, [part])[0]
                key = (int(ev['gap_sum'][0]), int(ev['tot_sum'][0]), float(ev['cv'][0]))
                feasB = key[2] <= cv_max + 1e-12
                hitA = key[:2] == refs['A'][:2] and abs(key[2] - refs['A'][2]) < 1e-6
                hitB = feasB and key[:2] == refs['B'][:2] and abs(key[2] - refs['B'][2]) < 1e-6
                label = name + (f'[规则{rule}]' if name in (exact_name, cpsat_name) else '')
                rows.append([K, label, ' | '.join(','.join(inst.sites_of(int(m))) for m in part), key[0], key[1],
                             int(ev['red_sum'][0]), round(key[2], 12), round(float(comp), 12), '是' if feasB else '否',
                             '是' if hitA else '否', '是' if hitB else '否', round(sec, 4), note])
                out[f'K{K}-{label}'] = dict(gap=key[0], total=key[1], cv=round(key[2], 12), time=round(sec, 4),
                                            hitA=hitA, hitB=hitB)
    write_csv(CMP / 'q4_methods.csv', ['K', '方法', '分区', '缺口总量', '资源总量', '冗余总量', '运输机占用时长CV',
                                       '紧凑度_km', f'满足CV≤{cv_max}', '命中规则A最优', '命中规则B最优', '用时_s', '说明'], rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--q3', default=None)
    ap.add_argument('--cv-max', type=float, default=0.5)
    ap.add_argument('--no-compare', action='store_true')
    ap.add_argument('--relay-mode', choices=('copy', 'shrink'), default='copy',
                    help='copy = 主设定；shrink = 讨论变体（中继副本服务时段收缩，结果写入 03_结果/q4/d013/，不做方法对比）')
    ap.add_argument('--out', default=None, help='输出目录（默认 03_结果/q4，shrink 时为其下的 d013）；'
                                                '给定时方法对比 q4_methods.csv 也写到这里，不覆盖 03_结果/compare')
    a = ap.parse_args()
    global OUT, CMP
    if a.out:
        OUT = Path(a.out)
        CMP = OUT
    elif a.relay_mode == 'shrink':
        OUT = OUT / 'd013'
    q3 = Path(a.q3) if a.q3 else ROOT / '03_结果' / 'q3'
    if not (q3 / 'relay_sorties.csv').exists():
        q3 = ROOT / '03_结果' / 'q3' / 'test'
    inst, summary = run(q3, a.cv_max, a.relay_mode)
    summary['relay_mode'] = a.relay_mode
    if not a.no_compare and a.relay_mode == 'copy':
        summary['methods'] = compare_methods(inst, a.cv_max)
    with open(OUT / 'q4_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for K, v in summary['K'].items():
        print(f'K={K}: 分区 {v["n_partitions"]}，主方案=拐点 {v["main_equals_knee"]}')
        for key in ('main', 'minres', 'balanced'):
            p = v[key]
            print(f'  {PLAN_CN[key]}: 缺口 {p["gap_sum"]} 总量 {p["total"]} 冗余 {p["redundancy_sum"]} CV {p["cv_uav_time"]} '
                  f'最大组占比 {p["max_share"]} :: ' + ' | '.join(','.join(g) for g in p['groups']))
            print('     各口径CV', p['cv_all'])
    if 'methods' in summary:
        for k, v in summary['methods'].items():
            print(k, v)


if __name__ == '__main__':
    main()
