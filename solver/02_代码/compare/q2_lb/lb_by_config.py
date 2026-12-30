# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""各资源配置下的时间槽松弛下界（与 03_结果/sensitivity/q2 的灵敏度实验逐配置对应）。

- 配置编号与 02_代码/sensitivity/q2/sens_patch.py 一致：base、bat_A4…、uav_B1…、chg_0.50…、rho_0.15…、
  bat_all+2、bat_inf、uav_all+1。
- 松弛只用到 U_g、J_g、τ_g、c_g、a_{g,s}：改无人机数、电池数只改 U、J；充电缩放只改 c_g；
  ρ 不进入松弛（τ、c、a 与 ρ 无关），所以 ρ 各配置的下界等于基线（仍然成立，只是没有利用 ρ 的信息）。
- 若某配置的松弛不可行，说明该资源水平下硬时限不可能全部满足（这是一个证明）。
- 单进程顺序计算（内存紧张时不并行）；每个 MILP 限时 --time 秒，取对偶界。
- 与灵敏度实验的实测 F2 合并（读 runs.jsonl，只读）；加 --join-only 时只重新合并，不重算下界。

用法：python lb_by_config.py [--time 120] [--join-only]
输出：03_结果/compare/q2_lb/lb_by_config.csv
"""
from __future__ import annotations

import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse
import copy
import csv
import json
import statistics as st
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slot_lb import OUT, ROOT, G, build, params, solve_milp, write_csv   # noqa: E402

from common import paths                   # noqa: E402
from common import scenario as sc          # noqa: E402
from common.charge import t_chg            # noqa: E402

BASE_U = {g: len(sc.TYPES[g].uavs) for g in G}
BASE_J = {g: len(sc.TYPES[g].bats) for g in G}
SENS = ROOT / '03_结果' / 'sensitivity' / 'q2' / 'runs.jsonl'
ENV = ROOT / '03_结果' / 'sensitivity' / 'q2' / 'envelope.csv'     # 灵敏度分析的单调包络 F2_env（灵敏度一节的比较口径）
CSV = OUT / 'lb_by_config.csv'


def configs():
    out = [dict(id='base', group='基线', obj='-', value='-', U=dict(BASE_U), J=dict(BASE_J), chg=1.0, rho=0.20)]

    def add(cid, group, obj, value, U=None, J=None, chg=1.0, rho=0.20):
        out.append(dict(id=cid, group=group, obj=obj, value=value, U={**BASE_U, **(U or {})},
                        J={**BASE_J, **(J or {})}, chg=chg, rho=rho))
    for g, vals in (('A', (4, 5, 7, 8)), ('B', (2, 3, 5, 6)), ('C', (2, 3, 5, 6))):
        for v in vals:
            add(f'bat_{g}{v}', '电池库存', g, v, J={g: v})
    for g, vals in (('A', (3, 5)), ('B', (1, 3)), ('C', (1, 3))):
        for v in vals:
            add(f'uav_{g}{v}', '无人机数量', g, v, U={g: v})
    for v in (0.5, 0.75, 1.25, 1.5):
        add(f'chg_{v:.2f}', '充电时间缩放', 'ABC', v, chg=v)
    for v in (0.15, 0.25, 0.30):
        add(f'rho_{v:.2f}', '返航安全余量', 'ABC', v, rho=v)
    add('bat_all+2', '资源渐近线', '全机型电池各加 2 组', 'A8/B6/C6', J={'A': 8, 'B': 6, 'C': 6})
    add('bat_inf', '资源渐近线', '电池不限', 'A/B/C 各 99', J={'A': 99, 'B': 99, 'C': 99})
    add('uav_all+1', '资源渐近线', '全机型各加 1 架无人机', 'A5/B3/C3', U={'A': 5, 'B': 3, 'C': 3})
    return out


def params_cfg(P0, cfg):
    P = copy.deepcopy(P0)
    for g in G:
        P[g]['U'], P[g]['J'] = cfg['U'][g], cfg['J'][g]
        P[g]['cmin'] = t_chg(max(0.0, 1.0 - P[g]['emin']), sc.TYPES[g].T_full * cfg['chg'])
    return P


def lb_key(cfg):
    """ρ 不进入松弛：同 U、J、充电系数的配置共用同一个下界"""
    return (tuple(cfg['U'][g] for g in G), tuple(cfg['J'][g] for g in G), cfg['chg'])


def measured():
    """灵敏度实验的实测 F2：{cfg: [F2 of ok runs]}"""
    res = {}
    if SENS.exists():
        for line in open(SENS, encoding='utf-8'):
            r = json.loads(line)
            m = r.get('metrics') or {}
            if r.get('status') == 'ok' and m.get('pen', 1) == 0 and m.get('F1', 1) == 0:
                res.setdefault(r['cfg'], []).append(m['F2'])
    return res


HDR = ['配置', '组别', '对象', '取值', 'U_A/B/C', 'J_A/B/C', '充电系数', 'ρ',
       '下界_LP_s', '下界_MILP对偶界_s', '松弛可行解_s', '状态', '用时_s', '备注',
       '实测F2最好_s', '实测F2中位_s', '实测种子数', '最好/下界', '实测F2包络_s', '包络/下界']


def envelope():
    """单调包络 F2_env：{cfg: F2}（envelope.csv 不存在时为空）"""
    if not ENV.exists():
        return {}
    return {r['配置']: float(r['F2_包络_s']) for r in csv.DictReader(open(ENV, encoding='utf-8-sig')) if r['F2_包络_s']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--time', type=float, default=120)
    ap.add_argument('--join-only', action='store_true')
    args = ap.parse_args()
    cfgs = configs()
    cache = {}
    if args.join_only and CSV.exists():
        for r in csv.DictReader(open(CSV, encoding='utf-8-sig')):
            cache[r['配置']] = r
    else:
        P0 = params('none')
        done = {}
        for c in cfgs:
            k = lb_key(c)
            if k not in done:
                P = params_cfg(P0, c)
                M = build(P)
                lp = solve_milp(M, relax=True)
                if lp['dual'] is None:                       # 松弛不可行：硬时限不可能全部满足
                    done[k] = dict(lp='', dual='', primal='', status='松弛不可行', t=lp['time_s'], note='硬时限无法全部满足')
                else:
                    mi = solve_milp(M, args.time)
                    stat = {0: '最优', 1: '限时', 2: '整数松弛不可行'}.get(mi['status'], f"状态{mi['status']}")
                    done[k] = dict(lp=round(lp['dual'], 2), dual=round(mi['dual'], 2) if mi['dual'] is not None else '',
                                   primal=round(mi['primal'], 2) if mi['primal'] is not None else '',
                                   status=stat, t=mi['time_s'],
                                   note='硬时限无法全部满足' if mi['status'] == 2 else '')
                print(c['id'], done[k], flush=True)
            d = dict(done[k])
            if c['id'].startswith('rho_'):
                d['note'] = 'ρ 不进入松弛，下界同基线'
            cache[c['id']] = {'下界_LP_s': d['lp'], '下界_MILP对偶界_s': d['dual'], '松弛可行解_s': d['primal'],
                              '状态': d['status'], '用时_s': d['t'], '备注': d['note']}
    meas = measured()
    env = envelope()
    rows = []
    for c in cfgs:
        d = cache.get(c['id'], {})
        f = meas.get(c['id'], [])
        lb = d.get('下界_MILP对偶界_s', '')
        best = min(f) if f else ''
        rows.append([c['id'], c['group'], c['obj'], c['value'], '/'.join(str(c['U'][g]) for g in G),
                     '/'.join(str(c['J'][g]) for g in G), c['chg'], c['rho'],
                     d.get('下界_LP_s', ''), lb, d.get('松弛可行解_s', ''), d.get('状态', ''), d.get('用时_s', ''),
                     d.get('备注', ''), round(best, 1) if f else '', round(st.median(f), 1) if f else '', len(f),
                     round(best / float(lb), 3) if f and lb not in ('', None) else '',
                     round(env[c['id']], 1) if c['id'] in env else '',
                     round(env[c['id']] / float(lb), 3) if c['id'] in env and lb not in ('', None) else ''])
    write_csv(CSV, HDR, rows)
    print('写出', paths.rel(CSV), len(rows), '行；有实测 F2 的配置', sum(1 for r in rows if r[16]))


if __name__ == '__main__':
    main()
