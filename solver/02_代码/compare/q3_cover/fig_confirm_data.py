# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题三站址"筛选 → 确认"的绘图数据（新增图 B：fig07_q3_confirm）。

(a) 第 0 步可行窗口：compare/q3_sites/plan_feas.csv（必要条件，全网格）与 plan_feas_verify.csv（ALNS 验证）整理成绘图用的表；
(b) 确认实验的决策平面：两组确认实验（阶段 1 lex、阶段 2 ε）全部候选，标出两层容差带与入选解；
(c) 逐运行的 F2（筛选 2 种子 × 300 s，确认阶段 1、2 各 4 种子 × 450 s）；
另附阈值与稳健性（δ 灵敏度、逐运行留一、逐种子配对、只看阶段 1、单层容差）。
取优规则为逐层容差字典序，与 q3.batch_q3 输出的 site_decide.json、site_confirm.json 独立实现，结果应一致。
候选 = 各运行 archive.csv 与最终解（metrics.json），按 (组, F2, Cmax, N, E) 去重；N 为总架次（运输 + 中继）。
输入（只读）：03_结果/q3/runs/altsites*、confirm*，03_结果/compare/q3_sites/plan_feas*.csv。
输出：03_结果/compare/q3_cover/fig_confirm_*.csv、fig_confirm_summary.json（各列含义见 README_station_cover.md）。

用法：python fig_confirm_data.py
"""
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / '03_结果' / 'q3' / 'runs'
FEAS = ROOT / '03_结果' / 'compare' / 'q3_sites'
OUT = ROOT / '03_结果' / 'compare' / 'q3_cover'
DELTA = 0.01
GNAME = {'W/E/N1（采用）': 'W/E/N1', 'ALL-cover3_min_energy': 'ALL', 'ESS-cover3_min_energy': 'ESS'}
SCREEN = {'W/E/N1': ['altsites_P1_T3000', 'altsites2_P7_T1600'],
          'ALL': ['altsites_P1@ALL-cover3_min_energy_T3000', 'altsites2_P7@ALL-cover3_min_energy_T1700',
                  'altsites2_P7@ALL-cover3_min_energy_T2100'],
          'ESS': ['altsites_P1@ESS-cover3_min_energy_T3000', 'altsites2_P7@ESS-cover3_min_energy_T1800',
                  'altsites2_P7@ESS-cover3_min_energy_T2100']}


def rcsv(path):
    return list(csv.DictReader(open(path, encoding='utf-8-sig')))


def wcsv(name, header, rows):
    with open(OUT / name, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f'写出 {OUT.name}/{name}：{len(rows)} 行')


def plan_of(run):
    fam = run.split('_')[1].split('@')[0]
    return f"{fam}@T{run.rsplit('_T', 1)[1]}"


def load_runs(runs, stage_of, group_of):
    C, per_run, seen = [], [], set()
    for run in runs:
        for sd in sorted(glob.glob(str(R / run / 'seed*'))):
            seed = int(os.path.basename(sd)[4:])
            g, st = group_of(run), stage_of(run)
            cands = []
            a = os.path.join(sd, 'archive.csv')
            if os.path.exists(a):
                for row in rcsv(a):
                    cands.append(dict(src=f"{run}:seed{seed}:archive{row['idx']}", F2=float(row['F2']),
                                      Cmax=float(row['Cmax']), N=int(row['N']), E=float(row['E'])))
            m = os.path.join(sd, 'metrics.json')
            M = json.load(open(m, encoding='utf-8')) if os.path.exists(m) else {}
            fin = None
            if M and float(M.get('F1_加权延迟', 1)) == 0.0 and not M.get('硬时限违约'):
                fin = dict(src=f'{run}:seed{seed}:final', F2=float(M['F2_加权平均送达时刻_s']), Cmax=float(M['Cmax_s']),
                           N=int(M['运输架次数']) + int(M['中继架次数']), E=float(M['总能耗_kWh']))
                cands.append(fin)
            for c in cands:
                c.update(g=g, st=st, seed=seed, run=f'{run}:seed{seed}')
                k = (g, round(c['F2'], 2), round(c['Cmax'], 1), c['N'], round(c['E'], 3))
                if k not in seen:
                    seen.add(k)
                    C.append(c)
            if cands:
                per_run.append(dict(stage=st, g=g, run=run, seed=seed, budget=M.get('限时_s', ''), fin=fin,
                                    best=min(cands, key=lambda c: c['F2']), n=len(cands)))
    return C, per_run


def decide(S, d=DELTA):
    f2s = min(c['F2'] for c in S)
    B1 = [c for c in S if c['F2'] <= (1 + d) * f2s + 1e-9]
    cms = min(c['Cmax'] for c in B1)
    B2 = [c for c in B1 if c['Cmax'] <= (1 + d) * cms + 1e-9]
    # 逐层容差字典序比到 总架次 → 总能耗 为止；两者完全相同的并列解按 F2 → Cmax 取代表（只影响并列时报哪一个，不影响组的胜负）
    return dict(f2s=f2s, cms=cms, B1=B1, B2=B2, best=min(B2, key=lambda c: (c['N'], c['E'], c['F2'], c['Cmax'])))


def brief(c):
    return dict(组=c['g'], 来源=c['src'], F2_s=round(c['F2'], 3), 联合Cmax_s=c['Cmax'], 总架次=c['N'], 总能耗_kWh=round(c['E'], 4))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # ---- (a) 可行窗口
    feas = rcsv(FEAS / 'plan_feas.csv')
    wcsv('fig_confirm_windows.csv', ['组', '方案族', 'T1_s', '判定', '中继计划问题', '严格条件违例', '单站直达违例', '各站服务窗'],
         [[GNAME[r['站址组']], r['方案族'], int(float(r['T1_s'])), r['判定'], r['中继计划问题'], r['严格条件违例'],
           r['单站直达违例'], r['各站服务窗']] for r in feas])
    win = []
    for g0, fam in sorted({(r['站址组'], r['方案族']) for r in feas}, key=lambda k: (GNAME[k[0]], k[1])):
        T = sorted(int(float(r['T1_s'])) for r in feas
                   if r['站址组'] == g0 and r['方案族'] == fam and r['判定'] == '通过必要条件')
        segs = []
        for t in T:
            if segs and t - segs[-1][-1] == 100:
                segs[-1].append(t)
            else:
                segs.append([t])
        win.append([GNAME[g0], fam, '；'.join(f'{s[0]}–{s[-1]}' if len(s) > 1 else f'{s[0]}' for s in segs) or '无', len(T)])
    wcsv('fig_confirm_windows_summary.csv', ['组', '方案族', '通过必要条件的T1区间', '通过点数'], win)
    wcsv('fig_confirm_alns.csv', ['组', '方案族', 'T1_s', '排出可行解', 'F2_s', '联合Cmax_s', '总架次', '总能耗_kWh', '不可行原因'],
         [[GNAME.get(r['站址组'], r['站址组']), r['方案族'], int(float(r['T1_s'])), r['是否排出可行解'], r['F2_s'],
           r['联合Cmax_s'], r['总架次'], r['总能耗_kWh'], r['不可行原因']] for r in rcsv(FEAS / 'plan_feas_verify.csv')])

    # ---- 候选
    grp_screen = {r: g for g, rs in SCREEN.items() for r in rs}
    Cs, pr_s = load_runs([r for rs in SCREEN.values() for r in rs], lambda r: '筛选', lambda r: grp_screen[r])
    conf = sorted(os.path.basename(p) for p in glob.glob(str(R / 'confirm[12]_*')) if os.path.isdir(p))
    Cc, pr_c = load_runs(conf, lambda r: '确认阶段1' if r.startswith('confirm1') else '确认阶段2',
                         lambda r: 'ALL' if 'ALL-cover3' in r else 'W/E/N1')
    ds, dc = decide(Cs), decide(Cc)

    # ---- (c) 逐运行
    rows = []
    for dsel, pr in ((ds, pr_s), (dc, pr_c)):
        for p in pr:
            f, b = p['fin'], p['best']
            rows.append([p['stage'], p['g'], plan_of(p['run']), p['seed'], p['budget'],
                         round(f['F2'], 3) if f else '', round(b['F2'], 3), b['Cmax'], b['N'], round(b['E'], 4), p['n'],
                         int(f"{p['run']}:seed{p['seed']}" == dsel['best']['run'])])
    wcsv('fig_confirm_runs.csv', ['阶段', '组', '计划', '种子', '限时_s', '最终解F2_s', '运行内最好F2_s', '该解联合Cmax_s',
                                  '该解总架次', '该解总能耗_kWh', '候选数', '含该阶段并池入选解'], rows)

    # ---- (b) 确认实验候选
    sel = dc['best']
    b1, b2 = {id(c) for c in dc['B1']}, {id(c) for c in dc['B2']}
    wcsv('fig_confirm_candidates.csv', ['组', '阶段', '种子', '来源', 'F2_s', '联合Cmax_s', '总架次', '总能耗_kWh',
                                        'F2带内', '两层带内', '入选'],
         [[c['g'], c['st'], c['seed'], c['src'], round(c['F2'], 3), c['Cmax'], c['N'], round(c['E'], 4),
           int(id(c) in b1), int(id(c) in b2), int(c is sel)]
          for c in sorted(Cc, key=lambda c: (c['g'], c['st'], c['seed'], c['F2']))])

    # ---- 阈值与稳健性
    own = {}
    for g in ('W/E/N1', 'ALL'):
        s1 = [c for c in Cc if c['g'] == g and c['st'] == '确认阶段1']
        f2own = min(c['F2'] for c in s1)
        bests = sorted(min(c['F2'] for c in s1 if c['seed'] == k) for k in sorted({c['seed'] for c in s1}))
        fin2 = sorted((p['fin'] for p in pr_c if p['g'] == g and p['stage'] == '确认阶段2' and p['fin']),
                      key=lambda c: c['seed'])
        mine = decide([c for c in Cc if c['g'] == g])
        own[g] = dict(阶段1组内F2星_s=round(f2own, 3), 阶段2的ε_s=round((1 + DELTA) * f2own, 1),
                      阶段1各种子最好F2_s=[round(x, 1) for x in bests], 阶段1中位数_s=round(float(np.median(bests)), 1),
                      阶段2各种子最终解=[dict(种子=c['seed'], **brief(c)) for c in fin2],
                      组内按口径81入选=brief(mine['best']),
                      组内入选比并池F2带上限多_s=round(mine['best']['F2'] - (1 + DELTA) * dc['f2s'], 2))
    rob = dict(δ灵敏度=[dict(δ=d, **brief(decide(Cc, d)['best'])) for d in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)],
               留一法=[], 逐种子配对=[])
    for run in sorted({c['run'] for c in Cc}):
        b = decide([c for c in Cc if c['run'] != run])['best']
        rob['留一法'].append(dict(去掉=run, 胜出组=b['g'], 翻转=int(b['g'] != sel['g']), 入选F2_s=round(b['F2'], 3)))
    rob['留一法翻转数'] = f"{sum(x['翻转'] for x in rob['留一法'])}/{len(rob['留一法'])}"
    for k in sorted({c['seed'] for c in Cc}):
        rob['逐种子配对'].append(dict(种子=k, **brief(decide([c for c in Cc if c['seed'] == k])['best'])))
    rob['只看阶段1'] = brief(decide([c for c in Cc if c['st'] == '确认阶段1'])['best'])
    B1l = [c for c in Cc if c['F2'] <= (1 + DELTA) * dc['f2s'] + 1e-9]
    rob['单层容差（F2 带内按 Cmax→N→E）'] = brief(min(B1l, key=lambda c: (c['Cmax'], c['N'], c['E'])))

    def lvl(dd, C, groups):
        return dict(候选数={g: sum(c['g'] == g for c in C) for g in groups}, F2星_s=round(dd['f2s'], 3),
                    F2带上限_s=round((1 + DELTA) * dd['f2s'], 2), F2带内分组={g: sum(c['g'] == g for c in dd['B1']) for g in groups},
                    Cmax星_s=dd['cms'], Cmax带上限_s=round((1 + DELTA) * dd['cms'], 1),
                    两层带内分组={g: sum(c['g'] == g for c in dd['B2']) for g in groups}, 入选=brief(dd['best']),
                    各组最好F2_s={g: round(min(c['F2'] for c in C if c['g'] == g), 3) for g in groups})
    info = dict(说明='口径 8.1（v1.6，D-030）：F2 ≤ (1+δ)F2*，其中联合 Cmax ≤ (1+δ)Cmax*，再按 总架次 → 总能耗；δ = 0.01。'
                   '候选为各运行 archive 与最终解，按 (组, F2, Cmax, N, E) 去重。',
                筛选=lvl(ds, Cs, list(SCREEN)), 确认=dict(**lvl(dc, Cc, ['W/E/N1', 'ALL']), 各组=own), 稳健性=rob)
    json.dump(info, open(OUT / 'fig_confirm_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
