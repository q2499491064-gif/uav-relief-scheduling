# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""从 run_q4.py 的输出目录生成论文问题四所需的表格（只读）。

用法：python q4_tables.py <q4 输出目录>        默认 <项目根>/03_结果/q4
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 项目根（相对路径）
D = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / '03_结果' / 'q4'
M = json.loads((D / 'q4_metrics.json').read_text(encoding='utf-8'))
RT = ['UA', 'UB', 'UC', 'BA', 'BB', 'BC', 'RU', 'RE']
CN = dict(UA='A型运输无人机', UB='B型运输无人机', UC='C型运输无人机', BA='A型电池组', BB='B型电池组', BC='C型电池组',
          RU='中继无人机', RE='中继能源组件')


def rows(name):
    return list(csv.DictReader(open(D / name, encoding='utf-8-sig')))


def trip(d, keys):
    return '/'.join(str(d[k]) for k in keys)


units = rows('q4_units.csv')
tot_time = sum(float(u['运输机占用时长_s']) for u in units)
print(f'== 表 4‑1 原子单元（n = {M["n_units"]}；中继架次 {M["relay_sorties"]}；relay_mode = {M.get("relay_mode")}）')
print('| 单元 | 服务区 | 架次 | 所需中继架次 | 单独执行所需（UA/UB/UC，BA/BB/BC，RU/RE） | 运输机占用时长 (s) | 占比 |')
print('|---|---|---|---|---|---|---|')
for u in units:
    need = '，'.join(['/'.join(u[f'{t}(单独)'] for t in c) for c in (
        ('A型运输无人机', 'B型运输无人机', 'C型运输无人机'), ('A型电池组', 'B型电池组', 'C型电池组'), ('中继无人机', '中继能源组件'))])
    relays = u['所需中继架次'].replace('Q3-', '').replace(',', '、') or '—'
    print(f"| $\\alpha_{{{u['单元']}}}$ | {u['服务区'].replace(',', '、')} | {int(float(u['运输架次数']))} | {relays} | {need} | "
          f"{float(u['运输机占用时长_s']):.1f} | {float(u['运输机占用时长_s']) / tot_time * 100:.1f}% |")
smax = max(float(u['运输机占用时长_s']) for u in units) / tot_time
print(f's_max = {smax:.4f}；K=3 下限 (3s−1)/√2 = {(3 * smax - 1) / 2 ** 0.5:.3f}；K=2 下限 {(2 * smax - 1):.3f}')
print('不分组需求', M['need_K1'], '库存', M['stock'], '利用率', M['utilization_K1'])

det = rows('q4_group_detail.csv')
gap_rows = rows('q4_gap_reasons.csv')
for K in ('2', '3'):
    k = M['K'][K]
    mn = k['main']
    print(f'\n== K = {K} 主方案：缺口 {mn["gap_sum"]}，总量 {mn["total"]}，冗余 {mn["redundancy_sum"]}，CV {mn["cv_uav_time"]:.3f}，'
          f'最大组占比 {mn["max_share"]:.3f}，紧凑度 {mn["compactness_km"]} km；分区数 {k["n_partitions"]}；主方案=拐点 {k["main_equals_knee"]}')
    print('| 组 | 服务区 | 架次 | 工作量占比 | UA/UB/UC | BA/BB/BC | RU/RE |')
    print('|---|---|---|---|---|---|---|')
    g = [r for r in det if r['K'] == K and r['方案'].startswith('主方案')]
    wt = sum(float(r['运输机占用时长_s']) for r in g)
    for r in g:
        print(f"| {r['任务组']} | {r['服务区'].replace(',', '、')} | {int(float(r['运输架次数']))} | {float(r['运输机占用时长_s']) / wt * 100:.1f}% | "
              f"{r['A型运输无人机']}/{r['B型运输无人机']}/{r['C型运输无人机']} | {r['A型电池组']}/{r['B型电池组']}/{r['C型电池组']} | "
              f"{r['中继无人机']}/{r['中继能源组件']} |")
    nd, st, gp = mn['need'], M['stock'], mn['gap']
    print(f"| 合计 | | {sum(int(float(r['运输架次数'])) for r in g)} | | {trip(nd, RT[:3])} | {trip(nd, RT[3:6])} | {trip(nd, RT[6:])} |")
    print(f"| 库存 | | | | {trip(st, RT[:3])} | {trip(st, RT[3:6])} | {trip(st, RT[6:])} |")
    print(f"| 缺口 | | | | {trip(gp, RT[:3])} | {trip(gp, RT[3:6])} | {trip(gp, RT[6:])} |")
    print('各口径 CV：', mn['cv_all'])
    print('-- 缺口原因（主方案）')
    print('| 资源 | 冗余 | 错峰损失 | 副本损失 | 缺口 | 原因 |')
    print('|---|---|---|---|---|---|')
    for r in gap_rows:
        if r['K'] == K and r['方案'].startswith('主方案') and int(r['冗余']) > 0:
            print(f"| {r['资源类型']} | {r['冗余']} | {r['其中错峰损失']} | {r['其中副本损失']} | {r['缺口']} | {r['原因分解']} |")
    part = rows(f'partition_K{K}.csv')
    front = sorted({(int(r['缺口总量']), float(r['运输机占用时长CV'])) for r in part if r['Pareto(缺口,CV)'] == '是'})
    knee = [r for r in part if r['前沿拐点'] == '是']
    print('-- (Gap, CV) 前沿：', '、'.join(f'({a}, {b:.3f})' for a, b in front))
    if knee:
        print('   拐点：', knee[0]['缺口总量'], knee[0]['资源总量'], knee[0]['运输机占用时长CV'], knee[0]['分区(组间用|分隔)'])
    for key, lab in (('minres', '资源最省端点'), ('main', '主方案'), ('balanced', '最均衡端点')):
        e = k[key]
        print(f"   {lab}: {e['gap_sum']} / {e['total']} / {e['cv_uav_time']:.3f}  :: {' | '.join('、'.join(x) for x in e['groups'])}  缺口 {e['gap']}")
    print('-- CV 上限灵敏度：', [(r['CV上限'], r['缺口总量'], r['资源总量'], r['CV']) for r in rows('q4_cv_sensitivity.csv') if r['K'] == K])

# ---------------------------------------------------------------- 追加：拐点两种定义、方法对比、服务时段收缩变体对照
for K in ('2', '3'):
    k = M['K'][K]
    for key, lab in (('knee', '拐点（L2 离理想点最近）'), ('knee_nbi', '拐点（Das NBI：坐标和最小）')):
        if key in k:
            e = k[key]
            print(f"K={K} {lab}: ({e['gap_sum']}, {e['cv_uav_time']:.3f}) 总量 {e['total']} :: "
                  f"{' | '.join('、'.join(x) for x in e['groups'])}；与主方案相同 {k.get('main_equals_' + key)}")
mp = D / 'q4_methods.csv'
if not mp.exists():
    mp = ROOT / '03_结果' / 'compare' / 'q4_methods.csv'
print(f'\n== 方法对比（{mp}）')
print('| K | 方法 | 缺口 | 总量 | CV | 满足 CV ≤ 0.5 | 命中规则 B 最优 | 用时 (s) |')
print('|---|---|---|---|---|---|---|---|')
for r in csv.DictReader(open(mp, encoding='utf-8-sig')):
    if '规则A' in r['方法']:
        continue
    t = float(r['用时_s'])
    print(f"| {r['K']} | {r['方法'].replace('[规则B]', ' [B]')} | {r['缺口总量']} | {r['资源总量']} | "
          f"{float(r['运输机占用时长CV']):.3f} | {r['满足CV≤0.5']} | {r['命中规则B最优']} | {'< 0.001' if t < 0.001 else f'{t:.3f}'} |")
print('规则 A：', [(r['K'], r['方法'], r['缺口总量'], r['资源总量']) for r in csv.DictReader(open(mp, encoding='utf-8-sig'))
                  if '规则A' in r['方法']])
dd = D / 'd013' / 'q4_metrics.json'
if dd.exists():
    M2 = json.loads(dd.read_text(encoding='utf-8'))
    print('\n== 服务时段收缩变体对照（主设定 → 服务时段收缩）')
    for K in ('2', '3'):
        for key in ('main', 'minres', 'balanced'):
            a, b = M['K'][K][key], M2['K'][K][key]
            same = a['groups'] == b['groups']
            print(f"K={K} {key}: 缺口 {a['gap_sum']} → {b['gap_sum']}，总量 {a['total']} → {b['total']}，"
                  f"RU {a['need']['RU']} → {b['need']['RU']}，RE {a['need']['RE']} → {b['need']['RE']}，分组相同 {same}")

# ---------------------------------------------------------------- 追加：5.4 节冗余分解合计、4.3 节虚拟算例
print('\n== 5.4 冗余分解（主方案）')
k1 = sum(M['need_K1'][t] for t in RT) if isinstance(M['need_K1'], dict) else M['need_K1']
print('不分组需求合计', k1)
for K in ('2', '3'):
    g = [r for r in gap_rows if r['K'] == K and r['方案'].startswith('主方案')]
    red = sum(int(r['冗余']) for r in g)
    stg = sum(int(r['其中错峰损失']) for r in g)
    cp = sum(int(r['其中副本损失']) for r in g)
    gap = sum(int(r['缺口']) for r in g)
    lst = '、'.join(f"{r['资源类型']} {r['缺口']}" for r in g if int(r['缺口']) > 0)
    print(f'K={K}: 冗余 {red}（错峰 {stg} + 副本 {cp}），缺口 {gap}：{lst}')

bp = D / 'q4_benchmark.csv'
if not bp.exists():
    bp = ROOT / '03_结果' / 'compare' / 'q4_benchmark.csv'
if bp.exists():
    B = list(csv.DictReader(open(bp, encoding='utf-8-sig')))

    def rng(vals, pct=True):
        lo, hi = min(vals), max(vals)
        f = (lambda v: f'{v * 100:.0f}%') if pct else (lambda v: f'{v:.1f}')
        return f(lo) if abs(hi - lo) < 1e-12 else f'{f(lo)}–{f(hi)}'

    print(f'\n== 4.3 虚拟算例（{bp}；区间为不同 (n, K) 的最小–最大值，命中率含 CV 一级）')
    print('| 方法 | 命中率（规则 A） | 命中率（规则 B） | 满足均衡约束的比例（规则 B） | 平均缺口超出（规则 B；规则 A） | 用时：各 (n,K) 平均的最大值 A / B，最坏 |')
    print('|---|---|---|---|---|---|')
    for m in dict.fromkeys(r['方法'] for r in B):
        a = [r for r in B if r['方法'] == m and r['规则'] == 'A']
        b = [r for r in B if r['方法'] == m and r['规则'] == 'B']
        exb = [float(r['平均缺口超出(满足规则者)']) for r in b if r['平均缺口超出(满足规则者)'] != '']
        exa = [float(r['平均缺口超出(满足规则者)']) for r in a if r['平均缺口超出(满足规则者)'] != '']
        print(f"| {m} | {rng([float(r['命中率_含CV']) for r in a])} | {rng([float(r['命中率_含CV']) for r in b])} | "
              f"{rng([float(r['满足规则比例']) for r in b])} | {rng(exb, False) if exb else '—'}；{rng(exa, False) if exa else '—'} | "
              f"{max(float(r['平均用时_s']) for r in a):.3f} / {max(float(r['平均用时_s']) for r in b):.3f}，"
              f"{max(float(r['最大用时_s']) for r in a + b):.3f} s |")
    sp = bp.with_name('q4_scaling.csv')
    if sp.exists():
        print('-- 规模（n, K, 分区数, 穷举平均, CP-SAT 平均, CP-SAT 未证最优次数, 一致率）：')
        for r in csv.DictReader(open(sp, encoding='utf-8-sig')):
            print('  ', r['单元数n'], r['K'], r['分区总数'], r['穷举平均用时_s'], r['CP-SAT平均用时_s'], r['CP-SAT未证最优次数'],
                  r['CP-SAT与穷举完全一致率'])
