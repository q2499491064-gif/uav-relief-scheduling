# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题三两方案对照：主方案（WEN1 站组、换站方案 1、T1 = 3000）与稳健备选方案（原主方案 ALL 站组、
换站方案 7、T1 = 1400）并列的指标、链路余量、资源与求解预算。只读结果文件，不求解。

输入：
    主方案      03_结果/q3/（metrics.json、sorties.csv、relay_sorties.csv、comm_status_1s.csv）、03_结果/sensitivity/q3/
    稳健备选    03_结果/_backup/q3_ALL_P7_T1400/（同名文件）、03_结果/sensitivity/q3_v2_ALL/
    站址覆盖    03_结果/compare/q3_cover/fig_sites_stations.csv、fig_sites_pairs.csv（"组"列：W/E/N1、ALL）
    长跑记录    03_结果/q3/runs/final*.json、stage2.json
输出：03_结果/compare/q3_two_plans/对照表.csv（逐项两列）、keys.json（"键"为论文显示值，"原值"为未舍入值；
      显示值按十进制四舍五入由原值一次舍入）。

    python compare/q3_two_plans/two_plans.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from bisect import bisect_left, bisect_right
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import paths  # noqa: E402

R = paths.RESULTS
OUT = R / 'compare' / 'q3_two_plans'
PLANS = {'sel': dict(q3=R / 'q3', sens=R / 'sensitivity' / 'q3', grp='W/E/N1', rounds=('final', 'final2', 'final3'), eps='stage2'),
         'alt': dict(q3=R / '_backup' / 'q3_ALL_P7_T1400', sens=R / 'sensitivity' / 'q3_v2_ALL', grp='ALL',
                     rounds=('finalA', 'finalA2'), eps=None)}
COV = R / 'compare' / 'q3_cover'
USED = []
ML = {}          # 各方案逐秒最优余量原值（升序）


def compare_curves(a, b, top=12.0):
    """两方案"全部门限统一收紧 m dB 时的中断秒数"n(m) = #{余量 < m} 的逐段比较，m ∈ (0, top]。
    n(m) 只在越过某个余量值后跳变，故在相邻两个余量值 (lo, hi] 上为常值 #{余量 < hi}。返回 [(lo, hi, 主方案 − 备选的符号)]。"""
    segs = []
    lo = 0.0
    for hi in sorted(set(a) | set(b) | {top}):
        if hi > top:
            break
        s = (bisect_left(a, hi) > bisect_left(b, hi)) - (bisect_left(a, hi) < bisect_left(b, hi))
        if segs and segs[-1][2] == s:
            segs[-1][1] = hi
        else:
            segs.append([lo, hi, s])
        lo = hi
    return segs


def hu(x, nd):
    """十进制四舍五入（ROUND_HALF_UP）到 nd 位小数"""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rd(p: Path):
    USED.append(p)
    return list(csv.DictReader(open(p, encoding='utf-8-sig')))


def rj(p: Path):
    USED.append(p)
    return json.loads(p.read_text(encoding='utf-8-sig'))


def plan(tag, g):
    m = rj(g['q3'] / 'metrics.json')
    s = rj(g['sens'] / 'summary.json')
    st = [r for r in rd(COV / 'fig_sites_stations.csv') if r['组'] == g['grp']]
    pr = [r for r in rd(COV / 'fig_sites_pairs.csv') if r['组'] == g['grp'] and r['悬停点可覆盖'] == '1']
    mc = {float(r['m']): r for r in rd(g['sens'] / 'margin_curve.csv')}
    so, rs = rd(g['q3'] / 'sorties.csv'), rd(g['q3'] / 'relay_sorties.csv')
    cs = Counter(r['保障方式'] for r in rd(g['q3'] / 'comm_status_1s.csv'))
    bh = min(st, key=lambda r: float(r['回传余量dB']))
    acc = min(pr, key=lambda r: float(r['悬停点接入余量dB']))
    thin = [r for r in pr if float(r['悬停点接入余量dB']) < 1.0]
    bat = Counter(r['电池编号'] for r in so)
    ex = [r for r in st if r['3600s个数'] not in ('', '0')]
    cap = next(c['容量上限'] for c in s['中继容量灵敏度']['逐容量'] if int(c['中断秒次']) == 0)
    runs = {p: rj(R / 'q3' / 'runs' / f'{p}.json') for p in g['rounds']}
    src = m['方案来源']
    rnd = next(i + 1 for i, p in enumerate(g['rounds']) if src.startswith(p + '_'))
    seeds = {len(v) for v in runs.values()}
    tl = {x.get('tlim') for v in runs.values() for x in v}
    assert len(seeds) == 1 and len(tl) == 1, (seeds, tl)
    budget = f"{len(runs)} 轮 × {seeds.pop()} 种子 × {tl.pop():g} s"
    if g['eps']:
        e = rj(R / 'q3' / 'runs' / f"{g['eps']}.json")
        budget += f"；另 ε 阶段 {len({tuple(x['spec']) for x in e})} 个 T1 × {len({x['seed'] for x in e})} 种子 × {max(x.get('tlim') for x in e):g} s"
    raw = {'F2': m['F2_加权平均送达时刻_s'], 'cmax': m['Cmax_s'], 'cmax_tr': m['运输Cmax_s'], 'n_tr': m['运输架次数'],
           'n_relay': m['中继架次数'], 'E': m['总能耗_kWh'], 'E_relay': m['中继能耗_kWh'],
           'bh_min': float(bh['回传余量dB']), 'e2e_min': s['最小余量_dB'], 'acc_min': float(acc['悬停点接入余量dB']),
           'acc_lt1_n': len(thin), 'acc_lt1_excl_n': sum(r['独占'] == '1' for r in thin), 'pts': s['逐秒采样点'],
           'cap_need': int(cap), 'excl_hard_n': sum(int(r['3600s个数']) for r in ex),
           'soc_tr_min': min(float(r['返航SOC（%）']) for r in so), 'soc_relay_min': min(float(r['返航SOC（%）']) for r in rs),
           'uav_n': len({r['无人机编号'] for r in so}), 'bat_n': len(bat), 'pack_n': len({r['能源组件编号'] for r in rs}),
           'relay_uav_n': len({r['中继无人机编号'] for r in rs}), 'bat_max_use': max(bat.values()),
           'relay_s_file': cs['中继'], 'direct_s_file': cs['直连'], 'relay_s_margin': s['中继秒数'], 'direct_s_margin': s['直连秒数']}
    raw['diff_s'] = raw['relay_s_file'] - raw['relay_s_margin']
    ml = rj(g['sens'] / 'margin_low.json')              # 逐秒最优余量原值（< 12 dB，升序）：细门限 0.05 dB 要用原值计数
    assert ml['逐秒采样点'] == s['逐秒采样点'] and bisect_left(ml['余量_dB'], 0.5) == int(mc[0.5]['中断秒数'])
    ML[tag] = ml['余量_dB']
    raw['m0_05_s'] = bisect_left(ml['余量_dB'], 0.05)
    raw['m0_05_pct'] = 100 * raw['m0_05_s'] / s['逐秒采样点']
    for k in (0.5, 1.0, 1.5, 2.0):
        n = f"m{str(k).rstrip('0').rstrip('.').replace('.', '_')}"
        raw[f'{n}_s'] = int(mc[k]['中断秒数'])
        raw[f'{n}_pct'] = 100 * raw[f'{n}_s'] / s['逐秒采样点']      # 由秒数与采样点直接算（csv 的占比列已舍入）
        assert abs(raw[f'{n}_pct'] - 100 * float(mc[k]['中断占比'])) < 0.01, (n, raw[f'{n}_pct'], mc[k]['中断占比'])
    nd = {'F2': 3, 'cmax': 1, 'cmax_tr': 1, 'E': 4, 'E_relay': 4, 'bh_min': 2, 'e2e_min': 3, 'acc_min': 3, 'soc_tr_min': 2,
          'soc_relay_min': 2}
    keys = {k: (hu(v, nd[k]) if k in nd else hu(v, 2) if k.endswith('_pct') else str(v)) for k, v in raw.items()}
    keys.update(bh_min_site=bh['显示名'], acc_min_link=f"{acc['显示名']}→{acc['服务区']}",
                acc_lt1_links='、'.join(f"{r['显示名']}→{r['服务区']}" for r in thin),
                excl_hard_sites='；'.join(f"{r['显示名']}：{r['其中3600s硬时限']}" for r in ex),
                bat_max_use_ids='、'.join(k for k, v in bat.items() if v == raw['bat_max_use']),
                budget=budget, src=src, src_round=f'第 {rnd} 轮（{g["rounds"][rnd - 1]}）')
    return raw, keys


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {tag: plan(tag, g) for tag, g in PLANS.items()}
    # 门限统一收紧 m dB 时两方案中断秒数的逐段比较（原值精确分段）；主方案更少的第一段给两个端点键
    segs = compare_curves(ML['sel'], ML['alt'])
    k1 = next(i for i, x in enumerate(segs) if x[2] < 0)
    lo, hi, _ = segs[k1]
    more_hi = next(x[1] for x in segs[k1 + 1:] if x[2] > 0)       # 其后"主方案更多"一段的上端（备选的最小回传余量处）
    cmp_raw = {'zero_hi': segs[0][1] if segs[0][2] == 0 else 0.0, 'less_lo': lo, 'less_hi': hi, 'more_hi': more_hi,
               'segments': [dict(m下端_不含=a, m上端_含=b, 比较={1: '主方案更多', -1: '主方案更少', 0: '相等'}[s]) for a, b, s in segs]}
    for t in res:                  # m 刚超过 more_hi（≈5.12 dB）时的中断秒数与占比：#{余量 ≤ more_hi}
        n5 = bisect_right(ML[t], more_hi)
        res[t][0].update(m5_12_s=n5, m5_12_pct=100 * n5 / res[t][0]['pts'])
        res[t][1].update(m5_12_s=str(n5), m5_12_pct=hu(100 * n5 / res[t][0]['pts'], 2))
    items = list(res['sel'][1])
    with open(OUT / '对照表.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['项目', '主方案（WEN1，换站方案 1，T1 = 3000）', '稳健备选（ALL，换站方案 7，T1 = 1400）'])
        for k in items:
            w.writerow([k, res['sel'][1][k], res['alt'][1][k]])
    out = {'说明': '问题三主方案与稳健备选方案的对照（V3-02）；键名 q3.two.{sel,alt}.*；显示值由原值十进制四舍五入一次得到。'
                 '全部门限统一收紧 m dB 时（中断秒数 = 逐秒最优余量 < m 的个数，余量取原值）：m ≤ q3.two.cmp.zero_hi 两方案都无中断；'
                 'm ∈ (less_lo, less_hi] 是主方案中断秒数少于备选的第一段；(less_hi, more_hi] 主方案更多；'
                 'm5_12_* 为 m 刚超过 more_hi（备选的最小回传余量）时的值；逐段比较见 原值 → q3.two.cmp.segments',
           '生成时间': time.strftime('%Y-%m-%d %H:%M:%S'),
           '输入SHA256': {p.relative_to(R).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in dict.fromkeys(USED)},
           '原值': {**{f'q3.two.{t}.{k}': v for t in res for k, v in res[t][0].items()},
                  **{f'q3.two.cmp.{k}': v for k, v in cmp_raw.items()}},
           '键': {**{f'q3.two.{t}.{k}': v for t in res for k, v in res[t][1].items()},
                 **{f'q3.two.cmp.{k}': hu(cmp_raw[k], 4) for k in ('zero_hi', 'less_lo', 'less_hi', 'more_hi')},
                 **{f'q3.two.cmp.{k}_2': hu(cmp_raw[k], 2) for k in ('zero_hi', 'less_lo', 'less_hi', 'more_hi')}}}   # 正文与 dB 余量同为两位
    (OUT / 'keys.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'写出 {OUT / "对照表.csv"}（{len(items)} 项）与 keys.json（{len(out["键"])} 个键）')


if __name__ == '__main__':
    main()
