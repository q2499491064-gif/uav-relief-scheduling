# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""子实例精确对照的论文用值：从汇总结果生成显示值（四舍五入到论文位数），供论文数字脚本直接读取。

输入：03_结果/compare/q2_exact/ 下的 per_instance.csv、runs/*/exact.json、runs/FULL-INF/known.json、instances.json
      （先运行 run_exact.py --only-summary）。
输出：03_结果/compare/q2_exact/paper_values.json
  "键"：q2.exact.* → 显示串（比值 2 位小数，百分数 1 位，F2 一位，计数为整数）；
  "说明"：每个键的含义；"原值"：未舍入的数。

    python paper_values.py
"""
import csv
import json
import statistics
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

from common_exact import CP_BUDGET, CP_WORKERS, OUT, SEEDS, load_instances, run_dir

NS = len(SEEDS)                                                   # 种子个数

FAM = {'主族': 'a', '电池共享族': 'b'}
SRC = {'(2-18)': '时间槽下界', '(2-17)': '资源松弛下界', 'CP-SAT': 'CP-SAT 界'}


def hu(x, nd):
    """四舍五入（半数进位），返回显示串。"""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rng(vals, nd):
    """范围串：空 → —；相等 → 单值；否则 lo～hi。"""
    if not vals:
        return '—'
    lo, hi = hu(min(vals), nd), hu(max(vals), nd)
    return lo if lo == hi else f'{lo}～{hi}'


def main():
    insts = {x['id']: x for x in load_instances()}
    rows = [r for r in csv.DictReader(open(OUT / 'per_instance.csv', encoding='utf-8-sig')) if r.get('状态') == '完成']
    for r in rows:
        for k in ('档', '箱数', '证毕', '命中种子数', '列数'):
            r[k] = int(r[k])
        v = r.get('未证时达到已知最好种子数', '')
        r['达到已知最好'] = int(v) if v not in ('', None) else None    # 只在未证毕行有值
    K, D, RAW = {}, {}, {}

    def put(key, val, desc, raw=None):
        K['q2.exact.' + key], D['q2.exact.' + key] = val, desc
        if raw is not None:
            RAW['q2.exact.' + key] = raw

    pv = [r for r in rows if r['证毕']]
    un = [r for r in rows if not r['证毕']]
    put('n_inst', str(len(rows)), '已完成的子实例数（应为 30）')
    put('n_group', str(len({insts[r['实例']]['group'] for r in rows})), '服务区组数（每组配两种机队）')
    put('seeds', str(NS), 'ALNS 种子数')
    put('cp_budget', str(int(CP_BUDGET)), 'CP-SAT 每例限时 s')
    put('cp_threads', str(CP_WORKERS), 'CP-SAT 线程数')
    put('alns_t20', hu(max(15.0, 180 * 20 / 80), 0), 'n = 20 箱时 ALNS 每个种子的限时 s（t_n = max(15, 180n/80)）')
    put('cols_max', str(max(r['列数'] for r in rows)), '完全枚举的列数最大值')
    put('cols_min', str(min(r['列数'] for r in rows)), '完全枚举的列数最小值')
    put('n_proven', str(len(pv)), '证得最优的子实例数')
    put('n_unproven', str(len(un)), '限时内未证毕的子实例数')
    put('pv_nmax', str(max((r['箱数'] for r in pv), default=0)), '证得最优的子实例中最大箱数')
    put('pv_nmin', str(min((r['箱数'] for r in pv), default=0)), '证得最优的子实例中最小箱数')
    put('un_nmin', str(min((r['箱数'] for r in un), default=0)), '未证毕的子实例中最小箱数')
    put('un_nmax', str(max((r['箱数'] for r in un), default=0)), '未证毕的子实例中最大箱数')
    # 证得最优的：命中率、最大差距、最优 / 时间槽下界
    hs = sum(r['命中种子数'] for r in pv)
    put('hit_seeds', str(hs), '证毕实例上达到最优的种子数（分子）')
    put('hit_total', str(NS * len(pv)), '证毕实例上的种子总数（分母）')
    put('hit_pct', hu(100 * hs / (NS * len(pv)), 1) if pv else '—', '证毕实例上达到最优的种子占比 %', hs / (NS * len(pv)) if pv else None)
    put('hit_inst_any', str(sum(r['命中种子数'] > 0 for r in pv)), '证毕实例中至少 1 个种子达到最优的实例数')
    put('hit_inst_all', str(sum(r['命中种子数'] == NS for r in pv)), '证毕实例中全部种子都达到最优的实例数')
    gaps = [float(r['最大F2相对差距_pct']) for r in pv]
    put('gap_max_pct', hu(max(gaps), 1) if gaps else '—', '证毕实例上各种子 F2 与最优的最大相对差距 %', max(gaps) if gaps else None)
    rat = [float(r['最优比2_18']) for r in pv if r['最优比2_18'] != '']
    put('ratio_lo', hu(min(rat), 2) if rat else '—', '证毕实例的 最优 F2 / 时间槽下界 最小值', min(rat) if rat else None)
    put('ratio_hi', hu(max(rat), 2) if rat else '—', '证毕实例的 最优 F2 / 时间槽下界 最大值', max(rat) if rat else None)
    # 首次达到最优的用时（证毕实例上所有命中种子）
    tf = []
    for r in pv:
        ex = json.load(open(run_dir(r['实例']) / 'exact.json', encoding='utf-8'))
        tf += [s['首次达到最优_s'] for s in ex['ALNS对照']['逐种子'] if s.get('命中') and s.get('首次达到最优_s') is not None]
    put('tfirst_med', hu(statistics.median(tf), 1) if tf else '—', '证毕实例上命中种子首次达到最优用时的中位数 s', statistics.median(tf) if tf else None)
    put('tfirst_max', hu(max(tf), 1) if tf else '—', '同上，最大值 s', max(tf) if tf else None)
    # 未证毕的：已知最好解 / 最好下界、下界来源、ALNS 是否达到已知最好解
    ur = [float(r['未证时最好解比下界']) for r in un if r['未证时最好解比下界'] != '']
    put('un_ratio_lo', hu(min(ur), 2) if ur else '—', '未证实例的 已知最好 F2 / 最好下界 最小值', min(ur) if ur else None)
    put('un_ratio_hi', hu(max(ur), 2) if ur else '—', '未证实例的 已知最好 F2 / 最好下界 最大值', max(ur) if ur else None)
    src = Counter(r['最好下界来源'] for r in un)
    put('un_src', '、'.join(SRC.get(k, k) + (f' {v} 例' if len(src) > 1 else '') for k, v in src.most_common()) or '—',
        '未证实例最好下界的来源（全部相同时只写名称）')
    put('un_src_slot', str(src.get('(2-18)', 0)), '未证实例中最好下界为时间槽下界的例数')
    put('un_src_cp', str(src.get('CP-SAT', 0)), '未证实例中最好下界为 CP-SAT 界（减 0.1 s 后）的例数')
    put('un_src_res', str(src.get('(2-17)', 0)), '未证实例中最好下界为资源松弛下界的例数')
    # "达到已知最好"按逐种子对已知最好解判定（列"未证时达到已知最好种子数"），不用"命中"（命中是对 CP-SAT 所得解的模型值判的）
    put('un_alns_best', str(sum(r['达到已知最好'] > 0 for r in un)), '未证实例中 ALNS 至少 1 个种子达到已知最好解的实例数')
    # 未证实例中 CP-SAT 找到比 ALNS 各种子都好的解的：ALNS 最好解比已知最好解高出的百分比
    cpb = [r for r in un if r['达到已知最好'] == 0]
    cb = [float(r['未证时ALNS最好比已知最好高_pct']) for r in cpb if r['未证时ALNS最好比已知最好高_pct'] != '']
    if len(cb) < len(cpb):
        print('注意：有未证实例 ALNS 最好解的 F1 比已知最好解差，百分比只计 F1 相同的', len(cpb) - len(cb), '例')
    put('un_cp_better', str(len(cpb)), '未证实例中 CP-SAT 找到的解优于 ALNS 全部种子的实例数')
    put('un_cp_better_box', '、'.join(str(n) for n in sorted({r['箱数'] for r in cpb})) or '—', '上述实例的箱数（去重、升序）')
    put('un_alns_gap_max_pct', hu(max(cb), 2) if cb else '—', '上述实例中 ALNS 最好解比已知最好解高出的最大百分比（取 2 位小数）', max(cb) if cb else None)
    put('un_alns_gap_min_pct', hu(min(cb), 2) if cb else '—', '同上，最小值', min(cb) if cb else None)
    # 上述实例中 ALNS 最好解差距最大的一例：只记事实特征（箱数、机队、CP-SAT 解的架次数、种子停在同一解上的情况）
    if cpb:
        w = max(cpb, key=lambda r: float(r['未证时ALNS最好比已知最好高_pct'] or 0))
        ss = json.load(open(run_dir(w['实例']) / 'exact.json', encoding='utf-8'))['ALNS对照']['逐种子']
        f2m, k = Counter(round(s_['F2'], 3) for s_ in ss).most_common(1)[0]
        bkf = float(w['未证时已知最好F2'])
        RAW['q2.exact.worst.实例'] = w['实例']                          # 数据标识只记在原值里，不作论文键
        put('worst.n', str(w['箱数']), '该例箱数')
        put('worst.fleet', {'主族': '1 机 1 电', '电池共享族': '1 机 2 电'}[w['机队']], '该例机队')
        put('worst.cpN', str(w['最优解架次数']), '该例 CP-SAT 所得解的架次数')
        put('worst.gap', hu(float(w['未证时ALNS最好比已知最好高_pct']), 2), '该例 ALNS 最好解比已知最好解高出的百分比')
        put('worst.mode_k', str(k), '该例停在同一个解上的种子数（最多的那个解）')
        put('worst.mode_N', '、'.join(str(x) for x in sorted({s_['N'] for s_ in ss if round(s_['F2'], 3) == f2m})), '这些种子的解的架次数')
        put('worst.mode_gap', hu(100 * (f2m - bkf) / bkf, 1), '这些种子的解比已知最好解高出的百分比', 100 * (f2m - bkf) / bkf)
        put('worst.N_rng', rng([s_['N'] for s_ in ss], 0), '该例各种子解的架次数范围')
    SG = '未证时种子比已知最好最大高_pct'
    if any(r[SG] == '' for r in un):
        print('注意：有未证实例的种子 F1 比已知最好解差或被罚，该例不计入种子最大差距')
    ug = [float(r[SG]) for r in un if r[SG] != '']
    put('un_seed_gap_max_pct', hu(max(ug), 1) if ug else '—', '未证实例上各种子 F2 比已知最好解高出的最大百分比', max(ug) if ug else None)
    put('un_seed_best', str(sum(r['达到已知最好'] for r in un)), '未证实例上达到已知最好解的种子数（分母 = seeds × n_unproven）')
    put('un_seed_total', str(NS * len(un)), '未证实例上的种子总数')
    # 表格：档 × 机队
    for t in (1, 2, 3):
        st = [r for r in rows if r['档'] == t]
        if st:
            put(f't{t}.box', rng([r['箱数'] for r in st], 0), f'第 {t} 档子实例的箱数范围')
        for fam, f in FAM.items():
            s = [r for r in st if r['机队'] == fam]
            p_ = [r for r in s if r['证毕']]
            u_ = [r for r in s if not r['证毕']]
            pre = f't{t}.{f}.'
            put(pre + 'n', str(len(s)), f'第 {t} 档{fam}子实例数')
            put(pre + 'pv', str(len(p_)), '证毕数')
            put(pre + 'hit', f"{sum(r['命中种子数'] for r in p_)}/{NS * len(p_)}" if p_ else '—', '证毕实例上达到最优的种子数/种子总数')
            put(pre + 'all', f"{sum(r['命中种子数'] == NS for r in p_)}/{len(p_)}" if p_ else '—', '全部种子都达到最优的实例数/证毕数')
            put(pre + 'gap', hu(max(float(r['最大F2相对差距_pct']) for r in p_), 1) if p_ else '—', '证毕实例最大相对差距 %')
            put(pre + 'r', rng([float(r['最优比2_18']) for r in p_ if r['最优比2_18'] != ''], 2), '最优 F2 / 时间槽下界（范围）')
            put(pre + 'un', str(len(u_)), '未证毕数')
            put(pre + 'ur', rng([float(r['未证时最好解比下界']) for r in u_ if r['未证时最好解比下界'] != ''], 2), '未证：已知最好 F2 / 最好下界（范围）')
            put(pre + 'ub', f"{sum(r['达到已知最好'] > 0 for r in u_)}/{len(u_)}" if u_ else '—', '未证：ALNS 达到已知最好解的实例数/未证数')
            put(pre + 'useed', f"{sum(r['达到已知最好'] for r in u_)}/{NS * len(u_)}" if u_ else '—', '未证：达到已知最好解的种子数/种子总数')
            ugs = [float(r[SG]) for r in u_ if r[SG] != '']
            put(pre + 'ugap', hu(max(ugs), 1) if ugs else '—', '未证：各种子 F2 比已知最好解高出的最大百分比')
            put(pre + 'us', '、'.join(f'{SRC.get(k, k)}' + (f'×{v}' if v > 1 else '')
                                      for k, v in Counter(r['最好下界来源'] for r in u_).most_common()) or '—', '未证：最好下界的来源')
    # 全规模、资源不限的已知最优算例
    kn = run_dir('FULL-INF') / 'known.json'
    if kn.exists():
        fk = json.load(open(kn, encoding='utf-8'))
        a = fk['ALNS对照']
        put('full.opt', hu(fk['已知最优']['F2'], 1), '全规模资源不限算例的已知最优 F2 s（= 资源松弛下界，与 q2.lb.res 同位数；正文引 q2.lb.res）', fk['已知最优']['F2'])
        put('full.hit', str(a['命中种子数']), '10 个种子中达到已知最优的个数')
        put('full.gap_max_pct', hu(100 * a['最大F2相对差距'], 1), '各种子与已知最优的最大相对差距 %', 100 * a['最大F2相对差距'])
        gs = sorted(s['F2相对差距'] for s in a['逐种子'])
        put('full.gap_min_pct', hu(100 * gs[0], 1), '各种子与已知最优的最小相对差距 %', 100 * gs[0])
        put('full.gap_med_pct', hu(100 * statistics.median(gs), 1), '各种子与已知最优的相对差距中位数 %', 100 * statistics.median(gs))
        put('full.N_opt', str(fk['已知最优']['N']), '已知最优解的架次数（每箱单独直飞）')
        put('full.N_rng', rng([s['N'] for s in a['逐种子']], 0), 'ALNS 各种子解的架次数范围')
        put('full.best', hu(a['F2最好'], 1), 'ALNS 最好 F2 s', a['F2最好'])
        put('full.med', hu(a['F2中位'], 1), 'ALNS 中位 F2 s', a['F2中位'])
        put('full.t', hu(180, 0), '每个种子的限时 s')
        tf_ = a.get('首次达到最优_s_中位')
        put('full.tfirst_med', hu(tf_, 0) if tf_ is not None else '—', '达到已知最优的种子首次达到的用时中位数 s', tf_)
    res = dict(说明文件='子实例精确对照的论文用值；未证实例的下界取 CP-SAT 界、时间槽下界、资源松弛下界三者最大（三者对子实例都成立）；'
                        '未证实例"达到已知最好解"逐种子与已知最好值比较（F1、F2 都不超过，容差 1e-6）',
               键=K, 说明=D, 原值=RAW)
    (OUT / 'paper_values.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    for k, v in K.items():
        print(k, '=', v)


if __name__ == '__main__':
    main()
