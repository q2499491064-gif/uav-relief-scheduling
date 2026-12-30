# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题四均衡口径的稳健性（只读补充分析；不改正式结果）

判定规则（运行前写定）
--------------------------------------------------------------------------------
第 1 步　复现（任一项不通过即以退出码 2 停止，不做第 2 步）
  (a) 用冻结代码 02_代码/q4/q4_core.py 从 03_结果/q3 重建实例，按原规则（run_q4.py 的
      lex_order + pick）重选：CV(运输机占用时长) ≤ 0.5 的分区中按 缺口 → 资源总量 → CV → 紧凑度 取第一；
      K=2、3 都须与 03_结果/q4/q4_partition.csv 的分组一致（也与 q4_metrics.json 的 main 一致）。
  (b) 逐行核对 partition_K2/K3.csv：分区集合、缺口、资源总量、字典序名次、"满足CV≤0.5"标记相同；
      CV（四种工作量）差 ≤ 5e-5，紧凑度差 ≤ 5e-4（CSV 分别保留 4、3 位小数）。
  (c) 直接在 CSV 的列上按原规则重选，结果相同。
  (d) 由 q4_units.csv 的单元工作量独立重算 CV（四种工作量），与 CSV 的差 ≤ 1e-4。
      〔首次运行后修订，第 2 步尚未运行：单元表只保留 2 位小数，能耗口径因舍入传播差 3.5e-4、3.8e-4，
       超出 1e-4。改为 (d1) 单元表逐值核对 + (d2) 按舍入传播上界核对；原容差的结果照记、不作门槛。
       (a)–(c) 不受影响；第 2 步用冻结代码的精确工作量，不用单元表。〕
〔09-25 修订（源头舍入修正）：run_q4 写出的 CV 由 4 位小数改为全精度，(a) 中 CV 的比较由
  "4 位小数相等"改为"差 ≤ 5e-5"（与 check_all 的容差同量级）；判定内容不变。〕
第 2 步　换口径（W_m 为组 m 的工作量，W̄ 为 K 组平均）
  极差比 R = (max W − min W)/W̄；最大相对偏差 D = max|W_m − W̄|/W̄；基尼系数 G = Σ_i Σ_j |W_i − W_j| /(2K²W̄)。
  阈值：n_B = 该 K 下 CV(运输机占用时长) ≤ 0.5 的分区数；τ = 全部分区该口径值（保留 9 位小数）的第 n_B 小值；
        可行 ⇔ 值 ≤ τ（与 τ 并列的一并计入）。
  选择：可行分区中按 缺口 → 资源总量 → 新口径 → 紧凑度 取第一。
  名次：可行分区中按 缺口 → 资源总量 → 新口径 比较，名次 = 1 + 严格优于推荐分区的个数（并列数另报）；
        推荐分区不可行时记"未通过阈值"，另报其口径值与在全部分区中的分位。
可选　　工作量换成 运输能耗、箱数、交付质量，四种口径（CV、R、D、G）各做一次，阈值规则同上
        （可行比例对齐原规则 CV(运输机占用时长) ≤ 0.5）；CV 另报固定阈值 0.5 的结果（补充）。

输入（只读）：03_结果/q3/{sorties,relay_sorties,comm_phases}.csv（经 q4_core.load_q3）；
             03_结果/q4/{partition_K2,partition_K3,q4_partition,q4_units}.csv、q4_metrics.json
输出：03_结果/sensitivity/q4_balance/
    reproduce_check.csv          第 1 步核对明细
    balance_variants.csv         各 (K, 工作量, 口径, 阈值规则) 的阈值、可行数、选中分区、推荐分区名次
    partition_measures_K2.csv    全部分区的各口径值（4 种工作量 × 4 种口径）与可行标记（按原字典序排列）
    partition_measures_K3.csv
    summary.json                 论文要用的关键数字
用法：python q4_balance.py　（单进程、无随机数；重复运行结果相同）
"""
import os
import sys

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'                        # 数值库单线程：import numpy 之前限制线程
sys.dont_write_bytecode = True                  # 只读：不在 02_代码/q4、common 下生成 .pyc

import csv                                      # noqa: E402
import hashlib                                  # noqa: E402
import json                                     # noqa: E402
from pathlib import Path                        # noqa: E402

import numpy as np                              # noqa: E402

ROOT = Path(__file__).resolve().parents[3]      # 02_代码/sensitivity/q4_balance/ 的上三级 = 项目根
Q3DIR = ROOT / '03_结果' / 'q3'
Q4DIR = ROOT / '03_结果' / 'q4'
OUT = ROOT / '03_结果' / 'sensitivity' / 'q4_balance'
sys.path.insert(0, str(ROOT / '02_代码' / 'q4'))
import q4_core as qc                            # noqa: E402  冻结代码，只调用、不修改

CV_MAX = 0.5
TOL_CV = 1e-12                                  # 与 run_q4.pick 相同
WORKLOADS = ['uav_time', 'energy', 'boxes', 'mass']
WL_CN = {'uav_time': '运输机占用时长', 'energy': '运输能耗', 'boxes': '箱数', 'mass': '交付质量'}
WL_COL = {'uav_time': '运输机占用时长_s', 'energy': '运输能耗_kWh', 'boxes': '箱数', 'mass': '交付质量_kg'}
MEASURES = ['cv', 'range', 'maxdev', 'gini']
MS_CN = {'cv': 'CV', 'range': '极差比', 'maxdev': '最大相对偏差', 'gini': '基尼系数'}
NEW3 = ['range', 'maxdev', 'gini']


class ReproError(RuntimeError):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(p, header, rows):
    with open(p, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def pkey(groups):
    return frozenset(frozenset(g) for g in groups)


def pkey_from_str(s):
    """'S001,S002 | S003' → frozenset(frozenset)"""
    return pkey([x.strip() for x in g.split(',') if x.strip()] for g in s.split('|'))


def measures(W):
    """W: (分区数, K) 各组工作量 → 四种均衡口径。CV 的写法与 q4_core.evaluate 逐字相同。"""
    K = W.shape[1]
    mu = np.maximum(W.mean(axis=1), 1e-9)
    cv = W.std(axis=1) / mu
    rng = (W.max(axis=1) - W.min(axis=1)) / mu
    dev = np.abs(W - W.mean(axis=1, keepdims=True)).max(axis=1) / mu
    gini = np.abs(W[:, :, None] - W[:, None, :]).sum(axis=(1, 2)) / (2.0 * K * K * mu)
    return dict(cv=cv, range=rng, maxdev=dev, gini=gini)


def r4(x):
    return round(float(x), 4)


# ============================================================================ 第 1 步：复现
def reproduce(inst, frozen, metrics, units_rows):
    checks = []

    def chk(K, item, ok, note=''):
        checks.append([K, item, '通过' if ok else '不通过', note])
        return bool(ok)

    all_ok = chk('-', '原子单元与 q4_metrics.json 一致', [list(u) for u in inst.units] == metrics['units'],
                 f'{inst.n} 个单元')
    # q4_units.csv 的单元工作量（(d) 用）
    unit_of_site, uw = {}, {wl: [] for wl in WORKLOADS}
    for k, r in enumerate(units_rows):
        for s in r['服务区'].split(','):
            unit_of_site[s] = k
        for wl in WORKLOADS:
            uw[wl].append(float(r[WL_COL[wl]]))
    all_ok &= chk('-', 'q4_units.csv 的单元划分与冻结代码一致',
                  [sorted(r['服务区'].split(',')) for r in units_rows] == [sorted(u) for u in inst.units])
    uw = {wl: np.array(v) for wl, v in uw.items()}
    n_eq = sum(int(round(float(inst.work[k, qc.WORK_KEYS.index(wl)]), 2) == uw[wl][k])
               for wl in WORKLOADS for k in range(inst.n))
    all_ok &= chk('-', '(d1) 冻结代码的单元工作量保留 2 位小数后与 q4_units.csv 逐值相同',
                  n_eq == len(WORKLOADS) * inst.n, f'{n_eq}/{len(WORKLOADS) * inst.n} 个值相同')
    res = {}
    for K in (2, 3):
        parts = qc.enumerate_partitions(inst.n, K)
        ev = qc.evaluate(inst, parts)
        comp = qc.compactness(inst, parts)
        order = qc.lex_order(ev, comp)
        i0 = next(int(i) for i in order if ev['cv'][i] <= CV_MAX + TOL_CV)          # run_q4.pick
        keys = [pkey(inst.sites_of(int(m)) for m in P) for P in ev['parts']]
        pstr = [' | '.join(','.join(inst.sites_of(int(m))) for m in P) for P in ev['parts']]
        # (a)
        ok_a = chk(K, '(a) 冻结代码按原规则重选 = q4_partition.csv', keys[i0] == frozen[K], pstr[i0])
        mm = metrics['K'][str(K)]['main']
        ok_a &= chk(K, '(a) 重选结果 = q4_metrics.json 的 main（分组、缺口、总量、CV）',
                    keys[i0] == pkey(mm['groups']) and int(ev['gap_sum'][i0]) == mm['gap_sum']
                    and int(ev['tot_sum'][i0]) == mm['total'] and abs(ev['cv'][i0] - mm['cv_uav_time']) <= 5e-5,   # 09-25 修订：q4_metrics.json 的 CV 改为全精度，原为 4 位小数相等
                    f"缺口 {int(ev['gap_sum'][i0])}，总量 {int(ev['tot_sum'][i0])}，CV {r4(ev['cv'][i0])}")
        # (b)
        rows = read_csv(Q4DIR / f'partition_K{K}.csv')
        byk = {pkey_from_str(r['分区(组间用|分隔)']): r for r in rows}
        ok_b = chk(K, '(b) 分区集合一致（个数、成员）',
                   len(rows) == len(parts) == len(byk) and set(byk) == set(keys), f'{len(parts)} 个分区')
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(1, len(order) + 1)
        bad = dict(gap=0, tot=0, rank=0, flag=0, main=0)
        dmax = dict(cv=0.0, comp=0.0)
        dmax.update({f'cv_{wl}': 0.0 for wl in WORKLOADS})
        Wall = inst.sub_work[ev['parts']]
        cv_wl = {wl: measures(Wall[:, :, qc.WORK_KEYS.index(wl)])['cv'] for wl in WORKLOADS}
        for i, k in enumerate(keys):
            r = byk[k]
            bad['gap'] += int(r['缺口总量']) != int(ev['gap_sum'][i])
            bad['tot'] += int(r['资源总量']) != int(ev['tot_sum'][i])
            bad['rank'] += int(r['字典序名次']) != int(rank[i])
            bad['flag'] += (r['满足CV≤0.5'] == '是') != bool(ev['cv'][i] <= CV_MAX + TOL_CV)
            bad['main'] += ('主方案' in r['选中方案']) != (i == i0)
            dmax['cv'] = max(dmax['cv'], abs(float(r['运输机占用时长CV']) - ev['cv'][i]))
            dmax['comp'] = max(dmax['comp'], abs(float(r['紧凑度_km']) - comp[i]))
            for wl in WORKLOADS:
                dmax[f'cv_{wl}'] = max(dmax[f'cv_{wl}'], abs(float(r['CV_' + WL_COL[wl]]) - cv_wl[wl][i]))
        ok_b &= chk(K, '(b) 缺口、资源总量、字典序名次、可行标记、主方案标记逐行相同', not any(bad.values()),
                    '不一致行数 ' + '，'.join(f'{a}={b}' for a, b in bad.items()))
        ok_b &= chk(K, '(b) CV 与紧凑度（CSV 分别保留 4、3 位小数）',
                    dmax['cv'] <= 5e-5 + 1e-9 and dmax['comp'] <= 5e-4 + 1e-9
                    and all(dmax[f'cv_{wl}'] <= 5e-5 + 1e-9 for wl in WORKLOADS),
                    '最大差：' + '，'.join(f'{a} {b:.2e}' for a, b in dmax.items()))
        # (c)
        g = np.array([int(r['缺口总量']) for r in rows])
        t = np.array([int(r['资源总量']) for r in rows])
        c4 = np.array([float(r['运输机占用时长CV']) for r in rows])
        cp = np.array([float(r['紧凑度_km']) for r in rows])
        fz = np.array([r['满足CV≤0.5'] == '是' for r in rows])
        o = np.lexsort((cp, c4, t, g))
        j0 = next(int(j) for j in o if fz[j])
        ok_c = chk(K, '(c) 在 CSV 列上按原规则重选 = q4_partition.csv',
                   pkey_from_str(rows[j0]['分区(组间用|分隔)']) == frozen[K], rows[j0]['分区(组间用|分隔)'])
        # (d) 由 q4_units.csv 的单元工作量独立重算 CV。
        #   事先定的容差 1e-4 没有考虑 q4_units.csv 只保留 2 位小数（能耗单位 kWh，单元能耗小至 1.82）带来的
        #   舍入传播；首次运行（第 2 步尚未运行）能耗口径最大差 3.5e-4、3.8e-4 超出 1e-4。改为：
        #   (d-原) 原容差 1e-4 的结果照记，不作门槛；
        #   (d2)  |CV_单元表 − CV_CSV| ≤ 舍入传播上界 + 5e-5。上界：各单元值误差 ≤ δ = 0.005，组 m 含 n_m 个单元，
        #         |ΔCV| ≤ (sqrt(Σ n_m²)·δ/√K + CV'·nδ/K) / (μ' − nδ/K)（CV'、μ' 由单元表算出，n 为单元总数）；
        #   (d1)  单元表逐值核对见上方（冻结代码的精确单元工作量保留 2 位小数后与单元表相同）。
        dd = {wl: 0.0 for wl in WORKLOADS}
        dratio = {wl: 0.0 for wl in WORKLOADS}                 # 差 / 允许值 的最大值（≤ 1 为通过）
        whole = True
        delta, n_all = 0.005, inst.n
        for r in rows:
            gw = []
            for grp in r['分区(组间用|分隔)'].split('|'):
                ss = [x.strip() for x in grp.split(',') if x.strip()]
                us = sorted({unit_of_site[s] for s in ss})
                whole &= sorted(ss) == sorted(s for s in unit_of_site if unit_of_site[s] in us)
                gw.append(us)
            nm = np.array([len(us) for us in gw], dtype=float)
            for wl in WORKLOADS:
                W = np.array([[uw[wl][us].sum() for us in gw]])
                cvp = measures(W)['cv'][0]
                mup = W.mean()
                diff = abs(cvp - float(r['CV_' + WL_COL[wl]]))
                bound = (np.sqrt((nm ** 2).sum()) * delta / np.sqrt(K) + cvp * n_all * delta / K) \
                    / (mup - n_all * delta / K) + 5e-5
                dd[wl] = max(dd[wl], diff)
                dratio[wl] = max(dratio[wl], diff / bound)
        chk(K, '(d-原) 由 q4_units.csv 重算 CV，差 ≤ 1e-4（事先容差，只记录）', all(v <= 1e-4 for v in dd.values()),
            '最大差：' + '，'.join(f'{WL_CN[wl]} {v:.2e}' for wl, v in dd.items()))
        ok_d = chk(K, '(d2) 由 q4_units.csv 重算 CV，差 ≤ 舍入传播上界 + 5e-5；各组由整单元构成',
                   whole and all(v <= 1.0 for v in dratio.values()),
                   '差/允许值 最大为：' + '，'.join(f'{WL_CN[wl]} {v:.3f}' for wl, v in dratio.items()))
        all_ok &= ok_a and ok_b and ok_c and ok_d
        res[K] = dict(parts=parts, ev=ev, comp=comp, order=order, i0=i0, keys=keys, pstr=pstr, rank=rank)
    return all_ok, checks, res


# ============================================================================ 第 2 步：换口径
def rank_info(i0, feas, gap, tot, vals):
    g0, t0, v0 = gap[i0], tot[i0], vals[i0]
    b_gap = feas & (gap < g0)
    b_tot = feas & (gap == g0) & (tot < t0)
    b_val = feas & (gap == g0) & (tot == t0) & (vals < v0)
    tie = feas & (gap == g0) & (tot == t0) & (vals == v0)
    tie[i0] = False
    n_better = int(b_gap.sum() + b_tot.sum() + b_val.sum())
    return dict(feasible=bool(feas[i0]), rank=(1 + n_better) if feas[i0] else None, ties=int(tie.sum()),
                better_gap=int(b_gap.sum()), better_total=int(b_tot.sum()), better_measure=int(b_val.sum()),
                better_idx=np.where(b_gap | b_tot | b_val)[0])


def variant(R, allm, wl, m, rule, nB):
    ev, comp, i0 = R['ev'], R['comp'], R['i0']
    gap, tot = ev['gap_sum'].astype(np.int64), ev['tot_sum'].astype(np.int64)
    vals = np.round(allm[wl][m], 9)
    if rule == 'quantile':
        tau = float(np.sort(vals)[nB - 1])
        feas = vals <= tau
    else:                                        # 'fixed'：CV ≤ 0.5（与原规则同一写法）
        tau = CV_MAX
        feas = allm[wl]['cv'] <= CV_MAX + TOL_CV
    o = np.lexsort((comp, vals, tot, gap))
    fo = o[feas[o]]
    pick = int(fo[0])
    ri = rank_info(i0, feas, gap, tot, vals)
    pos = int(np.where(fo == i0)[0][0]) + 1 if feas[i0] else None      # 含紧凑度一级的位次
    N = len(vals)
    # 补充（描述性，不参与选择）：(缺口, 总量) 优于推荐分区的分区中口径值最小者 = 放宽阈值时最先改变选择的分区
    better_all = (gap < gap[i0]) | ((gap == gap[i0]) & (tot < tot[i0]))
    near = None
    if better_all.any():
        idx = np.where(better_all)[0]
        jn = int(idx[np.lexsort((comp[idx], vals[idx]))][0])
        near = dict(j=jn, gap=int(gap[jn]), tot=int(tot[jn]), val=float(allm[wl][m][jn]),
                    ratio=float(vals[jn] / tau), frac_needed=float((vals <= vals[jn]).mean()))
    return dict(wl=wl, m=m, rule=rule, tau=tau, n_feas=int(feas.sum()), frac=float(feas.mean()),
                feas=feas, pick=pick, pick_is_rec=(pick == i0), pick_gap=int(gap[pick]), pick_tot=int(tot[pick]),
                pick_val=float(allm[wl][m][pick]), pick_cv_uav=float(allm['uav_time']['cv'][pick]),
                rec_val=float(allm[wl][m][i0]), rec_pct=float((vals <= vals[i0]).sum() / N), pos=pos, near=near, **ri)


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:                            # noqa: BLE001
        pass
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = {}
    for r in read_csv(Q4DIR / 'q4_partition.csv'):
        frozen.setdefault(int(r['K（2或3）']), []).append(r['服务区列表'].split(','))
    frozen = {K: pkey(v) for K, v in frozen.items()}
    with open(Q4DIR / 'q4_metrics.json', encoding='utf-8') as f:
        metrics = json.load(f)
    units_rows = read_csv(Q4DIR / 'q4_units.csv')

    data = qc.load_q3(Q3DIR)
    inst = qc.Q4Instance(data)                   # relay_mode='copy'（共用中继按整架次复制），与 run_q4 默认相同
    ok, checks, res = reproduce(inst, frozen, metrics, units_rows)
    write_csv(OUT / 'reproduce_check.csv', ['K', '核对项', '结果', '说明'], checks)
    for c in checks:
        print('[复现]', *c)
    if not ok:
        print('复现未通过：按事先规则停止，不做第 2 步。明细见 reproduce_check.csv')
        sys.exit(2)

    summary = dict(
        说明='J-C09 问题四均衡口径稳健性（只读补充分析；推荐分区不变，D-049）',
        事先规则=('原规则：CV(运输机占用时长) ≤ 0.5 下按 缺口→资源总量→CV→紧凑度 取第一。新口径：极差比 (max−min)/mean、'
              '最大相对偏差 max|x−mean|/mean、基尼系数 ΣΣ|xi−xj|/(2K²mean)；阈值取全部分区该口径值的第 n_B 小值'
              '（n_B 为 CV ≤ 0.5 的分区数，使可行比例相同，并列计入）；可行分区中按 缺口→资源总量→新口径→紧凑度 重选；'
              '名次 = 1 + 可行分区中按 缺口→资源总量→新口径 严格优于推荐分区的个数'),
        复现=dict(全部通过=True, 明细=[dict(K=c[0], 核对项=c[1], 结果=c[2], 说明=c[3]) for c in checks]))
    var_rows, ident = [], {}
    for K in (2, 3):
        R = res[K]
        ev, i0, parts = R['ev'], R['i0'], R['parts']
        N = len(parts)
        Wall = inst.sub_work[ev['parts']]
        allm = {wl: measures(Wall[:, :, qc.WORK_KEYS.index(wl)]) for wl in WORKLOADS}
        d_cv = float(np.abs(allm['uav_time']['cv'] - ev['cv']).max())
        assert d_cv <= 1e-12, d_cv                # 与冻结代码的 CV 逐位一致（容差 1e-12）
        base_feas = ev['cv'] <= CV_MAX + TOL_CV
        nB = int(base_feas.sum())
        mu = allm['uav_time']
        if K == 2:
            ident['K2'] = {'极差比 = 2·CV': float(np.abs(mu['range'] - 2 * mu['cv']).max()),
                           '最大相对偏差 = CV': float(np.abs(mu['maxdev'] - mu['cv']).max()),
                           '基尼系数 = CV/2': float(np.abs(mu['gini'] - mu['cv'] / 2).max())}
        else:
            ident['K3'] = {'基尼系数 = (2/9)·极差比': float(np.abs(mu['gini'] - mu['range'] * 2 / 9).max())}
        # ---- 各变体
        vres = {}
        for wl in WORKLOADS:
            for m in MEASURES:
                rules = ['quantile'] + (['fixed'] if m == 'cv' and wl != 'uav_time' else [])
                for rule in rules:
                    v = variant(R, allm, wl, m, rule, nB)
                    vres[(wl, m, rule)] = v
                    better = ('' if not v['feasible'] else
                              f"缺口更小 {v['better_gap']}；缺口同、总量更小 {v['better_total']}；"
                              f"前两者同、口径值更小 {v['better_measure']}")
                    var_rows.append([K, WL_CN[wl], MS_CN[m],
                                     '分位对齐（可行比例同 CV≤0.5）' if rule == 'quantile' else '固定 CV≤0.5',
                                     round(v['tau'], 6), v['n_feas'], round(v['frac'], 4), R['pstr'][v['pick']],
                                     v['pick_gap'], v['pick_tot'], r4(v['pick_val']), r4(v['pick_cv_uav']),
                                     '是' if v['pick_is_rec'] else '否', r4(v['rec_val']),
                                     '是' if v['feasible'] else '否',
                                     v['rank'] if v['feasible'] else '未通过阈值', v['ties'] if v['feasible'] else '',
                                     round(v['rec_pct'], 4), better]
                                    + ([R['pstr'][v['near']['j']], f"{v['near']['gap']}/{v['near']['tot']}",
                                        r4(v['near']['val']), r4(v['near']['ratio']), round(v['near']['frac_needed'], 4)]
                                       if v['near'] else ['', '', '', '', '']))
        base = vres[('uav_time', 'cv', 'quantile')]
        assert np.array_equal(base['feas'], base_feas) and base['pick_is_rec'] and base['rank'] == 1, 'CV 基准不自洽'
        # ---- 逐分区口径值（按原字典序排列）
        hdr = ['原字典序名次', '分区(组间用|分隔)', '缺口总量', '资源总量', '紧凑度_km']
        hdr += [f'{MS_CN[m]}_{WL_CN[wl]}' for wl in WORKLOADS for m in MEASURES]
        hdr += ['可行_CV≤0.5(原规则)'] + [f'可行_{MS_CN[m]}_分位对齐' for m in NEW3] + ['推荐分区']
        prow = []
        for i in R['order']:
            i = int(i)
            prow.append([int(R['rank'][i]), R['pstr'][i], int(ev['gap_sum'][i]), int(ev['tot_sum'][i]),
                         round(float(R['comp'][i]), 3)]
                        + [round(float(allm[wl][m][i]), 6) for wl in WORKLOADS for m in MEASURES]
                        + ['是' if base_feas[i] else '']
                        + ['是' if vres[('uav_time', m, 'quantile')]['feas'][i] else '' for m in NEW3]
                        + ['是' if i == i0 else ''])
        write_csv(OUT / f'partition_measures_K{K}.csv', hdr, prow)
        # ---- 汇总
        Wr = Wall[i0, :, qc.WORK_KEYS.index('uav_time')]
        rec = dict(分组=[inst.sites_of(int(m)) for m in ev['parts'][i0]], 缺口=int(ev['gap_sum'][i0]),
                   资源总量=int(ev['tot_sum'][i0]), 原字典序名次=int(R['rank'][i0]),
                   各组运输机占用时长_s=[round(float(x), 1) for x in Wr],
                   各组占比=[round(float(x), 4) for x in Wr / Wr.sum()],
                   **{f'{MS_CN[m]}_{WL_CN[wl]}': r4(allm[wl][m][i0]) for wl in WORKLOADS for m in MEASURES})

        def vdict(v):
            d = dict(阈值=round(v['tau'], 6), 可行分区数=v['n_feas'], 可行比例=round(v['frac'], 4),
                     推荐分区口径值=r4(v['rec_val']), 推荐分区是否可行=v['feasible'],
                     推荐分区名次=v['rank'] if v['feasible'] else '未通过阈值',
                     并列数=v['ties'] if v['feasible'] else None, 推荐分区口径值分位=round(v['rec_pct'], 4),
                     推荐分区是否仍被选中=v['pick_is_rec'])
            if v['feasible'] and v['rank'] > 1:
                d['严格优于推荐分区的分区数'] = dict(缺口更小=v['better_gap'], 缺口同总量更小=v['better_total'],
                                          前两者同口径值更小=v['better_measure'])
                d['优于推荐分区的分区（至多 5 个，按新字典序）'] = [
                    dict(分区=R['pstr'][j], 缺口=int(ev['gap_sum'][j]), 资源总量=int(ev['tot_sum'][j]),
                         口径值=r4(allm[v['wl']][v['m']][j]), CV_运输机占用时长=r4(allm['uav_time']['cv'][j]))
                    for j in sorted(v['better_idx'].tolist(),
                                    key=lambda j: (int(ev['gap_sum'][j]), int(ev['tot_sum'][j]),
                                                   round(float(allm[v['wl']][v['m']][j]), 9), float(R['comp'][j])))[:5]]
            if v['near'] is not None:
                nr = v['near']
                d['补充_放宽阈值时最先改变选择的分区'] = dict(
                    说明='(缺口, 资源总量) 优于推荐分区的分区中该口径值最小者；描述性，不参与选择',
                    分区=R['pstr'][nr['j']], 缺口=nr['gap'], 资源总量=nr['tot'], 口径值=r4(nr['val']),
                    口径值与阈值之比=r4(nr['ratio']), 使其可行所需的可行比例=round(nr['frac_needed'], 4))
            if not v['pick_is_rec']:
                d['新选中分区'] = dict(分区=R['pstr'][v['pick']], 缺口=v['pick_gap'], 资源总量=v['pick_tot'],
                                  口径值=r4(v['pick_val']), CV_运输机占用时长=r4(v['pick_cv_uav']),
                                  **{'满足原规则CV≤0.5': bool(v['pick_cv_uav'] <= CV_MAX + TOL_CV)})
            return d

        kd = dict(分区数=N, **{'CV≤0.5可行数': nB}, 可行比例=round(nB / N, 4), 推荐分区=rec,
                  三种新口径_运输机占用时长={MS_CN[m]: vdict(vres[('uav_time', m, 'quantile')]) for m in NEW3},
                  可选_其他工作量={})
        for wl in WORKLOADS[1:]:
            dd = {MS_CN[m]: vdict(vres[(wl, m, 'quantile')]) for m in MEASURES}
            dd['CV_固定阈值0.5'] = vdict(vres[(wl, 'cv', 'fixed')])
            kd['可选_其他工作量'][WL_CN[wl]] = dd
        summary[f'K{K}'] = kd
        print(f'K={K}: 分区 {N}，CV≤0.5 可行 {nB}（{nB / N:.4f}）；推荐分区 {R["pstr"][i0]}')
        for (wl, m, rule), v in vres.items():
            print(f'   {WL_CN[wl]:8s} {MS_CN[m]:8s} {rule:8s} τ={v["tau"]:.4f} 可行 {v["n_feas"]:5d} '
                  f'选中=推荐 {v["pick_is_rec"]!s:5s} 名次 {v["rank"] if v["feasible"] else "未通过"} '
                  f'并列 {v["ties"]} 推荐值 {v["rec_val"]:.4f} 分位 {v["rec_pct"]:.4f}')
    write_csv(OUT / 'balance_variants.csv',
              ['K', '工作量口径', '均衡口径', '阈值规则', '阈值', '可行分区数', '可行比例', '选中分区', '选中_缺口',
               '选中_资源总量', '选中_口径值', '选中_CV(运输机占用时长)', '选中=推荐分区', '推荐分区_口径值',
               '推荐分区_是否可行', '推荐分区_名次', '推荐分区_并列数', '推荐分区_口径值分位(≤该值的分区比例)',
               '严格优于推荐分区的可行分区',
               '补充_(缺口,总量)更优分区中口径值最小者', '补充_其缺口/总量', '补充_其口径值', '补充_其口径值/阈值',
               '补充_使其可行所需的可行比例'], var_rows)
    summary['恒等关系_最大绝对差'] = ident
    summary['论文句用数'] = {
        f'K{K}_推荐分区名次_极差比_最大相对偏差_基尼系数': [summary[f'K{K}']['三种新口径_运输机占用时长'][MS_CN[m]]['推荐分区名次']
                                             for m in NEW3] for K in (2, 3)}
    summary['输入SHA256'] = {str(p.relative_to(ROOT)).replace('\\', '/'): sha256(p) for p in [
        Q4DIR / 'partition_K2.csv', Q4DIR / 'partition_K3.csv', Q4DIR / 'q4_partition.csv', Q4DIR / 'q4_units.csv',
        Q4DIR / 'q4_metrics.json', Q3DIR / 'sorties.csv', Q3DIR / 'relay_sorties.csv', Q3DIR / 'comm_phases.csv',
        ROOT / '02_代码' / 'q4' / 'q4_core.py']}
    summary['脚本SHA256'] = sha256(Path(__file__).resolve())
    with open(OUT / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print('论文句用数', summary['论文句用数'])
    print('输出目录', OUT)


if __name__ == '__main__':
    main()
