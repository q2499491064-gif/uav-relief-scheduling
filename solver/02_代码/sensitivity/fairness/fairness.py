# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""服务区公平：问题二、问题三冻结方案的逐服务区送达情况（只读补充分析；不改正式结果）

判定规则（运行前写定）
--------------------------------------------------------------------------------
送达时刻 C_b 取 deliveries.csv 的"交付完成时刻"（交接结束时刻）；期望时间 D_b、硬时限 H_b
取 deliveries.csv，并按附件核对 H_b = min(首批截止时间（首批箱）, 期望送达时间（医疗物资）)，无硬时限的箱不计入
硬时限余量。
每个服务区一行：箱数；首箱、末箱送达时刻；平均送达时刻（箱的简单平均）；加权平均送达时刻 Σw_bC_b/Σw_b
  （w_b 为应急优先系数，与 F2 同一权重）；距期望时间最小余量 min(D_b − C_b)；距硬时限最小余量 min(H_b − C_b)；
  人口加权累计等待（人·小时）：主口径 人口 × 末箱送达时刻 / 3600，另报 人口 × 加权平均送达时刻 / 3600。
汇总：各服务区平均送达时刻的变异系数（总体标准差，分母 15，与问题四的 CV 一致），加权平均送达时刻的变异系数
  作补充；最小硬时限余量及所在服务区；最晚末箱送达时刻及所在服务区；两种累计等待的合计与人均值；
  平均送达时刻与区内平均优先系数的 Spearman 秩相关系数；按区内最早硬时限（3600/7200/10800 s）分档的平均送达时刻。
核对：由 deliveries 重算的 F2 与 metrics.json 一致（差 < 1e-3 s）〔首次运行后修订：送达时刻只保留 1 位小数，
  改按舍入上界 0.05 s 核对，原容差结果照记；本项只核对文件一致性，不影响结果数字〕；最晚送达时刻 = metrics.json 的"最后交付时刻_s"；
  q3/deliveries.csv 的 SHA-256 = q3/FROZEN.json；期望时间、硬时限、优先系数与附件一致；
  人口与附件数据全文.txt（只在开发目录中有；不存在时跳过这项，人口以 xlsx 为准）、q4_units.csv 一致。任一项不通过即以退出码 2 停止。

输入（只读）：03_结果/q2/deliveries.csv、metrics.json；03_结果/q3/deliveries.csv、metrics.json、FROZEN.json（提交包中在同级的 支撑材料/q3/）；
             D题/数据/无人机应急物资运输基础数据/调度中心与服务区.xlsx、物资需求与配送时限.xlsx；
             附件数据全文.txt（可选，见上）；03_结果/q4/q4_units.csv
输出：03_结果/sensitivity/fairness/
    fairness_q2.csv、fairness_q3.csv   每个服务区一行
    fairness_tiers.csv                 按区内最早硬时限分档
    checks.csv                         核对明细
    summary.json                       论文要用的关键数字
用法：python fairness.py　（单进程、无随机数；重复运行结果相同）
"""
import os
import sys

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'                        # 数值库单线程：import numpy 之前限制线程
sys.dont_write_bytecode = True

import csv                                      # noqa: E402
import hashlib                                  # noqa: E402
import json                                     # noqa: E402
import math                                     # noqa: E402
import re                                       # noqa: E402
from pathlib import Path                        # noqa: E402

import numpy as np                              # noqa: E402
import openpyxl                                 # noqa: E402

ROOT = Path(__file__).resolve().parents[3]      # 02_代码/sensitivity/fairness/ 的上三级 = 项目根
RES = ROOT / '03_结果'
OUT = RES / 'sensitivity' / 'fairness'
BASE = ROOT / 'D题' / '数据' / '无人机应急物资运输基础数据'
XLSX_NODES = BASE / '调度中心与服务区.xlsx'
XLSX_BOXES = BASE / '物资需求与配送时限.xlsx'
ATT_TXT = ROOT / '00_总控' / '附件数据全文.txt'
Q4_UNITS = RES / 'q4' / 'q4_units.csv'
SUP = ROOT.parent / '支撑材料'                  # 提交包布局：程序/ 与 支撑材料/ 同级（只读）
INF = math.inf
QS = ('q2', 'q3')
QCN = {'q2': '问题二', 'q3': '问题三'}


def frozen_json(q):
    """冻结记录：先找 03_结果/<q>/FROZEN.json（开发布局），再找同级的 支撑材料/<q>/FROZEN.json（提交包布局）"""
    return next((p for p in (RES / q / 'FROZEN.json', SUP / q / 'FROZEN.json') if p.exists()), RES / q / 'FROZEN.json')


def relkey(p):
    """输入文件相对项目根的写法（提交包布局下 支撑材料 中的文件写作 ../支撑材料/…）"""
    return (str(p.relative_to(ROOT)) if ROOT in p.parents else '../' + str(p.relative_to(ROOT.parent))).replace('\\', '/')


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


def num(x):
    """空值 → inf（无硬时限）"""
    if x is None or (isinstance(x, str) and x.strip() == ''):
        return INF
    return float(x)


def xlsx_table(path, sheet, first_header):
    """只读打开 xlsx，返回首列为 first_header 的表头之后、遇空行为止的记录"""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = [list(r) for r in wb[sheet].iter_rows(values_only=True)]
    finally:
        wb.close()
    for i, r in enumerate(rows):
        if r and r[0] == first_header:
            hdr = [str(x).strip() if x is not None else '' for x in r]
            out = []
            for r2 in rows[i + 1:]:
                if not r2 or r2[0] in (None, ''):
                    break
                out.append({h: v for h, v in zip(hdr, r2) if h})
            return out
    raise KeyError(first_header)


def pop_from_text():
    pat = re.compile(r'^\s*\d+\s+(S\d{3})\s*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|\s*(\d+)\s*$')
    pop = {}
    with open(ATT_TXT, encoding='utf-8') as f:
        for line in f:
            m = pat.match(line.rstrip('\r\n'))
            if m:
                pop[m.group(1)] = int(m.group(2))
    return pop


def rankdata(x):
    """平均秩（并列取平均）"""
    x = np.asarray(x, dtype=float)
    o = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    sx = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def cv(x):
    x = np.asarray(x, dtype=float)
    return float(x.std() / x.mean())             # 总体标准差（分母为个数），与问题四 CV 一致


def r1(x):
    return round(float(x), 1)


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:                            # noqa: BLE001
        pass
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []

    def chk(q, item, ok, note=''):
        checks.append([q, item, '通过' if ok else '不通过', note])
        return bool(ok)

    # ------------------------------------------------------------ 附件：人口、逐箱时限
    nodes = xlsx_table(XLSX_NODES, '数据', '服务区编号')
    pop = {d['服务区编号']: int(d['本次需保障人口（人）']) for d in nodes}
    sites = sorted(pop)
    ok = chk('-', '附件服务区人口：15 个服务区', len(sites) == 15, f'总人口 {sum(pop.values())}')
    if ATT_TXT.exists():                        # 附件文字版只在开发目录中有；程序包里没有时跳过这项重复核对
        ok &= chk('-', '人口与 附件数据全文.txt 一致', pop_from_text() == pop)
    else:
        checks.append(['-', '人口与 附件数据全文.txt 一致', '跳过', '未找到附件数据全文.txt，人口以 xlsx 为准'])
    upop_ok = True
    for r in read_csv(Q4_UNITS):
        upop_ok &= sum(pop[s] for s in r['服务区'].split(',')) == int(float(r['保障人口']))
    ok &= chk('-', '人口与 q4_units.csv 的单元人口一致', upop_ok)
    boxes = {}
    for d in xlsx_table(XLSX_BOXES, '逐箱货箱清单', '货箱编号'):
        first = d['是否首批保障'] == '是'
        due = float(d['期望送达时间（s）'])
        hard = min(num(d['首批截止时间（s）']) if first else INF, due if d['物资类型'] == '医疗物资' else INF)
        boxes[d['货箱编号']] = dict(site=d['服务区编号'], due=due, hard=hard, pri=float(d['应急优先系数']))
    ok &= chk('-', '附件逐箱清单 80 箱', len(boxes) == 80)

    # ------------------------------------------------------------ 冻结方案的逐箱送达
    frozen_q3 = json.load(open(frozen_json('q3'), encoding='utf-8'))
    summary = dict(说明='J-C04 服务区公平（只读补充分析；主答案不变，D-049）',
                   口径=('送达时刻取交付完成时刻（交接结束）；平均送达时刻为箱的简单平均；加权平均按应急优先系数（同 F2）；'
                       '余量 = 时限 − 送达时刻；人口加权累计等待：主口径 人口×末箱送达时刻/3600（人·小时），'
                       '另报 人口×加权平均送达时刻/3600；变异系数取总体标准差（分母 15）'),
                   人口来源='D题/数据/无人机应急物资运输基础数据/调度中心与服务区.xlsx（本次需保障人口）')
    tier_rows, per_q = [], {}
    for q in QS:
        path = RES / q / 'deliveries.csv'
        dl = read_csv(path)
        met = json.load(open(RES / q / 'metrics.json', encoding='utf-8'))
        rec = [dict(box=r['货箱编号'], site=r['服务区编号'], C=float(r['交付完成时刻（s）']), w=float(r['应急优先系数']),
                    D=float(r['期望送达时间（s）']), H=num(r['硬时限（s）']), ontime=r['是否准时']) for r in dl]
        ok &= chk(q, '80 箱各出现一次、服务区编号与附件一致',
                  len(rec) == 80 and sorted(x['box'] for x in rec) == sorted(boxes)
                  and all(boxes[x['box']]['site'] == x['site'] for x in rec))
        ok &= chk(q, '期望时间、硬时限、优先系数与附件一致',
                  all(boxes[x['box']]['due'] == x['D'] and boxes[x['box']]['hard'] == x['H']
                      and boxes[x['box']]['pri'] == x['w'] for x in rec))
        C = np.array([x['C'] for x in rec])
        W = np.array([x['w'] for x in rec])
        f2 = float((W * C).sum() / W.sum())
        # 事先容差 1e-3 s 没有考虑 deliveries.csv 的送达时刻只保留 1 位小数：加权平均的舍入误差上界为 0.05 s。
        # 首次运行问题三差 0.003 s 超出 1e-3（问题二差 0.0006 s）。原容差结果照记、不作门槛，改按 0.05 s 核对。
        # 本项只核对文件一致性，不影响任何结果数字。
        d2 = abs(f2 - met['F2_加权平均送达时刻_s'])
        chk(q, 'F2 重算 = metrics.json，差 < 1e-3 s（事先容差，只记录）', d2 < 1e-3,
            f"重算 {f2:.4f}，metrics {met['F2_加权平均送达时刻_s']}，差 {d2:.4f} s")
        ok &= chk(q, 'F2 重算 = metrics.json，差 ≤ 0.05 s（送达时刻保留 1 位小数的舍入上界）', d2 <= 0.05 + 1e-9,
                  f"差 {d2:.4f} s")
        ok &= chk(q, '最晚送达 = metrics.json 最后交付时刻', abs(C.max() - met['最后交付时刻_s']) < 1e-6,
                  f"{C.max()} / {met['最后交付时刻_s']}")
        ok &= chk(q, '全部箱准时且无硬时限违约（deliveries 与 metrics）',
                  all(x['ontime'] == '1' and x['C'] <= x['D'] + 1e-9 and x['C'] <= x['H'] + 1e-9 for x in rec)
                  and met['硬时限违约'] == [] and met['准时率'] == 1.0)
        h = sha256(path)
        if q == 'q3':
            ok &= chk(q, 'deliveries.csv 的 SHA-256 = FROZEN.json', h == frozen_q3['SHA256']['deliveries.csv'], h[:16])
        else:
            chk(q, 'deliveries.csv 的 SHA-256（q2/FROZEN.json 未登记此文件，只记录）', True, h[:16])
        # ---------------- 逐服务区
        rows, A = [], []
        for s in sites:
            bs = [x for x in rec if x['site'] == s]
            c = np.array([x['C'] for x in bs])
            w = np.array([x['w'] for x in bs])
            d = np.array([x['D'] for x in bs])
            hh = np.array([x['H'] for x in bs])
            hm = np.isfinite(hh)
            mD = d - c
            iD = int(np.argmin(mD))
            mH = np.where(hm, hh - c, np.inf)
            iH = int(np.argmin(mH))
            a = dict(site=s, pop=pop[s], n=len(bs), n_hard=int(hm.sum()), first=float(c.min()), last=float(c.max()),
                     mean=float(c.mean()), wmean=float((w * c).sum() / w.sum()),
                     mD=float(mD[iD]), mD_box=bs[iD]['box'], mH=float(mH[iH]), mH_box=bs[iH]['box'],
                     pri_mean=float(w.mean()), tier=float(hh[hm].min()))
            a['wait_last'] = a['pop'] * a['last'] / 3600.0
            a['wait_wmean'] = a['pop'] * a['wmean'] / 3600.0
            A.append(a)
            rows.append([s, a['pop'], a['n'], r1(a['first']), r1(a['last']), r1(a['mean']), r1(a['wmean']),
                         r1(a['mD']), a['mD_box'], r1(a['mH']), a['mH_box'], a['n_hard'], int(a['tier']),
                         round(a['pri_mean'], 2), r1(a['wait_last']), r1(a['wait_wmean'])])
        write_csv(OUT / f'fairness_{q}.csv',
                  ['服务区', '人口', '箱数', '首箱送达时刻_s', '末箱送达时刻_s', '平均送达时刻_s', '加权平均送达时刻_s',
                   '距期望时间最小余量_s', '该箱', '距硬时限最小余量_s', '该箱', '有硬时限的箱数', '区内最早硬时限_s',
                   '区内平均优先系数', '人口加权累计等待_末箱_人时', '人口加权累计等待_加权平均_人时'], rows)
        # ---------------- 汇总
        means = np.array([a['mean'] for a in A])
        wmeans = np.array([a['wmean'] for a in A])
        P = np.array([a['pop'] for a in A], dtype=float)
        iH = int(np.argmin([a['mH'] for a in A]))
        iD = int(np.argmin([a['mD'] for a in A]))
        iL = int(np.argmax([a['last'] for a in A]))
        iF = int(np.argmin([a['first'] for a in A]))
        iLf = int(np.argmax([a['first'] for a in A]))
        tiers = {}
        for a in A:
            tiers.setdefault(int(a['tier']), []).append(a)
        tier_sum = {}
        for t in sorted(tiers):
            g = tiers[t]
            tier_sum[str(t)] = dict(服务区=[a['site'] for a in g],
                                    平均送达时刻的平均_s=r1(np.mean([a['mean'] for a in g])),
                                    首箱送达时刻最晚_s=r1(max(a['first'] for a in g)),
                                    末箱送达时刻最晚_s=r1(max(a['last'] for a in g)),
                                    硬时限最小余量_s=r1(min(a['mH'] for a in g)))
            tier_rows.append([QCN[q], t, len(g), ','.join(a['site'] for a in g),
                              r1(np.mean([a['mean'] for a in g])), r1(max(a['first'] for a in g)),
                              r1(max(a['last'] for a in g)), r1(min(a['mH'] for a in g))])
        sq = dict(
            平均送达时刻的变异系数=round(cv(means), 4),
            加权平均送达时刻的变异系数=round(cv(wmeans), 4),
            平均送达时刻_最早与最晚=dict(最早=dict(服务区=A[int(np.argmin(means))]['site'], 时刻_s=r1(means.min())),
                                   最晚=dict(服务区=A[int(np.argmax(means))]['site'], 时刻_s=r1(means.max()))),
            最小硬时限余量=dict(余量_s=r1(A[iH]['mH']), 服务区=A[iH]['site'], 货箱=A[iH]['mH_box'],
                          硬时限_s=int(boxes[A[iH]['mH_box']]['hard'])),
            最小期望时间余量=dict(余量_s=r1(A[iD]['mD']), 服务区=A[iD]['site'], 货箱=A[iD]['mD_box'],
                           期望时间_s=int(boxes[A[iD]['mD_box']]['due'])),
            最晚末箱=dict(时刻_s=r1(A[iL]['last']), 服务区=A[iL]['site'], 区内最早硬时限_s=int(A[iL]['tier'])),
            最早首箱=dict(时刻_s=r1(A[iF]['first']), 服务区=A[iF]['site']),
            最晚首箱=dict(时刻_s=r1(A[iLf]['first']), 服务区=A[iLf]['site'], 区内最早硬时限_s=int(A[iLf]['tier'])),
            人口加权累计等待_人时=dict(
                末箱口径合计=r1(sum(a['wait_last'] for a in A)),
                加权平均口径合计=r1(sum(a['wait_wmean'] for a in A)),
                末箱口径人均_h=round(float(sum(a['wait_last'] for a in A) / P.sum()), 3),
                加权平均口径人均_h=round(float(sum(a['wait_wmean'] for a in A) / P.sum()), 3),
                末箱口径最大的服务区=max(A, key=lambda a: a['wait_last'])['site'],
                末箱口径最大值=r1(max(a['wait_last'] for a in A)),
                末箱口径最大者占合计比例=round(max(a['wait_last'] for a in A) / sum(a['wait_last'] for a in A), 4)),
            总人口=int(P.sum()),
            Spearman_平均送达时刻_区内平均优先系数=round(spearman(means, [a['pri_mean'] for a in A]), 4),
            按区内最早硬时限分档=tier_sum,
            F2重算_s=round(f2, 3),
            deliveries_SHA256=h)
        per_q[q] = sq
        summary[QCN[q]] = sq
        print(f'{QCN[q]}：平均送达时刻 CV {sq["平均送达时刻的变异系数"]}（加权 {sq["加权平均送达时刻的变异系数"]}）；'
              f'最小硬时限余量 {sq["最小硬时限余量"]}；最晚末箱 {sq["最晚末箱"]}；'
              f'累计等待 {sq["人口加权累计等待_人时"]}；Spearman {sq["Spearman_平均送达时刻_区内平均优先系数"]}')
    write_csv(OUT / 'fairness_tiers.csv', ['问题', '区内最早硬时限_s', '服务区数', '服务区', '平均送达时刻的平均_s',
                                           '首箱送达时刻最晚_s', '末箱送达时刻最晚_s', '硬时限最小余量_s'], tier_rows)
    write_csv(OUT / 'checks.csv', ['问题', '核对项', '结果', '说明'], checks)
    for c in checks:
        print('[核对]', *c)
    if not ok:
        print('核对未通过：按事先规则停止。明细见 checks.csv')
        sys.exit(2)
    summary['核对'] = dict(全部通过=True, 明细=[dict(问题=c[0], 核对项=c[1], 结果=c[2], 说明=c[3]) for c in checks])
    summary['问题三较问题二'] = dict(
        平均送达时刻的变异系数=[per_q['q2']['平均送达时刻的变异系数'], per_q['q3']['平均送达时刻的变异系数']],
        最小硬时限余量_s=[per_q['q2']['最小硬时限余量']['余量_s'], per_q['q3']['最小硬时限余量']['余量_s']],
        最晚末箱_s=[per_q['q2']['最晚末箱']['时刻_s'], per_q['q3']['最晚末箱']['时刻_s']],
        人口加权累计等待_末箱口径_人时=[per_q['q2']['人口加权累计等待_人时']['末箱口径合计'],
                           per_q['q3']['人口加权累计等待_人时']['末箱口径合计']])
    summary['输入SHA256'] = {relkey(p): sha256(p) for p in [
        RES / 'q2' / 'deliveries.csv', RES / 'q2' / 'metrics.json', RES / 'q3' / 'deliveries.csv',
        RES / 'q3' / 'metrics.json', frozen_json('q3'), XLSX_NODES, XLSX_BOXES, ATT_TXT, Q4_UNITS]
        if p != ATT_TXT or p.exists()}
    summary['脚本SHA256'] = sha256(Path(__file__).resolve())
    with open(OUT / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print('输出目录', OUT)


if __name__ == '__main__':
    main()
