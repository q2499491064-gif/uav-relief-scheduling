# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题三反事实三栏：不设中继 / 两阶段（问题二方案固定，事后配中继，照飞）/ 联合（冻结方案）。

口径：逐秒（整数秒）采样，与 sensitivity/q3/summary.json 的"无中继时中断秒数"（冻结方案 14631 s / 36057 个飞行秒）相同。
      只读复用 02_代码/sensitivity/q3/link_margin.py（独立实现，不调用 common 的通信判定）：
      它的逐秒轨迹、传播损耗与遮挡判定原样沿用，输出写到临时目录，不改动 03_结果/sensitivity。
      某秒的最优余量 = max(直连余量, 在服务期的中继的 min(接入余量, 回传余量))，< 0 记为中断秒。
三栏：
  ① 不设中继：运输方案按原时刻表照飞，只用直连。
  ② 两阶段照飞：运输方案与时刻表都不变，中继计划在所选站组的 7 种换站方案 × T1（500–7000 s，步长 100）
     上逐一试配（中继计划本身须可行：能量、能源组件），取中断秒数最少者；服务窗取计划的最长服务窗（不压缩），
     这是对两阶段最有利的取法。另单列两阶段法（固定问题二方案的顺序）报告的计划点（MTS_POINTS）。
  ③ 联合：通信代价表的"Q3 入选"与问题三冻结方案，中继服务窗按各自方案。
运输方案：
  Q2对照 = compare/q2_alns/best（通信代价表 compare/comm_cost.csv 的"Q2 入选"，两阶段法固定的也是它）；
  Q3对照 = q3/runs/commcostW_P1_T3000/seed8（所选站组、换站方案 1、T1 = 3000 s；通信代价表的"Q3 入选"，
           与 Q2对照 同协议，两者之差即通信代价）；
  Q2冻结 = 03_结果/q2（问题二主答案）；Q3冻结 = 03_结果/q3（问题三主答案；另用于 ① 的核对）。
另外统计：受影响架次（至少 1 个中断秒）；在中断中交接的医疗箱（其交接悬停期间至少 1 个中断秒）；最长连续中断。

用法：python counterfactual.py
输出：03_结果/compare/q3_cover/counterfactual.csv（三栏汇总）、counterfactual_plans.csv（②的逐计划点明细）。
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')                                 # 数值库单线程
os.environ.setdefault('NUMBA_NUM_THREADS', '2')                    # 本脚本只用 1–2 线程
import contextlib
import csv
import io
import json
import math
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / '02_代码'))
SCRIPT = ROOT / '02_代码' / 'sensitivity' / 'q3' / 'link_margin.py'
RES = ROOT / '03_结果'
OUT = RES / 'compare' / 'q3_cover'
PLANS = {'Q2对照': RES / 'compare' / 'q2_alns' / 'best', 'Q2冻结': RES / 'q2', 'Q3冻结': RES / 'q3',
         'Q3对照': RES / 'q3' / 'runs' / 'commcostW_P1_T3000' / 'seed8'}
GROUP = None                  # 所选站组即换站方案的默认站址（方案名不带站组后缀）；对照另一组时填其站组名
MTS_POINTS = {('P5', 2000.0)}  # 两阶段法在所选站组上报告的计划点（其方法对比汇总的"中继计划(族,T1)"）
FAMS = ('P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7')
T1S = [float(t) for t in range(500, 7001, 100)]
STAT_KEYS = ['飞行秒', '中断秒数', '中断占比', '受影响架次数', '运输架次数', '中断中交接的服务区次数', '交接服务区次数',
             '中断中交接的医疗箱数', '医疗箱总数', '最长连续中断_s']
RELAY_HDR = ['中继架次编号', '悬停经度（°）', '悬停纬度（°）', '悬停海拔（m）', '建链完成时刻（s）', '服务结束时刻（s）', '站名']


def run_lm(plan_dir, with_relays):
    """在临时目录上运行 link_margin.py，返回其全局变量。with_relays=False 时中继表只写表头（不设中继）。"""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'src'
        src.mkdir()
        shutil.copy(plan_dir / 'sorties.csv', src / 'sorties.csv')
        if with_relays:
            shutil.copy(plan_dir / 'relay_sorties.csv', src / 'relay_sorties.csv')
        else:
            with open(src / 'relay_sorties.csv', 'w', encoding='utf-8-sig', newline='') as f:
                csv.writer(f).writerow(RELAY_HDR)
        argv0 = sys.argv
        sys.argv = [str(SCRIPT), str(src), str(Path(tmp) / 'out')]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                g = runpy.run_path(str(SCRIPT), run_name='__main__')
        finally:
            sys.argv = argv0
    return g


def hover_rows(plan_dir, sid, tt):
    """每个交接（架次, 服务区）→ (该次交接悬停期间的逐秒下标, 该站交付的医疗箱数)。"""
    out = []
    for r in csv.DictReader(open(plan_dir / 'sorties.csv', encoding='utf-8-sig')):
        arr = dict(x.split(':') for x in r['各站到达时刻（s）'].split(';') if x)
        dep = dict(x.split(':') for x in r['各站离开时刻（s）'].split(';') if x)
        boxes = [b.strip() for b in r['货箱编号列表'].split(',') if b.strip()]
        for s in arr:
            a, d = float(arr[s]), float(dep[s])
            idx = np.flatnonzero((sid == r['架次编号']) & (tt >= math.ceil(a - 0.05)) & (tt <= math.floor(d + 0.05)))
            nmed = sum(1 for b in boxes if b.startswith(s + '-') and '-MED-' in b)
            out.append((r['架次编号'], s, idx, nmed))
    return out


def longest_run(sid, tt, bad):
    best = 0
    for s in np.unique(sid[bad]):
        t = np.sort(tt[bad & (sid == s)])
        cur = 1
        for x, y in zip(t[:-1], t[1:]):
            cur = cur + 1 if y - x == 1 else 1
            best = max(best, cur)
        best = max(best, 1)
    return int(best)


def stats(g, hov, bad):
    sid, tt = g['sid'], g['tt']
    med_bad = sum(nm for _, _, idx, nm in hov if len(idx) and bad[idx].any())
    stops_bad = sum(1 for _, _, idx, _ in hov if len(idx) and bad[idx].any())
    return dict(飞行秒=int(len(tt)), 中断秒数=int(bad.sum()), 中断占比=round(float(bad.mean()), 4),
                受影响架次数=int(len(set(sid[bad]))), 运输架次数=int(len(set(sid))),
                中断中交接的服务区次数=stops_bad, 交接服务区次数=len(hov),
                中断中交接的医疗箱数=int(med_bad), 医疗箱总数=int(sum(nm for *_, nm in hov)),
                最长连续中断_s=longest_run(sid, tt, bad) if bad.any() else 0)


def relay_plans():
    """所选站组 7 个换站方案 × T1 → (族, T1, 中继窗列表 [(站显示名, lon, lat, z, ready, end, E)] 或 None, 不可行原因)。"""
    from q3.batch_q3 import build
    from q3.output_q3 import display_name, floor4, relay_table
    for fam in FAMS:
        for T1 in T1S:
            try:
                ss, plan = build((fam if GROUP is None else f'{fam}@{GROUP}', T1))
                rel = relay_table(ss, plan)
            except Exception as e:                                  # noqa: BLE001  能源组件不足等
                yield fam, T1, None, str(e)
                continue
            bad = [f'{rid}: {"；".join(ev.reasons)}' for rid, rs, ev, pk in rel if not ev.feasible]
            if bad:
                yield fam, T1, None, ' | '.join(bad)
                continue
            yield fam, T1, [(display_name(ss.st[rs.st].name), ev.path.lon, ev.path.lat, floor4(ev.path.z_h), ev.ready,
                             ev.serve_end, ev.E) for rid, rs, ev, pk in rel], ''


def station_margins(g, wins):
    """各站（按位置）对全部逐秒点的 min(接入余量, 回传余量)，缓存。"""
    cache = {}
    geom, loss, A = g['geom'], g['loss'], g['A']
    for w in wins:
        key = w[1:4]
        if key in cache:
            continue
        pos = np.array([key])
        Db, bb = geom(pos, g['G01'])
        Da, ba = geom(A, key)
        cache[key] = np.minimum(g['L_TR'] - loss(Da, ba), g['L_RG'] - loss(float(Db[0]), bool(bb[0])))
    return cache


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = {k: json.loads((d / 'metrics.json').read_text(encoding='utf-8')) for k, d in PLANS.items()}
    rows, detail = [], []
    G = {}
    for name in ('Q2对照', 'Q2冻结', 'Q3冻结'):
        g = run_lm(PLANS[name], with_relays=False)
        G[name] = g
        hov = hover_rows(PLANS[name], g['sid'], g['tt'])
        g['_hov'] = hov
        dm = g['L_TG'] - g['loss'](g['Dd'], g['bd'])
        g['_dm'] = dm
        st = stats(g, hov, dm < 0)
        rows.append(dict(栏='① 不设中继', 运输方案=name, 中继计划='无', **st))
        print(rows[-1], flush=True)
    # ② 两阶段照飞
    plans = list(relay_plans())
    print(f'中继计划点 {len(plans)}，其中可行 {sum(1 for p in plans if p[2] is not None)}', flush=True)
    for name in ('Q2对照', 'Q2冻结'):
        g = G[name]
        tt, dm, hov = g['tt'], g['_dm'], g['_hov']
        cache = station_margins(g, [w for p in plans if p[2] for w in p[2]])
        best = None
        for fam, T1, wins, why in plans:
            if wins is None:
                detail.append(dict(运输方案=name, 方案族=fam, T1_s=T1, 中继计划可行=0, 不可行原因=why))
                continue
            m = dm.copy()
            for disp, lon, lat, z, a, e, E in wins:
                inw = (tt >= a - 1e-6) & (tt <= e + 1e-6)
                m = np.where(inw, np.maximum(m, cache[(lon, lat, z)]), m)
            st = stats(g, hov, m < 0)
            win_txt = '；'.join(f'{d}:[{a:.0f},{e:.0f}]' for d, lon, lat, z, a, e, E in wins)
            rec = dict(运输方案=name, 方案族=fam, T1_s=T1, 中继计划可行=1, 不可行原因='', 各站服务窗=win_txt,
                       中继能耗_kWh=round(sum(w[6] for w in wins), 4), **st)
            detail.append(rec)
            if best is None or (st['中断秒数'], st['受影响架次数']) < (best['中断秒数'], best['受影响架次数']):
                best = rec
        rows.append(dict(栏='② 两阶段照飞（全部计划点中最好）', 运输方案=name,
                         中继计划=f"{best['方案族']}@T1={best['T1_s']:.0f}（{best['各站服务窗']}）",
                         **{k: best[k] for k in STAT_KEYS}))
        print(rows[-1], flush=True)
        mts = [r for r in detail if r['运输方案'] == name and (r['方案族'], r['T1_s']) in MTS_POINTS
               and r['中继计划可行']]
        for r in mts:
            rows.append(dict(栏='② 两阶段照飞（两阶段法报告的计划点）', 运输方案=name,
                             中继计划=f"{r['方案族']}@T1={r['T1_s']:.0f}（{r['各站服务窗']}）",
                             **{k: r[k] for k in STAT_KEYS}))
    # ③ 联合：通信代价表的"Q3 入选"（与 Q2对照 同协议）与问题三冻结方案
    for name, lab in (('Q3对照', '③ 联合（通信代价表的 Q3 入选）'), ('Q3冻结', '③ 联合（问题三冻结方案）')):
        g3 = run_lm(PLANS[name], with_relays=True)
        hov3 = hover_rows(PLANS[name], g3['sid'], g3['tt'])
        st = stats(g3, hov3, g3['best0'] < 0)
        rel = list(csv.DictReader(open(PLANS[name] / 'relay_sorties.csv', encoding='utf-8-sig')))
        rows.append(dict(栏=lab, 运输方案=name,
                         中继计划='；'.join(f"{r.get('显示名') or r['站名']}:[{float(r['建链完成时刻（s）']):.0f},{float(r['服务结束时刻（s）']):.0f}]"
                                         for r in rel), **st))
        print(rows[-1], flush=True)
    for r in rows:                                                  # 方案指标（与 compare/comm_cost.csv 同列）
        m = metrics[r['运输方案']]
        r['F2_s'] = m.get('F2_加权平均送达时刻_s')
        r['Cmax_s(Q3为联合)'] = m.get('Cmax_s')
        r['N(Q3含中继)'] = m.get('运输架次数', m.get('架次数', m.get('总架次'))) + m.get('中继架次数', 0)
        r['E_kWh(Q3含中继)'] = m.get('总能耗_kWh')
    hdr = list(rows[0].keys())
    with open(OUT / 'counterfactual.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows(rows)
    dh = ['运输方案', '方案族', 'T1_s', '中继计划可行', '不可行原因', '各站服务窗', '中继能耗_kWh'] + STAT_KEYS
    with open(OUT / 'counterfactual_plans.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=dh, extrasaction='ignore')
        w.writeheader()
        w.writerows(detail)
    print(f'写出 counterfactual.csv（{len(rows)} 行）、counterfactual_plans.csv（{len(detail)} 行）')


if __name__ == '__main__':
    main()
