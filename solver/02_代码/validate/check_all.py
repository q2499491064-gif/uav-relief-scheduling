# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""独立约束校验程序：只读取结果表与原始数据，调用 common 从头重算并检查全部约束。

    cd 02_代码 && python -m validate.check_all            # 校验全部已有结果
    python -m validate.check_all q2                                   # 只校验 Q2

报告写入 03_结果/校验报告.md。不依赖任何求解器代码（q2/q3 包）。
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402
from common import scenario as sc  # noqa: E402
from common.charge import t_chg  # noqa: E402
from common.metrics import delivery_metrics  # noqa: E402
from common.sortie import eval_sortie, parse_route  # noqa: E402

TOL_T = 0.051        # 导出时刻保留 0.1 s
TOL_E = 5.1e-5       # 能耗保留 4 位小数
EPS = 1e-6


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


class Report:
    def __init__(self, title):
        self.title = title
        self.items = []       # (ok, text)
        self.errors = []

    def check(self, ok, text, detail=None):
        self.items.append((bool(ok), text))
        if not ok:
            self.errors.append(text + (f'：{detail}' if detail else ''))
        return ok

    @property
    def ok(self):
        return not self.errors

    def md(self):
        lines = [f'## {self.title}：{"✅ 全部通过" if self.ok else "❌ 存在违规"}', '']
        lines += [f'- {"✅" if ok else "❌"} {t}' for ok, t in self.items]
        if self.errors:
            lines += ['', '**违规明细：**', ''] + [f'- {e}' for e in self.errors[:200]]
        return '\n'.join(lines) + '\n'


# ----------------------------------------------------------------------------- 运输架次（Q2 / Q3 共用）
def check_transport(res_dir: Path, label: str, prefix: str, rep: Report):
    """校验运输架次表与逐箱交付表；返回重算结果 {sid: ev}。"""
    rows = read_csv(res_dir / 'sorties.csv')
    drows = read_csv(res_dir / 'deliveries.csv')
    evs, info = {}, {}
    bad_fmt, bad_type, bad_phys, bad_ret, bad_E = [], [], [], [], []
    for r in rows:
        sid, uav, g, bat = r['架次编号'], r['无人机编号'], r['机型编号'], r['电池编号']
        if not re.fullmatch(prefix.replace('-', r'\-') + r'\d{3}', sid):
            bad_fmt.append(sid)
        if not re.fullmatch(r'O01(-S0(0[1-9]|1[0-5]))+-O01', r['访问服务区顺序']):
            bad_fmt.append(r['访问服务区顺序'])
        if sc.UAVS.get(uav) != g or bat not in sc.BATTERIES.get(g, ()):
            bad_type.append(f'{sid}:{uav}/{g}/{bat}')
            continue
        S = float(r['开始时刻（s）'])
        boxes = [b.strip() for b in r['货箱编号列表'].split(',') if b.strip()]
        ev = eval_sortie(g, parse_route(r['访问服务区顺序']), boxes, start=S)
        evs[sid] = ev
        info[sid] = (uav, g, bat, S)
        if not ev.feasible:
            bad_phys.append(f'{sid}:{ev.reasons}')
        if abs(ev.ret - float(r['返回O01时刻（s）'])) > TOL_T:
            bad_ret.append(f'{sid}: 表 {r["返回O01时刻（s）"]} vs 重算 {ev.ret:.2f}')
        if abs(ev.E - float(r['架次能耗（kWh）'])) > TOL_E:
            bad_E.append(f'{sid}: 表 {r["架次能耗（kWh）"]} vs 重算 {ev.E:.5f}')
        if S < -EPS:
            bad_phys.append(f'{sid}: 开始时刻为负')
    n = len(rows)
    rep.check(not bad_fmt, f'{label} 编号与访问顺序格式（{n} 个架次）', bad_fmt)
    rep.check(not bad_type, f'{label} 无人机/电池编号与机型一致', bad_type)
    rep.check(not bad_phys, f'{label} 载重、体积、逐航段剩余载荷能耗 ≤ (1-ρ)E（返航 SOC ≥ 20%）、货箱属于所访服务区', bad_phys)
    rep.check(not bad_ret, f'{label} 返回时刻与重算一致（±0.05 s）', bad_ret)
    rep.check(not bad_E, f'{label} 架次能耗与重算一致（±5e-5 kWh）', bad_E)

    # 每箱恰好一次
    cnt = Counter(b for ev in evs.values() for b in ev.box_list)
    dup = [b for b, c in cnt.items() if c > 1]
    miss = [b for b in sc.BOX_IDS if b not in cnt]
    rep.check(not dup and not miss, f'{label} 80 箱每箱恰好安排一次', f'重复 {dup} 缺失 {miss}')

    # 逐箱交付表
    deliver = {}
    for sid, ev in evs.items():
        for b, t in ev.deliver.items():
            deliver[b] = (sid, t)
    bad_d = []
    for r in drows:
        b = r['货箱编号']
        if b not in deliver:
            bad_d.append(f'{b} 未出现在架次表')
            continue
        sid, t = deliver[b]
        if r['架次编号'] != sid or r['服务区编号'] != sc.BOXES[b].site or abs(float(r['交付完成时刻（s）']) - t) > TOL_T:
            bad_d.append(f'{b}: 表({r["架次编号"]},{r["交付完成时刻（s）"]}) vs 重算({sid},{t:.2f})')
    rep.check(len(drows) == 80 and not bad_d, f'{label} 逐箱交付表与架次表一致（架次、服务区、交付时刻=该站交接结束）', bad_d)

    # 硬时限
    viol = [f'{b}: {t:.1f} > {sc.BOXES[b].hard_dl}' for b, (sid, t) in deliver.items() if t > sc.BOXES[b].hard_dl + EPS]
    rep.check(not viol, f'{label} 硬时限：医疗物资 ≤ 期望送达时间、首批货箱 ≤ 首批截止时间（{sum(1 for b in sc.BOXES.values() if b.hard_dl < math.inf)} 箱）', viol)

    # 无人机不重叠（左闭右开）
    by_u = defaultdict(list)
    for sid, (uav, g, bat, S) in info.items():
        by_u[uav].append((S, evs[sid].ret, sid))
    ov = []
    for u, lst in by_u.items():
        lst.sort()
        for (s1, r1_, a), (s2, r2, b) in zip(lst, lst[1:]):
            if s2 < r1_ - EPS:
                ov.append(f'{u}: {a}[{s1:.1f},{r1_:.1f}) 与 {b}[{s2:.1f},{r2:.1f})')
    rep.check(not ov, f'{label} 同一无人机架次不重叠（下一架次开始 ≥ 上一架次返回）', ov)

    # 电池：占用 + 充电不重叠，满电出发
    by_b = defaultdict(list)
    for sid, (uav, g, bat, S) in info.items():
        ev = evs[sid]
        by_b[bat].append((S, ev.ret, ev.ret + t_chg(ev.soc_end, sc.TYPES[g].T_full), sid))
    ovb = []
    for bt, lst in by_b.items():
        lst.sort()
        for (s1, r1_, f1, a), (s2, r2, f2, b) in zip(lst, lst[1:]):
            if s2 < f1 - EPS:
                ovb.append(f'{bt}: {a} 充满 {f1:.1f} > {b} 开始 {s2:.1f}')
    rep.check(not ovb, f'{label} 电池占用与充电不重叠、充满后才再用（开始 ≥ 上次返回 + t_chg）', ovb)
    return evs, deliver


def metrics_from(evs, deliver, extra_E=0.0, extra_ret=()):
    dm = delivery_metrics({b: t for b, (sid, t) in deliver.items()})
    rets = [ev.ret for ev in evs.values()] + list(extra_ret)
    return {'F1': dm['F1'], 'F2': dm['F2'], 'Cmax': max(rets), 'E': sum(ev.E for ev in evs.values()) + extra_E,
            'N': len(evs), 'on_time': dm['on_time_rate']}


def check_metrics(res_dir, m, rep, label, n_relay=None):
    """n_relay 给定时（Q3 联合指标）在显示中注明 Cmax、E 含中继，N 只计运输架次。"""
    p = res_dir / 'metrics.json'
    if not p.exists():
        rep.check(False, f'{label} metrics.json 存在')
        return
    j = json.loads(p.read_text(encoding='utf-8'))
    bad = []
    for k, jk, tol in (('F1', 'F1_加权延迟', 1.0), ('F2', 'F2_加权平均送达时刻_s', 0.1), ('Cmax', 'Cmax_s', 0.051),
                       ('E', '总能耗_kWh', 5e-4), ('N', '架次数', 0)):
        if jk not in j:                           # 缺键即未能核对，记为不通过（原先直接放过）
            bad.append(f'{jk}: metrics.json 中没有这一项')
        elif abs(float(j[jk]) - m[k]) > tol:
            bad.append(f'{jk}: 表 {j[jk]} vs 重算 {m[k]:.4f}')
    rel = n_relay is not None
    rep.check(not bad, f'{label} 指标重算一致：F1={m["F1"]:.1f}，F2={m["F2"]:.2f} s，'   # F2 显示 2 位小数，与论文一致（只改显示）
                       f'Cmax={m["Cmax"]:.1f} s{"（联合，含中继）" if rel else ""}，'
                       f'E={m["E"]:.4f} kWh{"（含中继）" if rel else ""}，'
                       f'N={m["N"]}{f"（运输架次，另有中继架次 {n_relay} 个）" if rel else ""}，准时率={m["on_time"]:.4f}', bad)


# ----------------------------------------------------------------------------- Q1（单点往返组批）
def check_q1(d=None, title='问题一（Q1）'):
    """逐架次按 O01→Si→O01（去程载货、回程空载）用 common 重算；另核对最大安全载荷表与推荐方案指标。"""
    from common.energy import leg_time, max_payload, roundtrip_energy
    d = Path(d) if d else paths.RESULTS / 'q1'
    rep = Report(title)
    if not (d / 'q1_batches.csv').exists():
        rep.check(False, 'Q1 结果文件存在（03_结果/q1/q1_batches.csv）')
        return rep
    rows = read_csv(d / 'q1_batches.csv')
    bad_fmt, bad_phys, bad_col, bad_t, bad_E, bad_soc = [], [], [], [], [], []
    cnt, types = Counter(), Counter()
    tot = {'E': 0.0, 'T': 0.0, 'F': 0.0}
    for r in rows:
        sid, s, g = r['架次编号'], r['服务区编号'], r['机型编号']
        boxes = [b.strip() for b in r['货箱编号列表'].split(',') if b.strip()]
        cnt.update(boxes)
        if not re.fullmatch(r'Q1-S0(0[1-9]|1[0-5])-\d{2}', sid) or sid[3:7] != s or g not in sc.TYPES:
            bad_fmt.append(f'{sid}/{s}/{g}')
            continue
        ev = eval_sortie(g, (s,), boxes)
        qm = max_payload(g, s)
        if not ev.feasible or not ev.mass <= qm + EPS:          # qm 为 NaN（空载往返也超限）时同样判违规
            bad_phys.append(f'{sid}: {ev.reasons or f"质量 {ev.mass} kg > 最大安全载荷 {qm:.2f} kg"}')
        if abs(ev.mass - float(r['总质量（kg）'])) > EPS or abs(ev.volume - float(r['总体积（m³）'])) > 5.1e-4:
            bad_col.append(f'{sid}: 表 {r["总质量（kg）"]} kg、{r["总体积（m³）"]} m³ vs 重算 {ev.mass} kg、{ev.volume:.4f} m³')
        if abs(ev.duration - float(r['往返时间（s）'])) > TOL_T:
            bad_t.append(f'{sid}: 表 {r["往返时间（s）"]} vs 重算 {ev.duration:.2f}')
        if abs(ev.E - float(r['架次能耗（kWh）'])) > TOL_E:
            bad_E.append(f'{sid}: 表 {r["架次能耗（kWh）"]} vs 重算 {ev.E:.5f}')
        if abs(ev.soc_end * 100 - float(r['返航SOC（%）'])) > 0.0051:
            bad_soc.append(f'{sid}: 表 {r["返航SOC（%）"]} vs 重算 {ev.soc_end * 100:.3f}')
        types[g] += 1
        tot['E'] += ev.E
        tot['T'] += ev.duration
        tot['F'] += leg_time(g, 'O01', s) + leg_time(g, s, 'O01')
    n = len(rows)
    rep.check(not bad_fmt, f'Q1 架次编号、服务区与机型编号格式（{n} 个单点往返架次，每架次只服务一个服务区）', bad_fmt)
    rep.check(not bad_phys, 'Q1 载重 ≤ min(Q, 最大安全载荷)、体积 ≤ V、往返能耗 ≤ (1-ρ)E（返航 SOC ≥ 20%）、'
                            '货箱属于该服务区（不跨区组批）', bad_phys)
    rep.check(not bad_col, 'Q1 总质量、总体积两列与货箱数据一致', bad_col)
    rep.check(not bad_t, 'Q1 往返时间与重算一致（准备 + 装载 + 去程 + 交接 + 回程，±0.05 s）', bad_t)
    rep.check(not bad_E, 'Q1 架次能耗与重算一致（去程载货、回程空载，±5e-5 kWh）', bad_E)
    rep.check(not bad_soc, 'Q1 返航 SOC 与重算一致（±0.005 个百分点）', bad_soc)
    dup = [b for b, c in cnt.items() if c > 1]
    miss = [b for b in sc.BOX_IDS if b not in cnt]
    rep.check(not dup and not miss, 'Q1 80 箱每箱恰好安排一次', f'重复 {dup} 缺失 {miss}')

    # 最大安全载荷表：3 机型 × 15 服务区
    mp = read_csv(d / 'max_payload.csv') if (d / 'max_payload.csv').exists() else []
    bad_mp, seen = [], set()
    for r in mp:
        g, s = r['机型'], r['服务区']
        seen.add((g, s))
        T = sc.TYPES[g]
        for col, val, tol in (('最大安全载荷_kg', max_payload(g, s), 0.0051),
                              ('空载往返能耗_kWh', roundtrip_energy(g, s, 0.0), TOL_E),
                              ('允许能耗_kWh', T.cap, TOL_E),
                              ('往返飞行时间_s', leg_time(g, 'O01', s) + leg_time(g, s, 'O01'), TOL_T)):
            if not abs(float(r[col]) - val) <= tol:
                bad_mp.append(f'{g}-{s} {col}: 表 {r[col]} vs 重算 {val:.4f}')
    lack = [f'{g}-{s}' for g in sc.TYPES for s in sc.SITES if (g, s) not in seen]
    rep.check(mp and not bad_mp and not lack, f'Q1 最大安全载荷表与重算一致（{len(mp)} 行：最大安全载荷、空载往返能耗、'
                                             f'允许能耗、往返飞行时间）', bad_mp + [f'缺 {x}' for x in lack])

    # 推荐方案指标（q1_summary.json → recommended）
    p = d / 'q1_summary.json'
    rec = json.loads(p.read_text(encoding='utf-8')).get('recommended', {}) if p.exists() else {}
    bad = [f'{k}: 表 {rec.get(k)} vs 重算 {v:.4f}' for k, v, tol in
           (('N', n, 0), ('E', tot['E'], 5.1e-5), ('T', tot['T'], 5.1e-5), ('F', tot['F'], 5.1e-5),
            *((f'N{g}', types[g], 0) for g in sc.TYPES)) if rec.get(k) is None or abs(float(rec[k]) - v) > tol]
    rep.check(not bad, f'Q1 推荐方案指标重算一致：N={n}（{"、".join(f"{g} 型 {types[g]}" for g in sc.TYPES)}），'
                       f'总能耗 E={tot["E"]:.4f} kWh，累计作业时间 T={tot["T"]:.1f} s（其中纯飞行 {tot["F"]:.1f} s）', bad)
    return rep


def check_q2(d=None, title='问题二（Q2）'):
    d = Path(d) if d else paths.RESULTS / 'q2'
    rep = Report(title)
    if not (d / 'sorties.csv').exists():
        rep.check(False, 'Q2 结果文件存在（03_结果/q2/sorties.csv）')
        return rep
    evs, deliver = check_transport(d, 'Q2', 'Q2-T', rep)
    check_metrics(d, metrics_from(evs, deliver), rep, 'Q2')
    return rep


# ----------------------------------------------------------------------------- Q3
def check_q3(d=None, title='问题三（Q3）'):
    import numpy as np
    from common import comm
    from common.commcheck import RelayWin, _stage_samples, comm_timeline
    from common.relay import eval_relay
    d = Path(d) if d else paths.RESULTS / 'q3'
    rep = Report(title)
    if not (d / 'relay_sorties.csv').exists():
        rep.check(False, 'Q3 结果文件存在（relay_sorties.csv）')
        return rep
    evs, deliver = check_transport(d, 'Q3 运输', 'Q3-T', rep)
    R = sc.RELAY
    rows = read_csv(d / 'relay_sorties.csv')
    bad_fmt, bad_pos, bad_bh, bad_E, bad_t = [], [], [], [], []
    rel = {}
    for r in rows:
        rid, u, pk = r['中继架次编号'], r['中继无人机编号'], r['能源组件编号']
        if not re.fullmatch(r'Q3-R[0-9]{3}', rid) or u not in R.uavs or pk not in R.packs:
            bad_fmt.append(f'{rid}/{u}/{pk}')
        lon, lat, zh = float(r['悬停经度（°）']), float(r['悬停纬度（°）']), float(r['悬停海拔（m）'])
        if not sc.DEM.inside(lon, lat):
            bad_pos.append(f'{rid}: 悬停点不在 DEM 内')
            continue
        agl = zh - sc.DEM.elev(lon, lat)
        if not (0 < agl <= R.h_max + 1e-9):          # 悬停海拔按 4 位小数向下取整输出，读表复算不得超过 300 m
            bad_pos.append(f'{rid}: 离地高度 {agl:.2f} m')
        col = r.get('悬停离地高度（m）', '')          # 冗余列与重算值一致
        if col != '' and abs(float(col) - agl) > 0.01:
            bad_pos.append(f'{rid}: 离地高度列 {col} m 与按悬停海拔重算的 {agl:.4f} m 不一致')
        if not comm.backhaul_ok((lon, lat, zh)):
            bad_bh.append(rid)
        S, end = float(r['开始时刻（s）']), float(r['服务结束时刻（s）'])
        ev = eval_relay(lon, lat, min(max(agl, 1e-6), R.h_max), S, end)
        if ev.E > R.cap + 1e-6 or abs(ev.E - float(r['架次能耗（kWh）'])) > 6e-5:
            bad_E.append(f'{rid}: 表 {r["架次能耗（kWh）"]} 重算 {ev.E:.5f} 上限 {R.cap}')
        if abs(ev.ready - float(r['建链完成时刻（s）'])) > TOL_T or abs(ev.ret - float(r['返回O01时刻（s）'])) > TOL_T                 or end < ev.ready - EPS:
            bad_t.append(f'{rid}: 建链 {r["建链完成时刻（s）"]}/{ev.ready:.2f} 返回 {r["返回O01时刻（s）"]}/{ev.ret:.2f}')
        rel[rid] = (u, pk, S, ev)
    rep.check(not bad_fmt, f'Q3 中继编号、中继机、能源组件编号格式（{len(rows)} 个中继架次）', bad_fmt)
    rep.check(not bad_pos, 'Q3 悬停点位于 DEM 覆盖范围内，悬停离地高度 ∈ (0, 300] m', bad_pos)
    rep.check(not bad_bh, 'Q3 各悬停点中继回传链路（中继↔G01）可用', bad_bh)
    rep.check(not bad_E, 'Q3 中继能耗 ≤ (1-ρ)E = 2.56 kWh，且与重算一致', bad_E)
    rep.check(not bad_t, 'Q3 中继建链完成、返回时刻与重算一致（准备 180 s、建链 30 s）', bad_t)
    ov = []
    by_u = defaultdict(list)
    for rid, (u, pk, S, ev) in rel.items():
        by_u[u].append((S, ev.ret, rid))
    for u, lst in by_u.items():
        lst.sort()
        for (s1, r1_, a), (s2, r2, b) in zip(lst, lst[1:]):
            if s2 < r1_ + R.turn - EPS:
                ov.append(f'{u}: {a} 返回 {r1_:.1f} + 300 > {b} 开始 {s2:.1f}')
    rep.check(not ov, 'Q3 同一中继机：下一架次开始 ≥ 上一架次返回 + 300 s', ov)
    ovp = []
    by_p = defaultdict(list)
    for rid, (u, pk, S, ev) in rel.items():
        by_p[pk].append((S, ev.ret + t_chg(ev.soc_end, R.T_full), rid))
    for pk, lst in by_p.items():
        lst.sort()
        for (s1, f1, a), (s2, f2, b) in zip(lst, lst[1:]):
            if s2 < f1 - EPS:
                ovp.append(f'{pk}: {a} 充满 {f1:.1f} > {b} 开始 {s2:.1f}')
    rep.check(not ovp, 'Q3 能源组件占用与充电不重叠、充满后才再用', ovp)
    # 通信连续性：精确时间轴重算
    wins = [RelayWin(rid, ev.path.lon, ev.path.lat, ev.path.z_h, ev.ready, ev.serve_end) for rid, (u, pk, S, ev) in rel.items()]
    gaps, total_gap = [], 0.0
    for sid, ev in evs.items():
        tl = comm_timeline(ev, wins)
        total_gap += tl.gap
        if not tl.ok:
            gaps.append(f'{sid}: 中断 {tl.gap:.2f} s')
    rep.check(not gaps, f'Q3 运输架次通信全程连续（爬升/巡航/下降/交接，精确时间轴重算，中断总时长 {total_gap:.3f} s）', gaps)
    # 通信保障表逐行复核
    crow = read_csv(d / 'comm_phases.csv')
    by_s = defaultdict(list)
    for r in crow:
        by_s[r['运输架次编号']].append(r)
    bad_rows, bad_tile = [], []
    wmap = {w.rid: w for w in wins}
    for sid, ev in evs.items():
        rs = sorted(by_s.get(sid, []), key=lambda r: float(r['开始时刻（s）']))
        t_prev = ev.takeoff
        for r in rs:
            t0, t1 = float(r['开始时刻（s）']), float(r['结束时刻（s）'])
            if abs(t0 - t_prev) > TOL_T:
                bad_tile.append(f'{sid}: {t_prev:.1f}–{t0:.1f} 无记录')
            t_prev = t1
        if abs(t_prev - ev.ret) > TOL_T:
            bad_tile.append(f'{sid}: 记录止于 {t_prev:.1f}，返回 {ev.ret:.1f}')
        stages = {st: (t, P) for st, t, P in _stage_samples(ev)}
        for r in rs:
            st, mode, rid = r['通信阶段'], r['保障方式'], r['中继架次编号']
            if st not in stages:
                bad_rows.append(f'{sid}: 未知阶段 {st}')
                continue
            t, P = stages[st]
            t0, t1 = float(r['开始时刻（s）']) + TOL_T, float(r['结束时刻（s）']) - TOL_T
            if t1 <= t0:
                continue
            sel = (t >= t0) & (t <= t1)
            tt = np.concatenate([[t0], t[sel], [t1]])
            PP = np.stack([np.interp(tt, t, P[:, i]) for i in range(3)], 1)
            if mode == '直连':
                ok = comm.direct_ok_many(PP).all()
            elif mode == '中继' and rid in wmap:
                w = wmap[rid]
                ok = w.ready - EPS <= t0 and t1 <= w.end + EPS and comm.access_ok_many(PP, w.pos).all()
            else:
                ok = False
            if not ok:
                bad_rows.append(f'{sid} {st} [{r["开始时刻（s）"]},{r["结束时刻（s）"]}] {mode} {rid}')
    rep.check(not bad_tile, 'Q3 通信保障表覆盖每个运输架次从起飞到返回的全部时段（无缺口）', bad_tile)
    rep.check(not bad_rows, f'Q3 通信保障表逐行复核：直连行 G01 链路可用、中继行该中继在服务期且接入可用（{len(crow)} 行）', bad_rows)
    microgap(d, rep)
    # 指标
    m = metrics_from(evs, deliver, extra_E=sum(ev.E for (u, pk, S, ev) in rel.values()),
                     extra_ret=[ev.ret for (u, pk, S, ev) in rel.values()])
    check_metrics(d, m, rep, 'Q3（联合）', n_relay=len(rel))
    return rep


MICROGAP = Path(__file__).resolve().parents[1] / 'sensitivity' / 'q3' / 'link_microgap.py'


def microgap(d, rep):
    """通信精细复核：调用独立实现的 link_microgap.py（0.1 s 时间步长 × 0.1 像元视线采样，不依赖 common），
    要求无保障采样点为 0。该工具不在时跳过并注明。"""
    import subprocess
    if not MICROGAP.exists():                     # 缺件即未能核对，记为不通过（原先记 ✅"跳过"）
        rep.check(False, 'Q3 通信精细复核：找不到 link_microgap.py，未能核对', [str(MICROGAP)])
        return
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    r = subprocess.run([sys.executable, str(MICROGAP), str(Path(d).resolve())], capture_output=True, text=True,
                       encoding='utf-8', env=env)
    line = next((x for x in r.stdout.splitlines() if x.startswith('无保障采样点')), None)
    n = int(line.split()[1].split('，')[0]) if line else -1
    detail = [x.strip() for x in r.stdout.splitlines() if x.startswith('   ')] or ([r.stderr[-500:]] if n < 0 else [])
    rep.check(n == 0, f'Q3 通信精细复核（独立实现 link_microgap.py，不依赖 common；dt=0.1 s、视线 0.1 像元）：'
                      f'无保障采样点 {n if n >= 0 else "?"}', detail)


# ----------------------------------------------------------------------------- Q4（分区与资源配置）
Q4_TYPES = ('UA', 'UB', 'UC', 'BA', 'BB', 'BC', 'RU', 'RE')
Q4_COLS = ('A型运输无人机数', 'B型运输无人机数', 'C型运输无人机数', 'A型电池组数', 'B型电池组数', 'C型电池组数',
           '中继无人机数', '中继能源组件数')


def _omega(iv):
    """半开区间 [a, b) 的最大重叠数（最大值在某个左端点处取得）。"""
    return max((sum(a <= t < b for a, b in iv) for t, _ in iv), default=0)


def _partitions(n, K):
    """把 0..n-1 划分为恰好 K 个非空块（限制增长串），逐个给出 [块, ...]。"""
    a = [0] * n

    def rec(i, m):
        if i == n:
            if m == K:
                yield [[j for j in range(n) if a[j] == b] for b in range(K)]
            return
        for b in range(min(m + 1, K)):
            if K - max(m, b + 1) <= n - i - 1:           # 剩下的元素还够开满 K 块
                a[i] = b
                yield from rec(i + 1, max(m, b + 1))
    yield from rec(0, 0)


def check_q4(d=None, q3=None, title='问题四（Q4）'):
    """按问题四模型的计数规则（资源占用区间左闭右开，共用的中继架次各组各计一份副本）独立重算，不调用 q4 包：
    原子单元 = 同一运输架次所访服务区的连通分支；组的各类资源数 = 占用区间（左闭右开）的最大重叠数，
    运输机 [S, R)、电池 [S, R + t_chg)、中继机 [S_r, R_r + 300)、能源组件 [S_r, R_r + t_chg)；
    组需要的中继架次 = 组内运输架次在 comm_phases.csv 各阶段的保障者（被多组共用时每组各计一份副本）。"""
    from common.relay import eval_relay
    d = Path(d) if d else paths.RESULTS / 'q4'
    q3 = Path(q3) if q3 else paths.RESULTS / 'q3'
    rep = Report(title)
    if not (d / 'q4_partition.csv').exists() or not (d / 'q4_metrics.json').exists():
        rep.check(False, 'Q4 结果文件存在（03_结果/q4/q4_partition.csv、q4_metrics.json）')
        return rep
    M = json.loads((d / 'q4_metrics.json').read_text(encoding='utf-8'))
    R = sc.RELAY
    tp = {}                                         # 运输架次 → (机型, 服务区集合, S, R, 电池充满时刻)
    for r in read_csv(q3 / 'sorties.csv'):
        g, route = r['机型编号'], parse_route(r['访问服务区顺序'])
        ev = eval_sortie(g, route, [b.strip() for b in r['货箱编号列表'].split(',') if b.strip()],
                         start=float(r['开始时刻（s）']))
        tp[r['架次编号']] = (g, frozenset(route), ev.start, ev.ret, ev.ret + ev.t_chg)
    rl = {}                                         # 中继架次 → (S_r, R_r + 300, 能源组件充满时刻)
    for r in read_csv(q3 / 'relay_sorties.csv'):
        lon, lat, zh = float(r['悬停经度（°）']), float(r['悬停纬度（°）']), float(r['悬停海拔（m）'])
        ev = eval_relay(lon, lat, min(max(zh - sc.DEM.elev(lon, lat), 1e-6), R.h_max), float(r['开始时刻（s）']),
                        float(r['服务结束时刻（s）']))
        rl[r['中继架次编号']] = (ev.start, ev.ret + R.turn, ev.ret + ev.t_chg)
    uses = defaultdict(set)
    for r in read_csv(q3 / 'comm_phases.csv'):
        if r['中继架次编号']:
            uses[r['运输架次编号']].add(r['中继架次编号'])
    # 坏输入不崩溃：保障记录引用、而中继架次表里没有的中继架次记 ❌，其余照常核对
    lost = sorted({x for v in uses.values() for x in v} - set(rl))
    rep.check(not lost, 'Q4 读取问题三：保障记录引用的中继架次都在中继架次表中', lost)
    for v in uses.values():
        v.intersection_update(rl)
    stock = {**{'U' + g: len(t.uavs) for g, t in sc.TYPES.items()}, **{'B' + g: len(t.bats) for g, t in sc.TYPES.items()},
             'RU': len(R.uavs), 'RE': len(R.packs)}

    # 原子单元：同一架次所访服务区连通
    par = {s: s for s in sc.SITES}

    def find(s):
        while par[s] != s:
            s = par[s]
        return s
    for g, ss, *_ in tp.values():
        a, *rest = sorted(ss)
        for b in rest:
            par[find(b)] = find(a)
    units = sorted(sorted(s for s in sc.SITES if find(s) == c) for c in {find(s) for s in sc.SITES})
    rep.check(sorted(map(sorted, M.get('units', []))) == units,
              f'Q4 原子单元（同一运输架次所访服务区的连通分支）重算为 {len(units)} 个，与 q4_metrics.json 一致',
              f'重算 {units}')

    cache = {}

    def need(sites):
        """服务区集合 → ({资源类型: 数量}, 运输机占用时长 W)"""
        key = frozenset(sites)
        if key not in cache:
            ps = [p for p, v in tp.items() if v[1] <= key]
            rs = set().union(*(uses[p] for p in ps))
            n = {}
            for g in sc.TYPES:
                n['U' + g] = _omega([(tp[p][2], tp[p][3]) for p in ps if tp[p][0] == g])
                n['B' + g] = _omega([(tp[p][2], tp[p][4]) for p in ps if tp[p][0] == g])
            n['RU'] = _omega([rl[r][:2] for r in rs])
            n['RE'] = _omega([(rl[r][0], rl[r][2]) for r in rs])
            cache[key] = (n, sum(tp[p][3] - tp[p][2] for p in ps))
        return cache[key]

    def evaluate(groups):
        ns, ws = zip(*(need(g) for g in groups))
        tot = {t: sum(n[t] for n in ns) for t in Q4_TYPES}
        mean = sum(ws) / len(ws)
        cv = math.sqrt(sum((w - mean) ** 2 for w in ws) / len(ws)) / mean
        return ns, tot, sum(max(0, tot[t] - stock[t]) for t in Q4_TYPES), sum(tot.values()), cv

    fmt = lambda n: '/'.join(str(n[t]) for t in Q4_TYPES)
    n1, _ = need(sc.SITES)
    ok1 = all(n1[t] == stock[t] for t in Q4_TYPES if t != 'RE') and n1 == M.get('need_K1')
    rep.check(ok1, f'Q4 不分组（K=1）需求重算 UA/UB/UC/BA/BB/BC/RU/RE = {fmt(n1)}：运输机、电池、中继机都等于库存，'
                   f'能源组件 {n1["RE"]}/{stock["RE"]}；与 q4_metrics.json 一致', f'重算 {n1}；表 {M.get("need_K1")}')

    rows = read_csv(d / 'q4_partition.csv')
    byK = defaultdict(list)
    for r in rows:
        byK[int(r['K（2或3）'])].append(r)
    bad_cover, bad_cnt, bad_main = [], [], []
    for K, rs in sorted(byK.items()):
        groups = [[s.strip() for s in r['服务区列表'].split(',')] for r in rs]
        flat = [s for g in groups for s in g]
        if len(rs) != K or sorted(flat) != sorted(sc.SITES) or any(
                any(set(u) & set(g) and not set(u) <= set(g) for u in units) for g in groups):
            bad_cover.append(f'K={K}: {groups}')
            # 分区表不合规时后两项无从核对，记为不通过，不得空过（反向检验发现）
            bad_cnt.append(f'K={K}: 分区表不合规，未能核对')
            bad_main.append(f'K={K}: 分区表不合规，未能核对')
            continue
        ns, tot, gap, total, cv = evaluate(groups)
        for r, n in zip(rs, ns):
            got = [int(float(r[c])) for c in Q4_COLS]
            if got != [n[t] for t in Q4_TYPES]:
                bad_cnt.append(f'K={K} {r["任务组编号"]}: 表 {"/".join(map(str, got))} vs 重算 {fmt(n)}')
        m = M['K'][str(K)]['main']
        if (sorted(map(sorted, m['groups'])) != sorted(map(sorted, groups)) or m['gap_sum'] != gap
                or m['total'] != total or abs(m['cv_uav_time'] - cv) > 5.1e-5 or m['need'] != tot):
            bad_main.append(f'K={K}: 表 缺口 {m["gap_sum"]} 总量 {m["total"]} CV {m["cv_uav_time"]} vs 重算 {gap}/{total}/{cv:.4f}')
    summ = '；'.join(f'K={K} 缺口 {evaluate([[s.strip() for s in r["服务区列表"].split(",")] for r in rs])[2]}、'
                    f'总量 {evaluate([[s.strip() for s in r["服务区列表"].split(",")] for r in rs])[3]}'
                    for K, rs in sorted(byK.items()) if not any(x.startswith(f'K={K}') for x in bad_cover))
    rep.check(byK and not bad_cover, f'Q4 分区表（{"、".join(f"K={K}" for K in sorted(byK))}）：各组恰好覆盖 15 个服务区，不拆分原子单元',
              bad_cover)
    rep.check(not bad_cnt, f'Q4 分区表各组 8 类资源数与 Q3 冻结时刻表重算一致（{len(rows)} 组 × 8 类）', bad_cnt)
    rep.check(not bad_main, f'Q4 主方案缺口、总量、各类合计、CV 与重算一致（{summ or "分区表不合规，未能核对"}）', bad_main)

    # 其余报告的分区（规则 A 端点、最均衡端点、两种拐点）与规则 A/B 的最优性（穷举全部分区独立复核）
    bad_other, bad_opt, info = [], [], []
    for K in sorted(byK):
        E = M['K'][str(K)]
        for name in ('minres', 'balanced', 'knee', 'knee_nbi'):
            x = E.get(name)
            if x and 'groups' in x:
                _, tot, gap, total, cv = evaluate(x['groups'])
                if x['gap_sum'] != gap or x['total'] != total or abs(x['cv_uav_time'] - cv) > 5.1e-5:
                    bad_other.append(f'K={K} {name}: 表 {x["gap_sum"]}/{x["total"]}/{x["cv_uav_time"]} vs 重算 {gap}/{total}/{cv:.4f}')
        cand = []
        for blocks in _partitions(len(units), K):
            groups = [[s for i in b for s in units[i]] for b in blocks]
            _, _, gap, total, cv = evaluate(groups)
            cand.append(((gap, total, cv), frozenset(frozenset(g) for g in groups)))
        best = {}
        for rule, lim in (('B', 0.5), ('A', math.inf)):
            ok = [c for c in cand if c[0][2] <= lim + 1e-12]
            k0 = min(c[0] for c in ok)
            ties = [c[1] for c in ok if c[0][:2] == k0[:2] and abs(c[0][2] - k0[2]) <= 1e-9]
            best[rule] = (k0, ties)
        want = {'B': E['main']['groups'], 'A': E['minres']['groups']}
        for rule in ('B', 'A'):
            k0, ties = best[rule]
            if frozenset(frozenset(g) for g in want[rule]) not in ties:
                bad_opt.append(f'K={K} 规则 {rule}: 穷举最优 缺口 {k0[0]} 总量 {k0[1]} CV {k0[2]:.4f}，表中方案不在其中')
            elif len(ties) > 1:
                info.append(f'K={K} 规则 {rule} 并列 {len(ties)} 个（由紧凑度裁决）')
        if len(cand) != E.get('n_partitions'):
            bad_opt.append(f'K={K}: 分区数 重算 {len(cand)} vs 表 {E.get("n_partitions")}')
        info.append(f'K={K} 共 {len(cand)} 种分区')
    rep.check(not bad_other, 'Q4 其余报告的分区（规则 A 端点、最均衡端点、两种拐点）缺口、总量、CV 与重算一致', bad_other)
    rep.check(not bad_opt, f'Q4 选择规则复核（穷举全部分区：{"；".join(info)}）：主方案为 CV ≤ 0.5 下（缺口, 总量, CV）'
                           f'字典序最小（规则 B），资源最省端点为不加均衡约束时的字典序最小（规则 A）', bad_opt)
    return rep


# ----------------------------------------------------------------------------- 结果提交.xlsx
# 工作表 → 已校验的结果表（与 export/fill_template.py 的对应关系相同，此处独立列出，用来核对导出结果）
XLSX_SRC = {'Q1_单点组批': 'q1/q1_batches.csv', 'Q2_运输架次': 'q2/sorties.csv', 'Q2_逐箱交付': 'q2/deliveries.csv',
            'Q3_中继架次': 'q3/relay_sorties.csv', 'Q3_通信保障': 'q3/comm_phases.csv', 'Q4_分区配置': 'q4/q4_partition.csv',
            'Q3_运输架次': 'q3/sorties.csv', 'Q3_逐箱交付': 'q3/deliveries.csv'}   # 按工作簿页序
XLSX_NEW = {'Q3_运输架次': 'Q2_运输架次', 'Q3_逐箱交付': 'Q2_逐箱交付'}     # 新增页 → 列头来源的模板页；按此顺序置于模板各页之后


def _cell_eq(x, s):
    if x is None:
        return s in (None, '')
    if isinstance(x, (int, float)):
        try:
            return abs(float(s) - x) <= 1e-9 * max(1.0, abs(x))
        except (TypeError, ValueError):
            return False
    return str(x) == s


def check_xlsx(p=None, title='结果提交.xlsx'):
    """模板各页的页名、列头与顺序原样保留，新增页置于最后；每页每格等于对应结果表的同名列（这些结果表已在上面各节校验）。"""
    import openpyxl
    p = Path(p) if p else paths.RESULTS / '结果提交.xlsx'
    rep = Report(title)
    if not p.exists():
        rep.check(False, '结果提交.xlsx 存在（export.fill_template 导出）')
        return rep
    wb = openpyxl.load_workbook(p, read_only=True)
    tpl = openpyxl.load_workbook(paths.TEMPLATE, read_only=True)

    def hdr(ws):
        return [c for c in next(ws.iter_rows(max_row=1, values_only=True)) if c not in (None, '')]

    bad_h = [n for n in tpl.sheetnames if n not in wb.sheetnames or hdr(wb[n]) != hdr(tpl[n])]
    extra = [n for n in wb.sheetnames if n not in tpl.sheetnames]
    bad_h += [n for n in extra if n not in XLSX_NEW or hdr(wb[n]) != hdr(tpl[XLSX_NEW[n]])]
    order = list(wb.sheetnames) == list(tpl.sheetnames) + list(XLSX_NEW)     # 模板页原序在前，新增页置于最后
    rep.check(not bad_h and order,
              f'模板 {len(tpl.sheetnames)} 页的页名、列头与顺序原样保留；新增 {"、".join(XLSX_NEW)} 两页置于最后，列头同 Q2 对应页',
              bad_h or ([] if order else [f'页序 {"、".join(wb.sheetnames)}']))
    bad, nrow = [], []
    for n, src in XLSX_SRC.items():
        if n not in wb.sheetnames or not (paths.RESULTS / src).exists():
            bad.append(f'{n}: 缺工作表或结果表 {src}')
            continue
        rows, h = read_csv(paths.RESULTS / src), hdr(wb[n])
        vals = [r[:len(h)] for r in wb[n].iter_rows(min_row=2, values_only=True) if any(v not in (None, '') for v in r)]
        nrow.append(f'{n} {len(vals)}')
        if len(vals) != len(rows):
            bad.append(f'{n}: {len(vals)} 行 vs {src} {len(rows)} 行')
            continue
        for i, (v, r) in enumerate(zip(vals, rows), 2):
            j = next((j for j, col in enumerate(h) if not _cell_eq(v[j], r.get(col))), None)
            if j is not None:
                bad.append(f'{n} 第 {i} 行 {h[j]}：{v[j]!r} vs {src} 的 {r.get(h[j])!r}')
    rep.check(not bad, f'各页逐格等于对应结果表（{"；".join(nrow)} 行）', bad)
    return rep


CHECKS = {'q1': check_q1, 'q2': check_q2, 'q3': check_q3, 'q4': check_q4, 'xlsx': check_xlsx}


def main(argv):
    if len(argv) >= 2 and argv[0].lower() in ('q2dir', 'q3dir'):      # 校验任意目录（算法对比用）
        fn = check_q2 if argv[0].lower() == 'q2dir' else check_q3
        rep = fn(argv[1], f'{argv[0][:2].upper()} 格式结果：{argv[1]}')
        print(rep.md())
        (Path(argv[1]) / '校验报告.md').write_text('# 校验报告' + chr(10) * 2 + rep.md(), encoding='utf-8')
        return 0 if rep.ok else 1
    which = [a.lower() for a in argv] or list(CHECKS)
    reps = [CHECKS[w]() for w in which if w in CHECKS]
    head = ['# 结果校验报告', '', f'生成时间：{time.strftime("%Y-%m-%d %H:%M:%S")}；程序：02_代码/validate/check_all.py；'
            '只读取结果表与原始数据，调用 common 重算。', '']
    body = '\n'.join(r.md() for r in reps)
    if not argv:                     # 只跑部分检查时只打印，不覆盖全局报告
        (paths.RESULTS / '校验报告.md').write_text('\n'.join(head) + body, encoding='utf-8')
    for r in reps:
        print(r.md())
    return 0 if all(r.ok for r in reps) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
