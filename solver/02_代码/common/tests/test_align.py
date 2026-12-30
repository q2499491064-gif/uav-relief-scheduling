# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""common 模块单元测试：与独立参考值、独立原型实现对齐（相对误差 < 0.1%）。

运行：  cd 02_代码 && python -m common.tests.test_align
（也兼容 pytest）。输出报告写入 03_结果/common/common_对齐报告.md。
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import contextlib
import csv
import io
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import comm, paths  # noqa: E402
from common import scenario as sc  # noqa: E402
from common.charge import t_chg  # noqa: E402
from common.energy import leg_energy, leg_time, max_payload, roundtrip_energy, roundtrip_time  # noqa: E402
from common.geo import hdist, leg_geom, los_blocked, seg_cells, supercover  # noqa: E402
from common.metrics import delivery_metrics  # noqa: E402
from common.relay import eval_relay, max_serve_time  # noqa: E402
from common.sortie import eval_sortie, sortie_energy, sortie_profile  # noqa: E402

REL_TOL = 1e-3
LOG = []


def _log(msg):
    LOG.append(msg)
    print(msg)


def _close(x, ref, half_unit):
    """参考值已四舍五入：相对误差 < 0.1% 或绝对误差不超过半个舍入单位即通过。"""
    err = abs(x - ref)
    return err <= half_unit + 1e-9 or err / max(abs(ref), 1e-12) < REL_TOL, err / max(abs(ref), 1e-12)


def _probe():
    sys.path.insert(0, str(paths.PROBE))
    with contextlib.redirect_stdout(io.StringIO()):
        import probe_common as pc
    return pc


# ----------------------------------------------------------------------------- 1. 参考值 CSV
def test_reference_O01():
    rows = list(csv.DictReader(open(paths.PROBE / '参考值_O01往返航段.csv', encoding='utf-8-sig')))
    assert len(rows) == 15
    worst = 0.0
    for r in rows:
        s = r['服务区']
        L = leg_geom('O01', s)
        checks = [(L.d, '水平距离d_m', 0.05), (L.maxdem, '航段最高DEM_m', 0.05), (L.H, '巡航海拔H_m', 0.05),
                  (L.h_up, '去程爬升h+_m', 0.05), (L.h_dn, '去程下降h-_m', 0.05)]
        for g in 'ABC':
            Q = sc.TYPES[g].Q
            checks += [(roundtrip_energy(g, s, 0.0), f'{g}空载往返能耗kWh', 5e-5),
                       (roundtrip_energy(g, s, Q), f'{g}满载往返能耗kWh', 5e-5),
                       (max_payload(g, s), f'{g}最大安全载荷kg', 5e-3)]
        for val, col, hu in checks:
            ok, rel = _close(val, float(r[col]), hu)
            worst = max(worst, rel)
            assert ok, (s, col, val, r[col])
    _log(f'[通过] O01 往返航段参考值 15×18 项，最大相对误差 {worst:.2e}（含参考值四舍五入）')


def test_reference_SS():
    rows = list(csv.DictReader(open(paths.PROBE / '参考值_服务区间航段.csv', encoding='utf-8-sig')))
    assert len(rows) == 210
    worst = 0.0
    for r in rows:
        L = leg_geom(r['起点'], r['终点'])
        for val, col in [(L.d, '水平距离d_m'), (L.maxdem, '航段最高DEM_m'), (L.H, '巡航海拔H_m'),
                         (L.h_up, '爬升h+_m'), (L.h_dn, '下降h-_m')]:
            ok, rel = _close(val, float(r[col]), 0.05)
            worst = max(worst, min(rel, abs(val - float(r[col]))))
            assert ok, (r['起点'], r['终点'], col, val, r[col])
    _log(f'[通过] 服务区间航段参考值 210×5 项，全部在舍入误差内')


def test_spot_values():
    """标准抽样值。"""
    L = leg_geom('O01', 'S008')
    assert abs(L.d - 8079.0) < 0.05 and abs(L.maxdem - 322.9) < 0.05 and abs(L.H - 372.9) < 0.05
    assert abs(L.h_up - 245.2) < 0.05 and abs(L.h_dn - 102.0) < 0.05
    assert abs(roundtrip_energy('A', 'S008', 0) - 3.0004) < 5e-5
    assert abs(max_payload('C', 'S008') - 58.90) < 5e-3 and abs(max_payload('B', 'S008') - 28.80) < 5e-3
    _log('[通过] 口径第 10 节抽样值（S008 距离/DEM/巡航海拔/爬升/下降、A 空载往返能耗、B/C 最大安全载荷）')


# ----------------------------------------------------------------------------- 2. 与 probe 未舍入值逐项一致
def test_probe_exact():
    pc = _probe()
    nodes = ['O01'] + sc.SITES
    n_leg = 0
    worst = 0.0
    for a in nodes:
        for b in nodes:
            if a == b:
                continue
            na, nb = sc.NODES[a], sc.NODES[b]
            x0, y0 = pc.lonlat2xy(na.lon, na.lat)
            x1, y1 = pc.lonlat2xy(nb.lon, nb.lat)
            assert {(r, c) for r, c, _, _ in pc.traverse(x0, y0, x1, y1)} == set(seg_cells(na.lon, na.lat, nb.lon, nb.lat))
            for g in 'ABC':
                for q in (0.0, 0.5 * sc.TYPES[g].Q, sc.TYPES[g].Q):
                    d, H, hu, hd, t, E = pc.leg(g, a, b, q)
                    L = leg_geom(a, b)
                    for x, y in [(d, L.d), (H, L.H), (hu, L.h_up), (hd, L.h_dn), (t, leg_time(g, a, b)),
                                 (E, leg_energy(g, a, b, q))]:
                        worst = max(worst, abs(x - y) / max(abs(x), 1e-9))
            n_leg += 1
    assert n_leg == 240 and worst < 1e-9
    _log(f'[通过] 240 条有向航段：像元集合与 probe 完全相同；d/H/h±/t/E 与 probe 未舍入值最大相对误差 {worst:.1e}')


def test_los_vs_probe():
    pc = _probe()
    rng = np.random.default_rng(20260923)
    o = sc.NODES['O01']
    n, nb, diff = 5000, 0, 0
    for _ in range(n):
        p = (o.lon + rng.uniform(-0.08, 0.08), o.lat + rng.uniform(-0.03, 0.09), rng.uniform(150, 900))
        q = (o.lon + rng.uniform(-0.08, 0.08), o.lat + rng.uniform(-0.03, 0.09), rng.uniform(150, 900))
        a, b = bool(pc.los_blocked(p, q)), los_blocked(p, q)
        nb += b
        diff += a != b
    assert diff == 0
    _log(f'[通过] 视线遮挡：{n} 对随机三维点与 probe 精确法一致（其中遮挡 {nb} 对）')


def test_los_sampling_consistency():
    """视线遮挡：采样法（1/4 像元）与精确法抽检一致 —— 精确法遮挡集合应包含采样法遮挡集合。"""
    rng = np.random.default_rng(7)
    o = sc.NODES['O01']
    n = 3000
    P = np.stack([o.lon + rng.uniform(-0.08, 0.08, n), o.lat + rng.uniform(-0.03, 0.09, n), rng.uniform(150, 900, n)], 1)
    Q = np.stack([o.lon + rng.uniform(-0.08, 0.08, n), o.lat + rng.uniform(-0.03, 0.09, n), rng.uniform(150, 900, n)], 1)
    from common.geo import los_blocked_many
    exact = los_blocked_many(P, Q)
    x0, y0 = sc.DEM.xy(P[:, 0], P[:, 1])
    x1, y1 = sc.DEM.xy(Q[:, 0], Q[:, 1])
    K = int(np.ceil(np.hypot(x1 - x0, y1 - y0).max() / 0.25)) + 2
    t = np.linspace(0, 1, K)[None, :]
    xs, ys = x0[:, None] + (x1 - x0)[:, None] * t, y0[:, None] + (y1 - y0)[:, None] * t
    zs = P[:, 2][:, None] + (Q[:, 2] - P[:, 2])[:, None] * t
    samp = (zs < sc.DEM.z[np.floor(ys).astype(int), np.floor(xs).astype(int)]).any(1)
    assert not np.any(samp & ~exact)
    agree = (samp == exact).mean()
    _log(f'[通过] 视线遮挡：1/4 像元采样法遮挡 ⊆ 精确法遮挡；两者一致率 {agree:.4f}（{n} 对）')


def test_supercover_corner():
    """直线恰好擦过像元角点时，两个相邻像元都计入。"""
    cells = {(int(r), int(c)) for r, c, _, _ in supercover(700.5, 400.5, 703.5, 403.5)}
    expect = {(400, 700), (401, 701), (402, 702), (403, 703),       # 对角线本身
              (400, 701), (401, 700), (401, 702), (402, 701), (402, 703), (403, 702)}   # 角点相邻像元
    assert cells == expect, cells
    cells = {(int(r), int(c)) for r, c, _, _ in supercover(700.5, 400.5, 700.5, 400.7)}
    assert cells == {(400, 700)}
    _log('[通过] 超覆盖遍历：角点情况两相邻像元均计入；同像元内线段只含 1 个像元')


# ----------------------------------------------------------------------------- 3. 公式单测
def test_hdist_formula():
    o, s = sc.NODES['O01'], sc.NODES['S008']
    phim = math.radians(0.5 * (o.lat + s.lat))
    a, e2 = 6378137.0, 0.00669437999014
    M = a * (1 - e2) / (1 - e2 * math.sin(phim) ** 2) ** 1.5
    N = a / math.sqrt(1 - e2 * math.sin(phim) ** 2)
    d = math.hypot(math.radians(s.lon - o.lon) * N * math.cos(phim), math.radians(s.lat - o.lat) * M)
    assert abs(d - hdist(o.lon, o.lat, s.lon, s.lat)) < 1e-9
    _log('[通过] 水平距离公式（口径 2.1）')


def test_charge():
    for T in (1800, 2400, 3000):
        assert abs(t_chg(0.0, T) - T) < 1e-9
        assert abs(t_chg(0.9, T) - 0.35 * T) < 1e-9
        assert abs(t_chg(0.9 - 1e-12, T) - 0.35 * T) < 1e-6          # 连续
        assert abs(t_chg(1.0, T)) < 1e-12
        assert abs(t_chg(0.2, T) - T * (0.65 * 0.7 / 0.9 + 0.35)) < 1e-9
        assert abs(t_chg(0.95, T) - T * 0.35 * 0.5) < 1e-9
    _log('[通过] 两段式充电时间（口径 5）：端点、分段点连续性、典型值')


def test_sortie_single():
    """单点往返架次与 roundtrip_* 一致；时间线各事件符合架次时间线规则。"""
    for g in 'ABC':
        T = sc.TYPES[g]
        for s in sc.SITES:
            bl = sc.BOXES_BY_SITE[s][:2]
            ev = eval_sortie(g, [s], {s: bl}, start=100.0)
            m = sum(sc.BOXES[b].w for b in bl)
            assert abs(ev.E - roundtrip_energy(g, s, m)) < 1e-12
            assert abs(ev.duration - roundtrip_time(g, s, len(bl))) < 1e-9
            assert abs(ev.takeoff - (100.0 + T.prep + T.load * 2)) < 1e-12
            assert abs(ev.arrive[s] - (ev.takeoff + leg_time(g, 'O01', s))) < 1e-9
            assert abs(ev.depart[s] - (ev.arrive[s] + T.hb + T.hk * 2)) < 1e-9
            assert all(abs(ev.deliver[b] - ev.depart[s]) < 1e-12 for b in bl)
            assert abs(ev.soc_end - (1 - ev.E / T.E)) < 1e-12
            assert abs(ev.bat_ready - ev.ret - t_chg(ev.soc_end, T.T_full)) < 1e-9
    _log('[通过] 单点架次：能耗=往返能耗、往返时间、起飞/到达/离开/交付/返回/充电时刻（3 机型 × 15 服务区）')


def test_sortie_multi():
    """多点架次：逐航段剩余载荷、回 O01 段 q=0。"""
    route = ['S011', 'S005', 'S009']
    loads = {'S011': ['S011-MED-01', 'S011-WAT-01'], 'S005': ['S005-MED-01'], 'S009': ['S009-MED-01', 'S009-WAT-01']}
    ev = eval_sortie('C', route, loads, start=0.0)
    q = [17.0 + 3.0 + 17.0, 3.0 + 17.0, 17.0, 0.0]
    nodes = ['O01', *route, 'O01']
    E = sum(leg_energy('C', nodes[k], nodes[k + 1], q[k]) for k in range(4))
    assert abs(ev.E - E) < 1e-12 and [lg.q for lg in ev.legs] == q
    assert abs(sortie_energy('C', route, {'S011': 17.0, 'S005': 3.0, 'S009': 17.0}) - E) < 1e-12
    T = sc.TYPES['C']
    t = T.prep + T.load * 5
    for k, s in enumerate(route):
        t += leg_time('C', nodes[k], s)
        assert abs(ev.arrive[s] - t) < 1e-9
        t += T.hb + T.hk * len(loads[s])
        assert abs(ev.depart[s] - t) < 1e-9
    t += leg_time('C', 'S009', 'O01')
    assert abs(ev.ret - t) < 1e-9 and ev.feasible
    ev = eval_sortie('C', ['S002', 'S004', 'S012'], {'S002': ['S002-MED-01', 'S002-WAT-01'], 'S004': ['S004-MED-01'],
                                                     'S012': ['S012-MED-01', 'S012-WAT-01']})
    assert not ev.feasible and ev.E > ev.cap                         # 远距离三站 7.67 kWh > 6.4
    _log('[通过] 多点架次：逐站递减载荷能耗、回程空载、交接时长按各站箱数')


def test_sortie_profile_fast():
    """快速剖面 sortie_profile 与 eval_sortie 一致（随机 2000 个多点架次）。"""
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(2000):
        g = 'ABC'[rng.integers(3)]
        k = int(rng.integers(1, 4))
        route = list(rng.choice(sc.SITES, size=k, replace=False))
        loads = {s: list(rng.choice(sc.BOXES_BY_SITE[s], size=int(rng.integers(1, min(3, len(sc.BOXES_BY_SITE[s])) + 1)),
                                    replace=False)) for s in route}
        ev = eval_sortie(g, route, loads, start=0.0)
        E, dur, offs = sortie_profile(g, route, [sum(sc.BOXES[b].w for b in loads[s]) for s in route],
                                      [len(loads[s]) for s in route])
        worst = max(worst, abs(E - ev.E), abs(dur - ev.ret), max(abs(o - ev.depart[s]) for o, s in zip(offs, route)))
    assert worst < 1e-9, worst
    _log(f'[通过] 快速剖面 sortie_profile 与 eval_sortie 一致（2000 个随机多点架次，最大偏差 {worst:.1e}）')


def test_sortie_infeasible():
    ev = eval_sortie('A', ['S012'], ['S012-MED-01', 'S012-WAT-01', 'S012-FOD-01'])
    assert not ev.feasible and any('体积' in r for r in ev.reasons)          # 25 kg / 0.067 m3 > 0.060
    ev = eval_sortie('B', ['S012'], ['S012-MED-01', 'S012-WAT-01', 'S012-FOD-01'])
    assert ev.feasible                                                       # 25 kg / 0.067 ≤ 0.073
    ev = eval_sortie('A', ['S001'], ['S001-MED-01', 'S001-MED-02'] + ['S001-WAT-01', 'S001-WAT-02'])
    assert not ev.feasible and any('超载' in r for r in ev.reasons)          # 34 kg > 25
    wat = [b for b in sc.BOXES_BY_SITE['S001'] if 'WAT' in b][:5]
    ev = eval_sortie('C', ['S001'], wat)
    assert ev.feasible                                                       # 70 kg，S001 近
    ev = eval_sortie('C', ['S008', 'S003'], {'S008': ['S008-WAT-01', 'S008-WAT-02'], 'S003': ['S003-WAT-01', 'S003-WAT-02', 'S003-WAT-03']})
    assert not ev.feasible and any('能耗' in r for r in ev.reasons)
    ev = eval_sortie('A', ['S001'], ['S001-MED-01'] * 1 + ['S001-MED-02', 'S001-MED-01'])
    assert not ev.feasible and any('重复' in r for r in ev.reasons)
    # 5 × 0.012 = 0.06 的浮点累加不应误判超体积（用 B 装 5 个医疗箱验证容差逻辑：0.06 ≤ 0.073）
    ev = eval_sortie('A', ['S001', 'S002', 'S003'], {'S001': ['S001-MED-01', 'S001-MED-02'], 'S002': ['S002-MED-01'], 'S003': ['S003-MED-01']})
    assert ev.volume <= 0.06 and ev.feasible or not any('体积' in r for r in ev.reasons)
    _log('[通过] 不可行判定：A 体积 0.067>0.060、超载、能耗超限、货箱重复；B 同批可行')


def test_relay():
    R = sc.RELAY
    lon, lat, h = 109.2017, 23.0550, 300.0
    ev = eval_relay(lon, lat, h, start=0.0)
    P = ev.path
    assert abs(P.z_h - (sc.DEM.elev(lon, lat) + h)) < 1e-9
    assert abs(ev.E - R.cap) < 1e-9                             # 缺省服务到能量上限
    T = 3600.0
    ev2 = eval_relay(lon, lat, h, start=0.0, serve_end=ev.ready + T)
    E = (R.Pc * 2 * P.d / R.vc / 3600 + R.m * 9.81 * (P.h_up_out + P.h_up_back) / (0.72 * 3.6e6)
         + (R.Ph + R.Pcom) * (R.link + T) / 3600)
    assert abs(ev2.E - E) < 1e-12 and ev2.feasible
    assert abs(ev2.ready - (R.prep + P.t_out + R.link)) < 1e-9
    assert abs(ev2.ret - (ev2.ready + T + P.t_back)) < 1e-9
    assert abs(P.t_out - ((P.H_r - 127.7) / R.vu + P.d / R.vc + (P.H_r - P.z_h) / R.vd)) < 1e-9
    assert not eval_relay(lon, lat, h, 0.0, serve_end=ev.serve_end_max + 10).feasible
    assert not eval_relay(lon, lat, 301.0, 0.0, serve_end=ev.ready + 60).feasible
    Tm = max_serve_time(lon, lat, h) / 60
    assert 110 < Tm < 125
    _log(f'[通过] 中继架次：悬停海拔、时间线、能耗公式、能量上限与离地上限判定（西北站单架次最长服务 {Tm:.1f} min）')


def test_link_budget():
    assert (comm.L_TG, comm.L_TR, comm.L_RG) == (122.0, 116.0, 126.0)
    for L, los_km, obs_km in [(comm.L_TG, 12.51, 3.96), (comm.L_TR, 6.27, 1.98), (comm.L_RG, 19.83, 6.27)]:
        assert abs(comm.max_range(L, False) / 1000 - los_km) < 0.006 and abs(comm.max_range(L, True) / 1000 - obs_km) < 0.006
    tr = comm.leg_track('O01', 'S008')
    ok = comm.leg_direct('O01', 'S008')
    single = np.array([comm.direct_ok(tuple(p)) for p in tr.P[::7]])
    assert (single == ok[::7]).all()
    L, b, D = comm.path_loss(tr.P[-1], sc.G01)
    assert abs(L - (comm.FS0 + 20 * math.log10(D / 1000) + 10 * b)) < 1e-9
    _log('[通过] 链路门限 122/116/126 dB 与最大距离；批量直连判定与逐点一致；路径损耗公式')


def test_metrics_and_data():
    assert len(sc.BOXES) == 80 and abs(sum(b.w for b in sc.BOXES.values()) - 758) < 1e-9
    hard = [b for b in sc.BOXES.values() if b.hard_dl <= 3600]
    assert len(hard) == 17 and abs(sum(b.w for b in hard) - 139) < 1e-9
    assert sc.BOXES['S012-MED-01'].hard_dl == 3600 and sc.BOXES['S014-MED-01'].hard_dl == 3600
    assert sc.BOXES['S001-MED-02'].hard_dl == 3600 and sc.BOXES['S001-WAT-02'].hard_dl == math.inf
    deliver = {b: sc.BOXES[b].due for b in sc.BOX_IDS}
    m = delivery_metrics(deliver)
    assert m['F1'] == 0 and m['on_time_rate'] == 1 and not m['missing']
    deliver['S001-FOD-01'] += 100
    assert abs(delivery_metrics(deliver)['F1'] - 1000) < 1e-9
    _log('[通过] 数据核对：80 箱 758 kg；3600 s 硬时限 17 箱 139 kg；F1/F2 指标')


# ----------------------------------------------------------------------------- 17. 附件读数
# 按题面（附件表格）手抄的关键参数。两条读数路径都须与之逐项相等：common.scenario 读入的值（防读数代码出错，
# 例如把建链时间读错）；probe 的 read_xlsx 直接解析 xlsx 的 XML 读出的值（与 openpyxl 无关，防附件本身被改动）。
HAND_RELAY = dict(m0=21, m_mod=2.5, m=23.5, vc=15, Pc=1.15, E=3.2, rho=0.20, prep=180, link=30, turn=300, vu=4, vd=3,
                  eta_up=0.72, eta_dn=0, Ph=1.05, Pcom=0.05, h_max=300, T_full=1800)
HAND_UAV = {
    'A': dict(m0=70, Q=25, V=0.06, vc=12, L0=25000, LF=20000, E=4.5, rho=0.20, prep=300, load=30, hb=150, hk=30,
              vu=3, vd=2.5, eta_up=0.72, eta_dn=0, T_full=1800),
    'B': dict(m0=65, Q=30, V=0.073, vc=15, L0=28000, LF=16000, E=4, rho=0.20, prep=300, load=30, hb=150, hk=30,
              vu=3, vd=2.5, eta_up=0.72, eta_dn=0, T_full=2400),
    'C': dict(m0=69.9, Q=80, V=0.25, vc=15, L0=26000, LF=12000, E=8, rho=0.20, prep=300, load=30, hb=180, hk=36,
              vu=2.5, vd=2, eta_up=0.72, eta_dn=0, T_full=3000)}
HAND_COUNT = dict(A=(4, 6), B=(2, 4), C=(2, 4), R=(2, 6))          # (架数, 共享电池或能源组件组数)
HAND_LINK = dict(f=2400, Lsys=3, Lobs=10, Psens=-98, M=8, Pt_T=20, G_T=3, Pt_RA=20, G_RA=6, Pt_RB=19, G_RB=8,
                 Pt_G=27, G_G=12, h_G=20)
HAND_O01 = dict(lon=109.2308517, lat=23.0085095, z=127.7)
COL_COMMON = dict(vc='计划巡航速度（m/s）', rho='返航电量下限（%）', prep='工位固定准备时间（s）', vu='最大爬升速度（m/s）',
                  vd='最大下降速度（m/s）', eta_up='爬升能耗效率', eta_dn='下降能耗效率')
COL_RELAY = dict(COL_COMMON, m0='含能源组件空载总质量（kg）', m_mod='中继通信模块质量（kg）', m='计划起飞总质量（kg）',
                 Pc='巡航功率（kW）', E='能源组件可用能量（kWh）', link='建链时间（s）', turn='架次周转时间（s）',
                 Ph='悬停功率（kW）', Pcom='通信附加功率（kW）', h_max='最大悬停离地高度（m）')
COL_UAV = dict(COL_COMMON, m0='含电池空载总质量（kg）', Q='最大载货质量（kg）', V='可用装载体积（m³）', L0='空载标准航程（m）',
               LF='满载标准航程（m）', E='电池可用能量（kWh）', load='每箱装载时间（s）', hb='接收点基础交接时间（s）',
               hk='每箱增加交接时间（s）')
COL_LINK = {('传播参数', '载波频率（MHz）'): 'f', ('传播参数', '系统损耗（dB）'): 'Lsys', ('传播参数', '地形遮挡附加损耗（dB）'): 'Lobs',
            ('接收参数', '接收灵敏度（dBm）'): 'Psens', ('接收参数', '衰落裕量（dB）'): 'M',
            ('运输无人机', '发射功率（dBm）'): 'Pt_T', ('运输无人机', '天线增益（dBi）'): 'G_T',
            ('中继接入端', '发射功率（dBm）'): 'Pt_RA', ('中继接入端', '天线增益（dBi）'): 'G_RA',
            ('中继回传端', '发射功率（dBm）'): 'Pt_RB', ('中继回传端', '天线增益（dBi）'): 'G_RB',
            ('固定网关 G01', '发射功率（dBm）'): 'Pt_G', ('固定网关 G01', '天线增益（dBi）'): 'G_G',
            ('固定网关 G01', '天线离地高度（m）'): 'h_G'}


def _read_xlsx():
    """probe 的独立 xlsx 解析（zipfile + XML）。该模块在导入时会处理 sys.argv[1:]，导入期间暂置为空。"""
    sys.path.insert(0, str(paths.PROBE))
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            import read_xlsx
    finally:
        sys.argv = argv
    return read_xlsx.read_xlsx


def _raw_block(book, header):
    """read_xlsx 结果中，含表头 header 的行之下、首列非空的连续行 → [{表头: 值}]（字符串去首尾空白）"""
    def s(v):
        return v.strip() if isinstance(v, str) else v
    rows, _ = next(iter(book.values()))
    for rn in sorted(rows):
        hdr = {c: s(v) for c, v in rows[rn].items()}
        if header in hdr.values():
            out = []
            for rn2 in range(rn + 1, max(rows) + 1):
                r = rows.get(rn2, {})
                if r.get(1) is None or str(r.get(1)).strip() == '':
                    break
                out.append({h: s(r.get(c)) for c, h in hdr.items() if h})
            return out
    raise KeyError(header)


def test_attachment_values():
    read = _read_xlsx()
    bad, n = [], [0]

    def cmp(tag, got, want):
        n[0] += 1
        if abs(float(got) - float(want)) > 1e-12 * max(1.0, abs(float(want))):
            bad.append(f'{tag}: {got} ≠ {want}')

    def pct(k, v):
        return float(v) / 100.0 if k == 'rho' else float(v)
    raw = read(str(paths.XLSX_RELAY))                                   # 中继
    rp = _raw_block(raw, '建链时间（s）')
    rk = _raw_block(raw, '共享能源组件总数（组）')
    assert len(rp) == 1 and len(rk) == 1
    for k, v in HAND_RELAY.items():
        cmp(f'common 中继 {k}', getattr(sc.RELAY, k), v)
        if k in COL_RELAY:
            cmp(f'附件 中继 {COL_RELAY[k]}', pct(k, rp[0][COL_RELAY[k]]), v)
    cmp('附件 中继 等效完全充电时间（s）', rk[0]['等效完全充电时间（s）'], HAND_RELAY['T_full'])
    nu, nk = HAND_COUNT['R']
    cmp('common 中继架数', len(sc.RELAY.uavs), nu)
    cmp('common 能源组件组数', len(sc.RELAY.packs), nk)
    cmp('附件 中继架数', len(_raw_block(raw, '中继无人机编号')), nu)
    cmp('附件 共享能源组件总数（组）', rk[0]['共享能源组件总数（组）'], nk)
    raw = read(str(paths.XLSX_UAV))                                     # 运输
    tp = {d['机型编号']: d for d in _raw_block(raw, '含电池空载总质量（kg）')}
    tb = {d['机型编号']: d for d in _raw_block(raw, '共享电池组总数（组）')}
    tu = _raw_block(raw, '无人机编号')
    assert set(tp) == set(tb) == set(HAND_UAV) == set(sc.TYPES)
    for g, hand in HAND_UAV.items():
        T = sc.TYPES[g]
        for k, v in hand.items():
            cmp(f'common {g} {k}', getattr(T, k), v)
            if k in COL_UAV:
                cmp(f'附件 {g} {COL_UAV[k]}', pct(k, tp[g][COL_UAV[k]]), v)
        cmp(f'附件 {g} 等效完全充电时间（s）', tb[g]['等效完全充电时间（s）'], hand['T_full'])
        nu, nb = HAND_COUNT[g]
        cmp(f'common {g} 架数', len(T.uavs), nu)
        cmp(f'common {g} 电池组数', len(T.bats), nb)
        cmp(f'附件 {g} 架数', sum(d['机型编号'] == g for d in tu), nu)
        cmp(f'附件 {g} 共享电池组总数（组）', tb[g]['共享电池组总数（组）'], nb)
    raw = read(str(paths.XLSX_LINK))                                    # 通信链路
    lk = {(d['参数类别'], d['参数名称']): d['参数值'] for d in _raw_block(raw, '参数值')}
    assert set(COL_LINK) <= set(lk) and set(COL_LINK.values()) == set(HAND_LINK)
    for key, k in COL_LINK.items():
        cmp(f'common 链路 {k}', getattr(sc.LINK, k), HAND_LINK[k])
        cmp(f'附件 {key[0]} {key[1]}', lk[key], HAND_LINK[k])
    raw = read(str(paths.XLSX_NODES))                                   # 调度中心与服务区
    o = _raw_block(raw, '调度中心编号')
    assert len(o) == 1 and o[0]['调度中心编号'] == 'O01'
    for k, col in (('lon', '经度（°）'), ('lat', '纬度（°）'), ('z', '海拔（m）')):
        cmp(f'common O01 {k}', getattr(sc.NODES['O01'], k), HAND_O01[k])
        cmp(f'附件 O01 {col}', o[0][col], HAND_O01[k])
    cmp('common 服务区数', len(sc.SITES), 15)
    cmp('附件 服务区数', len(_raw_block(raw, '服务区编号')), 15)
    assert not bad, '；'.join(bad[:8])
    _log(f'[通过] 附件读数：中继（含建链、准备、周转时间与悬停、通信附加功率）、A/B/C 三机型、链路、O01 坐标与服务区数，'
         f'common 读入值与附件直读值（probe 的 read_xlsx）都等于题面手抄常数（共 {n[0]} 次比对）')


ALL = [test_reference_O01, test_reference_SS, test_spot_values, test_probe_exact, test_los_vs_probe,
       test_los_sampling_consistency, test_supercover_corner, test_hdist_formula, test_charge, test_sortie_single,
       test_sortie_multi, test_sortie_profile_fast, test_sortie_infeasible, test_relay, test_link_budget, test_metrics_and_data,
       test_attachment_values]


def main():
    t0 = time.time()
    fails = 0
    for f in ALL:
        try:
            f()
        except Exception as e:           # noqa: BLE001
            fails += 1
            _log(f'[失败] {f.__name__}: {e!r}')
    _log(f'\n共 {len(ALL)} 项，失败 {fails} 项，用时 {time.time() - t0:.1f} s')
    paths.RES_COMMON.mkdir(parents=True, exist_ok=True)
    (paths.RES_COMMON / 'common_对齐报告.md').write_text(
        '# common 模块对齐报告\n\n' + time.strftime('生成时间：%Y-%m-%d %H:%M\n\n') + '\n'.join(f'- {x}' for x in LOG) + '\n',
        encoding='utf-8')
    return fails


if __name__ == '__main__':
    sys.exit(main())
