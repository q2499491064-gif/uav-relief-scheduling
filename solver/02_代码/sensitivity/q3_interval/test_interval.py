# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""区间复核的单元测试（含人为构造的穿越反例）。只读公共模块；改动的 DEM 都是副本。

用法：python test_interval.py        （也可用 pytest 运行；运行前设 NUMBA_CACHE_DIR 到可写目录）
  1. 零外扩的视线判定不比题设判定（geo._sweep）宽松：随机视线上，本判定说"不遮挡"时题设判定也不遮挡。
  2. 逐点精确余量与 common.comm.link_ok 等价（余量 ≥ 0 ⇔ 可用）。
  3. 距离对端点位移的利普希茨常数：随机近邻点对上 |ΔD| ≤ LAM·位移。
  4. 保守余量的可靠性：在主方案的真实区间上加密取点，每点精确余量都不低于区间保守余量。
  5. 竖直段精确：爬升、下降区间的整族视线判定等于较低一端的题设判定。
  6. 穿越反例：在一段 20 s 巡航区间中部的视线下抬高一个像元（DEM 副本），两端可用、中部不可用；
     逐 0.1 s 整格取点漏掉它时，区间判定不得判为可用，二分须找到反例时刻。
  7. 擦边：像元顶恰低于整族视线最低点 1 cm 时不得报反例；恰高于 1 cm 时不得判为可用。
  8. 注入错误：把一架中继的建链完成推迟 30 s（副本），第一层须在推迟段报反例，第二层须报所记中继不可用。
"""
import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_v] = '1'

import sys  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from common import scenario as sc  # noqa: E402
from common.comm import L_OBS, L_TG, L_TR, fspl, link_ok  # noqa: E402
from common.geo import _sweep  # noqa: E402
from interval_check import Cands, find_input, load_internal, phases_of, refine  # noqa: E402
from ivcore import LAM, _dil_many, _los_exact_many, bound_margin, dist3_arr, exact_margin  # noqa: E402

RNG = np.random.default_rng(20260925)
G01 = np.asarray(sc.G01, float)
_PLAN = {}


def plan():
    if not _PLAN:
        spec, wins, names, evs = load_internal(find_input('q3/solution.json'))
        _PLAN.update(wins=wins, names=names, evs=evs, ph=[p for s, ev in evs for p in phases_of(s, ev)])
    return _PLAN


def _xy(P):
    P = np.atleast_2d(P)
    x, y = sc.DEM.xy(P[:, 0], P[:, 1])
    return np.ascontiguousarray(x, float), np.ascontiguousarray(y, float)


def _c(a):
    return np.ascontiguousarray(a, float)


def random_points(n, zlo=0.0, zhi=300.0):
    """主方案航迹附近的随机点：取阶段端点附近 ±3 km，离地 zlo～zhi m。"""
    ph = plan()['ph']
    base = np.array([p.P0 for p in ph])[RNG.integers(0, len(ph), n)]
    lon = base[:, 0] + RNG.uniform(-0.03, 0.03, n)
    lat = base[:, 1] + RNG.uniform(-0.03, 0.03, n)
    ground = np.array([sc.DEM.elev(a, b) for a, b in zip(lon, lat)])
    return np.stack([lon, lat, ground + RNG.uniform(zlo, zhi, n)], 1)


def pixels_on(P, Q):
    """视线 P→Q 经过的闭像元与视线在其中的最低高度 {(r, c): zmin}（题设规则）。"""
    x0, y0 = sc.DEM.xy(P[0], P[1])
    x1, y1 = sc.DEM.xy(Q[0], Q[1])
    buf = np.zeros((4096, 4))
    n = int(_sweep(float(x0), float(y0), float(P[2]), float(x1), float(y1), float(Q[2]), sc.DEM.z, 2, buf))
    out = {}
    for r, c, ti, to in buf[:n]:
        z = min(P[2] + (Q[2] - P[2]) * ti, P[2] + (Q[2] - P[2]) * to)
        out[(int(r), int(c))] = min(out.get((int(r), int(c)), np.inf), z)
    return out


# ============================================================================ 1–3
def test_dil_zero_margin_not_looser():
    P = random_points(20000, 0.0, 200.0)
    Q = np.where(RNG.random(20000)[:, None] < 0.5, G01[None, :],
                 np.array([w.pos for w in plan()['wins']])[RNG.integers(0, 3, 20000)])
    xp, yp = _xy(P)
    xq, yq = _xy(Q)
    z0 = np.zeros(len(P))
    ex = _los_exact_many(xq, yq, _c(Q[:, 2]), xp, yp, _c(P[:, 2]), sc.DEM.z)
    dl = _dil_many(xq, yq, _c(Q[:, 2]), xp, yp, _c(P[:, 2]), z0, z0, z0, z0, sc.DEM.z)
    assert not np.any((dl == 1) & (ex == 1)), '零外扩判定比题设判定宽松'
    agree = float(np.mean((dl == 1) == (ex == 0)))
    print(f'  1. 随机视线 {len(P)} 条：题设遮挡 {int((ex == 1).sum())} 条；本判定"不遮挡"时题设全部不遮挡；一致率 {agree:.6f}')
    assert agree > 0.999


def test_exact_margin_matches_link_ok():
    P = random_points(3000, 0.0, 300.0)
    bad = 0
    for Q, L in ((G01, L_TG), (np.array(plan()['wins'][0].pos), L_TR)):
        m = exact_margin(P, Q, L)
        ok = np.array([link_ok(tuple(p), tuple(Q), L) for p in P])
        bad += int(np.sum((m >= 0) != ok))
    print(f'  2. 逐点精确余量与 link_ok 不一致 {bad} 处（6000 点）')
    assert bad == 0


def test_lipschitz():
    P = random_points(20000, 0.0, 300.0)
    d = RNG.normal(size=(len(P), 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    step = RNG.uniform(0.01, 100.0, len(P))[:, None]
    P2 = P.copy()
    P2[:, 0] += d[:, 0] * step[:, 0] / 102000.0
    P2[:, 1] += d[:, 1] * step[:, 0] / 111000.0
    P2[:, 2] += d[:, 2] * step[:, 0]
    worst = 0.0
    for Q in [G01] + [np.array(w.pos) for w in plan()['wins']]:
        r = np.abs(dist3_arr(P, Q) - dist3_arr(P2, Q)) / dist3_arr(P, P2)
        worst = max(worst, float(r.max()))
    print(f'  3. |ΔD| / 位移 的最大值 {worst:.6f}（取值 LAM = {LAM}）')
    assert worst <= LAM


# ============================================================================ 4–5
def test_bound_sound_on_real_intervals():
    ph = [p for p in plan()['ph'] if not p.static]
    C = Cands(plan()['wins'], plan()['names'])
    worst, n = np.inf, 0
    for k in C.C:
        Q, L = C.C[k][0], C.C[k][1]
        for _ in range(300):
            p = ph[RNG.integers(0, len(ph))]
            span = min(p.t1 - p.t0, RNG.choice([0.1, 1.0, 5.0]))
            a = RNG.uniform(p.t0, p.t1 - span)
            b = a + span
            m = float(bound_margin(p.pos(a)[0], p.pos(b)[0], Q, L)[0][0])
            ts = np.linspace(a, b, 201)
            e = exact_margin(p.pos(ts), Q, L)
            worst = min(worst, float((e - m).min()))
            n += 1
    print(f'  4. {n} 个真实区间（0.1、1、5 s）内加密 201 点：精确余量 − 保守余量 的最小值 {worst:.6g} dB')
    assert worst >= -1e-9


def test_vertical_exact():
    ph = [p for p in plan()['ph'] if p.kind in ('爬升', '下降')]
    Qs = [G01] + [np.array(w.pos) for w in plan()['wins']]
    diff = 0
    for p in ph:
        for Q in Qs:
            low = p.P0 if p.P0[2] <= p.P1[2] else p.P1
            xq, yq = _xy(Q)
            xl, yl = _xy(low)
            z0 = np.zeros(1)
            dl = _dil_many(xq, yq, _c([Q[2]]), xl, yl, _c([low[2]]), z0, z0, z0, z0, sc.DEM.z)[0]
            ex = _los_exact_many(xq, yq, _c([Q[2]]), xl, yl, _c([low[2]]), sc.DEM.z)[0]
            diff += int((dl == 1) != (ex == 0))
    print(f'  5. 竖直段 {len(ph)} 个 × 端点 {len(Qs)} 个：整族判定与较低一端题设判定不同 {diff} 处')
    assert diff == 0


# ============================================================================ 6–7：穿越反例与擦边
def _crossing_setup():
    """找一段 20 s 巡航：直连靠视线（D 在有遮挡最大距离与无遮挡最大距离之间），两端视线都不遮挡。
    在中点视线经过、两端视线都不经过的像元中，取中点视线参数最大（靠运输机一端）的那个。"""
    for p in plan()['ph']:
        if p.kind != '巡航' or p.t1 - p.t0 < 40:
            continue
        for a in np.arange(p.t0 + 1, p.t1 - 21, 7.0):
            b = a + 20.0
            P0, P1, Pm = p.pos(a)[0], p.pos(b)[0], p.pos(0.5 * (a + b))[0]
            F = fspl(dist3_arr(np.stack([P0, Pm, P1]), G01))
            if not (np.all(F <= L_TG - 0.5) and np.all(F + L_OBS > L_TG + 0.5)):
                continue
            if exact_margin(np.stack([P0, P1]), G01, L_TG).min() < 0:
                continue
            pm, pe = pixels_on(G01, Pm), set(pixels_on(G01, P0)) | set(pixels_on(G01, P1))
            cand = [(rc, z) for rc, z in pm.items() if rc not in pe]
            if not cand:
                continue
            xg, yg = sc.DEM.xy(G01[0], G01[1])
            rc, z = max(cand, key=lambda t: (t[0][0] + 0.5 - yg) ** 2 + (t[0][1] + 0.5 - xg) ** 2)
            return p, a, b, rc, z
    raise RuntimeError('找不到构造穿越反例的巡航区间')


def _prove(dem, p, a, b):
    C = Cands(plan()['wins'], plan()['names'], dem=dem)
    return refine(C, ['D'], p, a, b, 1e-3), C


def test_crossing_counterexample():
    """(a) 抬高 1 m：遮挡持续数秒，两端可用；(b) 只高出整族最低点 5 mm，并平移区间使遮挡落在两个 0.1 s 整格点之间：
    逐 0.1 s 取点全部可用（漏检），区间判定须找到反例。"""
    p, a, b, (r, c), z = _crossing_setup()
    dem = sc.DEM.z.copy()
    dem[r, c] = z + 1.0
    C = Cands(plan()['wins'], plan()['names'], dem=dem)
    ex0 = C.exact('D', p, a), C.exact('D', p, b)
    lv, _ = _prove(dem, p, a, b)
    cex = [x for x in lv if x[2] == 'cex']
    print(f'  6a. 穿越反例：{p.sid} {p.stage} [{a:.1f}, {b:.1f}] s，抬高像元 ({r}, {c}) 至中点视线以上 1 m；'
          f'两端精确余量 {ex0[0]:.3f} / {ex0[1]:.3f} dB；区间判定反例叶 {len(cex)}，首个反例时刻 {cex[0][3] if cex else "—"}')
    assert min(ex0) >= 0 and cex, '穿越反例未被找到'
    assert exact_margin(p.pos(float(cex[0][3])), G01, L_TG, dem)[0] < 0
    lv0, _ = _prove(sc.DEM.z, p, a, b)
    assert all(x[2] == 'ok' for x in lv0), '原 DEM 下该区间应能证明'
    # (b) 整格点之间的短时遮挡
    ts = np.linspace(a, b, 20001)
    zt = np.array([pixels_on(G01, p.pos(t)[0]).get((r, c), np.inf) for t in ts])
    k = int(np.argmin(zt))
    t_star, h = float(ts[k]), 0.005
    dem = sc.DEM.z.copy()
    dem[r, c] = zt[k] + h
    win = ts[zt < dem[r, c]]
    a2 = t_star - 10.05
    assert p.t0 <= a2 and a2 + 20.0 <= p.t1
    grid = a2 + 0.1 * np.arange(201)
    ex_grid = exact_margin(p.pos(grid), G01, L_TG, dem)
    C = Cands(plan()['wins'], plan()['names'], dem=dem)
    found, und = [], 0
    for g0, g1 in zip(grid[:-1], grid[1:]):
        if C.margin('D', p, g0, g1) >= 0:
            continue
        lv = refine(C, ['D'], p, g0, g1, 1e-3)
        found += [float(x[3]) for x in lv if x[2] == 'cex']
        und += sum(1 for x in lv if x[2] == 'und')
    print(f'  6b. 整格点之间的短时遮挡：像元顶高出整族最低点 {h * 1000:.0f} mm，遮挡约 {win.min():.4f}–{win.max():.4f} s'
          f'（{1000 * (win.max() - win.min()):.1f} ms）；0.1 s 整格点 {len(grid)} 个全部可用：{bool((ex_grid >= 0).all())}；'
          f'区间判定反例 {len(found)} 个（{", ".join(f"{t:.4f}" for t in found)}），未证叶 {und}')
    assert (ex_grid >= 0).all(), '构造失败：整格点已能发现'
    assert found and all(exact_margin(p.pos(t), G01, L_TG, dem)[0] < 0 for t in found)


def _family_min(p, a, b, r, c, n=20001):
    """整族视线（G01 → P(t)，t ∈ [a, b]）在闭像元 (r, c) 内的最低高度（逐 1 ms 取 20001 条）。"""
    zmin = np.inf
    for t in np.linspace(a, b, n):
        zmin = min(zmin, pixels_on(G01, p.pos(t)[0]).get((r, c), np.inf))
    return zmin


def test_grazing():
    p, a, b, (r, c), z = _crossing_setup()
    zf = _family_min(p, a, b, r, c)
    out = []
    for dz, name in ((-0.01, '低 1 cm'), (0.01, '高 1 cm')):
        dem = sc.DEM.z.copy()
        dem[r, c] = zf + dz
        lv, _ = _prove(dem, p, a, b)
        k = {s: sum(1 for x in lv if x[2] == s) for s in ('ok', 'und', 'cex')}
        out.append((name, k))
        if dz < 0:
            assert k['cex'] == 0, '擦边但不遮挡时报了反例'
        else:
            assert k['cex'] + k['und'] > 0, '擦边遮挡时被判为整段可用'
    print(f'  7. 擦边：整族视线在像元 ({r}, {c}) 内最低 {zf:.3f} m；' + '；'.join(f'像元顶{n}：{k}' for n, k in out))


# ============================================================================ 8：注入错误
def test_injected_relay_delay():
    from interval_check import cut_points, with_ground  # noqa: F401
    P = plan()
    wins = list(P['wins'])
    # 取一架中继：推迟它的建链完成 30 s；找依赖它的运输架次段
    C0 = Cands(wins, P['names'])
    hit = None
    for i, w in enumerate(wins):
        for p in P['ph']:
            t0, t1 = max(p.t0, w.ready), min(p.t1, w.ready + 30.0)
            if t1 - t0 < 1.0:
                continue
            ts = np.linspace(t0, t1, 50)
            others = [k for k in C0.C if k != w.rid]
            ok_other = np.array([max(C0.exact(k, p, t) for k in others) for t in ts])
            if np.any(ok_other < 0):
                hit = (i, w, p, t0, t1)
                break
        if hit:
            break
    assert hit, '找不到依赖中继建链的运输段'
    i, w, p, t0, t1 = hit
    wins2 = wins[:i] + [replace(w, ready=w.ready + 30.0)] + wins[i + 1:]
    C = Cands(wins2, P['names'])
    keys = [k for k in C.C if k != w.rid]          # 推迟段内该中继不在服务期
    lv = refine(C, keys, p, t0, t1, 1e-3)
    ncex = sum(1 for x in lv if x[2] == 'cex')
    lv2 = refine(C, [w.rid], p, t0, t1, 1e-3)      # 第二层：若记录仍写该中继
    print(f'  8. 注入：{C.names[w.rid]}（{w.rid}）建链推迟 30 s；{p.sid} {p.stage} [{t0:.1f}, {t1:.1f}] s：'
          f'第一层反例叶 {ncex}；第二层（记该中继）已证叶 {sum(1 for x in lv2 if x[2] == "ok")}、'
          f'反例叶 {sum(1 for x in lv2 if x[2] == "cex")}')
    assert ncex > 0
    assert all(x[2] != 'ok' for x in lv2)


if __name__ == '__main__':
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
            except AssertionError as e:
                fails += 1
                print(f'  ✗ {name}: {e}')
    print('全部通过' if fails == 0 else f'{fails} 项失败')
    sys.exit(1 if fails else 0)
