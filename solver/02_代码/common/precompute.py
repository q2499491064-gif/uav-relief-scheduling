# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""公共预计算 → 03_结果/common/

    python -m common.precompute          （在 02_代码 下运行）

输出：
- legs.csv                  240 条有向航段几何量 + 各机型分段时间、能耗系数
- direct_link_legs.npz      各航段航迹采样点（≤10 m / 垂直 ≤5 m）及直连可用性、路径损耗、遮挡
- direct_link_summary.csv   各航段直连可用比例、需中继的巡航区间、终点悬停直连
- site_hover_link.csv       各服务区交接悬停点与 G01 的链路（距离、遮挡、损耗、是否直连）
- g01_horizon.csv           G01 地平线：每 0.5° 方位的地形最大仰角及其距离
- direct_cover_grid.npz/.csv  研究区网格（3 像元≈90 m）在不同高度层的直连可用性
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import comm, paths  # noqa: E402
from common import scenario as sc  # noqa: E402
from common.energy import climb_coef, leg_energy, leg_phase_times  # noqa: E402
from common.geo import hdist_arr, leg_geom  # noqa: E402

OUT = paths.RES_COMMON
NODES = ['O01'] + sc.SITES


def _csv(name, header, rows):
    with open(OUT / name, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def legs_csv():
    hdr = ['起点', '终点', '水平距离d_m', '航段最高DEM_m', '巡航海拔H_m', '起点作业高度_m', '终点作业高度_m',
           '爬升h+_m', '下降h-_m', '经过像元数']
    for g in 'ABC':
        hdr += [f'{g}_爬升s', f'{g}_巡航s', f'{g}_下降s', f'{g}_航段时间s', f'{g}_空载能耗kWh', f'{g}_满载能耗kWh',
                f'{g}_爬升系数kWh每kg']
    rows = []
    for a in NODES:
        for b in NODES:
            if a == b:
                continue
            L = leg_geom(a, b)
            r = [a, b, round(L.d, 3), round(L.maxdem, 3), round(L.H, 3), L.z_a, L.z_b, round(L.h_up, 3),
                 round(L.h_dn, 3), L.n_cells]
            for g in 'ABC':
                tu, tc, td = leg_phase_times(g, a, b)
                r += [round(tu, 3), round(tc, 3), round(td, 3), round(tu + tc + td, 3),
                      round(leg_energy(g, a, b, 0.0), 6), round(leg_energy(g, a, b, sc.TYPES[g].Q), 6),
                      f'{climb_coef(g, a, b):.8f}']
            rows.append(r)
    _csv('legs.csv', hdr, rows)
    return len(rows)


def _intervals(mask, u):
    """bool 掩码为 True 的连续段 -> [(u_start, u_end)]（按采样点）。"""
    out = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((float(u[i]), float(u[j])))
            i = j + 1
        else:
            i += 1
    return out


def direct_legs():
    keys, off = [], [0]
    cols = {k: [] for k in ('phase', 'u', 'lon', 'lat', 'alt', 'ok', 'L', 'b')}
    summ = []
    for a in NODES:
        for b in NODES:
            if a == b:
                continue
            tr = comm.leg_track(a, b)
            ok = comm.leg_direct(a, b)
            Lp, bl, _ = comm.path_loss_many(tr.P, np.asarray(sc.G01)[None, :])
            assert np.array_equal(ok, Lp <= comm.L_TG)
            keys.append(f'{a}-{b}')
            off.append(off[-1] + len(tr.u))
            for k, v in (('phase', tr.phase), ('u', tr.u), ('lon', tr.lon), ('lat', tr.lat), ('alt', tr.alt),
                         ('ok', ok), ('L', Lp), ('b', bl)):
                cols[k].append(np.asarray(v))
            fr = [ok[tr.phase == ph].mean() for ph in range(3)]
            cr = tr.phase == 1
            bad = _intervals(~ok[cr], tr.u[cr])
            summ.append([a, b, len(tr.u), round(ok.mean(), 4), round(fr[0], 4), round(fr[1], 4), round(fr[2], 4),
                         int(ok[-1]), len(bad), ';'.join(f'{x:.0f}-{y:.0f}' for x, y in bad),
                         round(sum(y - x for x, y in bad), 1)])
    np.savez_compressed(OUT / 'direct_link_legs.npz', keys=np.array(keys), offsets=np.array(off),
                        **{k: np.concatenate(v) for k, v in cols.items()})
    _csv('direct_link_summary.csv',
         ['起点', '终点', '采样点数', '直连可用比例', '爬升段直连比例', '巡航段直连比例', '下降段直连比例',
          '终点悬停直连', '巡航不可用段数', '巡航不可用区间_距起点m', '巡航不可用总长m'], summ)
    return len(keys), off[-1]


def site_hover():
    rows = []
    for s in sc.SITES:
        p = comm.hover_pos(s)
        L, b, D = comm.path_loss(p, sc.G01)
        rows.append([s, p[0], p[1], p[2], round(D, 1), b, round(L, 2), int(L <= comm.L_TG)])
    _csv('site_hover_link.csv', ['服务区', '经度', '纬度', '悬停海拔_m', '至G01三维距离_m', '遮挡b', '路径损耗dB',
                                 '直连可用'], rows)
    return sum(r[-1] for r in rows)


def g01_horizon(step_deg=0.5, ds=5.0, rmax=20000.0):
    """G01 地平线：沿方位射线每 ds 米取所在像元高程，求最大仰角（不计地球曲率，与视线遮挡判定一致）。"""
    lon0, lat0, z0 = sc.G01
    phim = math.radians(lat0)
    s = math.sin(phim)
    w = 1 - 0.00669437999014 * s * s
    M = 6378137.0 * (1 - 0.00669437999014) / w ** 1.5
    N = 6378137.0 / math.sqrt(w)
    rows = []
    r = np.arange(ds, rmax + ds, ds)
    for az in np.arange(0, 360, step_deg):
        e, n = r * math.sin(math.radians(az)), r * math.cos(math.radians(az))
        lon = lon0 + np.degrees(e / (N * math.cos(phim)))
        lat = lat0 + np.degrees(n / M)
        x, y = sc.DEM.xy(lon, lat)
        c, rr = np.floor(x).astype(int), np.floor(y).astype(int)
        inside = (rr >= 0) & (rr < sc.DEM.nr) & (c >= 0) & (c < sc.DEM.nc)
        zz = sc.DEM.z[rr[inside], c[inside]]
        dd = hdist_arr(lon0, lat0, lon[inside], lat[inside])
        ang = np.degrees(np.arctan2(zz - z0, dd))
        k = int(np.argmax(ang))
        rows.append([float(az), round(float(ang[k]), 4), round(float(dd[k]), 1), round(float(zz[k]), 1)])
    _csv('g01_horizon.csv', ['方位角deg(北=0顺时针)', '地平线仰角deg', '仰角最大点距离m', '该点地面海拔m'], rows)
    return rows


def cover_grid(step=3):
    """研究区网格直连覆盖：层 = 离地 30/100/200 m 与海拔 400/500/600 m（低于地面+10 m 的点记为无效）。"""
    lons = np.array([n.lon for n in sc.NODES.values()])
    lats = np.array([n.lat for n in sc.NODES.values()])
    x0, y0 = sc.DEM.xy(lons.min() - 0.03, lats.max() + 0.03)
    x1, y1 = sc.DEM.xy(lons.max() + 0.03, lats.min() - 0.03)
    rows = np.arange(int(y0), int(y1) + 1, step)
    cols = np.arange(int(x0), int(x1) + 1, step)
    RR, CC = np.meshgrid(rows, cols, indexing='ij')
    lon, lat = sc.DEM.center(RR, CC)
    zg = sc.DEM.z[RR, CC]
    layers = {'AGL30': zg + 30, 'AGL100': zg + 100, 'AGL200': zg + 200,
              'ALT400': np.full_like(zg, 400.0), 'ALT500': np.full_like(zg, 500.0), 'ALT600': np.full_like(zg, 600.0)}
    res = {}
    for k, z in layers.items():
        P = np.stack([lon.ravel(), lat.ravel(), z.ravel()], 1)
        ok = comm.direct_ok_many(P).reshape(lon.shape).astype(np.int8)
        ok[z < zg + 10] = -1
        res[k] = ok
    np.savez_compressed(OUT / 'direct_cover_grid.npz', lon=lon, lat=lat, ground=zg, rows=RR, cols=CC, **res)
    with open(OUT / 'direct_cover_grid.csv', 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['经度', '纬度', '地面DEM_m'] + [f'直连_{k}' for k in layers])
        for i in range(lon.size):
            wr.writerow([f'{lon.flat[i]:.6f}', f'{lat.flat[i]:.6f}', round(float(zg.flat[i]), 1)] +
                        [int(res[k].flat[i]) for k in layers])
    return lon.shape, {k: float((v == 1).sum() / (v >= 0).sum()) for k, v in res.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print('legs.csv 行数', legs_csv(), f'{time.time() - t0:.1f}s')
    print('direct_link_legs 航段/采样点', direct_legs(), f'{time.time() - t0:.1f}s')
    print('服务区悬停点可直连个数', site_hover())
    hz = g01_horizon()
    print('G01 地平线仰角范围 %.2f~%.2f deg' % (min(r[1] for r in hz), max(r[1] for r in hz)), f'{time.time() - t0:.1f}s')
    print('直连覆盖网格', cover_grid(), f'{time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
