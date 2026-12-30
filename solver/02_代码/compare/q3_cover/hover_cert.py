# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""最少站数的交接悬停点证明：只用任何路线都必须保障的交接悬停点。

交接悬停点（服务区上方 30 m）是每个方案都必经的位置，与路线选择无关；直连不可用的悬停点必须由某个中继站接入。
(1) 名义门限：S003、S004、S010 三个服务区的交接悬停点逐对检查是否存在一个站位能同时接入两点。
    站位取两点视距接入圆（半径 = 接入门限下的最大视距距离）的交集内，DEM 每个像元的中心，离地 50～300 m 每 10 m 一档，
    且须回传可用。三对都不存在这样的站位时，三点需要三个不同的站，故至少需要 3 个站。
    另在选址模型的候选网格（每 4 个像元、离地 50～300 m 每 50 m）上，检查任意两站能否接入全部需中继的交接悬停点。
(2) 三条门限统一收紧 2.75 dB：在同一候选网格上检查任意三站能否接入全部需中继的交接悬停点。
判定与选址、调度所用的链路计算完全相同（公共计算模块 comm）。

输出：03_结果/compare/q3_cover/hover_cert.json（除"生成时间"外逐字节可复现；"键"为论文用的显示值）。

    python hover_cert.py
"""
import hashlib
import itertools
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]            # 02_代码 的上一级
sys.path.insert(0, str(ROOT / '02_代码'))
from common import comm, paths  # noqa: E402
from common import scenario as sc  # noqa: E402
from q3.coverage import candidates  # noqa: E402

BASE_L = (float(comm.L_TG), float(comm.L_TR), float(comm.L_RG))


def set_margin(m):
    """三条门限（直连、接入、回传）统一收紧 m dB，并清空依赖门限的缓存。"""
    comm.L_TG, comm.L_TR, comm.L_RG = (x - float(m) for x in BASE_L)
    comm.leg_direct.cache_clear()

OUT = ROOT / '03_结果' / 'compare' / 'q3_cover' / 'hover_cert.json'
TRIO = ('S003', 'S004', 'S010')
AGL = np.arange(50.0, 300.0 + 1e-9, 10.0)
M_TIGHT = 2.75
M_PER_DEG_LAT = 110574.0


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def hover_need():
    """需中继的交接悬停点（直连不可用）：[(服务区, (lon, lat, z))]。"""
    P = np.array([comm.hover_pos(s) for s in sc.SITES], float)
    ok = comm.direct_ok_many(P)
    return [(s, tuple(P[i])) for i, s in enumerate(sc.SITES) if not ok[i]]


def pair_check(a, b):
    """两悬停点视距接入圆交集内的逐像元 × 逐 10 m 站位，统计能同时接入两点的站位数。"""
    pa, pb = np.array(comm.hover_pos(a), float), np.array(comm.hover_pos(b), float)
    R0 = comm.max_range(comm.L_TR, False)
    mlon = 111320.0 * np.cos(np.radians((pa[1] + pb[1]) / 2))
    x0, y0 = sc.DEM.xy(min(pa[0], pb[0]) - R0 / mlon, max(pa[1], pb[1]) + R0 / M_PER_DEG_LAT)
    x1, y1 = sc.DEM.xy(max(pa[0], pb[0]) + R0 / mlon, min(pa[1], pb[1]) - R0 / M_PER_DEG_LAT)
    RR, CC = np.meshgrid(np.arange(max(0, int(y0)), min(sc.DEM.nr, int(y1) + 1)),
                         np.arange(max(0, int(x0)), min(sc.DEM.nc, int(x1) + 1)), indexing='ij')
    lon, lat = sc.DEM.center(RR.ravel(), CC.ravel())
    zg = sc.DEM.z[RR.ravel(), CC.ravel()]
    keep = ((np.hypot((lon - pa[0]) * mlon, (lat - pa[1]) * M_PER_DEG_LAT) <= R0)
            & (np.hypot((lon - pb[0]) * mlon, (lat - pb[1]) * M_PER_DEG_LAT) <= R0))
    lon, lat, zg = lon[keep], lat[keep], zg[keep]
    n = dict(站位数=0, 回传可用=0, 同时接入两点=0, 接入前一点=0, 接入后一点=0)
    for h in AGL:
        C = np.stack([lon, lat, zg + h], 1)
        n['站位数'] += len(C)
        C = C[comm.backhaul_ok_many(C)]
        n['回传可用'] += len(C)
        if len(C):
            A = comm.bits_to_bool(comm.link_bits(C, np.stack([pa, pb]), comm.L_TR), 2)
            n['同时接入两点'] += int((A[:, 0] & A[:, 1]).sum())
            n['接入前一点'] += int(A[:, 0].sum())
            n['接入后一点'] += int(A[:, 1].sum())
    return OrderedDict([('像元数', int(keep.sum())), ('高度档数', len(AGL))] + list(n.items()))


def min_stations(k_max):
    """在选址候选网格上求覆盖全部需中继交接悬停点的最少站数（≤ k_max 时逐一枚举覆盖模式）。"""
    need = hover_need()
    C = candidates(step=4)
    A = comm.bits_to_bool(comm.link_bits(C[:, :3], np.array([p for _, p in need]), comm.L_TR), len(need))
    rows = np.unique(A, axis=0)
    rows = rows[rows.any(1)]
    for k in range(1, k_max + 1):
        if any(np.logical_or.reduce(rows[list(c)], axis=0).all() for c in itertools.combinations(range(len(rows)), k)):
            return len(need), [s for s, _ in need], len(C), len(rows), k
    return len(need), [s for s, _ in need], len(C), len(rows), None


res = OrderedDict()
res['说明'] = ('交接悬停点（服务区上方 30 m）是任何方案都必经的位置；直连不可用的悬停点必须由中继站接入。'
             '逐对检查：两点视距接入圆交集内，DEM 每个像元中心、离地 50～300 m 每 10 m 一档、回传可用的站位中，能否有一个同时接入两点。'
             '候选网格检查：选址模型的候选网格（每 4 个像元、离地 50～300 m 每 50 m、回传可用）上枚举站的组合。')
res['生成时间'] = time.strftime('%Y-%m-%d %H:%M:%S')
res['输入SHA256'] = OrderedDict([(p.name, sha256(p)) for p in (paths.XLSX_NODES, paths.XLSX_LINK, paths.DEM_MAT)])
pairs = OrderedDict((f'{a}-{b}', pair_check(a, b)) for a, b in itertools.combinations(TRIO, 2))
n12, sites12, nc0, np0, k0 = min_stations(3)
res['名义门限'] = OrderedDict(接入最大视距距离_m=round(comm.max_range(comm.L_TR, False), 1), 逐对检查=pairs,
                          需中继的交接悬停点数=n12, 需中继的服务区=sites12, 候选站数=nc0, 覆盖模式数=np0, 最少站数=k0)
set_margin(M_TIGHT)
n14, sites14, nc1, np1, k1 = min_stations(3)
set_margin(0.0)
res['收紧2.75dB'] = OrderedDict(门限收紧_dB=M_TIGHT, 需中继的交接悬停点数=n14, 需中继的服务区=sites14, 候选站数=nc1,
                              覆盖模式数=np1, 三站内可覆盖=k1 is not None, 最少站数下界=(k1 if k1 is not None else 4))
both = sum(v['同时接入两点'] for v in pairs.values())
res['键'] = OrderedDict([
    ('q3.cert.trio', '、'.join(TRIO)),
    ('q3.cert.both', str(both)),
    ('q3.cert.npos', '～'.join(f'{x:,}'.replace(',', '') for x in (min(v['站位数'] for v in pairs.values()),
                                                                    max(v['站位数'] for v in pairs.values())))),
    ('q3.cert.range_m', f"{res['名义门限']['接入最大视距距离_m']:.0f}"),
    ('q3.cert.nhover', str(n12)),
    ('q3.cert.kmin', str(k0)),
    ('q3.cert.m275.nhover', str(n14)),
    ('q3.cert.m275.kmin', str(res['收紧2.75dB']['最少站数下界'])),
])
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
for k, v in res['键'].items():
    print(k, '=', v)
