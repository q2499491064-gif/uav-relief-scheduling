# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 中继候选覆盖预计算 → 03_结果/q3/relay_cov.npz

需求点：选定航段（O01↔S 全部 + 距离 ≤ SS_MAX 的服务区间航段）上直连不可用的航迹采样点
        （巡航每 `cruise_every` 个 10 m 采样取 1 个，垂直每 `vert_every` 个 5 m 采样取 1 个；各段端点必取）。
候选站：研究区网格（step 像元）× 离地高度 AGLS，先筛"回传 G01 可用"。
覆盖：候选站 × 需求点的接入链路可用性（位压缩），判定与 common.comm.link_ok 完全一致。

    python -m q3.coverage [--step 4] [--cruise-every 3] [--vert-every 2]
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import comm, paths  # noqa: E402
from common import scenario as sc  # noqa: E402
from common.geo import leg_geom  # noqa: E402

OUT = paths.RESULTS / 'q3'
AGLS = (50.0, 100.0, 150.0, 200.0, 250.0, 300.0)
SS_MAX = 6000.0


def legs_set(ss_max=SS_MAX):
    nodes = ['O01'] + sc.SITES
    out = []
    for a in nodes:
        for b in nodes:
            if a == b:
                continue
            if a != 'O01' and b != 'O01' and leg_geom(a, b).d > ss_max:
                continue
            out.append((a, b))
    return out


def need_points(legs, cruise_every=3, vert_every=2):
    """返回 dict：P (n,3)、leg (n,) 航段下标、idx (n,) 该航段采样下标、phase、u。"""
    P, L, I, PH, U = [], [], [], [], []
    for li, (a, b) in enumerate(legs):
        tr = comm.leg_track(a, b)
        ok = comm.leg_direct(a, b)
        n = len(tr.u)
        keep = np.zeros(n, bool)
        for ph, every in ((0, vert_every), (1, cruise_every), (2, vert_every)):
            ids = np.nonzero(tr.phase == ph)[0]
            if len(ids):
                keep[ids[::every]] = True
                keep[ids[0]] = keep[ids[-1]] = True
        # 需求点 = 直连不可用（抽稀）；另加直连状态切换处两侧的采样点（切换处的配对判定需要）
        bad = ~ok
        edge = np.zeros(n, bool)
        chg = np.nonzero(bad[1:] != bad[:-1])[0]
        edge[chg] = True
        edge[chg + 1] = True
        sel = np.nonzero((bad & keep) | edge)[0]
        if len(sel) == 0:
            continue
        P.append(tr.P[sel]); L.append(np.full(len(sel), li)); I.append(sel)
        PH.append(tr.phase[sel]); U.append(tr.u[sel])
    return dict(P=np.concatenate(P), leg=np.concatenate(L), idx=np.concatenate(I), phase=np.concatenate(PH),
                u=np.concatenate(U))


def candidates(step=4, margin=0.02, agls=AGLS):
    lons = np.array([n.lon for n in sc.NODES.values()])
    lats = np.array([n.lat for n in sc.NODES.values()])
    x0, y0 = sc.DEM.xy(lons.min() - margin, lats.max() + margin)
    x1, y1 = sc.DEM.xy(lons.max() + margin, lats.min() - margin)
    rows = np.arange(max(0, int(y0)), min(sc.DEM.nr, int(y1) + 1), step)
    cols = np.arange(max(0, int(x0)), min(sc.DEM.nc, int(x1) + 1), step)
    RR, CC = np.meshgrid(rows, cols, indexing='ij')
    RR, CC = RR.ravel(), CC.ravel()
    lon, lat = sc.DEM.center(RR, CC)
    zg = sc.DEM.z[RR, CC]
    out = []
    for h in agls:
        C = np.stack([lon, lat, zg + h], 1)
        ok = comm.backhaul_ok_many(C)
        out.append(np.column_stack([C[ok], np.full(ok.sum(), h), zg[ok], RR[ok], CC[ok]]))
    return np.concatenate(out)          # [lon, lat, z_h, agl, z_ground, r, c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=int, default=4)
    ap.add_argument('--cruise-every', type=int, default=3)
    ap.add_argument('--vert-every', type=int, default=2)
    ap.add_argument('--out', default=str(OUT / 'relay_cov.npz'))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    legs = legs_set()
    pts = need_points(legs, a.cruise_every, a.vert_every)
    C = candidates(a.step)
    print(f'航段 {len(legs)}，需求点 {len(pts["P"])}，回传可用候选 {len(C)}，准备用时 {time.time() - t0:.1f}s', flush=True)
    bits = comm.link_bits(C[:, :3], pts['P'], comm.L_TR)
    print(f'覆盖矩阵 {bits.shape} 用时 {time.time() - t0:.1f}s', flush=True)
    direct = np.concatenate([comm.leg_direct(*legs[li])[[i]] for li, i in zip(pts['leg'], pts['idx'])])
    np.savez_compressed(a.out, bits=bits, cand=C, P=pts['P'], leg=pts['leg'], idx=pts['idx'], phase=pts['phase'],
                        u=pts['u'], direct=direct, legs=np.array(['-'.join(x) for x in legs]))
    cnt = np.unpackbits(bits.view(np.uint8), axis=1, bitorder='little')[:, :len(pts['P'])].sum(1)
    need = ~direct
    print(f'保存 {a.out}；单站最多覆盖点数 {cnt.max()}，需求点（直连不可用）{need.sum()}，总用时 {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
