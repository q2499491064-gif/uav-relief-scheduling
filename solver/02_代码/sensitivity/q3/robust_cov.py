# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""余量 m dB 下的中继候选覆盖重算（复用 q3.coverage 的 legs_set / need_points / candidates 逻辑）。

    python robust_cov.py <m> [--step 8] [--cruise-every 3] [--vert-every 2]
输出 03_结果/sensitivity/q3/robust/cov/cov_m{m}_s{step}.npz（键同 03_结果/q3/relay_cov.npz，另加 bm 回传余量、E_fly、m、step）。
全部链路门限统一收紧 m dB：需求点 = 直连（L_TG−m）不可用的点；候选站 = 回传（L_RG−m）可用；覆盖 = 接入（L_TR−m）可用。
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robust_common as rc  # noqa: E402

from common import comm  # noqa: E402
from common import scenario as sc  # noqa: E402
from common.relay import relay_path  # noqa: E402
from q3 import coverage as qcov  # noqa: E402


def cov_path(m, step):
    return rc.COV_DIR / f'cov_m{m:g}_s{step}.npz'


def compute(m, step=8, cruise_every=3, vert_every=2, out=None):
    rc.set_margin(m)
    rc.selfcheck()
    t0 = time.time()
    legs = qcov.legs_set()
    pts = qcov.need_points(legs, cruise_every, vert_every)
    C = qcov.candidates(step)
    n = len(pts['P'])
    direct = np.concatenate([comm.leg_direct(*legs[li])[[i]] for li, i in zip(pts['leg'], pts['idx'])])
    print(f'm={m}: 航段 {len(legs)}，采样点 {n}（直连不可用 {int((~direct).sum())}），回传可用候选 {len(C)}（step={step}），'
          f'准备 {time.time() - t0:.1f}s', flush=True)
    Lb, bb, Db = comm.path_loss_many(C[:, :3], np.asarray(sc.G01, float)[None, :])
    bm = rc.BASE[2] - Lb                                   # 相对原始门限 126 dB 的回传余量
    assert (bm >= m - 1e-9).all()
    E_fly = np.array([relay_path(float(c[0]), float(c[1]), float(c[3])).E_fly for c in C])
    t1 = time.time()
    bits = comm.link_bits(C[:, :3], pts['P'], comm.L_TR)
    print(f'   覆盖矩阵 {bits.shape}（L_TR={comm.L_TR}）用时 {time.time() - t1:.1f}s', flush=True)
    out = Path(out) if out else cov_path(m, step)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, bits=bits, cand=C, P=pts['P'], leg=pts['leg'], idx=pts['idx'], phase=pts['phase'],
                        u=pts['u'], direct=direct, legs=np.array(['-'.join(x) for x in legs]), bm=bm, E_fly=E_fly,
                        m=np.float64(m), step=np.int64(step), L=np.array([comm.L_TG, comm.L_TR, comm.L_RG]))
    print(f'   保存 {out}，总用时 {time.time() - t0:.1f}s', flush=True)
    return out


def load(m, step):
    z = np.load(cov_path(m, step))
    return {k: z[k] for k in z.files}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('m', type=float, nargs='+')
    ap.add_argument('--step', type=int, default=8)
    ap.add_argument('--cruise-every', type=int, default=3)
    ap.add_argument('--vert-every', type=int, default=2)
    a = ap.parse_args()
    for m in a.m:
        compute(m, a.step, a.cruise_every, a.vert_every)
