# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 方案的"微缝隙"扫描（独立实现）

常规判定沿航迹 ≤10 m 采样、相邻两点都可用即认为其间可用；小于采样间距的擦边遮挡可能被漏检。
本脚本把时间分辨率提高到 dt（默认 0.1 s，约 1.5 m 航迹），视线采样步长提高到 0.1 像元，
对每个时刻检查直连与全部在服务期中继的可用性，列出"无任何保障者"的时间段。
用法：python link_microgap.py [结果目录] [dt] [视线步长(像元)]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, io, csv, math, json, contextlib, time
from collections import defaultdict
import numpy as np

from pathlib import Path
_R = Path(__file__).resolve().parents[3]  # 项目根（相对路径）
sys.path.insert(0, str(next((p for p in (_R / '独立核验' / 'probe', _R / '00_总控' / 'probe') if p.is_dir()),
                            _R / '00_总控' / 'probe')))   # 独立核验原型：提交包布局或开发布局
with contextlib.redirect_stdout(io.StringIO()):
    import probe_common as P
    from probe_comm import G01, L_TG, L_TR, L_RG

SRC = sys.argv[1] if len(sys.argv) > 1 else str(_R / '03_结果' / 'q3')
DT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
STEP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1


def _rel(p):
    """写进结果文件的路径记录：在项目根之下时写相对项目根的路径（正斜杠），不写本机绝对路径。"""
    try:
        return Path(p).resolve().relative_to(_R).as_posix()
    except ValueError:
        return str(p)

FS0 = 32.45 + 20 * math.log10(2400)
lo0, la0, z0 = P.NODES['O01']


def enu(lon, lat):
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    phim = 0.5 * (lat + la0); s = np.sin(np.radians(phim)); w = 1 - P.E2 * s * s
    M = P.A_WGS * (1 - P.E2) / w ** 1.5; N = P.A_WGS / np.sqrt(w)
    return np.radians(lon - lo0) * N * np.cos(np.radians(phim)), np.radians(lat - la0) * M


def ok_many(A, B, Lmax, step=STEP):
    B = np.broadcast_to(np.asarray(B, float), A.shape)
    e1, n1 = enu(A[:, 0], A[:, 1]); e2, n2 = enu(B[:, 0], B[:, 1])
    D = np.sqrt((e1 - e2) ** 2 + (n1 - n2) ** 2 + (A[:, 2] - B[:, 2]) ** 2) / 1000.0
    Lf = FS0 + 20 * np.log10(np.maximum(D, 1e-3))
    ok = Lf + 10 <= Lmax                      # 即使遮挡也可用
    cand = (~ok) & (Lf <= Lmax)               # 取决于是否遮挡
    idx = np.nonzero(cand)[0]
    x0 = (A[:, 0] - P.LON0) / P.PIX; y0 = (P.LAT0 - A[:, 1]) / P.PIX
    x1 = (B[:, 0] - P.LON0) / P.PIX; y1 = (P.LAT0 - B[:, 1]) / P.PIX
    for i0 in range(0, len(idx), 1500):
        ii = idx[i0:i0 + 1500]
        L = np.hypot(x1[ii] - x0[ii], y1[ii] - y0[ii]); K = int(np.ceil(L.max() / step)) + 2
        t = np.linspace(0, 1, K)[None, :]
        xs = x0[ii, None] + (x1 - x0)[ii, None] * t; ys = y0[ii, None] + (y1 - y0)[ii, None] * t
        zs = A[ii, 2][:, None] + (B[ii, 2] - A[ii, 2])[:, None] * t
        r = np.clip(np.floor(ys).astype(int), 0, P.NR - 1); c = np.clip(np.floor(xs).astype(int), 0, P.NC - 1)
        ok[ii] = ~(zs < P.DEM[r, c]).any(1)
    return ok


S = list(csv.DictReader(open(os.path.join(SRC, 'sorties.csv'), encoding='utf-8-sig')))
R = list(csv.DictReader(open(os.path.join(SRC, 'relay_sorties.csv'), encoding='utf-8-sig')))
BX = {b['id']: b for b in P.BOXES}
relays = []
for r in R:
    p = (float(r['悬停经度（°）']), float(r['悬停纬度（°）']), float(r['悬停海拔（m）']))
    bh = ok_many(np.array([p]), G01, L_RG)[0]
    relays.append(dict(id=r['中继架次编号'], p=p, a=float(r['建链完成时刻（s）']), e=float(r['服务结束时刻（s）']), bh=bh,
                       st=r.get('站名', '')))

t0 = time.time()
rows = []
for r in S:
    g = r['机型编号']; T = P.TYPES[g]
    route = r['访问服务区顺序'].split('-')
    boxes = [x.strip() for x in r['货箱编号列表'].split(',') if x.strip()]
    nstop = defaultdict(int)
    for b in boxes: nstop[BX[b]['s']] += 1
    t = float(r['开始时刻（s）']) + T['prep'] + T['load'] * len(boxes)
    for a, bnode in zip(route[:-1], route[1:]):
        la_, lb_ = P.NODES[a], P.NODES[bnode]
        d_, H, hu, hd, tt, e = P.leg(g, a, bnode, 0)
        za = la_[2] + (0 if a == 'O01' else 30); zb = lb_[2] + (0 if bnode == 'O01' else 30)
        t1 = t + hu / T['vu']; t2 = t1 + d_ / T['vc']; t3 = t2 + hd / T['vd']
        seg = f'{a}-{bnode}'
        for tau in np.arange(t, t1, DT): rows.append((r['架次编号'], tau, la_[0], la_[1], za + (tau - t) * T['vu'], seg + '爬升'))
        for tau in np.arange(t1, t2, DT):
            f = (tau - t1) / (t2 - t1)
            rows.append((r['架次编号'], tau, la_[0] + (lb_[0] - la_[0]) * f, la_[1] + (lb_[1] - la_[1]) * f, H, seg + '巡航'))
        for tau in np.arange(t2, t3, DT): rows.append((r['架次编号'], tau, lb_[0], lb_[1], H - (tau - t2) * T['vd'], seg + '下降'))
        t = t3
        if bnode != 'O01':
            th = t + T['hb'] + T['hk'] * nstop[bnode]
            rows.append((r['架次编号'], t, lb_[0], lb_[1], zb, bnode + '交接'))   # 悬停静止，一个点即可代表
            rows.append((r['架次编号'], th, lb_[0], lb_[1], zb, bnode + '交接'))
            t = th
sid = np.array([x[0] for x in rows]); tt = np.array([x[1] for x in rows]); ph = np.array([x[5] for x in rows])
A = np.array([[x[2], x[3], x[4]] for x in rows])
ok = ok_many(A, G01, L_TG)
for rl in relays:
    if not rl['bh']: continue
    m = (~ok) & (tt >= rl['a'] - 1e-6) & (tt <= rl['e'] + 1e-6)
    if m.any():
        ok[m] = ok_many(A[m], rl['p'], L_TR)
print(f'采样点 {len(A)}（dt={DT}s，视线步长 {STEP} 像元），用时 {time.time() - t0:.1f}s')
# 连续无保障区段
gaps = []
order = np.lexsort((tt, sid))
prev = None
for i in order:
    if not ok[i]:
        if prev is not None and sid[prev] == sid[i] and not ok[prev] and tt[i] - tt[prev] <= DT * 1.5:
            gaps[-1][2] = tt[i]; gaps[-1][4] += 1
        else:
            gaps.append([sid[i], tt[i], tt[i], ph[i], 1])
    prev = i
tot = sum(g[4] for g in gaps) * DT
print(f'无保障采样点 {int((~ok).sum())}，约 {tot:.1f} s；区段数 {len(gaps)}')
for g in sorted(gaps, key=lambda x: -x[4])[:30]:
    print(f'   {g[0]}  {g[1]:.1f}–{g[2]:.1f} s  ≈{g[4] * DT:.1f} s  {g[3]}')
# 主方案目录的结果写到 03_结果/sensitivity/q3/；其他目录写回该目录自身，避免互相覆盖
_main = os.path.normcase(os.path.abspath(str(_R / '03_结果' / 'q3')))
out = (os.path.join(str(_R / '03_结果' / 'sensitivity' / 'q3'), 'microgap.json')
       if os.path.normcase(os.path.abspath(SRC)) == _main else os.path.join(SRC, 'microgap.json'))
os.makedirs(os.path.dirname(out), exist_ok=True)   # 全新的程序包里 03_结果/sensitivity/q3/ 还不存在
json.dump(dict(结果目录=_rel(SRC), dt=DT, 视线步长_像元=STEP, 采样点=int(len(A)), 无保障秒数约=round(tot, 2),
               区段=[dict(架次=g[0], 起=round(g[1], 2), 止=round(g[2], 2), 时长约=round(g[4] * DT, 2), 阶段=g[3]) for g in gaps]),
          open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('写出', out)
