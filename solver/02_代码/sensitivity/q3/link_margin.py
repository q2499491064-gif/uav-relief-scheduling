# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 方案的通信鲁棒性检验（独立实现，不调用 common 模块）

对给定 Q3 结果目录（sorties.csv + relay_sorties.csv），逐秒重建运输机三维轨迹，计算每一秒的"最优保障余量"：
    余量 = max( 直连余量 L_TG − L_path(T,G01),
               max_{在服务期的中继 r} min( L_TR − L_path(T,r),  L_RG − L_path(r,G01) ) )
其中 L_path = 100.05 + 20 lg D_km + L_obs·b，b 为地形遮挡指示（DEM 平顶柱体、视线逐 0.25 像元采样）。
方案在"全部链路阈值统一收紧 m dB"下仍无中断 ⇔ 每一秒余量 ≥ m。据此给出：
    1) 余量曲线：m → 中断秒数、受影响架次数；
    2) 遮挡附加损耗 L_obs ∈ {0,…,20} dB → 中断秒数（中继窗口与时刻表保持不变）；
    3) 去掉全部中继时的中断秒数（中继的必要性）；
    4) 每架中继每秒同时服务的运输机数量（中继容量需求）；
    5) 中继容量上限 c = 1…6 时的最少中断秒次（每秒最大 b-匹配，保障者可切换，时刻表不变）；
    6) margin_low.json：低于 12 dB（与余量曲线同范围）的逐秒最优余量原值（升序），供 0.05 dB 这类细门限与曲线交点的精确计数。
用法：python link_margin.py [结果目录] [输出目录]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, io, csv, json, math, contextlib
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
OUT = sys.argv[2] if len(sys.argv) > 2 else str(_R / '03_结果' / 'sensitivity' / 'q3')


def _rel(p):
    """写进结果文件的路径记录：在项目根之下时写相对项目根的路径（正斜杠），不写本机绝对路径。"""
    try:
        return Path(p).resolve().relative_to(_R).as_posix()
    except ValueError:
        return str(p)

os.makedirs(OUT, exist_ok=True)
FS0 = 32.45 + 20 * math.log10(2400)
LOBS0 = 10.0
lo0, la0, z0 = P.NODES['O01']


def enu(lon, lat):
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    phim = 0.5 * (lat + la0); s = np.sin(np.radians(phim)); w = 1 - P.E2 * s * s
    M = P.A_WGS * (1 - P.E2) / w ** 1.5; N = P.A_WGS / np.sqrt(w)
    return np.radians(lon - lo0) * N * np.cos(np.radians(phim)), np.radians(lat - la0) * M


def blocked(A, B, step=0.25):
    """A、B：(n,3) 经度、纬度、海拔；逐 0.25 像元采样视线，任一采样点低于所在像元 DEM 即遮挡。"""
    x0 = (A[:, 0] - P.LON0) / P.PIX; y0 = (P.LAT0 - A[:, 1]) / P.PIX
    x1 = (B[:, 0] - P.LON0) / P.PIX; y1 = (P.LAT0 - B[:, 1]) / P.PIX
    out = np.zeros(len(A), bool)
    for i0 in range(0, len(A), 2000):
        sl = slice(i0, i0 + 2000)
        L = np.hypot(x1[sl] - x0[sl], y1[sl] - y0[sl]); K = int(np.ceil(L.max() / step)) + 2
        t = np.linspace(0, 1, K)[None, :]
        xs = x0[sl, None] + (x1 - x0)[sl, None] * t; ys = y0[sl, None] + (y1 - y0)[sl, None] * t
        zs = A[sl, 2][:, None] + (B[sl, 2] - A[sl, 2])[:, None] * t
        r = np.clip(np.floor(ys).astype(int), 0, P.NR - 1); c = np.clip(np.floor(xs).astype(int), 0, P.NC - 1)
        out[sl] = (zs < P.DEM[r, c]).any(1)
    return out


def geom(A, B):
    """返回三维距离 (km) 与遮挡指示。"""
    B = np.broadcast_to(np.asarray(B, float), A.shape)
    e1, n1 = enu(A[:, 0], A[:, 1]); e2, n2 = enu(B[:, 0], B[:, 1])
    D = np.sqrt((e1 - e2) ** 2 + (n1 - n2) ** 2 + (A[:, 2] - B[:, 2]) ** 2) / 1000.0
    return np.maximum(D, 1e-3), blocked(A, B)


def loss(D, b, lobs=LOBS0):
    return FS0 + 20 * np.log10(D) + lobs * b


# ---------------- 读取方案
S = list(csv.DictReader(open(os.path.join(SRC, 'sorties.csv'), encoding='utf-8-sig')))
R = list(csv.DictReader(open(os.path.join(SRC, 'relay_sorties.csv'), encoding='utf-8-sig')))
BX = {b['id']: b for b in P.BOXES}
relays = []
for r in R:
    relays.append(dict(id=r['中继架次编号'], lon=float(r['悬停经度（°）']), lat=float(r['悬停纬度（°）']),
                       z=float(r['悬停海拔（m）']), a=float(r['建链完成时刻（s）']), e=float(r['服务结束时刻（s）']),
                       st=r.get('站名', '')))
for rl in relays:
    D, b = geom(np.array([[rl['lon'], rl['lat'], rl['z']]]), G01)
    rl['Db'], rl['bb'] = float(D[0]), bool(b[0])

# ---------------- 逐秒轨迹（航迹：爬升–巡航–下降三段，交接在作业高度悬停）
rows = []  # (架次, t, lon, lat, z)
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
        for tau in np.arange(math.ceil(t), t1, 1.0): rows.append((r['架次编号'], tau, la_[0], la_[1], za + (tau - t) * T['vu']))
        for tau in np.arange(math.ceil(t1), t2, 1.0):
            f = (tau - t1) / (t2 - t1)
            rows.append((r['架次编号'], tau, la_[0] + (lb_[0] - la_[0]) * f, la_[1] + (lb_[1] - la_[1]) * f, H))
        for tau in np.arange(math.ceil(t2), t3, 1.0): rows.append((r['架次编号'], tau, lb_[0], lb_[1], H - (tau - t2) * T['vd']))
        t = t3
        if bnode != 'O01':
            th = t + T['hb'] + T['hk'] * nstop[bnode]
            for tau in np.arange(math.ceil(t), th + 1e-9, 1.0): rows.append((r['架次编号'], tau, lb_[0], lb_[1], zb))
            t = th
sid = np.array([x[0] for x in rows]); tt = np.array([x[1] for x in rows])
A = np.array([[x[2], x[3], x[4]] for x in rows])
n = len(A)
Dd, bd = geom(A, G01)
acc = []  # 每架中继：在服务期掩码、接入距离、接入遮挡
for rl in relays:
    m = (tt >= rl['a'] - 1e-6) & (tt <= rl['e'] + 1e-6)
    Da = np.full(n, np.inf); ba = np.zeros(n, bool)
    if m.any():
        Da[m], ba[m] = geom(A[m], (rl['lon'], rl['lat'], rl['z']))
    acc.append((m, Da, ba))


def margins(lobs=LOBS0, use_relay=True):
    """每秒最优余量（dB）及对应保障者（-1 直连，k 第 k 架中继）。"""
    best = L_TG - loss(Dd, bd, lobs); who = np.full(n, -1)
    if use_relay:
        for k, (rl, (m, Da, ba)) in enumerate(zip(relays, acc)):
            if not m.any(): continue
            mr = np.full(n, -np.inf)
            mr[m] = np.minimum(L_TR - loss(Da[m], ba[m], lobs), L_RG - loss(rl['Db'], rl['bb'], lobs))
            better = mr > best; best = np.where(better, mr, best); who = np.where(better, k, who)
    return best, who


best0, who0 = margins()
# 状态判定规则：直连可用优先
direct_ok = (L_TG - loss(Dd, bd)) >= 0
state = np.where(direct_ok, '直连', np.where(best0 >= 0, '中继', '中断'))
with open(os.path.join(OUT, 'link_margin_1s.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.writer(fh); w.writerow(['运输架次编号', '时刻（s）', '最优余量（dB）', '直连余量（dB）', '状态', '余量最大的保障者'])
    dm = L_TG - loss(Dd, bd)
    for i in range(n):
        w.writerow([sid[i], f'{tt[i]:.0f}', f'{best0[i]:.2f}', f'{dm[i]:.2f}', state[i],
                    'G01' if who0[i] < 0 else relays[who0[i]]['id']])

# 1) 余量曲线
mgrid = np.round(np.arange(0, 12.01, 0.5), 2)
curve = []
for mm in mgrid:
    bad = best0 < mm
    curve.append(dict(m=float(mm), 中断秒数=int(bad.sum()), 受影响架次数=int(len(set(sid[bad]))),
                      中断占比=float(bad.mean())))
# 2) 遮挡附加损耗
lobs_rows = []
for lo in [0, 4, 6, 8, 10, 12, 14, 16, 20]:
    b_, _ = margins(lobs=lo)
    bad = b_ < 0
    lobs_rows.append(dict(L_obs=lo, 中断秒数=int(bad.sum()), 受影响架次数=int(len(set(sid[bad]))),
                          直连可用秒数=int(((L_TG - loss(Dd, bd, lo)) >= 0).sum())))
# 3) 无中继
b_nr, _ = margins(use_relay=False)
# 4) 中继同时服务数（状态判定规则：直连不可用时由余量最大的在服务中继保障）
load = {}
for k, rl in enumerate(relays):
    served = (state == '中继') & (who0 == k)
    cnt = defaultdict(int)
    for t_ in tt[served]: cnt[int(t_)] += 1
    load[rl['id']] = dict(站名=rl['st'], 服务秒次=int(served.sum()), 峰值同时服务架数=max(cnt.values()) if cnt else 0,
                          同时服务架数分布={str(v): sum(1 for x in cnt.values() if x == v) for v in sorted(set(cnt.values()))})

# 5) 中继容量（每架中继同一秒最多保障 c 架运输机）：时刻表不变，每秒在"需中继的运输机 × 可保障它的在服务中继"
#    二部图上求容量为 c 的最大 b-匹配（保障者可逐秒切换，按切换瞬时完成的假设），未匹配者计为中断。
feas = []  # 每架中继：可保障掩码（接入与回传余量均 ≥ 0）
for rl, (m, Da, ba) in zip(relays, acc):
    ok = np.zeros(n, bool)
    if m.any():
        ok[m] = (np.minimum(L_TR - loss(Da[m], ba[m]), L_RG - loss(rl['Db'], rl['bb'])) >= 0)
    feas.append(ok)
need = ~direct_ok
by_t = defaultdict(list)
for i in np.flatnonzero(need):
    by_t[int(tt[i])].append(i)


def bmatch(items, cap):
    """items：每架运输机可用中继集合的列表；返回最大匹配数（容量 cap，增广路）。"""
    load_, owner = defaultdict(list), {}

    def aug(j, seen):
        for k in items[j]:
            if k in seen:
                continue
            seen.add(k)
            if len(load_[k]) < cap:
                load_[k].append(j); owner[j] = k
                return True
            for j2 in list(load_[k]):
                if aug(j2, seen):
                    load_[k].remove(j2); load_[k].append(j); owner[j] = k
                    return True
        return False
    return sum(1 for j in range(len(items)) if aug(j, set()))


cap_rows = []
for c in range(1, 7):
    lost, hit = 0, set()
    for t_, idx in by_t.items():
        items = [[k for k in range(len(relays)) if feas[k][i]] for i in idx]
        got = bmatch(items, c)
        if got < len(idx):
            lost += len(idx) - got
            # 记录受影响架次：无可用中继者必受影响；其余按需求超额计入该秒所有候选（保守）
            hit.update(sid[i] for i in idx)
    cap_rows.append(dict(容量上限=c, 中断秒次=int(lost), 受影响架次数_保守=len(hit)))
cap_min = next((r['容量上限'] for r in cap_rows if r['中断秒次'] == 0), None)
with open(os.path.join(OUT, 'relay_capacity.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=list(cap_rows[0].keys())); w.writeheader(); w.writerows(cap_rows)

with open(os.path.join(OUT, 'margin_curve.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=list(curve[0].keys())); w.writeheader(); w.writerows(curve)
with open(os.path.join(OUT, 'lobs_curve.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=list(lobs_rows[0].keys())); w.writeheader(); w.writerows(lobs_rows)
summ = dict(
    结果目录=_rel(SRC), 逐秒采样点=int(n), 运输架次数=len(S), 中继架次数=len(R),
    基准中断秒数=int((best0 < 0).sum()), 直连秒数=int(direct_ok.sum()), 中继秒数=int(((~direct_ok) & (best0 >= 0)).sum()),
    最小余量_dB=float(best0.min()), 最小余量出现于=dict(架次=str(sid[best0.argmin()]), 时刻=float(tt[best0.argmin()])),
    余量分位数_dB={q: float(np.percentile(best0, q)) for q in (1, 5, 10, 25, 50)},
    需中继时段的余量分位数_dB={q: float(np.percentile(best0[~direct_ok], q)) for q in (1, 5, 10, 25, 50)} if (~direct_ok).any() else {},
    无中继时中断秒数=int((b_nr < 0).sum()),
    中继回传余量_dB={rl['id']: float(L_RG - loss(rl['Db'], rl['bb'])) for rl in relays},
    中继负载=load,
    中继容量灵敏度=dict(逐容量=cap_rows, 零中断所需最小容量=cap_min,
                  说明='时刻表不变，保障者可逐秒切换；每秒求容量为 c 的最大 b-匹配，未匹配者计为中断秒次'),
    说明='余量 = 链路门限 − 总传播损耗；方案在全部门限统一收紧 m dB 时无中断 ⇔ 每秒最优余量 ≥ m。时刻表与中继服务窗保持不变。',
)
json.dump(summ, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
# 余量低端（全精度，升序）：link_margin_1s.csv 只存 2 位小数，门限取 0.05 dB 这类细值时计数要用原值
LOW = 12.0
json.dump(dict(说明='逐秒最优余量低于 12 dB 的全部值（dB，全精度，升序）；全部门限统一收紧 m dB（0 < m ≤ 12）时的中断秒数 = 其中小于 m 的个数',
               上限_dB=LOW, 逐秒采样点=int(n), 余量_dB=[float(x) for x in np.sort(best0[best0 < LOW])]),
          open(os.path.join(OUT, 'margin_low.json'), 'w', encoding='utf-8'), ensure_ascii=False)
print(json.dumps(summ, ensure_ascii=False, indent=1))
print('余量曲线:', [(c['m'], c['中断秒数']) for c in curve])
print('L_obs 曲线:', [(c['L_obs'], c['中断秒数']) for c in lobs_rows])
