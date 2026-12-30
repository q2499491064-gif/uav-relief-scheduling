# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""独立复核 Q3：中继架次（时间/能耗/离地高度/周转/组件）+ 运输架次通信连续性（逐秒重建轨迹）
用法：python indep_check_q3.py <结果目录>"""
import sys, io, contextlib, csv, math
import numpy as np
from collections import defaultdict
with contextlib.redirect_stdout(io.StringIO()):
    import probe_common as P
    from probe_comm import G01, L_TG, L_TR, L_RG
lo0, la0, z0 = P.NODES['O01']
FS0 = 32.45 + 20*math.log10(2400)
def enu(lon, lat):
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    phim = 0.5*(lat+la0); s = np.sin(np.radians(phim)); w = 1 - P.E2*s*s
    M = P.A_WGS*(1-P.E2)/w**1.5; N = P.A_WGS/np.sqrt(w)
    return np.radians(lon-lo0)*N*np.cos(np.radians(phim)), np.radians(lat-la0)*M
def blocked(Pa, Q, step=0.25):
    x0 = (Pa[:,0]-P.LON0)/P.PIX; y0 = (P.LAT0-Pa[:,1])/P.PIX; x1 = (Q[:,0]-P.LON0)/P.PIX; y1 = (P.LAT0-Q[:,1])/P.PIX
    L = np.hypot(x1-x0, y1-y0); K = int(np.ceil(L.max()/step)) + 2
    t = np.linspace(0, 1, K)[None, :]
    xs = x0[:,None]+(x1-x0)[:,None]*t; ys = y0[:,None]+(y1-y0)[:,None]*t; zs = Pa[:,2][:,None]+(Q[:,2]-Pa[:,2])[:,None]*t
    r = np.clip(np.floor(ys).astype(int), 0, P.NR-1); c = np.clip(np.floor(xs).astype(int), 0, P.NC-1)
    return (zs < P.DEM[r, c]).any(1)
def avail(Pa, Q, Lmax):
    Q = np.broadcast_to(np.asarray(Q, float), Pa.shape)
    b = blocked(Pa, Q); e1, n1 = enu(Pa[:,0], Pa[:,1]); e2, n2 = enu(Q[:,0], Q[:,1])
    D = np.sqrt((e1-e2)**2 + (n1-n2)**2 + (Pa[:,2]-Q[:,2])**2)
    return FS0 + 20*np.log10(np.maximum(D, 1)/1000) + 10*b <= Lmax
d = sys.argv[1] if len(sys.argv) > 1 else (__import__('pathlib').Path(__file__).resolve().parents[2] / '03_结果/q3/test').as_posix()
S = list(csv.DictReader(open(d + '/sorties.csv', encoding='utf-8-sig')))
R = list(csv.DictReader(open(d + '/relay_sorties.csv', encoding='utf-8-sig')))
BX = {b['id']: b for b in P.BOXES}
err = []; warn_agl = []
# ---- 中继架次
RP = dict(m=23.5, vc=15, Pc=1.15, E=3.2, rho=0.2, prep=180, link=30, turn=300, vu=4, vd=3, eta=0.72, Ph=1.05, Pcom=0.05)
relays = []
by_drone = defaultdict(list); by_pack = defaultdict(list)
def tchg(s, Tf=1800): return Tf*(0.65*(0.9-s)/0.9+0.35) if s < 0.9 else Tf*0.35*(1-s)/0.1
for r in R:
    lon, lat, zh = float(r['悬停经度（°）']), float(r['悬停纬度（°）']), float(r['悬停海拔（m）'])
    Sr, ready, end, ret = float(r['开始时刻（s）']), float(r['建链完成时刻（s）']), float(r['服务结束时刻（s）']), float(r['返回O01时刻（s）'])
    x, y = P.lonlat2xy(lon, lat); zg = P.DEM[int(y), int(x)]
    # 容差 1e-3 m 对应结果表悬停海拔 4 位小数的舍入
    if not (0 < zh - zg <= 300 + 1e-3): err.append(f"{r['中继架次编号']}: 离地高度 {zh-zg:.5f} 超限")
    elif zh - zg > 300: warn_agl.append(f"{r['中继架次编号']}: 离地高度 {zh-zg:.5f}（舍入所致，建议输出时向下取整）")
    dd = P.hdist(lo0, la0, lon, lat); mx, _ = P.seg_maxdem(lo0, la0, lon, lat); H = max(mx + 50, zh)
    t_out = (H - z0)/RP['vu'] + dd/RP['vc'] + (H - zh)/RP['vd']; t_back = (H - zh)/RP['vu'] + dd/RP['vc'] + (H - z0)/RP['vd']
    exp_ready = Sr + RP['prep'] + t_out + RP['link']
    if ready < exp_ready - 0.2: err.append(f"{r['中继架次编号']}: 建链完成时刻过早 {ready} < {exp_ready:.1f}")
    if abs(ret - (end + t_back)) > 0.2: err.append(f"{r['中继架次编号']}: 返回时刻 {ret} vs {end + t_back:.1f}")
    E = RP['Pc']*(2*dd/RP['vc'])/3600 + RP['m']*9.81*((H - z0) + (H - zh))/(RP['eta']*3.6e6) + (RP['Ph'] + RP['Pcom'])*(RP['link'] + (end - ready))/3600
    # 注：若建链完成晚于"到达+30"（悬停等待），等待期间的悬停能耗此处未计，作为提示
    wait = ready - exp_ready
    if wait > 0.5: E += (RP['Ph'] + RP['Pcom'])*wait/3600
    if abs(E - float(r['架次能耗（kWh）'])) > 2e-3: err.append(f"{r['中继架次编号']}: 能耗 {float(r['架次能耗（kWh）']):.4f} vs 复算 {E:.4f}（等待 {wait:.1f}s）")
    if E > RP['E']*(1-RP['rho']) + 1e-6: err.append(f"{r['中继架次编号']}: 能耗超限 {E:.3f}")
    soc = 1 - E/RP['E']
    backhaul = avail(np.array([[lon, lat, zh]]), G01, L_RG)[0]
    if not backhaul: err.append(f"{r['中继架次编号']}: 回传不可用")
    by_drone[r['中继无人机编号']].append((Sr, ret + RP['turn'], r['中继架次编号']))
    by_pack[r['能源组件编号']].append((Sr, ret + tchg(soc), r['中继架次编号']))
    relays.append((r['中继架次编号'], lon, lat, zh, ready, end, backhaul))
for k, lst in list(by_drone.items()) + list(by_pack.items()):
    lst.sort()
    for (s1, e1, a), (s2, e2, b) in zip(lst, lst[1:]):
        if s2 < e1 - 1e-6: err.append(f"{k}: {a} 与 {b} 冲突 ({s2:.1f} < {e1:.1f})")
# ---- 运输通信：逐秒重建
tot_int = 0.0; n_pts = 0; worst = []
for r in S:
    g = r['机型编号']; T = P.TYPES[g]
    route = r['访问服务区顺序'].split('-')
    boxes = [x.strip() for x in r['货箱编号列表'].split(',') if x.strip()]
    nstop = defaultdict(int)
    for b in boxes: nstop[BX[b]['s']] += 1
    t = float(r['开始时刻（s）']) + T['prep'] + T['load']*len(boxes)
    pts = []  # (t, lon, lat, z)
    for a, b in zip(route[:-1], route[1:]):
        la_, lb_ = P.NODES[a], P.NODES[b]
        d_, H, hu, hd, tt, e = P.leg(g, a, b, 0)
        za = la_[2] + (0 if a == 'O01' else 30); zb = lb_[2] + (0 if b == 'O01' else 30)
        t1 = t + hu/T['vu']; t2 = t1 + d_/T['vc']; t3 = t2 + hd/T['vd']
        for tau in np.arange(math.ceil(t), t1, 1.0): pts.append((tau, la_[0], la_[1], za + (tau - t)*T['vu']))
        for tau in np.arange(math.ceil(t1), t2, 1.0):
            f = (tau - t1)/(t2 - t1); pts.append((tau, la_[0] + (lb_[0]-la_[0])*f, la_[1] + (lb_[1]-la_[1])*f, H))
        for tau in np.arange(math.ceil(t2), t3, 1.0): pts.append((tau, lb_[0], lb_[1], H - (tau - t2)*T['vd']))
        t = t3
        if b != 'O01':
            th = t + T['hb'] + T['hk']*nstop[b]
            for tau in np.arange(math.ceil(t), th + 1e-9, 1.0): pts.append((tau, lb_[0], lb_[1], zb))
            t = th
    A = np.array(pts); Pm = A[:, 1:4]; tt_ = A[:, 0]
    ok = avail(Pm, G01, L_TG)
    for (rid, lon, lat, zh, ready, end, bh) in relays:
        if not bh: continue
        m = (~ok) & (tt_ >= ready - 1e-6) & (tt_ <= end + 1e-6)
        if m.any(): ok[m] |= avail(Pm[m], (lon, lat, zh), L_TR)
    nbad = int((~ok).sum()); n_pts += len(ok); tot_int += nbad
    if nbad: worst.append((r['架次编号'], nbad, float(tt_[~ok][0]), float(tt_[~ok][-1])))
print(f"中继架次 {len(R)}；运输架次 {len(S)}；逐秒采样点 {n_pts}；无保障采样秒数 {tot_int:.0f}")
for w in sorted(worst, key=lambda x: -x[1])[:10]: print("   无保障:", w)
print("中继/资源违例数:", len(err)); [print('  ', e) for e in err]
if warn_agl: print("提示:"); [print("  ", w) for w in warn_agl]
