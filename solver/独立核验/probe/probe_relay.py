# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
import sys, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from probe_common import *
    from probe_comm import G01, L_TG, L_TR, L_RG, trajectory
import numpy as np, math, time
lo0, la0, z0 = NODES['O01']
def enu_arr(lon, lat):
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    phim = 0.5*(lat+la0)
    s = np.sin(np.radians(phim)); w = 1 - E2*s*s
    M = A_WGS*(1-E2)/w**1.5; N = A_WGS/np.sqrt(w)
    return np.radians(lon-lo0)*N*np.cos(np.radians(phim)), np.radians(lat-la0)*M
FS0 = 32.45 + 20*math.log10(2400)
def los_vec(P, Q, step_pix=0.25):
    """P,Q: (n,3) lon,lat,alt。向量化采样判遮挡（每 1/4 像元一点），返回 bool 数组 blocked"""
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    x0 = (P[:,0]-LON0)/PIX; y0 = (LAT0-P[:,1])/PIX
    x1 = (Q[:,0]-LON0)/PIX; y1 = (LAT0-Q[:,1])/PIX
    L = np.hypot(x1-x0, y1-y0)
    K = int(np.ceil(L.max()/step_pix)) + 2
    t = np.linspace(0, 1, K)[None, :]
    xs = x0[:,None] + (x1-x0)[:,None]*t; ys = y0[:,None] + (y1-y0)[:,None]*t
    zs = P[:,2][:,None] + (Q[:,2]-P[:,2])[:,None]*t
    r = np.clip(np.floor(ys).astype(int), 0, NR-1); c = np.clip(np.floor(xs).astype(int), 0, NC-1)
    return (zs < DEM[r, c]).any(axis=1)
def dist3(P, Q):
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    ex1, ny1 = enu_arr(P[:,0], P[:,1]); ex2, ny2 = enu_arr(Q[:,0], Q[:,1])
    return np.sqrt((ex1-ex2)**2 + (ny1-ny2)**2 + (P[:,2]-Q[:,2])**2)
def avail(P, Q, Lmax):
    b = los_vec(P, Q); D = dist3(P, Q)
    Lp = FS0 + 20*np.log10(np.maximum(D, 1)/1000) + 10*b
    return Lp <= Lmax

# 1) 各服务区需要中继的点（去程轨迹 + 投送悬停点；回程与去程共线）
SITES = [f"S{i:03d}" for i in range(1,16)]
need = {}
for s in SITES:
    pts = trajectory('O01', s, step=60.0)
    P = np.array([[p[1], p[2], p[3]] for p in pts])
    ok = avail(P, np.repeat([G01], len(P), 0), L_TG)
    need[s] = P[~ok]
print("需要中继的采样点数:", {s: len(v) for s, v in need.items()})

# 2) 候选中继点网格
lons = np.array([NODES[s][0] for s in SITES] + [lo0]); lats = np.array([NODES[s][1] for s in SITES] + [la0])
cx0, cy0 = lonlat2xy(lons.min()-0.02, lats.max()+0.02); cx1, cy1 = lonlat2xy(lons.max()+0.02, lats.min()-0.02)
STEP = 10  # 像元
rows = np.arange(int(cy0), int(cy1), STEP); cols = np.arange(int(cx0), int(cx1), STEP)
RR, CC = np.meshgrid(rows, cols, indexing='ij'); RR = RR.ravel(); CC = CC.ravel()
clon = LON0 + (CC+0.5)*PIX; clat = LAT0 - (RR+0.5)*PIX; cz = DEM[RR, CC]
print("候选水平位置数:", len(clon))
t0 = time.time()
results = []
for hag in (100, 200, 300):
    C = np.stack([clon, clat, cz + hag], 1)
    bh = avail(C, np.repeat([G01], len(C), 0), L_RG)
    idx = np.where(bh)[0]
    cover = np.zeros((len(C), len(SITES)), bool)
    frac = np.zeros((len(C), len(SITES)))
    for j, s in enumerate(SITES):
        Pn = need[s]
        if len(Pn) == 0: cover[:, j] = True; frac[:, j] = 1; continue
        for i in idx:
            ok = avail(np.repeat(C[i:i+1], len(Pn), 0), Pn, L_TR)
            frac[i, j] = ok.mean(); cover[i, j] = ok.all()
    cover[~bh] = False
    results.append((hag, C, bh, cover, frac))
    best = cover.sum(1).argmax()
    print(f"离地{hag}m: 回传可用 {bh.sum()}/{len(C)}；单点最多完全覆盖服务区数 {cover.sum(1).max()} "
          f"(位置 {C[best,0]:.4f},{C[best,1]:.4f}, 海拔{C[best,2]:.0f}) 覆盖 {[SITES[j] for j in np.where(cover[best])[0]]}  用时{time.time()-t0:.0f}s")
np.save('relay_probe.npy', np.array([(h, C, bh, cov, fr) for h, C, bh, cov, fr in results], dtype=object), allow_pickle=True)
# 3) 贪心集合覆盖
for hag, C, bh, cover, frac in results:
    un = set(range(len(SITES))); chosen = []
    while un:
        gain = np.array([len(un & set(np.where(cover[i])[0])) for i in range(len(C))])
        i = gain.argmax()
        if gain[i] == 0: break
        chosen.append((i, [SITES[j] for j in sorted(un & set(np.where(cover[i])[0]))])); un -= set(np.where(cover[i])[0])
    print(f"\n离地{hag}m 贪心集合覆盖: {len(chosen)} 个点, 未覆盖 {[SITES[j] for j in un]}")
    for i, ss in chosen: print(f"   ({C[i,0]:.4f},{C[i,1]:.4f}, 海拔{C[i,2]:.0f}m) -> {ss}")
