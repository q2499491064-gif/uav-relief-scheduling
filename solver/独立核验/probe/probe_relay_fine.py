# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
# 中继站址细网格搜索（围绕粗搜索的优势区域加密），判断两站能否全覆盖 O01<->S 航段需中继点
import io, contextlib, time, math
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    from probe_common import *
    from probe_comm import G01, L_TG, L_TR, L_RG
lo0, la0, z0 = NODES['O01']
FS0 = 32.45 + 20*math.log10(2400)
def enu_arr(lon, lat):
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    phim = 0.5*(lat+la0); s = np.sin(np.radians(phim)); w = 1 - E2*s*s
    M = A_WGS*(1-E2)/w**1.5; N = A_WGS/np.sqrt(w)
    return np.radians(lon-lo0)*N*np.cos(np.radians(phim)), np.radians(lat-la0)*M
def los_vec(P, Q, step_pix=0.25):
    x0 = (P[:,0]-LON0)/PIX; y0 = (LAT0-P[:,1])/PIX; x1 = (Q[:,0]-LON0)/PIX; y1 = (LAT0-Q[:,1])/PIX
    L = np.hypot(x1-x0, y1-y0); K = int(np.ceil(L.max()/step_pix)) + 2
    t = np.linspace(0, 1, K)[None, :]
    xs = x0[:,None] + (x1-x0)[:,None]*t; ys = y0[:,None] + (y1-y0)[:,None]*t
    zs = P[:,2][:,None] + (Q[:,2]-P[:,2])[:,None]*t
    r = np.clip(np.floor(ys).astype(int), 0, NR-1); c = np.clip(np.floor(xs).astype(int), 0, NC-1)
    return (zs < DEM[r, c]).any(axis=1)
def avail(P, Q, Lmax):
    b = los_vec(P, Q)
    e1, n1 = enu_arr(P[:,0], P[:,1]); e2, n2 = enu_arr(Q[:,0], Q[:,1])
    D = np.sqrt((e1-e2)**2 + (n1-n2)**2 + (P[:,2]-Q[:,2])**2)
    return FS0 + 20*np.log10(np.maximum(D, 1)/1000) + 10*b <= Lmax

d = np.load('relay_cov.npz'); covs0, cands0, allpts, owner = d['covs'], d['cands'], d['allpts'], d['owner']
SITES = [f"S{i:03d}" for i in range(1,16)]
regions = {'西北': (109.2017, 23.0550, 1500), '东': (109.2794, 23.0328, 1500),
           '北(S004)': (109.2350, 23.1000, 2000), '中': (109.2294, 23.0328, 1000)}
M0, N0 = radii(23.05)
t0 = time.time(); cands = []; covs = []
for name, (clo, cla, R) in regions.items():
    dlo = R/(N0*math.cos(math.radians(cla)))*180/math.pi; dla = R/M0*180/math.pi
    x0, y0 = lonlat2xy(clo-dlo, cla+dla); x1, y1 = lonlat2xy(clo+dlo, cla-dla)
    rr = np.arange(int(y0), int(y1)+1, 2); cc = np.arange(int(x0), int(x1)+1, 2)
    RR, CC = np.meshgrid(rr, cc, indexing='ij'); RR = RR.ravel(); CC = CC.ravel()
    lon = LON0 + (CC+0.5)*PIX; lat = LAT0 - (RR+0.5)*PIX; zg = DEM[RR, CC]
    n_ok = 0
    for hag in (150, 200, 250, 300):
        C = np.stack([lon, lat, zg + hag], 1)
        bh = avail(C, np.repeat([G01], len(C), 0), L_RG)
        for i in np.where(bh)[0]:
            ok = avail(np.repeat(C[i:i+1], len(allpts), 0), allpts, L_TR)
            if ok.sum() > 0:
                cands.append((C[i,0], C[i,1], C[i,2], hag)); covs.append(ok); n_ok += 1
    print(f"区域{name}: 候选 {len(lon)}x4, 有效 {n_ok}, 累计用时 {time.time()-t0:.0f}s", flush=True)
covs = np.vstack([covs0, np.array(covs)]); cands = np.vstack([cands0, np.array(cands)])
np.savez('relay_cov_fine.npz', covs=covs, cands=cands, allpts=allpts, owner=owner)
cnt = covs.sum(1); npt = len(allpts)
print("总候选", len(cands), " 单站最多覆盖", cnt.max(), "/", npt, np.round(cands[cnt.argmax()], 4))
# 完整覆盖某服务区的候选
full_site = np.stack([covs[:, owner == j].all(1) if (owner == j).any() else np.ones(len(covs), bool) for j in range(15)], 1)
print("完整覆盖服务区数最多的单站:", full_site.sum(1).max(), np.round(cands[full_site.sum(1).argmax()], 4))
print("能完整覆盖 S004 的候选数:", int(full_site[:, 3].sum()))
# 两站全覆盖搜索（位打包）
P = np.packbits(covs, axis=1); POP = np.array([bin(i).count('1') for i in range(256)], np.uint8)
order = np.argsort(-cnt)
best = (0, None); full_pairs = []
for a in order[:4000]:
    u = POP[P[a] | P].sum(1, dtype=np.int32)
    b = int(u.argmax())
    if u[b] > best[0]: best = (int(u[b]), (a, b))
    if u[b] == npt:
        for bb in np.where(u == npt)[0]: full_pairs.append((a, bb))
print("两站最多覆盖", best[0], "/", npt, "; 全覆盖组合数", len(full_pairs))
lines = []
if full_pairs:
    # 选"总距离 O01 最小"的全覆盖组合（中继往返能耗代理）
    def dist(i):
        e, n = enu_arr(cands[i,0], cands[i,1]); return float(np.hypot(e, n))
    fp = sorted(set(tuple(sorted(p)) for p in full_pairs), key=lambda p: dist(p[0]) + dist(p[1]))
    for p in fp[:10]:
        s = "  ".join(f"({cands[i,0]:.4f},{cands[i,1]:.4f}, 海拔{cands[i,2]:.0f}, 离地{cands[i,3]:.0f}, 距O01 {dist(i)/1000:.2f}km)" for i in p)
        lines.append(s); print("  全覆盖站对:", s)
else:
    a, b = best[1]; un = ~(covs[a] | covs[b])
    print("  最佳站对:", np.round(cands[a], 4), np.round(cands[b], 4), "未覆盖:", {SITES[s]: int((owner[un]==s).sum()) for s in set(owner[un])})
with open('relay_fine_summary.txt', 'w', encoding='utf-8') as f:
    f.write(f"总候选 {len(cands)}；两站最多覆盖 {best[0]}/{npt}；全覆盖组合数 {len(full_pairs)}\n" + "\n".join(lines))
print("完成，总用时 %.0fs" % (time.time()-t0))
