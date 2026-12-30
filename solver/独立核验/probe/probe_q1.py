# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
from probe_common import *
print("DEM shape", DEM.shape, "lon", LON[0], LON[-1], "lat", LAT[0], LAT[-1], "LON0/LAT0", LON0, LAT0, "pix", PIX)
print("check center formula:", LON0 + 0.5*PIX, LAT0 - 0.5*PIX)
print("\n节点：给定海拔 vs DEM像元值 / 3x3邻域最大")
for k, (lo, la, z) in NODES.items():
    x, y = lonlat2xy(lo, la); r0, c0 = int(y), int(x)
    nb = DEM[r0-1:r0+2, c0-1:c0+2]
    print(f"{k}: z={z:7.1f}  DEM={DEM[r0,c0]:7.1f}  3x3max={np.nanmax(nb):7.1f}  diff={DEM[r0,c0]-z:+6.1f}")
print("\n总需求: 箱数", len(BOXES), " 总质量", sum(b['w'] for b in BOXES), " 总体积", round(sum(b['v'] for b in BOXES),3))
from collections import defaultdict
agg = defaultdict(lambda: [0,0,0])
for b in BOXES:
    a = agg[b['s']]; a[0]+=1; a[1]+=b['w']; a[2]+=b['v']
print("\n 服务区  距离(m)  maxDEM  巡航海拔  爬升去  下降去  箱数  质量  体积")
for s in [f"S{i:03d}" for i in range(1,16)]:
    d, H, hu, hd, t, E = leg('A', 'O01', s, 0)
    print(f"{s}  {d:8.1f}  {H-50:7.1f}  {H:7.1f}  {hu:6.1f}  {hd:6.1f}  {agg[s][0]:3d}  {agg[s][1]:4.0f}  {agg[s][2]:.3f}")

def roundtrip(g, s, q):
    d1, H1, hu1, hd1, t1, E1 = leg(g, 'O01', s, q)
    d2, H2, hu2, hd2, t2, E2 = leg(g, s, 'O01', 0)
    return E1 + E2, t1 + t2
def qmax(g, s, rho=None):
    T = TYPES[g]; rho = T['rho'] if rho is None else rho
    cap = (1 - rho) * T['E']
    if roundtrip(g, s, 0)[0] > cap: return -1.0
    if roundtrip(g, s, T['Q'])[0] <= cap: return T['Q']
    lo, hi = 0.0, T['Q']
    for _ in range(60):
        mid = (lo + hi) / 2
        if roundtrip(g, s, mid)[0] <= cap: lo = mid
        else: hi = mid
    return lo
print("\n最大安全载荷(kg)  [rho=20%]    空载往返能耗(kWh)/可用(0.8E)    满载往返能耗")
for s in [f"S{i:03d}" for i in range(1,16)]:
    row = []
    for g in 'ABC':
        row.append(f"{g}:{qmax(g,s):6.2f}")
    e0 = [roundtrip(g, s, 0)[0] for g in 'ABC']
    ef = [roundtrip(g, s, TYPES[g]['Q'])[0] for g in 'ABC']
    print(s, '  '.join(row), '   E0=', ' '.join(f"{e:.3f}" for e in e0), '   Efull=', ' '.join(f"{e:.3f}" for e in ef))
print("\n可用能量上限 0.8E:", {g: 0.8*TYPES[g]['E'] for g in 'ABC'})
print("\n灵敏度：rho = 10%,15%,20%,25%,30%  各机型 qmax 在 S003/S008/S015/S010")
for s in ['S003','S008','S015','S010','S002']:
    for g in 'ABC':
        print(s, g, [round(qmax(g, s, rho),2) for rho in (0.10,0.15,0.20,0.25,0.30,0.35,0.40)])
