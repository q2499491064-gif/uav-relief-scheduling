# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
from probe_common import *
f = 2400.0
def fspl(Dm): return 32.45 + 20*math.log10(f) + 20*math.log10(max(Dm,1.0)/1000.0)
Pth = -98 + 8
Lsys = 3
def Lmax(Pa, Ga, Pb, Gb):   # 双向
    return min(Pa + Ga + Gb - Lsys - Pth, Pb + Gb + Ga - Lsys - Pth)
L_TG = Lmax(20, 3, 27, 12)     # 运输-G01
L_TR = Lmax(20, 3, 20, 6)      # 运输-中继接入
L_RG = Lmax(19, 8, 27, 12)     # 中继回传-G01
print("Lmax: 运输-G01 %.1f  运输-中继 %.1f  中继-G01 %.1f" % (L_TG, L_TR, L_RG))
for name, L in [('T-G', L_TG), ('T-R', L_TR), ('R-G', L_RG)]:
    Dlos = 10**((L - (32.45 + 20*math.log10(f)))/20)
    Dobs = 10**((L - 10 - (32.45 + 20*math.log10(f)))/20)
    print(f"  {name}: 视距最大 {Dlos:.2f} km, 遮挡最大 {Dobs:.2f} km")

# 局部ENU（以O01为原点）用于三维距离
lo0, la0, z0 = NODES['O01']
M0, N0 = radii(la0)
def enu(lon, lat):
    phim = 0.5*(lat+la0); M, N = radii(phim)
    return (math.radians(lon-lo0)*N*math.cos(math.radians(phim)), math.radians(lat-la0)*M)
def d3(p, q):
    a = enu(p[0], p[1]); b = enu(q[0], q[1])
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (p[2]-q[2])**2)
G01 = (lo0, la0, z0 + 20)
def link(p, q, L):
    b = los_blocked(p, q)
    Lp = fspl(d3(p, q)) + 10*b
    return int(Lp <= L), b, Lp

def trajectory(a, b, step=30.0):
    """a->b 航段的采样点序列 [(phase, lon, lat, alt)]"""
    la = NODES[a]; lb = NODES[b]
    mx, _ = seg_maxdem(la[0], la[1], lb[0], lb[1]); H = mx + 50
    za = la[2] + (0 if a == 'O01' else 30); zb = lb[2] + (0 if b == 'O01' else 30)
    pts = []
    for z in np.arange(za, H, 10.0): pts.append(('climb', la[0], la[1], z))
    d = hdist(la[0], la[1], lb[0], lb[1]); n = max(2, int(d/step))
    for k in range(n+1):
        t = k/n; pts.append(('cruise', la[0]+(lb[0]-la[0])*t, la[1]+(lb[1]-la[1])*t, H))
    for z in np.arange(H, zb, -10.0): pts.append(('descend', lb[0], lb[1], z))
    pts.append(('hover', lb[0], lb[1], zb))
    return pts

print("\n各服务区 O01->S 去程：直连不可用的采样点比例（按阶段）以及悬停投送点直连情况")
res = {}
for s in [f"S{i:03d}" for i in range(1,16)]:
    pts = trajectory('O01', s)
    stat = {}
    bad_cruise = []
    for ph, lo, la, z in pts:
        ok, blk, Lp = link((lo, la, z), G01, L_TG)
        st = stat.setdefault(ph, [0, 0]); st[0] += 1; st[1] += (1-ok)
        if not ok and ph == 'cruise': bad_cruise.append(hdist(lo0, la0, lo, la))
    ok, blk, Lp = link((NODES[s][0], NODES[s][1], NODES[s][2]+30), G01, L_TG)
    D = d3((NODES[s][0], NODES[s][1], NODES[s][2]+30), G01)
    res[s] = stat
    rng = f"[{min(bad_cruise)/1000:.2f},{max(bad_cruise)/1000:.2f}]km" if bad_cruise else "-"
    print(f"{s}: " + '  '.join(f"{ph}:{st[1]}/{st[0]}" for ph, st in stat.items()) + f"   悬停点: A={ok} 遮挡={blk} Lpath={Lp:.1f} D={D/1000:.2f}km   巡航断点距O01范围 {rng}")
