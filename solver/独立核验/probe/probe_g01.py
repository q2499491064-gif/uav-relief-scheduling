# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
from probe_common import *
from probe_comm import G01, enu, d3, link, L_TG, L_TR, L_RG, fspl, trajectory
lo0, la0, z0 = NODES['O01']
# G01 周边地形
x, y = lonlat2xy(lo0, la0); r0, c0 = int(y), int(x)
for R in (1, 2, 3, 5, 10, 20):
    blk = DEM[r0-R:r0+R+1, c0-R:c0+R+1]
    print(f"O01 周边 {2*R+1}x{2*R+1} 像元(±{R*30}m) 最高 {np.nanmax(blk):.1f}  G01天线海拔 {G01[2]:.1f}")
# 地平线仰角（每 5° 方位，10 km 内）
M, N = radii(la0)
print("\n方位角  地平线仰角(°)  在距离(m)处  地形高(m)")
for az in range(0, 360, 15):
    best = (-90, 0, 0)
    for dist in np.arange(30, 10000, 15):
        de = dist*math.sin(math.radians(az)); dn = dist*math.cos(math.radians(az))
        lon = lo0 + math.degrees(de/(N*math.cos(math.radians(la0)))); lat = la0 + math.degrees(dn/M)
        zt = dem_at(lon, lat)
        ang = math.degrees(math.atan2(zt - G01[2], dist))
        if ang > best[0]: best = (ang, dist, zt)
    print(f"{az:5d}  {best[0]:6.2f}  {best[1]:7.0f}  {best[2]:7.1f}")
# 各服务区：从 G01 看去程巡航段的遮挡比例
print("\n巡航段视线遮挡比例（b=1）：")
for s in [f"S{i:03d}" for i in range(1,16)]:
    pts = [p for p in trajectory('O01', s) if p[0] == 'cruise']
    nb = sum(los_blocked((p[1], p[2], p[3]), G01) for p in pts)
    print(s, f"{nb}/{len(pts)}")
