# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
# 独立抽检：common 模块 vs 独立原型 probe（多点架次、最大载荷、中继、充电、直连）
import sys, io, contextlib, math
from pathlib import Path
sys.path.insert(0, (Path(__file__).resolve().parents[2] / '02_代码').as_posix())
with contextlib.redirect_stdout(io.StringIO()):
    import probe_common as P
    from probe_comm import G01 as G01p, L_TG, trajectory, link
from common import scenario as sc
from common.sortie import eval_sortie
from common.energy import max_payload
from common.relay import eval_relay
from common.charge import t_chg
from common import comm

ok_all = True
def chk(name, a, b, tol=1e-6):
    global ok_all
    rel = abs(a - b) / max(abs(b), 1e-12)
    flag = rel < tol
    ok_all &= flag
    print(f"{'OK ' if flag else 'BAD'} {name}: common={a:.6f} probe={b:.6f} rel={rel:.1e}")

# 1) 多点架次：C 型 O01-S013-S014-S010-O01，逐站卸货
loads = {'S013': ['S013-MED-01', 'S013-WAT-01', 'S013-FOD-01'],
         'S014': ['S014-MED-01', 'S014-WAT-01'],
         'S010': ['S010-MED-01', 'S010-WAT-01', 'S010-FOD-01']}
ev = eval_sortie('C', ['S013', 'S014', 'S010'], loads, start=100.0)
T = P.TYPES['C']; W = {b['id']: b['w'] for b in P.BOXES}
route = ['O01', 'S013', 'S014', 'S010', 'O01']
q = sum(W[x] for v in loads.values() for x in v); t = 100.0 + T['prep'] + T['load'] * 8; E = 0.0
arr = {}
for a, b in zip(route[:-1], route[1:]):
    d, H, hu, hd, tt, e = P.leg('C', a, b, q)
    E += e; t += tt
    if b != 'O01':
        n = len(loads[b]); arr[b] = t; t += T['hb'] + T['hk'] * n; q -= sum(W[x] for x in loads[b])
chk('多点架次能耗E', ev.E, E); chk('多点架次返回时刻', ev.ret, t)
chk('S014到达时刻', ev.arrive['S014'], arr['S014'])
chk('S010-FOD-01交付时刻', ev.deliver['S010-FOD-01'], arr['S010'] + T['hb'] + T['hk'] * 3)
print('   可行:', ev.feasible, ev.reasons, ' SOC_end=%.4f' % ev.soc_end)
# 2) 最大载荷
from probe_q1 import qmax
for g, s, rho in [('C', 'S008', 0.2), ('B', 'S008', 0.2), ('A', 'S008', 0.3), ('C', 'S004', 0.25), ('B', 'S003', 0.35)]:
    chk(f'max_payload {g}-{s} rho={rho}', max_payload(g, s, rho), qmax(g, s, rho), 1e-6)
# 3) 充电
chk('t_chg(0.3,1800)', t_chg(0.3, 1800), 1800 * (0.65 * 0.6 / 0.9 + 0.35))
chk('t_chg(0.95,3000)', t_chg(0.95, 3000), 3000 * 0.35 * 0.05 / 0.1)
# 4) 中继：西北站 300 m
r = eval_relay(109.2017, 23.0550, 300, start=0.0)
lo0, la0, z0 = P.NODES['O01']
c = sc.DEM.cell(109.2017, 23.0550); zh = sc.DEM.z[c] + 300
d = P.hdist(lo0, la0, 109.2017, 23.0550); mx, _ = P.seg_maxdem(lo0, la0, 109.2017, 23.0550); H = max(mx + 50, zh)
t_out = (H - z0) / 4 + d / 15 + (H - zh) / 3
chk('中继建链完成时刻', r.ready, 180 + t_out + 30)
E_fly = 1.15 * (2 * d / 15) / 3600 + 23.5 * 9.81 * ((H - z0) + (H - zh)) / (0.72 * 3.6e6)
chk('中继往返飞行能耗', r.path.E_fly, E_fly)
print(f'   中继单架次最长服务 {(r.serve_end_max - r.ready)/60:.1f} min, 返回 {r.ret:.1f}, E={r.E:.4f}')
# 5) 直连：O01-S008 航迹，比较首个中断点离 O01 的水平距离
tr = comm.leg_track('O01', 'S008'); dl = comm.leg_direct('O01', 'S008')
import numpy as np
bad = np.where(~np.asarray(dl))[0]
dist_first = P.hdist(lo0, la0, tr.lon[bad[0]], tr.lat[bad[0]]) if len(bad) else float('nan')
print(f"   common: O01-S008 首个直连中断点距 O01 {dist_first:.0f} m（probe 约 4380 m），不可用比例 {len(bad)/len(dl):.3f}")
okp, blk, Lp = link((tr.lon[bad[0]], tr.lat[bad[0]], tr.alt[bad[0]]), G01p, L_TG)
print(f"   probe 在同一点判定可用={okp}（应为 0）")
print('\n总体结论:', '全部一致' if ok_all else '存在不一致，需排查')
