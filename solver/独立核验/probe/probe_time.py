# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from probe_common import *
SITES = [f"S{i:03d}" for i in range(1,16)]
def tchg(s, Tf):
    return Tf*(0.65*(0.9-s)/0.9 + 0.35) if s < 0.9 else Tf*0.35*(1-s)/0.1
print("单点往返（t=0 开始准备，携带首批 MED+WAT 两箱=17kg）：到达时刻 / 交接完成 / 返回 / 能耗 / 返航SOC / 充电时长")
for s in SITES:
    out = []
    for g in 'ABC':
        T = TYPES[g]; n = 2; q = 17
        d1, H, hu, hd, t1, E1 = leg(g, 'O01', s, q)
        d2, H2, hu2, hd2, t2, E2 = leg(g, s, 'O01', 0)
        tk = T['prep'] + T['load']*n
        arr = tk + t1; done = arr + T['hb'] + T['hk']*n; ret = done + t2
        soc = 1 - (E1+E2)/T['E']
        out.append(f"{g}: 达{arr:5.0f} 交{done:5.0f} 回{ret:5.0f} E{E1+E2:.2f} SOC{soc*100:4.1f}% 充{tchg(soc, T['Tf']):5.0f}")
    print(s, ' | '.join(out))
# 中继：到悬停点所需时间与能耗
R = dict(m=23.5, vc=15, Pc=1.15, E=3.2, rho=0.2, prep=180, link=30, turn=300, vu=4, vd=3, eta=0.72, Ph=1.05, Pcom=0.05)
def relay_leg(lon, lat, zh):
    lo0, la0, z0 = NODES['O01']
    d = hdist(lo0, la0, lon, lat); mx, _ = seg_maxdem(lo0, la0, lon, lat); H = max(mx + 50, zh)
    t_out = (H - z0)/R['vu'] + d/R['vc'] + (H - zh)/R['vd']
    t_back = (H - zh)/R['vu'] + d/R['vc'] + (H - z0)/R['vd']
    E_fly = R['Pc']*(2*d/R['vc'])/3600 + R['m']*G*((H - z0) + (H - zh))/(R['eta']*3.6e6)
    return d, H, t_out, t_back, E_fly
print()
for name, (lon, lat, zh) in {'西北站(300m AGL)': (109.2017, 23.0550, 905), '西北站(200m AGL)': (109.2017, 23.0522, 777),
                             '东站': (109.2822, 23.0300, 608), 'S004站': (109.2239, 23.0994, 604)}.items():
    d, H, to, tb, Ef = relay_leg(lon, lat, zh)
    ready = R['prep'] + to + R['link']
    Eserv = R['E']*(1-R['rho']) - Ef
    Tserv = Eserv/(R['Ph'] + R['Pcom'])*3600 - R['link']
    print(f"{name}: 距O01 {d/1000:.2f}km 巡航海拔{H:.0f} 去程{to:.0f}s 最早建链完成 {ready:.0f}s  往返飞行能耗{Ef:.3f}kWh  单架次最长服务 {Tserv/60:.0f} min")
print("\n总需求：", sum(b['w'] for b in BOXES), 'kg；首批+医疗(3600s内):',
      [(b['id']) for b in BOXES if (b['first'] and b['dl']==3600) or (b['typ']=='医疗物资' and b['due']==3600)])
