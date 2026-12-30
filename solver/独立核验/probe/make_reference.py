# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
import io, contextlib, csv
with contextlib.redirect_stdout(io.StringIO()):
    from probe_common import *
    from probe_q1 import roundtrip, qmax
SITES = [f"S{i:03d}" for i in range(1,16)]
with open('参考值_O01往返航段.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['服务区','水平距离d_m','航段最高DEM_m','巡航海拔H_m','去程爬升h+_m','去程下降h-_m',
                'A空载往返能耗kWh','B空载往返能耗kWh','C空载往返能耗kWh','A满载往返能耗kWh','B满载往返能耗kWh','C满载往返能耗kWh',
                'A最大安全载荷kg','B最大安全载荷kg','C最大安全载荷kg'])
    for s in SITES:
        d, H, hu, hd, t, E = leg('A', 'O01', s, 0)
        row = [s, round(d,1), round(H-50,1), round(H,1), round(hu,1), round(hd,1)]
        row += [round(roundtrip(g, s, 0)[0], 4) for g in 'ABC']
        row += [round(roundtrip(g, s, TYPES[g]['Q'])[0], 4) for g in 'ABC']
        row += [round(qmax(g, s), 2) for g in 'ABC']
        w.writerow(row)
# 服务区之间航段
with open('参考值_服务区间航段.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['起点','终点','水平距离d_m','航段最高DEM_m','巡航海拔H_m','爬升h+_m','下降h-_m'])
    for a in SITES:
        for b in SITES:
            if a == b: continue
            d, H, hu, hd, t, E = leg('A', a, b, 0)
            w.writerow([a, b, round(d,1), round(H-50,1), round(H,1), round(hu,1), round(hd,1)])
print(open('参考值_O01往返航段.csv', encoding='utf-8-sig').read())
