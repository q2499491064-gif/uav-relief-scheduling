# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""独立复核（不依赖 02_代码）：运输架次表 + 逐箱交付表
用法：python indep_check_transport.py <sorties.csv> <deliveries.csv>"""
import sys, io, contextlib, csv, math
from collections import defaultdict
with contextlib.redirect_stdout(io.StringIO()):
    import probe_common as P
def tchg(s, Tf): return Tf*(0.65*(0.9-s)/0.9+0.35) if s < 0.9 else Tf*0.35*(1-s)/0.1
sor_path, del_path = sys.argv[1], sys.argv[2]
S = list(csv.DictReader(open(sor_path, encoding='utf-8-sig')))
D = list(csv.DictReader(open(del_path, encoding='utf-8-sig')))
BX = {b['id']: b for b in P.BOXES}
UT = {'U01':'A','U02':'A','U03':'A','U04':'A','U05':'B','U06':'B','U07':'C','U08':'C'}
err = []; Cb = {}; Etot = 0; Cmax = 0; seen = defaultdict(list)
dcol = [c for c in S[0] if '货箱' in c and '列表' in c][0]
for r in S:
    pid, u, g, bat = r['架次编号'], r['无人机编号'], r['机型编号'], r['电池编号']
    T = P.TYPES[g]
    if UT.get(u) != g: err.append(f'{pid}: 无人机{u}机型不符')
    if not bat.startswith('B' + g): err.append(f'{pid}: 电池{bat}机型不符')
    route = r['访问服务区顺序'].split('-'); stops = route[1:-1]
    boxes = [x.strip() for x in r[dcol].split(',') if x.strip()]
    for b in boxes: seen[b].append(pid)
    by = defaultdict(list)
    for b in boxes: by[BX[b]['s']].append(b)
    if set(by) != set(stops): err.append(f'{pid}: 货箱服务区与路线不符 {set(by)} vs {stops}')
    m = sum(BX[b]['w'] for b in boxes); v = sum(BX[b]['v'] for b in boxes)
    if m > T['Q'] + 1e-9: err.append(f'{pid}: 超载 {m}')
    if v > T['V'] + 1e-9: err.append(f'{pid}: 超体积 {v:.3f}')
    t = float(r['开始时刻（s）']) + T['prep'] + T['load']*len(boxes); q = m; E = 0
    for a, b in zip(route[:-1], route[1:]):
        d, H, hu, hd, tt, e = P.leg(g, a, b, q); E += e; t += tt
        if b != 'O01':
            t += T['hb'] + T['hk']*len(by[b])
            for x in by[b]: Cb[x] = t
            q -= sum(BX[x]['w'] for x in by[b])
    if E > (1-T['rho'])*T['E'] + 1e-9: err.append(f'{pid}: 能耗超限 {E:.4f}')
    if abs(E - float(r['架次能耗（kWh）'])) > 1e-3: err.append(f'{pid}: 能耗不符 {E:.4f} vs {r["架次能耗（kWh）"]}')
    if abs(t - float(r['返回O01时刻（s）'])) > 0.2: err.append(f'{pid}: 返回时刻不符 {t:.1f} vs {r["返回O01时刻（s）"]}')
    r['_ret'] = t; r['_soc'] = 1 - E/T['E']; r['_E'] = E; Etot += E; Cmax = max(Cmax, t)
# 每箱恰好一次
for b in BX:
    if len(seen[b]) != 1: err.append(f'货箱 {b} 出现 {len(seen[b])} 次')
# 交付表一致 + 硬时限
for r in D:
    b = r['货箱编号']
    if b in Cb and abs(Cb[b] - float(r['交付完成时刻（s）'])) > 0.2: err.append(f'{b}: 交付时刻不符 {Cb[b]:.1f} vs {r["交付完成时刻（s）"]}')
for b, x in BX.items():
    if b not in Cb: continue
    hard = min([x['dl']] if x['first'] else [math.inf] + []) if x['first'] else math.inf
    if x['typ'] == '医疗物资': hard = min(hard, x['due'])
    if Cb[b] > hard + 1e-6: err.append(f'{b}: 违反硬时限 {Cb[b]:.1f} > {hard}')
# 无人机、电池不重叠（左闭右开）
for key, span in (('无人机编号', lambda r: r['_ret']), ('电池编号', lambda r: r['_ret'] + tchg(r['_soc'], P.TYPES[r['机型编号']]['Tf']))):
    grp = defaultdict(list)
    for r in S: grp[r[key]].append((float(r['开始时刻（s）']), span(r), r['架次编号']))
    for k, lst in grp.items():
        lst.sort()
        for (s1, e1, p1), (s2, e2, p2) in zip(lst, lst[1:]):
            if s2 < e1 - 1e-6: err.append(f'{key}{k}: {p1} 与 {p2} 重叠 ({s2:.1f} < {e1:.1f})')
W = sum(x['pri'] for x in BX.values())
F1 = sum(BX[b]['pri']*max(0, Cb[b]-BX[b]['due']) for b in Cb); F2 = sum(BX[b]['pri']*Cb[b] for b in Cb)/W
print(f"架次 {len(S)}；总能耗 {Etot:.4f} kWh；Cmax {Cmax:.1f} s；F1 {F1:.1f}；F2 {F2:.2f} s；已交付 {len(Cb)}/80")
print("违例数:", len(err)); [print('  ', e) for e in err[:30]]
