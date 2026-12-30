# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
import io, contextlib, csv
from collections import Counter
with contextlib.redirect_stdout(io.StringIO()):
    import probe_common as P
    from probe_q1 import qmax
BX = {b['id']: b for b in P.BOXES}
rows = list(csv.DictReader(open((__import__('pathlib').Path(__file__).resolve().parents[2] / '03_结果/q1/q1_batches.csv').as_posix(), encoding='utf-8-sig')))
err = []; cnt = Counter(); N = 0; Et = 0; Tt = 0; mix = Counter()
for r in rows:
    g, s = r['机型编号'], r['服务区编号']; T = P.TYPES[g]
    bx = [x.strip() for x in r['货箱编号列表'].split(',')]
    for b in bx:
        cnt[b] += 1
        if BX[b]['s'] != s: err.append(f"{r['架次编号']}: {b} 不属于 {s}")
    m = sum(BX[b]['w'] for b in bx); v = sum(BX[b]['v'] for b in bx); n = len(bx)
    if m > min(T['Q'], qmax(g, s)) + 1e-9: err.append(f"{r['架次编号']}: 超最大安全载荷 {m}")
    if v > T['V'] + 1e-9: err.append(f"{r['架次编号']}: 超体积 {v}")
    d1, H, hu, hd, t1, E1 = P.leg(g, 'O01', s, m); d2, H2, hu2, hd2, t2, E2 = P.leg(g, s, 'O01', 0)
    E = E1 + E2; tt = T['prep'] + T['load']*n + t1 + T['hb'] + T['hk']*n + t2
    if abs(E - float(r['架次能耗（kWh）'])) > 1e-3: err.append(f"{r['架次编号']}: 能耗 {E:.4f} vs {r['架次能耗（kWh）']}")
    if abs(tt - float(r['往返时间（s）'])) > 0.2: err.append(f"{r['架次编号']}: 往返时间 {tt:.1f} vs {r['往返时间（s）']}")
    if abs((1-E/T['E'])*100 - float(r['返航SOC（%）'])) > 0.01: err.append(f"{r['架次编号']}: SOC")
    if abs(m - float(r['总质量（kg）'])) > 1e-6 or abs(v - float(r['总体积（m³）'])) > 1e-6: err.append(f"{r['架次编号']}: 质量/体积列不符")
    N += 1; Et += E; Tt += tt; mix[g] += 1
miss = [b for b in BX if cnt[b] != 1]
print(f"N={N} {dict(mix)}  E={Et:.4f} kWh  T={Tt:.1f} s  货箱覆盖异常={miss}  违例={len(err)}")
for e in err[:20]: print('  ', e)
