# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""独立抽检：用 probe 独立实现核对 common 输出的 legs 表（03_结果/common/legs.csv）。
用法：python spotcheck_legs.py [legs.csv 路径]
自动识别列名中包含 起点/终点/from/to、距离/d_m、最高/maxdem、巡航/H 的列。"""
import sys, io, contextlib, csv, math
with contextlib.redirect_stdout(io.StringIO()):
    from probe_common import NODES, hdist, seg_maxdem

path = sys.argv[1] if len(sys.argv) > 1 else (__import__('pathlib').Path(__file__).resolve().parents[2] / '03_结果/common/legs.csv').as_posix()
rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
cols = rows[0].keys()
def pick(*keys):
    for c in cols:
        lc = c.lower()
        if any(k in lc for k in keys): return c
    return None
cf, ct = pick('起点', 'from', 'src', 'a'), pick('终点', 'to', 'dst', 'b')
cd, cm, ch = pick('距离', 'd_m', 'dist'), pick('最高', 'maxdem', 'dem_max'), pick('巡航', 'h_cruise', 'cruise')
print("识别列:", cf, ct, cd, cm, ch)
worst = {'d': 0, 'm': 0, 'h': 0}; n = 0
for r in rows:
    a, b = r[cf].strip(), r[ct].strip()
    if a not in NODES or b not in NODES or a == b: continue
    la, lb = NODES[a], NODES[b]
    d = hdist(la[0], la[1], lb[0], lb[1]); mx, _ = seg_maxdem(la[0], la[1], lb[0], lb[1])
    if cd: worst['d'] = max(worst['d'], abs(float(r[cd]) - d) / d)
    if cm: worst['m'] = max(worst['m'], abs(float(r[cm]) - mx))
    if ch: worst['h'] = max(worst['h'], abs(float(r[ch]) - (mx + 50)))
    n += 1
print(f"核对 {n} 条航段：距离最大相对误差 {worst['d']:.2e}；最高DEM最大偏差 {worst['m']:.2f} m；巡航海拔最大偏差 {worst['h']:.2f} m")
print("结论:", "通过" if worst['d'] < 1e-3 and worst['m'] < 0.05 and worst['h'] < 0.05 else "存在差异，需排查")
