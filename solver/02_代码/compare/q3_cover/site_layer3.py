# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""选址模型第 3 层指标（中继往返飞行能耗）的两组对照：按实际采用的站位（经度、纬度、离地高度）逐站计算，两组同源同口径。

中继往返飞行能耗 = 巡航功率 × 往返巡航时间 + 爬升附加能耗（common.relay.relay_path 的 E_fly，与选址模型第 3 层相同；
不含悬停服务，与服务时长无关）。每组三站求和。另给两组之差占问题三主答案总能耗的百分比。

输入：03_结果/compare/q3_cover/fig_sites_stations.csv（两组各站的站位）、03_结果/q3/metrics.json（主答案总能耗）、
      03_结果/q3/stations.csv（主答案站位，据此认定所选站组）；
      提交包中取同级 支撑材料/ 下的同名文件。
输出：03_结果/compare/q3_cover/site_layer3.json（除"生成时间"外逐字节可复现；"键"为论文用的显示值）。

    python site_layer3.py
"""
import csv
import hashlib
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]            # 02_代码 的上一级
sys.path.insert(0, str(ROOT / '02_代码'))
from common.relay import relay_path  # noqa: E402

SUP = ROOT.parent / '支撑材料'
OUT = ROOT / '03_结果' / 'compare' / 'q3_cover' / 'site_layer3.json'
SITE_CN = {'W': '西站', 'E': '东站', 'N': '北站'}          # 站位编号首字母 → 论文站名


def two_layout(rel):
    return next((p for p in (ROOT / '03_结果' / rel, SUP / rel) if p.exists()), ROOT / '03_结果' / rel)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


ST = two_layout('compare/q3_cover/fig_sites_stations.csv')
MET = two_layout('q3/metrics.json')
SEL = two_layout('q3/stations.csv')                   # 主答案的站位：用来判断哪一组是所选站组
sel_pos = {(round(float(r['经度']), 5), round(float(r['纬度']), 5)) for r in csv.DictReader(open(SEL, encoding='utf-8-sig'))}
rows = list(csv.DictReader(open(ST, encoding='utf-8-sig')))
lab = {}
for g in dict.fromkeys(r['组'] for r in rows):
    pos = {(round(float(r['经度']), 5), round(float(r['纬度']), 5)) for r in rows if r['组'] == g}
    lab[g] = '所选站组' if pos == sel_pos else '备选站组'
assert sorted(lab.values()) == ['备选站组', '所选站组'], lab
suffix = {g: ('all' if g == 'ALL' else 'wen1') for g in lab}   # 键名后缀沿用数据中的组名
per = OrderedDict()
for r in rows:
    e = relay_path(float(r['经度']), float(r['纬度']), float(r['离地高度m'])).E_fly
    per.setdefault(lab[r['组']], []).append(OrderedDict(站=SITE_CN[r['显示名'][0]], 离地高度_m=float(r['离地高度m']),
                                                      往返飞行能耗_kWh=round(e, 6)))
tot = OrderedDict((g, sum(s['往返飞行能耗_kWh'] for s in v)) for g, v in per.items())
m = json.loads(MET.read_text(encoding='utf-8'))
E_main = float(m['总能耗_kWh'])
dE = abs(tot['所选站组'] - tot['备选站组'])
res = OrderedDict()
res['说明'] = '选址模型第 3 层指标（中继往返飞行能耗，不含悬停服务）按实际站位逐站计算，两组同一公式；差值占问题三主答案总能耗的百分比。'
res['生成时间'] = time.strftime('%Y-%m-%d %H:%M:%S')
res['输入SHA256'] = OrderedDict([('compare/q3_cover/fig_sites_stations.csv', sha256(ST)), ('q3/metrics.json', sha256(MET)),
                                 ('q3/stations.csv', sha256(SEL))])
res['各站'] = per
res['各组合计_kWh'] = OrderedDict((g, round(v, 6)) for g, v in tot.items())
res['主答案总能耗_kWh'] = E_main
res['键'] = OrderedDict([(f'q3.l3.E_{suffix[g]}', f'{tot[lab[g]]:.3f}') for g in lab]
                       + [('q3.l3.dE', f'{dE:.3f}'), ('q3.l3.dE_pct', f'{100 * dE / E_main:.1f}')])
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
for k, v in res['键'].items():
    print(k, '=', v)
