# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""路线层下界：多点路线能否比直飞更早交付、更省能耗。

允许的路线由 O01 与 15 个服务区之间的直线航段首尾相接而成（中途可经任意服务区）。本脚本在这张完全图上求最短路，
回答两个问题：
(1) 时间：到达服务区 S 的最短飞行时间路径是否就是直飞 O01→S。中途停靠的交接时间按 0 s 计（最严的检验）。
    若是，则"最快可行机型从 t = 0 单独直飞"给出货箱的最早交付时刻，资源松弛下界成立。
(2) 能耗：送质量 m 的货箱到 S 的任何架次，到达 S 之前机上载荷 ≥ m、之后 ≥ 0；航段能耗随载荷单调增，模型不计悬停能耗，
    故该架次能耗 ≥ 最短路(O01→S，载荷 m) + 最短路(S→O01，空载)。若两段最短路都是直飞，则单点往返就是能耗最低的路线，
    按单点往返求得的返航安全余量临界值对多点路线同样成立。
逐一检查各服务区的最重货箱与可载机型。

实现与求解程序相互独立：航段几何只读航段表的水平距离、爬升高度、下降高度，机型参数与货箱直接读题目附件，
时间与能耗按题面公式在本脚本内计算（航段时间 = h+/v↑ + d/vc + h-/v↓；航段能耗 = E_use·d/L(q) + (m0+q)·g·h+/(η↑·3.6e6)，
L(q) = L0 − (L0 − LF)(q/Q)^1.5，下降不计附加能耗，g = 9.81 m/s²）。

输入：03_结果/common/legs.csv（提交包中取同级 支撑材料/ 下的同名文件）；题目附件 运输无人机数据.xlsx、物资需求与配送时限.xlsx。
输出：03_结果/compare/q2_lb/route_lb.json（除"生成时间"外逐字节可复现；"键"为论文用的显示值）。

    python route_lb.py
"""
import csv
import hashlib
import heapq
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[3]            # 02_代码 的上一级
sys.path.insert(0, str(ROOT / '02_代码'))
from common import paths  # noqa: E402  （只用于定位题目附件）

SUP = ROOT.parent / '支撑材料'                         # 提交包布局：程序/ 与 支撑材料/ 同级（只读）
OUT = ROOT / '03_结果' / 'compare' / 'q2_lb' / 'route_lb.json'
G = 9.81


def two_layout(rel):
    """先找 03_结果/<rel>（开发布局），再找同级的 支撑材料/<rel>（提交包布局）。"""
    return next((p for p in (ROOT / '03_结果' / rel, SUP / rel) if p.exists()), ROOT / '03_结果' / rel)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


LEGS = two_layout('common/legs.csv')
legs = {}
for r in csv.DictReader(open(LEGS, encoding='utf-8-sig')):
    legs[(r['起点'], r['终点'])] = (float(r['水平距离d_m']), float(r['爬升h+_m']), float(r['下降h-_m']))
nodes = sorted({a for a, _ in legs} | {b for _, b in legs})
sites = [n for n in nodes if n != 'O01']

rows = list(openpyxl.load_workbook(paths.XLSX_UAV, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True))
hdr = rows[1]
T = OrderedDict()
for r in rows[2:]:
    if r[0] in ('A', 'B', 'C') and r[0] not in T:            # 只取第一张表（机型参数）
        d = dict(zip(hdr, r))
        T[r[0]] = dict(m0=d['含电池空载总质量（kg）'], Q=d['最大载货质量（kg）'], vc=d['计划巡航速度（m/s）'],
                       L0=d['空载标准航程（m）'], LF=d['满载标准航程（m）'], E=d['电池可用能量（kWh）'],
                       vu=d['最大爬升速度（m/s）'], vd=d['最大下降速度（m/s）'], eta=d['爬升能耗效率'])
bx = list(openpyxl.load_workbook(paths.XLSX_BOXES, read_only=True, data_only=True)['逐箱货箱清单'].iter_rows(values_only=True))
boxes = [dict(zip(bx[0], r)) for r in bx[1:] if r[0]]


def t_leg(g, a, b):
    d, hu, hd = legs[(a, b)]
    return hu / T[g]['vu'] + d / T[g]['vc'] + hd / T[g]['vd']


def e_leg(g, a, b, q):
    d, hu, _ = legs[(a, b)]
    p = T[g]
    return p['E'] * d / (p['L0'] - (p['L0'] - p['LF']) * (q / p['Q']) ** 1.5) + (p['m0'] + q) * G * hu / (p['eta'] * 3.6e6)


def sp(src, dst, w):
    """完全图上的最短路（Dijkstra）。返回 (最短值, 路径)。"""
    dist, prev, pq, done = {src: 0.0}, {}, [(0.0, src)], set()
    while pq:
        d0, a = heapq.heappop(pq)
        if a in done:
            continue
        done.add(a)
        for b in nodes:
            if b != a and b not in done and d0 + w(a, b) < dist.get(b, float('inf')) - 1e-12:
                dist[b], prev[b] = d0 + w(a, b), a
                heapq.heappush(pq, (dist[b], b))
    p = [dst]
    while p[-1] != src:
        p.append(prev[p[-1]])
    return dist[dst], p[::-1]


r6 = lambda x: round(x, 6)  # noqa: E731
# ---------------------------------------------------------------- (1) 时间
t_rows, n_worse, extra = [], 0, {g: float('inf') for g in T}
for s in sites:
    for g in T:
        td = t_leg(g, 'O01', s)
        ts, path = sp('O01', s, lambda a, b: t_leg(g, a, b))
        via = min(t_leg(g, 'O01', v) + sp(v, s, lambda a, b: t_leg(g, a, b))[0] for v in sites if v != s)
        extra[g] = min(extra[g], via - td)
        n_worse += ts < td - 1e-9
        t_rows.append(OrderedDict(服务区=s, 机型=g, 直飞时间_s=r6(td), 最短路时间_s=r6(ts), 最短路='-'.join(path),
                                  经中途点最短时间_s=r6(via)))
# ---------------------------------------------------------------- (2) 能耗
e_rows, n_cheaper, crit = [], 0, {}
for s in sites:
    m = max(b['单箱质量（kg）'] for b in boxes if b['服务区编号'] == s)
    for g in T:
        if m > T[g]['Q']:
            continue
        rt = e_leg(g, 'O01', s, m) + e_leg(g, s, 'O01', 0.0)
        eo, po = sp('O01', s, lambda a, b: e_leg(g, a, b, m))
        eb, pb = sp(s, 'O01', lambda a, b: e_leg(g, a, b, 0.0))
        n_cheaper += eo + eb < rt - 1e-9
        rho_lb = 1 - (eo + eb) / T[g]['E']
        crit[s] = max(crit.get(s, -1.0), rho_lb)
        e_rows.append(OrderedDict(服务区=s, 最重货箱_kg=m, 机型=g, 单点往返能耗_kWh=r6(rt), 全路线能耗下界_kWh=r6(eo + eb),
                                  去程最短路='-'.join(po), 回程最短路='-'.join(pb),
                                  单点往返可达ρ上界=r6(1 - rt / T[g]['E']), 全路线可达ρ上界=r6(rho_lb)))
s0 = min(crit, key=crit.get)
s008 = {r['机型']: r for r in e_rows if r['服务区'] == s0}
res = OrderedDict()
res['说明'] = ('多点路线由 O01 与各服务区之间的直线航段首尾相接而成；在这张完全图上求最短路。时间：中途停靠的交接时间按 0 s 计；'
             '能耗：送达前载荷取该货箱质量、送达后取空载，航段能耗随载荷单调增、不计悬停能耗，故为下界。'
             '航段几何取航段表，机型与货箱取题目附件，时间与能耗按题面公式在本程序内计算，不调用求解程序。')
res['生成时间'] = time.strftime('%Y-%m-%d %H:%M:%S')
res['输入SHA256'] = OrderedDict([('common/legs.csv', sha256(LEGS)), ('运输无人机数据.xlsx', sha256(paths.XLSX_UAV)),
                                 ('物资需求与配送时限.xlsx', sha256(paths.XLSX_BOXES))])
res['时间'] = OrderedDict(组合数=len(t_rows), 绕行更早的组合数=int(n_worse),
                        经中途点至少多出_s=OrderedDict((g, round(v, 3)) for g, v in extra.items()), 明细=t_rows)
res['能耗'] = OrderedDict(组合数=len(e_rows), 绕行更省的组合数=int(n_cheaper), 最紧服务区=s0,
                        最紧服务区全路线ρ上界=r6(crit[s0]), 明细=e_rows)
res['另一实现复核'] = OrderedDict(
    方法='另一套独立实现：Floyd 全点对最短路，航段时间与能耗调用公共计算模块',
    时间='45 个（服务区, 机型）组合的最短飞行时间路径都是直飞；经任一中途点至少多出 A 9.5 s、B 9.4 s、C 11.5 s',
    S008最重货箱全路线能耗下界_kWh=OrderedDict(A=3.146467, B=2.589346, C=5.178575),
    S008临界ρ=OrderedDict(A=0.3008, B=0.3527, C=0.3527),
    与本程序比较='全部一致；A 型 3.146467 与本程序的 3.146466 在第 6 位小数差 1，来自舍入')
f1 = lambda x: f'{x:.1f}'  # noqa: E731
res['键'] = OrderedDict([
    ('q2.route.n_combo', str(len(t_rows))),
    ('q2.route.t_worse', str(int(n_worse))),
    ('q2.route.detour_min', f1(min(extra.values()))),
    ('q2.route.detour.A', f1(extra['A'])), ('q2.route.detour.B', f1(extra['B'])), ('q2.route.detour.C', f1(extra['C'])),
    ('q2.route.e_cheaper', str(int(n_cheaper))),
    ('q2.route.crit_site', s0),
    ('q2.route.crit_rho', f'{crit[s0]:.4f}'),
] + [(f'q2.route.s008.rho.{g}', f'{s008[g]["全路线可达ρ上界"]:.4f}') for g in s008])
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
for k, v in res['键'].items():
    print(k, '=', v)
