# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""可行性割的论文用值：所选站组、所选换站方案的 T1 可行窗口及两端的割（命题 7-2）。

读换站方案逐 T1 的必要条件判定表（03_结果/compare/q3_sites/plan_feas.csv，提交包中取同级 支撑材料/ 下的同名文件），
对给定的站组与换站方案，给出：
- 窗口：通过必要条件的 T1 最小值、最大值与宽度；
- 下端的割：窗口下方最近的 T1 及其"无可行起飞"的服务区，以及违例服务区集合第一次变化处；
- 上端的割：窗口上方最近的 T1、超出硬时限的服务区、最早交付时刻与硬时限；严格条件最早不满足的 T1 与服务区；
- 服务时段：在 T1 结束服务的站（提前结束站）与其建链完成时刻；T1 之后才开始服务的站（接替站）及其建链完成时刻与 T1 之差 Δ。

    python cut_keys.py [--group <站址组前缀>] [--fam P1] [--t1 3000]      # 缺省取表中标记为采用的站组
输出：03_结果/compare/q3_cover/cut_keys.json（除"生成时间"外逐字节可复现；"键"为论文用的显示值，命名空间 q3.cut.sel）。
"""
import argparse
import csv
import hashlib
import json
import re
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]            # 02_代码 的上一级
SUP = ROOT.parent / '支撑材料'                         # 提交包布局：程序/ 与 支撑材料/ 同级（只读）
OUT = ROOT / '03_结果' / 'compare' / 'q3_cover' / 'cut_keys.json'


def two_layout(rel):
    """先找 03_结果/<rel>（开发布局），再找同级的 支撑材料/<rel>（提交包布局）。"""
    return next((p for p in (ROOT / '03_结果' / rel, SUP / rel) if p.exists()), ROOT / '03_结果' / rel)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def windows(s):
    """"W:[696,8178]；E:[725,1400]；N1:[2976,10352]" → {"W": (696, 8178), ...}"""
    return {k: (int(a), int(b)) for k, a, b in re.findall(r'(\w+):\[(-?\d+),(-?\d+)\]', str(s))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', default=None, help='站址组列的取值前缀；缺省取标记为采用的一组')
    ap.add_argument('--fam', default='P1', help='换站方案（字母 P 加编号）')
    ap.add_argument('--t1', type=int, default=3000, help='所选方案的 T1（报告其服务时段）')
    a = ap.parse_args()
    src = two_layout('compare/q3_sites/plan_feas.csv')
    allrows = list(csv.DictReader(open(src, encoding='utf-8-sig')))
    grp = a.group or next(g for g in dict.fromkeys(r['站址组'] for r in allrows) if g.endswith('（采用）'))
    rows = [r for r in allrows if r['站址组'].startswith(grp) and r['方案族'] == a.fam]
    assert rows, f'表中没有 {grp} / {a.fam}'
    rows.sort(key=lambda r: float(r['T1_s']))
    T = lambda r: int(round(float(r['T1_s'])))  # noqa: E731
    ok = [r for r in rows if r['判定'] == '通过必要条件']
    lo, hi = T(ok[0]), T(ok[-1])
    assert all(r['判定'] == '通过必要条件' for r in rows if lo <= T(r) <= hi), '可行 T1 不连续'
    k = OrderedDict([('fam', a.fam), ('lo', str(lo)), ('hi', str(hi)), ('w', str(hi - lo))])
    # 下端：窗口下方最近的 T1，以及违例服务区集合第一次变化处
    below = [r for r in rows if T(r) < lo][::-1]
    nofly = lambda r: re.findall(r'(S\d{3})\(无可行起飞\)', r['单站直达违例'])  # noqa: E731
    if below:
        k['lo_bad'], k['lo_bad_s'] = str(T(below[0])), '、'.join(nofly(below[0]))
        nxt = next((r for r in below[1:] if nofly(r) != nofly(below[0])), None)
        if nxt is not None:
            k['lo_bad2'], k['lo_bad2_s'] = str(T(nxt)), '、'.join(nofly(nxt))
        planbad = [r for r in below if r['判定'] == '中继计划不可行']
        if planbad:
            k['plan_bad_max'] = str(T(planbad[0]))
    # 上端：窗口上方最近的 T1（超出硬时限的服务区、最早交付、硬时限），严格条件最早不满足处
    above = [r for r in rows if T(r) > hi]
    if above:
        mo = re.findall(r'(S\d{3})\((\d+)>(\d+)\)', above[0]['单站直达违例'])
        k['hi_bad'], k['hi_s'] = str(T(above[0])), '、'.join(m[0] for m in mo)
        if mo:
            k['hi_deliv'], k['hi_D'] = mo[0][1], mo[0][2]
        st = next((r for r in above if r['判定'] == '不可行(严格)'), None)
        if st is not None:
            k['strict'], k['strict_s'] = str(T(st)), '、'.join(st['严格条件违例'].split())
    # 服务时段：提前结束的站（服务结束 = T1）与接替站（T1 之后才建链完成）
    w_lo = windows(ok[0]['各站服务窗'])
    early = next(s for s, (_, e) in w_lo.items() if e == lo)
    late = next(s for s, (b, _) in w_lo.items() if b > lo)
    k['early'], k['early_on'] = early, str(w_lo[early][0])
    k['late'], k['Delta'] = late, str(w_lo[late][0] - lo)
    sel = next((r for r in rows if T(r) == a.t1), None)
    if sel is not None:
        w = windows(sel['各站服务窗'])
        k['t1'], k['late_on_t1'] = str(a.t1), str(w[late][0])
    res = OrderedDict()
    res['说明'] = ('换站方案逐 T1 的必要条件判定：通过必要条件的 T1 构成可行窗口；窗口下方的违例是提前结束服务的站独占的交接'
                 '在其服务时段内没有可行起飞时刻，窗口上方的违例是接替站独占的交接最早交付晚于硬时限（命题 7-2 的割）。'
                 '服务时段取各计划的最长服务窗。')
    res['生成时间'] = time.strftime('%Y-%m-%d %H:%M:%S')
    res['输入SHA256'] = OrderedDict([('compare/q3_sites/plan_feas.csv', sha256(src))])
    res['站址组'], res['换站方案'] = ('所选站组' if a.group is None else a.group), a.fam
    res['逐T1'] = [OrderedDict(T1_s=T(r), 判定=r['判定'], 各站服务窗=r['各站服务窗'], 单站直达违例=r['单站直达违例'],
                              严格条件违例=r['严格条件违例']) for r in rows]
    res['键'] = OrderedDict(('q3.cut.sel.' + kk, v) for kk, v in k.items())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    for kk, v in res['键'].items():
        print(kk, '=', v)


if __name__ == '__main__':
    main()
