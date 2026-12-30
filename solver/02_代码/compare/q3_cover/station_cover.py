# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题三站址的接入覆盖、交接悬停点独占关系与单站失效影响。

用途：
  - 问题三的站表、"任意两站都不够"、单站失效表，以及论文正文中的覆盖类数字；
  - 站址覆盖图（fig07_q3_sites：站点覆盖与独占关系）的绘图数据。
口径：各服务区 O01 往返航段上直连不可用的采样点（common.comm.leg_track，航迹采样：水平 ≤ 10 m、垂直 ≤ 5 m）为"需求点"；
      接入、回传、直连的可用性与损耗只调用 common.comm，不另写物理。
输入（只读）：备选站组 03_结果/_backup/q3_ALL_P7_T1400/stations.csv；所选站组（问题三主答案）03_结果/q3/stations.csv。
输出：03_结果/compare/q3_cover/ 下的 station_cover_ALL.csv、station_cover_WEN1.csv、station_failure.csv、fig_sites_*.csv；
      各列含义见同目录 README_station_cover.md。另在屏幕打印站表（Markdown）。

用法：python station_cover.py                      （两组，写文件）
      python station_cover.py --only <stations.csv>  （任一站点文件，只打印不写文件）
"""
import argparse
import csv
import itertools
import os
import sys
from pathlib import Path

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'                                           # 数值库单线程
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / '02_代码'))
import numpy as np                                                 # noqa: E402
from common import scenario as sc                                  # noqa: E402
from common import comm                                            # noqa: E402

OUT = ROOT / '03_结果' / 'compare' / 'q3_cover'
# 两组站址（09-25 起问题三主答案改用第二组，其站址即 03_结果/q3/stations.csv；第一组取其备份）。组名、文件名沿用数据中的写法。
GROUPS = [('ALL', 'ALL', ROOT / '03_结果' / '_backup' / 'q3_ALL_P7_T1400' / 'stations.csv'),
          ('W/E/N1', 'WEN1', ROOT / '03_结果' / 'q3' / 'stations.csv')]
TOL = 1e-9


def wcsv(name, header, rows):
    with open(OUT / name, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f'写出 {OUT.name}/{name}：{len(rows)} 行')


def hard_dl(s):
    """服务区 s 上货箱的最早硬时限（没有则 None）。"""
    v = [b.hard_dl for b in (sc.BOXES[i] for i in sc.BOXES_BY_SITE[s]) if b.hard_dl is not None and np.isfinite(b.hard_dl)]
    return min(v) if v else None


def load_stations(path, group):
    ST = []
    for r in csv.DictReader(open(path, encoding='utf-8-sig')):
        if r.get('显示名'):
            disp = r['显示名']
        else:
            disp = r['站名'].rsplit('-', 1)[-1] + '″' if group == 'ALL' else r['站名']
        pos = (float(r['经度']), float(r['纬度']), float(r['悬停海拔m']))
        ST.append(dict(name=r['站名'], disp=disp, pos=pos, agl=float(r['离地高度m']),
                       bh_margin=comm.L_RG - comm.path_loss(pos, comm.G01)[0]))
    return ST


# ---------------------------------------------------------------- 与站点无关的部分
NEED, HOVER, HOVER_DIRECT = {}, {}, {}
for s in sc.SITES:
    P = np.concatenate([comm.leg_track('O01', s).P, comm.leg_track(s, 'O01').P])
    d = np.concatenate([comm.leg_direct('O01', s), comm.leg_direct(s, 'O01')])
    NEED[s] = P[~d]
    HOVER[s] = comm.hover_pos(s)
    HOVER_DIRECT[s] = bool(comm.direct_ok_many(np.array([HOVER[s]]))[0])
RELAY_SITES = [s for s in sc.SITES if len(NEED[s]) or not HOVER_DIRECT[s]]


def analyse(ST):
    names = [t['disp'] for t in ST]
    cov = {s: {t['disp']: (comm.access_ok_many(NEED[s], t['pos']) if len(NEED[s]) else np.zeros(0, bool)) for t in ST}
           for s in sc.SITES}
    hmargin = {s: {t['disp']: comm.L_TR - comm.path_loss(HOVER[s], t['pos'])[0] for t in ST} for s in sc.SITES}
    hcov = {s: ([] if HOVER_DIRECT[s] else [t['disp'] for t in ST if comm.access_ok_many(np.array([HOVER[s]]), t['pos'])[0]])
            for s in sc.SITES}
    miss = {(a, b): {s: int((~(cov[s][a] | cov[s][b])).sum()) for s in sc.SITES if len(NEED[s])}
            for a, b in itertools.combinations(names, 2)}
    allmiss = {s: int((~np.any([cov[s][n] for n in names], axis=0)).sum()) for s in sc.SITES if len(NEED[s])}
    st = {}
    for t in ST:
        n = t['disp']
        full = [s for s in RELAY_SITES if len(NEED[s]) and cov[s][n].all()]
        part = [(s, float(cov[s][n].mean())) for s in RELAY_SITES if len(NEED[s]) and 0 < cov[s][n].mean() < 1]
        excl = [s for s in RELAY_SITES if hcov[s] == [n]]
        excl36 = [s for s in excl if hard_dl(s) is not None and hard_dl(s) <= 3600 + TOL]
        covered = [s for s in RELAY_SITES if n in hcov[s]]
        others = [m for m in names if m != n]
        lost_leg = [s for s in RELAY_SITES if len(NEED[s]) and s not in excl and
                    bool((cov[s][n] & ~np.any([cov[s][m] for m in others], axis=0)).any())]
        st[n] = dict(full=full, part=part, excl=excl, excl36=excl36, lost_leg=lost_leg,
                     hmin=min((hmargin[s][n] for s in covered), default=None))
    return dict(names=names, cov=cov, hmargin=hmargin, hcov=hcov, miss=miss, allmiss=allmiss, st=st)


def print_md(group, ST, A):
    print(f'\n==== {group}')
    print('| 站 | 位置，离地高度 | 回传余量 | 完整覆盖的服务区 | 部分覆盖 |')
    print('|---|---|---|---|---|')
    for t in ST:
        x = A['st'][t['disp']]
        part = '，'.join(f'{s} {f * 100:.0f}%' for s, f in x['part']) or '—'
        print(f"| {t['disp']} | ({t['pos'][0]:.5f}, {t['pos'][1]:.5f})，{t['agl']:.0f} m | {t['bh_margin']:.2f} dB | "
              f"{'、'.join(x['full'])} | {part} |")
    for (a, b), m in A['miss'].items():
        m = {s: k for s, k in m.items() if k}
        print(f'  {a} + {b}: 共漏 {sum(m.values())} 点', m)
    print('  三站合计漏：', sum(A['allmiss'].values()))
    print('  交接悬停点覆盖站：', {s: A['hcov'][s] for s in RELAY_SITES})
    print('| 失效站（回传余量） | 失去交接覆盖的服务区 | 其中 3600 s 硬时限 | 另有航段需求点失去覆盖的服务区 |')
    print('|---|---|---|---|')
    for t in ST:
        x = A['st'][t['disp']]
        print(f"| {t['disp']}（{t['bh_margin']:.2f} dB） | {'、'.join(x['excl']) or '—'}（{len(x['excl'])}） | "
              f"{'、'.join(x['excl36']) or '—'}（{len(x['excl36'])}） | {'、'.join(x['lost_leg']) or '—'} |")
    red = [s for s in RELAY_SITES if len(A['hcov'][s]) >= 2]
    print('  交接悬停点有冗余（≥ 2 站）的服务区：', red, f'{len(red)}/{len(RELAY_SITES)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='只分析这个站点文件并打印，不写文件')
    a = ap.parse_args()
    if a.only:
        ST = load_stations(a.only, 'ALL' if 'ALL' in open(a.only, encoding='utf-8-sig').read() else 'other')
        print_md(a.only, ST, analyse(ST))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    rows_st, rows_area, rows_pair, rows_miss, rows_fail = [], [], [], [], []
    for group, tag, path in GROUPS:
        ST = load_stations(path, group)
        A = analyse(ST)
        print_md(group, ST, A)
        names, pairs = A['names'], list(A['miss'])
        # ---- station_cover_<tag>.csv：每个服务区一行
        head = ['服务区', '经度', '纬度', '地面海拔m', '悬停海拔m', '最早硬时限s', '全程直连', '航段需求点数',
                '悬停点覆盖站', '覆盖站数', '冗余', '独占站']
        for n in names:
            head += [f'悬停点覆盖_{n}', f'悬停点接入余量dB_{n}', f'航段覆盖比例_{n}']
        head += [f'两站漏点_{p}+{q}' for p, q in pairs] + ['三站漏点']
        rows = []
        for s in sc.SITES:
            nd = sc.NODES[s]
            hc = A['hcov'][s]
            direct = int(not len(NEED[s]) and HOVER_DIRECT[s])
            r = [s, nd.lon, nd.lat, nd.z, nd.z_op, hard_dl(s), direct, len(NEED[s]), '|'.join(hc), len(hc),
                 int(len(hc) >= 2), hc[0] if len(hc) == 1 else '']
            for n in names:
                c = A['cov'][s][n]
                r += ['' if direct else int(n in hc), round(A['hmargin'][s][n], 3),
                      round(float(c.mean()), 4) if len(c) else '']
            r += [A['miss'][p][s] if len(NEED[s]) else '' for p in pairs]
            r += [A['allmiss'][s] if len(NEED[s]) else '']
            rows.append(r)
            area = [group, s, nd.lon, nd.lat, nd.z, nd.z_op, hard_dl(s), direct, len(NEED[s]), '|'.join(hc), len(hc),
                    int(len(hc) >= 2), hc[0] if len(hc) == 1 else '']
            rows_area.append(area)
        wcsv(f'station_cover_{tag}.csv', head, rows)
        # ---- 长表与站表
        for s in RELAY_SITES:
            for t in ST:
                n = t['disp']
                c = A['cov'][s][n]
                rows_pair.append([group, s, t['name'], n, int(n in A['hcov'][s]), round(A['hmargin'][s][n], 3),
                                  int(A['hcov'][s] == [n]), len(c), round(float(c.mean()), 4) if len(c) else '',
                                  int(len(c) > 0 and bool(c.all()))])
        for t in ST:
            n, x = t['disp'], A['st'][t['disp']]
            rows_st.append([group, t['name'], n, t['pos'][0], t['pos'][1], t['agl'], t['pos'][2],
                            round(comm.L_RG - t['bh_margin'], 3), round(t['bh_margin'], 3),
                            '、'.join(x['full']), len(x['full']), '、'.join(x['excl']), len(x['excl']),
                            '、'.join(x['excl36']), len(x['excl36']),
                            round(x['hmin'], 3) if x['hmin'] is not None else ''])
            rows_fail.append([group, n, round(t['bh_margin'], 2), '、'.join(x['excl']), len(x['excl']),
                              '、'.join(x['excl36']), len(x['excl36']), '、'.join(x['lost_leg'])])
        for (p, q), m in A['miss'].items():
            m = {s: k for s, k in m.items() if k}
            rows_miss.append([group, f'{p}+{q}', sum(m.values()), '；'.join(f'{s}:{k}' for s, k in m.items())])
    wcsv('station_failure.csv', ['组', '失效站', '回传余量dB', '失去交接覆盖的服务区', '个数', '其中3600s硬时限',
                                 '3600s个数', '另有航段需求点失去覆盖的服务区'], rows_fail)
    wcsv('fig_sites_stations.csv', ['组', '站名', '显示名', '经度', '纬度', '离地高度m', '悬停海拔m', '回传损耗dB', '回传余量dB',
                                    '完整覆盖服务区', '完整覆盖数', '独占交接服务区', '独占数', '其中3600s硬时限', '3600s个数',
                                    '所覆盖悬停点的最小接入余量dB'], rows_st)
    wcsv('fig_sites_areas.csv', ['组', '服务区', '经度', '纬度', '地面海拔m', '悬停海拔m', '最早硬时限s', '全程直连',
                                 '航段需求点数', '悬停点覆盖站', '覆盖站数', '冗余', '独占站'], rows_area)
    wcsv('fig_sites_pairs.csv', ['组', '服务区', '站名', '显示名', '悬停点可覆盖', '悬停点接入余量dB', '独占',
                                 '航段需求点数', '航段覆盖比例', '航段完整覆盖'], rows_pair)
    wcsv('fig_sites_pairmiss.csv', ['组', '站对', '漏点数', '分服务区'], rows_miss)


if __name__ == '__main__':
    main()
