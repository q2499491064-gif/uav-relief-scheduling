# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""局部平面距离（common.geo.hdist，中纬度处的子午圈与卯酉圈曲率半径）相对椭球大地线距离的误差。

    python -m validate.dist_error     → 03_结果/validation/距离近似误差.csv、距离近似误差.md

大地线距离用 Vincenty 反算（WGS-84，迭代到 |Δλ| < 1e-14 rad）。另用地心直角坐标的弦长加曲率改正
s ≈ c + c³/(24R²)（R 取两端点处沿线方向法截线曲率半径的平均）独立复核 Vincenty 的实现：两者之差应远小于被检误差。
点集：调度中心 O01、服务区 S001–S015（16 点，120 对），另加问题三冻结方案的 3 个中继站址（19 点，171 对）。
通信链路的三维距离（common.comm 的 dist3 / dist3_many）用同一水平距离公式，所以中继站址一并计算。
"""
from __future__ import annotations

import csv
import math
from itertools import combinations

from common import paths, scenario as sc
from common.geo import A_WGS, E2_WGS, hdist

F_WGS = 1 - math.sqrt(1 - E2_WGS)                 # 扁率，与 e² = f(2 − f) 一致（1/298.257223563）
OUT = paths.RESULTS / 'validation'


def vincenty(lon1, lat1, lon2, lat2, a=A_WGS, f=F_WGS):
    """Vincenty (1975) 反算：椭球面大地线长度 m。"""
    b = a * (1 - f)
    L = math.radians(lon2 - lon1)
    U1, U2 = math.atan((1 - f) * math.tan(math.radians(lat1))), math.atan((1 - f) * math.tan(math.radians(lat2)))
    sU1, cU1, sU2, cU2 = math.sin(U1), math.cos(U1), math.sin(U2), math.cos(U2)
    lam = L
    for _ in range(200):
        sl, cl = math.sin(lam), math.cos(lam)
        ss = math.hypot(cU2 * sl, cU1 * sU2 - sU1 * cU2 * cl)
        if ss == 0:
            return 0.0
        cs = sU1 * sU2 + cU1 * cU2 * cl
        sig = math.atan2(ss, cs)
        sa = cU1 * cU2 * sl / ss
        c2a = 1 - sa * sa
        c2m = cs - 2 * sU1 * sU2 / c2a if c2a else 0.0
        C = f / 16 * c2a * (4 + f * (4 - 3 * c2a))
        prev, lam = lam, L + (1 - C) * f * sa * (sig + C * ss * (c2m + C * cs * (-1 + 2 * c2m * c2m)))
        if abs(lam - prev) < 1e-14:
            break
    u2 = c2a * (a * a - b * b) / (b * b)
    A = 1 + u2 / 16384 * (4096 + u2 * (-768 + u2 * (320 - 175 * u2)))
    B = u2 / 1024 * (256 + u2 * (-128 + u2 * (74 - 47 * u2)))
    ds = B * ss * (c2m + B / 4 * (cs * (-1 + 2 * c2m * c2m) - B / 6 * c2m * (-3 + 4 * ss * ss) * (-3 + 4 * c2m * c2m)))
    return b * A * (sig - ds)


def chord_arc(lon1, lat1, lon2, lat2):
    """独立复核：地心直角坐标弦长 c，加曲率改正 c³/(24R²)（短线段，截断误差约 c⁵/R⁴）。"""
    def ecef(lon, lat):
        p, l = math.radians(lat), math.radians(lon)
        N = A_WGS / math.sqrt(1 - E2_WGS * math.sin(p) ** 2)
        return N * math.cos(p) * math.cos(l), N * math.cos(p) * math.sin(l), N * (1 - E2_WGS) * math.sin(p)

    def radius(lon, lat, lon_o, lat_o):             # 在 (lon, lat) 处朝向另一端的法截线曲率半径（Euler 公式）
        p = math.radians(lat)
        w = 1 - E2_WGS * math.sin(p) ** 2
        M, N = A_WGS * (1 - E2_WGS) / w ** 1.5, A_WGS / math.sqrt(w)
        de, dn = math.radians(lon_o - lon) * N * math.cos(p), math.radians(lat_o - lat) * M
        c2 = dn * dn / (de * de + dn * dn)
        return 1 / (c2 / M + (1 - c2) / N)

    c = math.dist(ecef(lon1, lat1), ecef(lon2, lat2))
    R = 0.5 * (radius(lon1, lat1, lon2, lat2) + radius(lon2, lat2, lon1, lat1))
    return c + c ** 3 / (24 * R * R)


def main():
    pts = [(k, sc.NODES[k].lon, sc.NODES[k].lat) for k in ['O01', *sc.SITES]]
    with open(paths.RESULTS / 'q3' / 'stations.csv', encoding='utf-8-sig') as f:
        relays = [(r['显示名'], float(r['经度']), float(r['纬度'])) for r in csv.DictReader(f)]
    rows = []
    for (n1, lo1, la1), (n2, lo2, la2) in combinations(pts + relays, 2):
        d, g, c = hdist(lo1, la1, lo2, la2), vincenty(lo1, la1, lo2, la2), chord_arc(lo1, la1, lo2, la2)
        rows.append(dict(p1=n1, p2=n2, relay=n1 in dict((r[0], 1) for r in relays) or n2 in dict((r[0], 1) for r in relays),
                         d=d, g=g, c=c, err=d - g, rel=(d - g) / g, chk=(c - g) / g))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / '距离近似误差.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['点1', '点2', '含中继站址', '局部平面距离（m）', '大地线距离 Vincenty（m）', '差（m）', '相对误差',
                    '复核：弦长加曲率改正与 Vincenty 的相对差'])
        for r in rows:
            w.writerow([r['p1'], r['p2'], int(r['relay']), f"{r['d']:.6f}", f"{r['g']:.6f}", f"{r['err']:.3e}",
                        f"{r['rel']:.3e}", f"{r['chk']:.1e}"])
    L = ['# 局部平面距离的误差（相对椭球大地线距离）', '',
         '由 `python -m validate.dist_error` 生成；逐对明细见同目录 距离近似误差.csv。', '',
         '| 点集 | 点对数 | 最长距离 | 最大相对误差（绝对值） | 出现的点对 | 该对绝对误差 | 最大绝对误差 | Vincenty 复核（最大相对差） |',
         '|---|---|---|---|---|---|---|---|']
    for name, sub in (('O01 + S001–S015', [r for r in rows if not r['relay']]),
                      ('另加问题三的 3 个中继站址', rows)):
        mx = max(sub, key=lambda r: abs(r['rel']))
        lg = max(sub, key=lambda r: r['g'])
        ab = max(sub, key=lambda r: abs(r['err']))
        L.append(f"| {name} | {len(sub)} | {lg['g'] / 1000:.3f} km（{lg['p1']}–{lg['p2']}） | {abs(mx['rel']):.2e} | "
                 f"{mx['p1']}–{mx['p2']}（{mx['g'] / 1000:.3f} km） | {mx['err'] * 1000:.3f} mm | "
                 f"{abs(ab['err']) * 1000:.3f} mm（{ab['p1']}–{ab['p2']}） | {max(abs(r['chk']) for r in sub):.1e} |")
    L += ['', '说明：局部平面距离取两点中纬度处的子午圈曲率半径 M 与卯酉圈曲率半径 N，'
          'd = √[(Δλ·N·cos φm)² + (Δφ·M)²]；大地线距离为 WGS-84 椭球面上的 Vincenty 反算值。', '']
    (OUT / '距离近似误差.md').write_text('\n'.join(L), encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
