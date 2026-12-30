# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""独立原型试算脚本（仅用于摸底和校核，不作为正式代码）"""
import numpy as np, scipy.io as sio, math, re, zipfile
from xml.etree import ElementTree as ET

from pathlib import Path
ROOT = (Path(__file__).resolve().parents[2] / "D题" / "数据").as_posix()  # 题目数据目录（相对路径）
DEM_MAT = ROOT + r"/镇龙乡地理空间数据/镇龙乡及周边地理数据/数字高程模型数据（DEM）/镇龙乡及周边30米DEM.mat"

m = sio.loadmat(DEM_MAT)
DEM = m['dem'].astype(float)
LAT = m['latitude'].ravel(); LON = m['longitude'].ravel()
TR = m['transform'].ravel()   # [a,b,c,d,e,f]
PIX = TR[0]; LON0 = TR[2]; LAT0 = TR[5]   # 左上角外边界
NR, NC = DEM.shape
DEM[DEM <= -30000] = np.nan

# ---------- WGS84 局部距离 ----------
A_WGS = 6378137.0; E2 = 6.69437999014e-3
def radii(phi_deg):
    s = math.sin(math.radians(phi_deg))
    w = 1 - E2 * s * s
    M = A_WGS * (1 - E2) / w ** 1.5
    N = A_WGS / math.sqrt(w)
    return M, N
def hdist(lon1, lat1, lon2, lat2):
    phim = 0.5 * (lat1 + lat2)
    M, N = radii(phim)
    dx = math.radians(lon2 - lon1) * N * math.cos(math.radians(phim))
    dy = math.radians(lat2 - lat1) * M
    return math.hypot(dx, dy)

# ---------- 像元 ----------
def lonlat2xy(lon, lat):  # 连续像元坐标：x 向东（列），y 向南（行）
    return (lon - LON0) / PIX, (LAT0 - lat) / PIX
def dem_at(lon, lat):
    x, y = lonlat2xy(lon, lat)
    return DEM[int(math.floor(y)), int(math.floor(x))]

def traverse(x0, y0, x1, y1):
    """Amanatides-Woo 超覆盖遍历，返回 [(row, col, t_in, t_out)]"""
    cells = []
    cx, cy = int(math.floor(x0)), int(math.floor(y0))
    ex, ey = int(math.floor(x1)), int(math.floor(y1))
    dx, dy = x1 - x0, y1 - y0
    stepx = 1 if dx > 0 else -1; stepy = 1 if dy > 0 else -1
    tdx = abs(1.0 / dx) if dx != 0 else math.inf
    tdy = abs(1.0 / dy) if dy != 0 else math.inf
    if dx > 0: tmx = (cx + 1 - x0) / dx
    elif dx < 0: tmx = (x0 - cx) / -dx
    else: tmx = math.inf
    if dy > 0: tmy = (cy + 1 - y0) / dy
    elif dy < 0: tmy = (y0 - cy) / -dy
    else: tmy = math.inf
    t = 0.0
    while True:
        tn = min(tmx, tmy, 1.0)
        cells.append((cy, cx, t, tn))
        if tn >= 1.0 or (cx == ex and cy == ey): 
            if cells[-1][3] < 1.0: cells[-1] = (cy, cx, t, 1.0)
            break
        if tmx < tmy: cx += stepx; t = tmx; tmx += tdx
        elif tmy < tmx: cy += stepy; t = tmy; tmy += tdy
        else:  # 恰好过角点：两个相邻像元都计入（超覆盖）
            cells.append((cy, cx + stepx, tmx, tmx)); cells.append((cy + stepy, cx, tmy, tmy))
            cx += stepx; cy += stepy; t = tmx; tmx += tdx; tmy += tdy
    return cells

def seg_maxdem(lon1, lat1, lon2, lat2):
    x0, y0 = lonlat2xy(lon1, lat1); x1, y1 = lonlat2xy(lon2, lat2)
    cells = traverse(x0, y0, x1, y1)
    return max(DEM[r, c] for r, c, _, _ in cells), len(cells)

def los_blocked(p1, p2, skip_end=False):
    """p=(lon,lat,alt)。像元按平顶柱体：像元内视线最低点低于像元高程即遮挡"""
    x0, y0 = lonlat2xy(p1[0], p1[1]); x1, y1 = lonlat2xy(p2[0], p2[1])
    cells = traverse(x0, y0, x1, y1)
    for r, c, ti, to in cells:
        zmin = min(p1[2] + (p2[2] - p1[2]) * ti, p1[2] + (p2[2] - p1[2]) * to)
        if zmin < DEM[r, c]:
            return 1
    return 0

# ---------- 读 xlsx ----------
NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def read_sheet(path, idx=0):
    z = zipfile.ZipFile(path); ss = []
    if 'xl/sharedStrings.xml' in z.namelist():
        r = ET.fromstring(z.read('xl/sharedStrings.xml'))
        for si in r.findall('m:si', NS):
            ss.append(''.join(t.text or '' for t in si.iter('{%s}t' % NS['m'])))
    wb = ET.fromstring(z.read('xl/workbook.xml'))
    rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    relmap = {r.get('Id'): r.get('Target') for r in rels}
    sh = list(wb.find('m:sheets', NS))[idx]
    tgt = relmap[sh.get('{%s}id' % NS['r'])].lstrip('/')
    if not tgt.startswith('xl/'): tgt = 'xl/' + tgt
    x = ET.fromstring(z.read(tgt)); rows = {}
    for row in x.iter('{%s}row' % NS['m']):
        for c in row.findall('m:c', NS):
            mm = re.match(r'([A-Z]+)(\d+)', c.get('r'))
            col = 0
            for ch in mm.group(1): col = col * 26 + ord(ch) - 64
            v = c.find('m:v', NS); t = c.get('t'); val = None
            if t == 's' and v is not None: val = ss[int(v.text)]
            elif v is not None:
                try: val = float(v.text)
                except: val = v.text
            rows.setdefault(int(mm.group(2)), {})[col] = val
    return rows

B = ROOT + "/无人机应急物资运输基础数据/"
r = read_sheet(B + "调度中心与服务区.xlsx")
NODES = {'O01': (r[3][3], r[3][4], r[3][5])}
POP = {}
for i in range(7, 22):
    NODES[r[i][1]] = (r[i][3], r[i][4], r[i][5]); POP[r[i][1]] = r[i][6]
r = read_sheet(B + "物资需求与配送时限.xlsx", 1)
BOXES = []
for i in sorted(r):
    if i == 1: continue
    x = r[i]
    BOXES.append(dict(id=x[1], s=x[2], typ=x[3], w=x[4], v=x[5], first=(x[6] == '是'),
                      dl=x.get(7), due=x[8], pri=x[9]))
TYPES = {
 'A': dict(m0=70, Q=25, V=0.06, vc=12, L0=25000, LF=20000, E=4.5, rho=0.20, prep=300, load=30, hb=150, hk=30, vu=3, vd=2.5, eta=0.72, nU=4, nB=6, Tf=1800),
 'B': dict(m0=65, Q=30, V=0.073, vc=15, L0=28000, LF=16000, E=4.0, rho=0.20, prep=300, load=30, hb=150, hk=30, vu=3, vd=2.5, eta=0.72, nU=2, nB=4, Tf=2400),
 'C': dict(m0=69.9, Q=80, V=0.25, vc=15, L0=26000, LF=12000, E=8.0, rho=0.20, prep=300, load=30, hb=180, hk=36, vu=2.5, vd=2.0, eta=0.72, nU=2, nB=4, Tf=3000),
}
G = 9.81
def Lg(g, q):
    T = TYPES[g]; return T['L0'] - (T['L0'] - T['LF']) * (q / T['Q']) ** 1.5
def leg(g, a, b, q, za=None, zb=None):
    """a,b 节点名；返回 (d, H, h_up, h_dn, t, E)"""
    la = NODES[a]; lb = NODES[b]
    d = hdist(la[0], la[1], lb[0], lb[1])
    mx, _ = seg_maxdem(la[0], la[1], lb[0], lb[1])
    H = mx + 50
    za = la[2] + (0 if a == 'O01' else 30) if za is None else za
    zb = lb[2] + (0 if b == 'O01' else 30) if zb is None else zb
    hu = max(0.0, H - za); hd = max(0.0, H - zb)
    T = TYPES[g]
    t = hu / T['vu'] + d / T['vc'] + hd / T['vd']
    E = T['E'] * d / Lg(g, q) + (T['m0'] + q) * G * hu / (T['eta'] * 3.6e6)
    return d, H, hu, hd, t, E
