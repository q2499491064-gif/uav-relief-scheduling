# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""场景数据读取。导入即加载，全部为只读对象。

    from common import scenario as sc
    sc.NODES['S008'].lon / .lat / .z / .z_op / .pop    节点（海拔用 xlsx 给定值）
    sc.SITES                     ['S001', ..., 'S015']
    sc.BOXES['S001-MED-02']      Box：site cat w v first first_dl due pri hard_dl
    sc.BOX_IDS                   80 箱编号（清单顺序）
    sc.BOXES_BY_SITE['S001']     该服务区的货箱编号列表
    sc.TYPES['A']                UAVType：m0 Q V vc L0 LF E rho prep load hb hk vu vd eta_up T_full uavs bats
    sc.UAVS                      {'U01': 'A', ...}
    sc.BATTERIES                 {'A': ['BA01', ...], 'B': [...], 'C': [...]}
    sc.RELAY                     RelayType：m vc Pc E rho prep link turn vu vd eta_up Ph Pcom h_max T_full uavs packs
    sc.LINK                      LinkParams（含三条双向链路门限 L_TG / L_TR / L_RG）
    sc.DEM                       DemGrid：z(2D float64) lon0 lat0 pix nr nc；xy() cell() elev() center()
    sc.G01                       (lon, lat, alt)，alt = O01 海拔 + 天线离地高度 = 147.7 m
    sc.GRAV                      9.81
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import openpyxl
import scipy.io as sio

from . import paths

GRAV = 9.81
CAT_CODE = {'医疗物资': 'MED', '饮用水': 'WAT', '应急食品': 'FOD', '生活卫生用品': 'HYG'}
CAT_NAME = {v: k for k, v in CAT_CODE.items()}
INF = math.inf


# ----------------------------------------------------------------------------- 数据类
@dataclass(frozen=True)
class Node:
    id: str
    name: str
    lon: float
    lat: float
    z: float          # 地面海拔（xlsx 给定值）
    z_op: float       # 作业高度：O01 取地面海拔；服务区取地面海拔 + 30
    pop: int = 0      # 本次需保障人口（O01 为 0）


@dataclass(frozen=True)
class Box:
    id: str
    site: str
    cat: str                  # 'MED' / 'WAT' / 'FOD' / 'HYG'
    w: float                  # 单箱质量 kg
    v: float                  # 单箱体积 m3
    first: bool               # 是否首批保障
    first_dl: float           # 首批截止时间 s（非首批为 inf）
    due: float                # 期望送达时间 s
    pri: float                # 应急优先系数 w_b
    hard_dl: float            # 硬时限 = min(首批截止(若首批), 期望送达(若医疗))；无硬时限为 inf

    @property
    def is_med(self) -> bool:
        return self.cat == 'MED'


@dataclass(frozen=True)
class UAVType:
    g: str
    name: str
    m0: float        # 含电池空载总质量 kg
    Q: float         # 最大载货质量 kg
    V: float         # 可用装载体积 m3
    vc: float        # 计划巡航速度 m/s
    L0: float        # 空载标准航程 m
    LF: float        # 满载标准航程 m
    E: float         # 电池可用能量 kWh
    rho: float       # 返航电量下限（小数）
    prep: float      # 工位固定准备时间 s
    load: float      # 每箱装载时间 s
    hb: float        # 接收点基础交接时间 s
    hk: float        # 每箱增加交接时间 s
    vu: float        # 最大爬升速度 m/s
    vd: float        # 最大下降速度 m/s
    eta_up: float    # 爬升能耗效率
    eta_dn: float    # 下降能耗效率（=0，不计下降能耗）
    T_full: float    # 电池等效完全充电时间 s
    uavs: tuple = ()     # 该型实体无人机编号
    bats: tuple = ()     # 该型共享电池编号

    @property
    def cap(self) -> float:
        """基准返航余量下的可用能量上限 (1-rho)E，kWh。"""
        return (1.0 - self.rho) * self.E


@dataclass(frozen=True)
class RelayType:
    m0: float        # 含能源组件空载总质量 kg
    m_mod: float     # 中继通信模块质量 kg
    m: float         # 计划起飞总质量 kg（能耗计算用）
    vc: float
    Pc: float        # 巡航功率 kW
    E: float         # 能源组件可用能量 kWh
    rho: float
    prep: float      # 工位固定准备时间 s
    link: float      # 建链时间 s
    turn: float      # 架次周转时间 s
    vu: float
    vd: float
    eta_up: float
    eta_dn: float
    Ph: float        # 悬停功率 kW
    Pcom: float      # 通信附加功率 kW
    h_max: float     # 最大悬停离地高度 m
    T_full: float    # 能源组件等效完全充电时间 s
    uavs: tuple = ()
    packs: tuple = ()

    @property
    def cap(self) -> float:
        return (1.0 - self.rho) * self.E


@dataclass(frozen=True)
class LinkParams:
    f: float          # MHz
    Lsys: float
    Lobs: float
    Psens: float
    M: float
    Pt_T: float       # 运输无人机
    G_T: float
    Pt_RA: float      # 中继接入端
    G_RA: float
    Pt_RB: float      # 中继回传端
    G_RB: float
    Pt_G: float       # 固定网关 G01
    G_G: float
    h_G: float        # 网关天线离地高度 m

    @property
    def P_th(self) -> float:
        return self.Psens + self.M

    def lmax_dir(self, Pt_a, Gt_a, Gr_b) -> float:
        """单向最大允许传播损耗 L_max^{a->b} = Pt_a + Gt_a + Gr_b - Lsys - P_th。"""
        return Pt_a + Gt_a + Gr_b - self.Lsys - self.P_th

    @property
    def L_TG(self) -> float:   # 运输 <-> G01
        return min(self.lmax_dir(self.Pt_T, self.G_T, self.G_G), self.lmax_dir(self.Pt_G, self.G_G, self.G_T))

    @property
    def L_TR(self) -> float:   # 运输 <-> 中继接入端
        return min(self.lmax_dir(self.Pt_T, self.G_T, self.G_RA), self.lmax_dir(self.Pt_RA, self.G_RA, self.G_T))

    @property
    def L_RG(self) -> float:   # 中继回传端 <-> G01
        return min(self.lmax_dir(self.Pt_RB, self.G_RB, self.G_G), self.lmax_dir(self.Pt_G, self.G_G, self.G_RB))


@dataclass
class DemGrid:
    """30 m DEM（EPSG:4326，1/3600°）。像元 (r, c) 覆盖 x∈[c,c+1)、y∈[r,r+1)，
    其中 x=(lon-lon0)·3600 向东，y=(lat0-lat)·3600 向南；(lon0, lat0) 为左上角外边界。"""
    z: np.ndarray
    lon0: float
    lat0: float
    pix: float
    inv: float = field(init=False)

    def __post_init__(self):
        self.inv = 1.0 / self.pix
        if abs(self.inv - round(self.inv)) < 1e-6:
            self.inv = float(round(self.inv))          # 3600.0
        self.nr, self.nc = self.z.shape

    def xy(self, lon, lat):
        """经纬度 -> 连续像元坐标 (x, y)，支持数组。"""
        return (np.asarray(lon) - self.lon0) * self.inv, (self.lat0 - np.asarray(lat)) * self.inv

    def cell(self, lon: float, lat: float):
        """点所在像元 (r, c)；越界抛异常。"""
        x, y = self.xy(lon, lat)
        r, c = int(math.floor(y)), int(math.floor(x))
        if not (0 <= r < self.nr and 0 <= c < self.nc):
            raise ValueError(f'点 ({lon}, {lat}) 不在 DEM 覆盖范围内')
        return r, c

    def inside(self, lon: float, lat: float) -> bool:
        x, y = self.xy(lon, lat)
        return 0 <= math.floor(y) < self.nr and 0 <= math.floor(x) < self.nc

    def elev(self, lon: float, lat: float) -> float:
        """点所在像元的栅格高程。"""
        r, c = self.cell(lon, lat)
        return float(self.z[r, c])

    def center(self, r, c):
        """像元中心经纬度，支持数组。"""
        return self.lon0 + (np.asarray(c) + 0.5) * self.pix, self.lat0 - (np.asarray(r) + 0.5) * self.pix


# ----------------------------------------------------------------------------- xlsx 读取
def _rows(path, sheet=None):
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb[sheet] if sheet else wb.worksheets[0]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    wb.close()
    return rows


def _clean(v):
    return v.strip() if isinstance(v, str) else v


def _table(rows, key_header):
    """找到包含表头 key_header 的行，返回其下连续数据行（首列为空即止）组成的 dict 列表。"""
    for i, r in enumerate(rows):
        hdr = [_clean(x) for x in r]
        if key_header in hdr:
            out = []
            for r2 in rows[i + 1:]:
                if r2 is None or len(r2) == 0 or r2[0] is None or str(r2[0]).strip() == '':
                    break
                out.append({h: _clean(v) for h, v in zip(hdr, r2) if h is not None})
            return out
    raise KeyError(f'未找到表头 {key_header}')


def _load_nodes():
    rows = _rows(paths.XLSX_NODES)
    nodes = {}
    for d in _table(rows, '调度中心编号'):
        z = float(d['海拔（m）'])
        nodes[d['调度中心编号']] = Node(d['调度中心编号'], d['调度中心名称'], float(d['经度（°）']),
                                   float(d['纬度（°）']), z, z, 0)
    for d in _table(rows, '服务区编号'):
        z = float(d['海拔（m）'])
        nodes[d['服务区编号']] = Node(d['服务区编号'], d['服务区名称'], float(d['经度（°）']),
                                  float(d['纬度（°）']), z, z + 30.0, int(d['本次需保障人口（人）']))
    return nodes


def _num_or_inf(v):
    return INF if v is None or (isinstance(v, str) and v.strip() == '') else float(v)


def _load_boxes():
    rows = _rows(paths.XLSX_BOXES, '逐箱货箱清单')
    boxes = {}
    for d in _table(rows, '货箱编号'):
        cat = CAT_CODE[d['物资类型']]
        bid = d['货箱编号']
        assert bid.split('-')[1] == cat and bid.split('-')[0] == d['服务区编号'], bid
        first = d['是否首批保障'] == '是'
        first_dl = _num_or_inf(d['首批截止时间（s）']) if first else INF
        due = float(d['期望送达时间（s）'])
        hard = min(first_dl, due if cat == 'MED' else INF)
        boxes[bid] = Box(bid, d['服务区编号'], cat, float(d['单箱质量（kg）']), float(d['单箱体积（m³）']),
                         first, first_dl, due, float(d['应急优先系数']), hard)
    # 与汇总表核对（箱数、首批箱数、单箱质量/体积、优先系数、时限）
    summ = _table(_rows(paths.XLSX_BOXES, '数据'), '服务区编号')
    for d in summ:
        s, cat = d['服务区编号'], CAT_CODE[d['物资类型']]
        bs = [b for b in boxes.values() if b.site == s and b.cat == cat]
        assert len(bs) == int(d['总需求箱数']), (s, cat)
        assert sum(b.first for b in bs) == int(d['首批必须送达箱数']), (s, cat)
        for b in bs:
            assert b.w == float(d['单箱质量（kg）']) and b.v == float(d['单箱体积（m³）']), b.id
            assert b.pri == float(d['应急优先系数']) and b.due == float(d['期望送达时间（s）']), b.id
    assert sum(int(d['总需求箱数']) for d in summ) == len(boxes)
    return boxes


def _load_types():
    rows = _rows(paths.XLSX_UAV)
    bat = {d['机型编号']: d for d in _table(rows, '共享电池组总数（组）')}
    uav_list = _table(rows, '无人机编号')
    types = {}
    for d in _table(rows, '含电池空载总质量（kg）'):
        g = d['机型编号']
        uavs = tuple(u['无人机编号'] for u in uav_list if u['机型编号'] == g)
        nb = int(bat[g]['共享电池组总数（组）'])
        types[g] = UAVType(
            g=g, name=d['机型名称'], m0=float(d['含电池空载总质量（kg）']), Q=float(d['最大载货质量（kg）']),
            V=float(d['可用装载体积（m³）']), vc=float(d['计划巡航速度（m/s）']), L0=float(d['空载标准航程（m）']),
            LF=float(d['满载标准航程（m）']), E=float(d['电池可用能量（kWh）']), rho=float(d['返航电量下限（%）']) / 100.0,
            prep=float(d['工位固定准备时间（s）']), load=float(d['每箱装载时间（s）']),
            hb=float(d['接收点基础交接时间（s）']), hk=float(d['每箱增加交接时间（s）']),
            vu=float(d['最大爬升速度（m/s）']), vd=float(d['最大下降速度（m/s）']),
            eta_up=float(d['爬升能耗效率']), eta_dn=float(d['下降能耗效率']),
            T_full=float(bat[g]['等效完全充电时间（s）']), uavs=uavs,
            bats=tuple(f'B{g}{k:02d}' for k in range(1, nb + 1)))
    return types, {u['无人机编号']: u['机型编号'] for u in uav_list}


def _load_relay():
    rows = _rows(paths.XLSX_RELAY)
    d = _table(rows, '计划起飞总质量（kg）')[0]
    uavs = tuple(u['中继无人机编号'] for u in _table(rows, '中继无人机编号'))
    pk = _table(rows, '共享能源组件总数（组）')[0]
    npk = int(pk['共享能源组件总数（组）'])
    return RelayType(
        m0=float(d['含能源组件空载总质量（kg）']), m_mod=float(d['中继通信模块质量（kg）']),
        m=float(d['计划起飞总质量（kg）']), vc=float(d['计划巡航速度（m/s）']), Pc=float(d['巡航功率（kW）']),
        E=float(d['能源组件可用能量（kWh）']), rho=float(d['返航电量下限（%）']) / 100.0,
        prep=float(d['工位固定准备时间（s）']), link=float(d['建链时间（s）']), turn=float(d['架次周转时间（s）']),
        vu=float(d['最大爬升速度（m/s）']), vd=float(d['最大下降速度（m/s）']),
        eta_up=float(d['爬升能耗效率']), eta_dn=float(d['下降能耗效率']),
        Ph=float(d['悬停功率（kW）']), Pcom=float(d['通信附加功率（kW）']), h_max=float(d['最大悬停离地高度（m）']),
        T_full=float(pk['等效完全充电时间（s）']), uavs=uavs,
        packs=tuple(f'RE{k:02d}' for k in range(1, npk + 1)))


def _load_link():
    rows = _rows(paths.XLSX_LINK)
    p = {}
    for r in rows:
        if r and r[0] and r[-1] is not None and isinstance(r[-1], (int, float)):
            p[(_clean(r[0]), _clean(r[1]))] = float(r[-1])
    return LinkParams(
        f=p[('传播参数', '载波频率（MHz）')], Lsys=p[('传播参数', '系统损耗（dB）')],
        Lobs=p[('传播参数', '地形遮挡附加损耗（dB）')], Psens=p[('接收参数', '接收灵敏度（dBm）')],
        M=p[('接收参数', '衰落裕量（dB）')],
        Pt_T=p[('运输无人机', '发射功率（dBm）')], G_T=p[('运输无人机', '天线增益（dBi）')],
        Pt_RA=p[('中继接入端', '发射功率（dBm）')], G_RA=p[('中继接入端', '天线增益（dBi）')],
        Pt_RB=p[('中继回传端', '发射功率（dBm）')], G_RB=p[('中继回传端', '天线增益（dBi）')],
        Pt_G=p[('固定网关 G01', '发射功率（dBm）')], G_G=p[('固定网关 G01', '天线增益（dBi）')],
        h_G=p[('固定网关 G01', '天线离地高度（m）')])


def _load_dem():
    m = sio.loadmat(str(paths.DEM_MAT))
    z = np.ascontiguousarray(m['dem'].astype(np.float64))
    tr = m['transform'].ravel().astype(float)
    nodata = float(np.ravel(m['nodata'])[0]) if 'nodata' in m else -32767.0
    assert abs(tr[0] * 3600 - 1) < 1e-9 and abs(tr[4] * 3600 + 1) < 1e-9 and tr[1] == 0 and tr[3] == 0
    assert not np.any(z <= nodata + 1) and np.all(np.isfinite(z)), 'DEM 含 NoData'
    return DemGrid(z, float(tr[2]), float(tr[5]), float(tr[0]))


# ----------------------------------------------------------------------------- 加载
NODES = _load_nodes()
SITES = sorted(k for k in NODES if k.startswith('S'))
BOXES = _load_boxes()
BOX_IDS = list(BOXES)
BOXES_BY_SITE = {s: [b for b in BOX_IDS if BOXES[b].site == s] for s in SITES}
TYPES, UAVS = _load_types()
BATTERIES = {g: list(t.bats) for g, t in TYPES.items()}
RELAY = _load_relay()
LINK = _load_link()
DEM = _load_dem()
G01 = (NODES['O01'].lon, NODES['O01'].lat, NODES['O01'].z + LINK.h_G)
T_FULL = {**{g: t.T_full for g, t in TYPES.items()}, 'R': RELAY.T_full}

# 研究区内（全部节点）无 NoData、均在 DEM 内
for _n in NODES.values():
    assert DEM.inside(_n.lon, _n.lat), _n.id


def site_demand(s):
    """服务区需求汇总：(箱数, 总质量, 总体积)。"""
    bs = [BOXES[b] for b in BOXES_BY_SITE[s]]
    return len(bs), sum(b.w for b in bs), sum(b.v for b in bs)


def uav_type(uav_id: str) -> str:
    return UAVS[uav_id]
