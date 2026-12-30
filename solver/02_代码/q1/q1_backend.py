# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q1 物理计算后端适配层。

正式结果只能用 02_代码/common 计算；common 未就绪时可设环境变量
Q1_BACKEND=probe 临时回退到独立原型 probe（仅供开发调试，不得用于提交结果）。

对外接口（与 common 解耦，Q1 其余代码只调用这里）：
    SITES, TYPES, BOXES, CATS, CAT_MASS, CAT_VOL_L
    rt_energy(g, s, q)   单点往返能耗 kWh（去程载 q，回程空载）
    rt_time(g, s, n)     往返时间 s = 准备 + 装载 + 往返飞行 + 交接（n 箱）
    rt_flight(g, s)      纯飞行时间 s（去程 + 回程）
    leg_geom_os(s)       O01->s 航段几何 (d, maxdem, H, h_up, h_dn)
"""
import os
import sys
import io
import contextlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # 项目根（02_代码 的上一级）
CATS = ['MED', 'WAT', 'FOD', 'HYG']
CAT_CN = {'医疗物资': 'MED', '饮用水': 'WAT', '应急食品': 'FOD', '生活卫生用品': 'HYG'}
# 单箱质量（kg）与体积（L，= m³×1000，取整后做精确整数比较）
CAT_MASS = {'MED': 3, 'WAT': 14, 'FOD': 8, 'HYG': 6}
CAT_VOL_L = {'MED': 12, 'WAT': 27, 'FOD': 28, 'HYG': 35}

_mode = os.environ.get('Q1_BACKEND', 'auto')
BACKEND = None


def _load_common():
    sys.path.insert(0, str(ROOT / '02_代码'))
    from common import scenario as sc                  # noqa: F401
    from common import energy as en                    # noqa: F401
    from common import geo as geo                      # noqa: F401
    return sc, en, geo


def _load_probe():
    sys.path.insert(0, str(ROOT / '00_总控' / 'probe'))
    with contextlib.redirect_stdout(io.StringIO()):
        import probe_common as pc
    return pc


if _mode in ('auto', 'common'):
    try:
        _sc, _en, _geo = _load_common()
        BACKEND = 'common'
    except Exception as exc:                           # common 未就绪
        if _mode == 'common':
            raise
        _err = exc
if BACKEND is None:
    _pc = _load_probe()
    BACKEND = 'probe'

# ---------------------------------------------------------------- 数据
if BACKEND == 'common':
    SITES = list(_sc.SITES)
    TYPES = {}
    for g in 'ABC':
        t = _sc.TYPES[g]
        TYPES[g] = dict(Q=t.Q, V=t.V, E=t.E, rho=t.rho, prep=t.prep, load=t.load,
                        hb=t.hb, hk=t.hk, m0=t.m0, vc=t.vc, vu=t.vu, vd=t.vd)
    BOXES = []
    for bid in _sc.BOX_IDS:
        b = _sc.BOXES[bid]
        BOXES.append(dict(id=bid, site=b.site, cat=b.cat, mass=b.w, vol=b.v,
                          first=bool(b.first), due=b.due, pri=b.pri,
                          first_dl=b.first_dl, hard=b.hard_dl))

    def rt_energy(g, s, q):
        return float(_en.roundtrip_energy(g, s, q))

    def rt_time(g, s, n):
        return float(_en.roundtrip_time(g, s, n))

    def rt_flight(g, s):
        return float(_en.leg_time(g, 'O01', s) + _en.leg_time(g, s, 'O01'))

    def leg_geom_os(s):
        lg = _geo.leg_geom('O01', s)
        return lg.d, lg.maxdem, lg.H, lg.h_up, lg.h_dn

    def max_payload_common(g, s, rho):
        return float(_en.max_payload(g, s, rho))
else:
    SITES = [f"S{i:03d}" for i in range(1, 16)]
    TYPES = {g: dict(Q=v['Q'], V=v['V'], E=v['E'], rho=v['rho'], prep=v['prep'], load=v['load'],
                     hb=v['hb'], hk=v['hk'], m0=v['m0'], vc=v['vc'], vu=v['vu'], vd=v['vd'])
             for g, v in _pc.TYPES.items()}
    BOXES = []
    for b in _pc.BOXES:
        BOXES.append(dict(id=b['id'], site=b['s'], cat=CAT_CN[b['typ']], mass=b['w'], vol=b['v'],
                          first=bool(b['first']), due=b['due'], pri=b['pri'],
                          first_dl=b.get('dl')))
    _cache = {}

    def _legs(g, s, q):
        key = (g, s, q)
        if key not in _cache:
            _cache[key] = (_pc.leg(g, 'O01', s, q), _pc.leg(g, s, 'O01', 0))
        return _cache[key]

    def rt_energy(g, s, q):
        a, b = _legs(g, s, q)
        return a[5] + b[5]

    def rt_flight(g, s):
        a, b = _legs(g, s, 0.0)
        return a[4] + b[4]

    def rt_time(g, s, n):
        t = TYPES[g]
        return t['prep'] + t['load'] * n + rt_flight(g, s) + t['hb'] + t['hk'] * n

    def leg_geom_os(s):
        a, _ = _legs('A', s, 0.0)
        d, H, hu, hd = a[0], a[1], a[2], a[3]
        return d, H - 50, H, hu, hd

    max_payload_common = None

for _b in BOXES:                                   # 一致性检查
    assert CAT_MASS[_b['cat']] == _b['mass'], _b
    assert abs(CAT_VOL_L[_b['cat']] / 1000 - _b['vol']) < 1e-12, _b
