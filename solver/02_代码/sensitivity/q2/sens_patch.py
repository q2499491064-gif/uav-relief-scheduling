# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 灵敏度分析：在进程内临时修改场景参数（猴子补丁），不改任何源文件。

补丁对象都是 common.scenario 的模块级对象，全部原地修改；各模块都在调用时通过 sc.xxx 读取，因此修改立即生效：
    sc.TYPES[g]   UAVType 是冻结 dataclass（frozen=True），不能直接赋值字段，所以用 dataclasses.replace
                  生成新实例后放回字典，可改字段为 bats / uavs / T_full / rho；
                  cap 是 @property，值为 (1-ρ)E，rho 改变后会自动随之改变
    sc.UAVS       {无人机编号: 机型}（校验器 check_transport 用它判定编号与机型是否一致）
    sc.BATTERIES  {机型: [电池编号]}（校验器用）
    sc.T_FULL     {A/B/C/R: T_full}（common.charge.t_chg_type 用）
补丁生效后必须清空的缓存：
    q2.core._PROFILE          架次剖面缓存，键为 (g, route, loads)，值中包含可行性（cap 判定）与充电时长
                              chg = t_chg(soc, T_full)。不清空会沿用旧参数，是唯一真正受影响的缓存
    common.sortie._leg_consts lru_cache，只依赖 E、vu/vc/vd、η_up，不受本补丁影响；为稳妥一并清空
其余 lru_cache（geo.leg_geom、comm.leg_track / leg_direct、relay.relay_path）只存几何量或中继量，
与补丁参数无关，不需要清空。

编号规则：电池沿用原编号格式 B{g}{k:02d} 顺序递增（如 BA07、BA08）；减少时去掉末尾编号。
新增无人机固定编号：A 型 U09、B 型 U10、C 型 U11（再增加时依次为 U12/U13/U14…），
与原编号 U01–U08 不冲突，相互之间也不冲突；减少时去掉该机型的末尾编号。

    python sens_patch.py        # 自检：验证补丁对可行性、充电时长、解码与校验器都生效，并验证能复原
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):      # 数值库单线程
    os.environ.setdefault(_v, "1")

import dataclasses  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[2]          # 02_代码
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from common import scenario as sc  # noqa: E402
from common import sortie as _sortie  # noqa: E402
from common.charge import t_chg, t_chg_type  # noqa: E402
from q2 import core as _core  # noqa: E402

TYPES = ('A', 'B', 'C')
RESULT_DIR = CODE.parent / '03_结果' / 'sensitivity' / 'q2'

# ------------------------------------------------------------------ 原始对象快照（导入时，未打补丁）
_ORIG_TYPES = {g: sc.TYPES[g] for g in sc.TYPES}
_ORIG_UAVS = dict(sc.UAVS)
_ORIG_BATS = {g: list(v) for g, v in sc.BATTERIES.items()}
_ORIG_TFULL = dict(sc.T_FULL)

BASE = {'bat': {g: len(_ORIG_TYPES[g].bats) for g in TYPES},
        'uav': {g: len(_ORIG_TYPES[g].uavs) for g in TYPES},
        'chg': 1.0,
        'rho': _ORIG_TYPES['A'].rho}
assert BASE['bat'] == {'A': 6, 'B': 4, 'C': 4}, BASE
assert BASE['uav'] == {'A': 4, 'B': 2, 'C': 2}, BASE
assert all(abs(_ORIG_TYPES[g].rho - 0.20) < 1e-12 for g in TYPES)

# 组 -> (中文名, 参数说明, {对象: 取值})；对象 'ABC' 表示三机型同时改
GROUPS = {
    'bat': ('电池库存', '该机型共享电池组数（组）', {'A': (4, 5, 6, 7, 8), 'B': (2, 3, 4, 5, 6), 'C': (2, 3, 4, 5, 6)}),
    'uav': ('无人机数量', '该机型实体无人机数（架）', {'A': (3, 4, 5), 'B': (1, 2, 3), 'C': (1, 2, 3)}),
    'chg': ('充电时间缩放', '三类电池 T_full 缩放系数', {'ABC': (0.5, 0.75, 1.0, 1.25, 1.5)}),
    'rho': ('返航安全余量', '三机型返航电量下限 ρ', {'ABC': (0.15, 0.20, 0.25, 0.30)}),
    'asym': ('资源渐近线', '多机型同时放宽资源', {}),
}
# 资源渐近线：三机型同时放宽资源，观察 F2 随资源增加逼近松弛下界的程度
COMBOS = {
    'bat_all+2': ('全机型电池各加 2 组', 'A8/B6/C6 组电池', {'bat': {'A': 8, 'B': 6, 'C': 6}}),
    'bat_inf': ('电池不限（每机型 99 组）', 'A/B/C 各 99 组电池', {'bat': {'A': 99, 'B': 99, 'C': 99}}),
    'uav_all+1': ('全机型各加 1 架无人机', 'A5/B3/C3 架无人机', {'uav': {'A': 5, 'B': 3, 'C': 3}}),
}
_UAV_SLOT = {'A': 0, 'B': 1, 'C': 2}


# ------------------------------------------------------------------ 配置
def bat_ids(g: str, n: int) -> tuple:
    return tuple(f'B{g}{k:02d}' for k in range(1, n + 1))


def uav_ids(g: str, n: int) -> tuple:
    orig = tuple(_ORIG_TYPES[g].uavs)
    if n <= len(orig):
        return orig[:n]
    return orig + tuple(f'U{9 + 3 * k + _UAV_SLOT[g]:02d}' for k in range(n - len(orig)))


def _vid(group, value):
    return f'{value:.2f}' if group in ('chg', 'rho') else str(value)


def is_base(cfg) -> bool:
    return (cfg['bat'] == BASE['bat'] and cfg['uav'] == BASE['uav'] and abs(cfg['chg'] - 1.0) < 1e-12
            and abs(cfg['rho'] - BASE['rho']) < 1e-12)


def base_config() -> dict:
    return dict(id='base', group='base', group_cn='基线', obj='-', value='-',
                bat=dict(BASE['bat']), uav=dict(BASE['uav']), chg=1.0, rho=BASE['rho'])


def make_config(group: str, obj: str, value) -> dict:
    cfg = dict(id=f'{group}_{obj}{_vid(group, value)}' if obj != 'ABC' else f'{group}_{_vid(group, value)}',
               group=group, group_cn=GROUPS[group][0], obj=obj, value=value,
               bat=dict(BASE['bat']), uav=dict(BASE['uav']), chg=1.0, rho=BASE['rho'])
    if group == 'bat':
        cfg['bat'][obj] = int(value)
    elif group == 'uav':
        cfg['uav'][obj] = int(value)
    elif group == 'chg':
        cfg['chg'] = float(value)
    elif group == 'rho':
        cfg['rho'] = float(value)
    else:
        raise ValueError(group)
    return base_config() if is_base(cfg) else cfg


def make_combo(cid: str) -> dict:
    name, val, over = COMBOS[cid]
    cfg = dict(id=cid, group='asym', group_cn=GROUPS['asym'][0], obj=name, value=val,
               bat=dict(BASE['bat']), uav=dict(BASE['uav']), chg=1.0, rho=BASE['rho'])
    for k, d in over.items():
        cfg[k].update(d)
    return cfg


def parse_groups(text: str) -> list:
    gs = [x.strip().lower() for x in text.split(',') if x.strip()]
    if not gs or 'all' in gs:
        return list(GROUPS)
    bad = [x for x in gs if x not in GROUPS]
    if bad:
        raise ValueError(f'未知组别 {bad}，可选 {list(GROUPS)} 或 all')
    return gs


def build_configs(groups) -> list:
    """基线（只一次）+ 各组非基线配置，按组别顺序。"""
    out, seen = [base_config()], {'base'}
    for grp in groups:
        if grp == 'asym':
            out += [make_combo(c) for c in COMBOS if c not in seen]
            seen.update(COMBOS)
            continue
        for obj, vals in GROUPS[grp][2].items():
            for v in vals:
                c = make_config(grp, obj, v)
                if c['id'] not in seen:
                    seen.add(c['id'])
                    out.append(c)
    return out


def series(groups) -> list:
    """作图/汇总用的序列：[{group, group_cn, obj, points: [(取值, 配置id)]}]，基线点映射到 'base'。"""
    out = []
    for grp in groups:
        cn, desc, objs = GROUPS[grp]
        for obj, vals in objs.items():
            out.append(dict(group=grp, group_cn=cn, desc=desc, obj=obj,
                            base_value=(BASE['bat'][obj] if grp == 'bat' else BASE['uav'][obj] if grp == 'uav'
                                        else 1.0 if grp == 'chg' else BASE['rho']),
                            points=[(v, make_config(grp, obj, v)['id']) for v in vals]))
    return out


# ------------------------------------------------------------------ 补丁
def clear_caches():
    _core._PROFILE.clear()
    _sortie._leg_consts.cache_clear()


def restore():
    """复原全部原始对象（原地），并清空缓存。"""
    for g, T in _ORIG_TYPES.items():
        sc.TYPES[g] = T
    sc.UAVS.clear()
    sc.UAVS.update(_ORIG_UAVS)
    for g, v in _ORIG_BATS.items():
        sc.BATTERIES[g] = list(v)
    sc.T_FULL.update(_ORIG_TFULL)
    clear_caches()


def _set(cfg):
    """只替换参数、不清缓存（自检里用它演示"不清缓存会沿用旧剖面"）。"""
    for g in TYPES:
        T0 = _ORIG_TYPES[g]
        kw = {}
        if cfg['bat'][g] != len(T0.bats):
            kw['bats'] = bat_ids(g, cfg['bat'][g])
        if cfg['uav'][g] != len(T0.uavs):
            kw['uavs'] = uav_ids(g, cfg['uav'][g])
        if abs(cfg['chg'] - 1.0) > 1e-12:
            kw['T_full'] = T0.T_full * cfg['chg']
        if abs(cfg['rho'] - T0.rho) > 1e-12:
            kw['rho'] = float(cfg['rho'])
        sc.TYPES[g] = dataclasses.replace(T0, **kw) if kw else T0
    sc.UAVS.clear()
    sc.UAVS.update(dict(sorted((u, g) for g in TYPES for u in sc.TYPES[g].uavs)))
    for g in TYPES:
        sc.BATTERIES[g] = list(sc.TYPES[g].bats)
        sc.T_FULL[g] = sc.TYPES[g].T_full


def apply(cfg):
    """先复原再施加配置 cfg，清空缓存并自检字段。每个配置都应在构造初始解之前调用。"""
    restore()
    _set(cfg)
    clear_caches()
    verify(cfg)
    return describe()


def verify(cfg):
    for g in TYPES:
        T, T0 = sc.TYPES[g], _ORIG_TYPES[g]
        assert len(T.bats) == cfg['bat'][g] and T.bats == bat_ids(g, cfg['bat'][g]), (g, T.bats)
        assert len(T.uavs) == cfg['uav'][g] and T.uavs == uav_ids(g, cfg['uav'][g]), (g, T.uavs)
        assert abs(T.T_full - T0.T_full * cfg['chg']) < 1e-9 and sc.T_FULL[g] == T.T_full
        assert abs(T.rho - cfg['rho']) < 1e-12 and abs(T.cap - (1.0 - cfg['rho']) * T.E) < 1e-12
        assert sc.BATTERIES[g] == list(T.bats)
        assert all(sc.UAVS[u] == g for u in T.uavs)
        # 其余字段保持原值
        for f in dataclasses.fields(T):
            if f.name not in ('bats', 'uavs', 'T_full', 'rho'):
                assert getattr(T, f.name) == getattr(T0, f.name), (g, f.name)
    assert len(sc.UAVS) == sum(cfg['uav'].values())
    assert sc.T_FULL['R'] == _ORIG_TFULL['R']
    assert len(_core._PROFILE) == 0


def describe() -> str:
    return '; '.join(f'{g}: 机{len(T.uavs)}[{",".join(T.uavs)}] 电池{len(T.bats)}[{T.bats[0]}–{T.bats[-1]}] '
                     f'T_full={T.T_full:g}s ρ={T.rho:g} cap={T.cap:.3f}kWh'
                     for g, T in ((g, sc.TYPES[g]) for g in TYPES))


# ------------------------------------------------------------------ 自检
def selftest(verbose=True) -> list:
    """逐项验证补丁确实改变了解码、架次可行性判定、充电时长与校验器所用的数据，并能完整复原。"""
    from common.energy import max_payload
    from q2.construct import construct
    from q2.core import Sortie, decode, decode_type
    res = []

    def ok(name, cond, detail=''):
        res.append((name, bool(cond), detail))
        if verbose:
            print(('PASS ' if cond else 'FAIL ') + name + (f'  [{detail}]' if detail else ''), flush=True)

    restore()
    T = sc.TYPES['A']
    frozen = type(T).__dataclass_params__.frozen
    try:
        setattr(T, 'rho', 0.3)
        direct = True
    except dataclasses.FrozenInstanceError:
        direct = False
    ok('UAVType 为冻结 dataclass、cap 为 @property（只能用 dataclasses.replace 替换）',
       frozen and not direct and isinstance(type(T).__dict__.get('cap'), property),
       f'frozen={frozen} cap={type(type(T).__dict__.get("cap")).__name__}')

    base_seqs = construct()
    allp = [p for g in TYPES for p in base_seqs[g]]
    q_base = max_payload('C', 'S008')

    # ρ：取基线下能耗率最高的架次，ρ=0.30 时应变为不可行
    p_hi = max(allp, key=lambda p: p.E / sc.TYPES[p.g].E)
    r_hi = p_hi.E / sc.TYPES[p_hi.g].E
    cfg = make_config('rho', 'ABC', 0.30)
    restore()
    Sortie(p_hi.g, p_hi.route, p_hi.loads)                           # 基线剖面进入缓存
    _set(cfg)                                                        # 只改参数、不清缓存
    stale = Sortie(p_hi.g, p_hi.route, p_hi.loads).feasible
    clear_caches()
    fresh = Sortie(p_hi.g, p_hi.route, p_hi.loads)
    ok('ρ=0.30：高能耗架次的可行性判定随 cap 改变（不清缓存会沿用旧结论，清空后正确）',
       r_hi > 0.70 and stale and not fresh.feasible and fresh.why == '能耗超限',
       f'{p_hi.g} {"-".join(p_hi.route)} E/E_use={r_hi:.3f}；未清缓存 feasible={stale}，清空后 feasible={fresh.feasible}（{fresh.why}）')
    q_30 = max_payload('C', 'S008')
    ok('ρ=0.30：common.energy.max_payload（构造初始解选种子用）随之改变',
       abs(q_base - 58.90) < 0.01 and q_30 < q_base - 1, f'C 型 S008 最大安全载荷 {q_base:.2f} → {q_30:.2f} kg')

    # 充电时间 ×1.5
    p0 = allp[0]
    apply(make_config('chg', 'ABC', 1.5))
    p1 = Sortie(p0.g, p0.route, p0.loads)
    ok('充电 ×1.5：架次充电时长 chg 同比放大，t_chg_type 与校验器公式一致',
       abs(p1.chg - 1.5 * p0.chg) < 1e-9 and abs(t_chg_type(p0.g, p1.soc) - p1.chg) < 1e-9
       and abs(t_chg(p1.soc, sc.TYPES[p0.g].T_full) - p1.chg) < 1e-9,
       f'{p0.g} {"-".join(p0.route)} chg {p0.chg:.1f} → {p1.chg:.1f} s')

    # 电池数：A = 8 与 4
    pa = next(p for p in allp if p.g == 'A')
    for nb in (8, 4):
        apply(make_config('bat', 'A', nb))
        sch = decode({'A': [Sortie('A', pa.route, pa.loads) for _ in range(12)], 'B': [], 'C': []})
        used = sorted({pl.bat for pl in sch.placed})
        ok(f'A 型电池 = {nb}：解码使用的电池编号集合正确，校验器电池表同步',
           used == list(bat_ids('A', nb)) and sc.BATTERIES['A'] == list(bat_ids('A', nb)),
           f'使用 {used[0]}–{used[-1]} 共 {len(used)} 组')
    # 电池数减少应使同一序列更晚完工
    apply(base_config())
    seqA = [Sortie('A', pa.route, pa.loads) for _ in range(12)]
    c6 = decode_type('A', seqA).Cmax
    apply(make_config('bat', 'A', 4))
    c4 = decode_type('A', [Sortie('A', pa.route, pa.loads) for _ in range(12)]).Cmax
    ok('A 型电池 6 → 4：同一架次序列的完工时刻变晚（decode_type 使用 len(T.bats)）', c4 > c6,
       f'Cmax {c6:.1f} → {c4:.1f} s')

    # 无人机数：A = 5（新增 U09）、B = 1（去掉 U06）
    apply(make_config('uav', 'A', 5))
    sch = decode({'A': [Sortie('A', pa.route, pa.loads) for _ in range(10)], 'B': [], 'C': []})
    used = sorted({pl.uav for pl in sch.placed})
    ok('A 型无人机 = 5：新增 U09 参与解码，校验器 UAVS 表同步',
       used == ['U01', 'U02', 'U03', 'U04', 'U09'] and sc.UAVS.get('U09') == 'A', f'使用 {used}')
    apply(make_config('uav', 'B', 1))
    pb = next(p for p in allp if p.g == 'B')
    sch = decode({'A': [], 'B': [Sortie('B', pb.route, pb.loads) for _ in range(4)], 'C': []})
    used = sorted({pl.uav for pl in sch.placed})
    ok('B 型无人机 = 1：只用 U05，U06 已从 UAVS 表移除', used == ['U05'] and 'U06' not in sc.UAVS, f'使用 {used}')

    # 复原
    restore()
    same = (all(sc.TYPES[g] is _ORIG_TYPES[g] for g in TYPES) and sc.UAVS == _ORIG_UAVS
            and {g: sc.BATTERIES[g] for g in _ORIG_BATS} == _ORIG_BATS and sc.T_FULL == _ORIG_TFULL)
    p2 = Sortie(p_hi.g, p_hi.route, p_hi.loads)
    ok('restore() 后全部对象恢复原值，架次剖面与基线一致', same and p2.feasible and abs(p2.chg - p_hi.chg) < 1e-12)
    return res


if __name__ == '__main__':
    import time
    rs = selftest()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ['# 补丁自检（sens_patch.selftest）', '', f'生成时间：{time.strftime("%Y-%m-%d %H:%M:%S")}', '']
    lines += [f'- {"✅" if o else "❌"} {n}' + (f'：{d}' if d else '') for n, o, d in rs]
    (RESULT_DIR / 'patch_selftest.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('全部通过' if all(o for _, o, _ in rs) else '存在失败项')
    sys.exit(0 if all(o for _, o, _ in rs) else 1)
