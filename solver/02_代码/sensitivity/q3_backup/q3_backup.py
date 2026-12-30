# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题三备用站位与失效分析（只读补充分析）

判定规则在计算前写定（先写规则，后计算）。不改正式结果。
  规则 1  独占需求点：relay_cov.npz 中直连不可用的需求采样点里，三站中只有该站能覆盖（接入与回传都可用）的点。
  规则 2  备用站位：42264 个候选中（去掉三站本身；与原站同一像元的其他离地高度另列为"抬高或降低原站"），
          按 独占点覆盖个数↓ → 回传余量↓ → 与原站水平距离↑ → 候选序号↑ 取前 2 名。
  规则 3  单机失效：失效机全程不可用，运输方案冻结；存活机 (a) 按原计划飞，(b) 沿用原服务时段与能源组件，
          在三站中选中断秒数最少的一站驻留。逐时刻检查用 0.1 s 网格（与 7.5.4 节精细复核的时间步长相同），
          另用 common.commcheck.comm_timeline 校核。单站失效：该站服务时段全部取消，其余按原计划。
  规则 4  单点依赖：交接悬停点在三站中只由一站覆盖、且该站前 2 名备用站位都覆盖不到的服务区。
链路判定只调用 02_代码/common（comm、commcheck、relay、sortie、geo），不另写一套判定。
覆盖位矩阵 bits（42264 × 244 个 uint64）从 npz 压缩包中按块流式读取，始终保持位压缩格式。

用法：python 02_代码/sensitivity/q3_backup/q3_backup.py        （任意工作目录；单进程；无随机数，重复运行结果相同）
输入（只读）：03_结果/q3/{sorties,relay_sorties,stations}.csv、FROZEN.json、relay_cov.npz；
            03_结果/compare/q3_cover/station_failure.csv
            （提交包中 FROZEN.json、station_failure.csv 取同级 支撑材料/ 下的同名文件；relay_cov.npz 先运行 python -m q3.coverage 生成）
输出：03_结果/sensitivity/q3_backup/{station_failure_ext.csv, uav_failure.csv, backup_sites.csv, summary.json}
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                          # 数值库单线程：必须在 import numpy 之前
os.environ.setdefault("NUMBA_NUM_THREADS", "4")   # common 的 numba 并行函数只用少量线程（仍是单进程）

import sys  # noqa: E402

sys.dont_write_bytecode = True                    # 不写 .pyc（common 与本目录）

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from collections import OrderedDict  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]        # 项目根：02_代码 的上一级
sys.path.insert(0, str(ROOT / '02_代码'))

import numpy as np  # noqa: E402

from common import comm  # noqa: E402
from common import scenario as sc  # noqa: E402
from common.commcheck import RelayWin, comm_timeline  # noqa: E402
from common.geo import hdist, hdist_arr  # noqa: E402
from common.relay import eval_relay, max_serve_time, relay_path  # noqa: E402
from common.sortie import eval_sortie  # noqa: E402

Q3 = ROOT / '03_结果' / 'q3'
COV = Q3 / 'relay_cov.npz'
SUP = ROOT.parent / '支撑材料'                     # 提交包布局：程序/ 与 支撑材料/ 同级（只读）


def two_layout(rel):
    """先找 03_结果/<rel>（开发布局），再找同级的 支撑材料/<rel>（提交包布局，只读）"""
    return next((p for p in (ROOT / '03_结果' / rel, SUP / rel) if p.exists()), ROOT / '03_结果' / rel)


FAIL_CSV = two_layout('compare/q3_cover/station_failure.csv')
OUT = ROOT / '03_结果' / 'sensitivity' / 'q3_backup'
DT = 0.1                   # 逐时刻检查的时间步长 s（= 7.5.4 节精细复核）
CHUNK = 4096               # 位矩阵每块行数（约 8 MB）
TOL = 1e-9
# 结果文件站位显示名 → 论文站名。两组候选站组都列出：主方案取 03_结果/q3/stations.csv 中的三站
PAPER = {'N″': '北站', 'E″': '东站', 'W″': '西站', 'N1': '北站', 'E': '东站', 'W': '西站'}
ORDER = ['北站', '东站', '西站']
PH_NAME = ('爬升', '巡航', '下降', '交接')
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


# ============================================================================ 小工具
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def rcsv(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def wcsv(name, header, rows):
    with open(OUT / name, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    log(f'写出 {name}：{len(rows)} 行')


def r1(x):
    return round(float(x) + 0.0, 1)


def r2(x):
    return round(float(x) + 0.0, 2)


def hard_dl(s):
    """服务区 s 货箱的最早硬时限 s（与原失效表同一口径）；没有则 None。"""
    v = [sc.BOXES[b].hard_dl for b in sc.BOXES_BY_SITE[s]]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return min(v) if v else None


def dl_str(s):
    d = hard_dl(s)
    return '无' if d is None else f'{d:.0f}'


def leg_group(name):
    """航段名 → 归属：O01 往返航段计入服务区；服务区间航段记作"起点→终点"。"""
    a, b = name.split('-')
    if a == 'O01':
        return b
    if b == 'O01':
        return a
    return f'{a}→{b}'


def pack_bool(b, nw):
    """bool 向量 → 与 common.comm.link_bits 相同布局的 uint64 位向量（位 j 在第 j>>6 个字的第 j&63 位）。"""
    by = np.packbits(np.asarray(b, bool), bitorder='little')
    out = np.zeros(nw * 8, np.uint8)
    out[:len(by)] = by
    return out.view(np.uint64)


def popcnt(words):
    return int(np.bitwise_count(words).sum())


def iter_bits(chunk=CHUNK):
    """从 relay_cov.npz 中流式读取 bits.npy：每次给出 (起始行, (n, nw) uint64 块)，不整体读入。"""
    with zipfile.ZipFile(COV) as zf, zf.open('bits.npy') as f:
        ver = np.lib.format.read_magic(f)
        rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = rd(f)
        if fortran or np.dtype(dtype) != np.dtype('<u8') or len(shape) != 2:
            raise RuntimeError(f'bits.npy 格式不符：{shape} {dtype} fortran={fortran}')
        nrow, nw = shape
        r0 = 0
        while r0 < nrow:
            n = min(chunk, nrow - r0)
            need = n * nw * 8
            buf = bytearray()
            while len(buf) < need:
                part = f.read(need - len(buf))
                if not part:
                    raise RuntimeError('bits.npy 提前结束')
                buf += part
            yield r0, np.frombuffer(buf, dtype='<u8').reshape(n, nw)
            r0 += n


def fetch_rows(want):
    """流式取出指定候选行（位压缩）。"""
    want = sorted({int(i) for i in want})
    out = {}
    for r0, blk in iter_bits():
        for i in want:
            if r0 <= i < r0 + len(blk):
                out[i] = blk[i - r0].copy()
        if len(out) == len(want):
            break
    return out


def peak_mem_mb():
    """本进程峰值工作集与峰值提交内存（MB，Windows）；只打印，不写入结果文件。"""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.WinDLL('kernel32'), ctypes.WinDLL('psapi')
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return None
        return pmc.PeakWorkingSetSize / 2 ** 20, pmc.PeakPagefileUsage / 2 ** 20
    except Exception:  # noqa: BLE001
        return None


def bh_margin(pos):
    return comm.L_RG - comm.path_loss(pos, comm.G01)[0]


def acc_margin(p, pos):
    return comm.L_TR - comm.path_loss(p, pos)[0]


# ============================================================================ 0. 输入与冻结核对
OUT.mkdir(parents=True, exist_ok=True)
SUMMARY = OrderedDict()
SUMMARY['说明'] = ('J-C03 备用站位与失效分析（只读补充分析，不改主答案，D-049）。事先规则见 00_总控/新计算/J-C03_报告.md 第 1 节；'
                 '链路判定只调用 02_代码/common。时间单位 s，余量单位 dB。')
frozen = json.load(open(two_layout('q3/FROZEN.json'), encoding='utf-8'))
sha_in = OrderedDict((k, sha256(Q3 / k)) for k in ('sorties.csv', 'relay_sorties.csv', 'stations.csv', 'relay_cov.npz'))
sha_in['compare/q3_cover/station_failure.csv'] = sha256(FAIL_CSV)
frozen_ok = all(sha_in[k] == frozen['SHA256'][k] for k in ('sorties.csv', 'relay_sorties.csv'))
SUMMARY['输入SHA256'] = sha_in
SUMMARY['冻结文件核对'] = dict(通过=bool(frozen_ok), 依据='sorties.csv、relay_sorties.csv 的 SHA-256 与 03_结果/q3/FROZEN.json 一致')
log('冻结文件 SHA-256 核对：', '通过' if frozen_ok else '不通过')


def stop(reason, detail):
    SUMMARY['复现核对'] = dict(通过=False, 原因=reason, 明细=detail)
    json.dump(SUMMARY, open(OUT / 'summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    log('复现核对未通过，停止：', reason)
    sys.exit(2)


if not frozen_ok:
    stop('冻结文件哈希不一致', {k: sha_in[k] for k in ('sorties.csv', 'relay_sorties.csv')})

# ---------------------------------------------------------------- 三站
REL = rcsv(Q3 / 'relay_sorties.csv')
REL_BY_ST = {}
for r in REL:
    REL_BY_ST.setdefault(PAPER[r['显示名']], []).append(r)
ST = OrderedDict()
_rows = {PAPER[r['显示名']]: r for r in rcsv(Q3 / 'stations.csv')}
for nm in ORDER:
    r = _rows[nm]
    rr = REL_BY_ST[nm][0]
    pos = (float(rr['悬停经度（°）']), float(rr['悬停纬度（°）']), float(rr['悬停海拔（m）']))  # 冻结方案中的悬停位置
    lon, lat, agl = float(r['经度']), float(r['纬度']), float(r['离地高度m'])
    assert abs(lon - pos[0]) < 1e-9 and abs(lat - pos[1]) < 1e-9 and abs(float(r['悬停海拔m']) - pos[2]) < 0.01, nm
    ST[nm] = dict(name=nm, code=r['显示名'], site=r['站名'], lon=lon, lat=lat, agl=agl, pos=pos,
                  bh_ok=bool(comm.backhaul_ok(pos)), bh=bh_margin(pos))
SUMMARY['站名对照'] = {nm: f"{ST[nm]['code']}（stations.csv 站名 {ST[nm]['site']}）" for nm in ORDER}

# ============================================================================ 1. 复现核对：单站失效时失去交接覆盖的服务区
log('复现核对：用 common 重算三站交接覆盖与原失效表比较')
NEED, HOVER, HOVER_DIRECT = {}, {}, {}
for s in sc.SITES:
    P = np.concatenate([comm.leg_track('O01', s).P, comm.leg_track(s, 'O01').P])
    d = np.concatenate([comm.leg_direct('O01', s), comm.leg_direct(s, 'O01')])
    NEED[s] = P[~d]
    HOVER[s] = comm.hover_pos(s)
    HOVER_DIRECT[s] = bool(comm.direct_ok_many(np.array([HOVER[s]]))[0])
RELAY_SITES = [s for s in sc.SITES if len(NEED[s]) or not HOVER_DIRECT[s]]
HCOV, HMAR, COVF = {}, {}, {}
for s in sc.SITES:
    HMAR[s] = {nm: acc_margin(HOVER[s], ST[nm]['pos']) for nm in ORDER}
    HCOV[s] = [] if HOVER_DIRECT[s] else [nm for nm in ORDER if ST[nm]['bh_ok'] and
                                          bool(comm.access_ok_many(np.array([HOVER[s]]), ST[nm]['pos'])[0])]
    COVF[s] = {nm: (comm.access_ok_many(NEED[s], ST[nm]['pos']) & ST[nm]['bh_ok']) if len(NEED[s])
               else np.zeros(0, bool) for nm in ORDER}
EXCL, EXCL36, LOSTLEG = {}, {}, {}
for nm in ORDER:
    others = [o for o in ORDER if o != nm]
    EXCL[nm] = [s for s in RELAY_SITES if HCOV[s] == [nm]]
    EXCL36[nm] = [s for s in EXCL[nm] if hard_dl(s) is not None and hard_dl(s) <= 3600 + TOL]
    LOSTLEG[nm] = [s for s in RELAY_SITES if len(NEED[s]) and s not in EXCL[nm] and
                   bool((COVF[s][nm] & ~np.any([COVF[s][o] for o in others], axis=0)).any())]
_fail = rcsv(FAIL_CSV)
_main_codes = {ST[nm]['code'] for nm in ORDER}
_groups = OrderedDict()
for _r in _fail:
    _groups.setdefault(_r['组'], set()).add(_r['失效站'])
_cand = [g for g, codes in _groups.items() if codes == _main_codes]
if len(_cand) != 1:
    stop('单站失效表中找不到主方案三站所在的组', dict(主方案三站=sorted(_main_codes),
                                             各组=OrderedDict((g, sorted(c)) for g, c in _groups.items())))
MAIN_GROUP = _cand[0]                             # 单站失效表中主方案所在组的标记（随主方案而定，不写死）
SUMMARY['主方案站组'] = dict(单站失效表中的组=MAIN_GROUP, 三站显示名=sorted(_main_codes))
orig = [r for r in _fail if r['组'] == MAIN_GROUP]
chk_rows, mism = [], []
for r in orig:
    nm = PAPER[r['失效站']]
    mine = OrderedDict([('回传余量dB', f"{ST[nm]['bh']:.2f}"), ('失去交接覆盖的服务区', '、'.join(EXCL[nm])),
                        ('个数', str(len(EXCL[nm]))), ('其中3600s硬时限', '、'.join(EXCL36[nm])),
                        ('3600s个数', str(len(EXCL36[nm]))), ('另有航段需求点失去覆盖的服务区', '、'.join(LOSTLEG[nm]))])
    for k, v in mine.items():
        ok = (abs(float(v) - float(r[k])) < 0.005 + TOL) if k == '回传余量dB' else (v == r[k].strip())
        chk_rows.append(dict(站=nm, 项=k, 原表=r[k], 重算=v, 一致=bool(ok)))
        if not ok:
            mism.append(chk_rows[-1])
if len(orig) != 3 or mism:
    stop('单站失效表复现不一致', mism or f'原表所选站组行数 {len(orig)}')
log('  三站 × 6 项全部一致')

# ---------------------------------------------------------------- 运输架次重建
SOR = rcsv(Q3 / 'sorties.csv')
EVS, SIDS, ev_dmax = [], [], 0.0
for r in SOR:
    boxes = [b.strip() for b in r['货箱编号列表'].split(',') if b.strip()]
    ev = eval_sortie(r['机型编号'], r['访问服务区顺序'], boxes, start=float(r['开始时刻（s）']))
    if not ev.feasible:
        stop('运输架次重建不可行', dict(架次=r['架次编号'], 原因=ev.reasons))
    arr = dict(kv.split(':') for kv in r['各站到达时刻（s）'].split(';'))
    dep = dict(kv.split(':') for kv in r['各站离开时刻（s）'].split(';'))
    dd = [abs(ev.takeoff - float(r['起飞时刻（s）'])), abs(ev.ret - float(r['返回O01时刻（s）']))]
    dd += [abs(ev.arrive[s] - float(arr[s])) for s in ev.route] + [abs(ev.depart[s] - float(dep[s])) for s in ev.route]
    ev_dmax = max(ev_dmax, max(dd))
    EVS.append(ev)
    SIDS.append(r['架次编号'])
if ev_dmax > 0.05 + 1e-6:
    stop('运输架次时刻重建不一致', dict(最大差s=ev_dmax))
log(f'  24 个运输架次重建，时刻最大差 {ev_dmax:.3f} s')

# ---------------------------------------------------------------- 中继计划（冻结）
PLAN = []
for r in REL:
    nm = PAPER[r['显示名']]
    p = dict(rid=r['中继架次编号'], uav=r['中继无人机编号'], pack=r['能源组件编号'], st=nm,
             start=float(r['开始时刻（s）']), ready=float(r['建链完成时刻（s）']), end=float(r['服务结束时刻（s）']),
             ret=float(r['返回O01时刻（s）']), E=float(r['架次能耗（kWh）']))
    e = eval_relay(ST[nm]['lon'], ST[nm]['lat'], ST[nm]['agl'], start=p['start'], serve_end=p['end'])
    dmax = max(abs(e.ready - p['ready']), abs(e.ret - p['ret']))
    if not e.feasible or dmax > 0.05 + 1e-6 or abs(e.E - p['E']) > 5e-5 + 1e-9:
        stop('中继架次重建不一致', dict(架次=p['rid'], 建链差=e.ready - p['ready'], 返回差=e.ret - p['ret'], 能耗差=e.E - p['E']))
    PLAN.append(p)
PLAN.sort(key=lambda p: (p['uav'], p['start']))
assert len({p['pack'] for p in PLAN}) == len(PLAN), '能源组件有复用，需另加组件充满约束'
UAVS = sorted({p['uav'] for p in PLAN})
UAV_ST = {u: '、'.join(p['st'] for p in PLAN if p['uav'] == u) for u in UAVS}
log('  中继架次重建一致：', '；'.join(f"{p['rid']} {p['uav']} {p['st']} {p['ready']}–{p['end']}" for p in PLAN))

# ============================================================================ 2. 规则 1：独占需求点（relay_cov.npz）
log('读取 relay_cov.npz 的小数组（位矩阵另行流式读取）')
with np.load(COV) as z:
    CAND = z['cand']            # [lon, lat, z_h, agl, z_ground, r, c]
    PN = z['P']
    PLEG = z['leg']
    DIRECT = z['direct']
    LEGS = [str(x) for x in z['legs']]
NC, NPT = len(CAND), len(PN)      # NC：网格候选数；备用站位只在这 NC 个候选中找
NW = (NPT + 63) // 64
NEED_B = ~DIRECT
VIRT = OrderedDict()               # 坐标不与候选行逐位相同的站：追加为虚拟行（序号 ≥ NC），覆盖位按实际坐标用 link_bits 直接算
for nm in ORDER:
    t = ST[nm]
    t['twin'] = []
    m = np.nonzero((np.abs(CAND[:, 0] - t['lon']) < 1e-6) & (np.abs(CAND[:, 1] - t['lat']) < 1e-6) &
                   (np.abs(CAND[:, 3] - t['agl']) < 1e-9))[0]
    if len(m) == 1 and abs(CAND[m[0], 2] - t['pos'][2]) <= 0.01:
        t['grid'] = True
        t['ci'] = int(m[0])
        t['rc'] = (int(CAND[m[0], 5]), int(CAND[m[0], 6]))
        t['samexy'] = [int(i) for i in np.nonzero((CAND[:, 5] == CAND[m[0], 5]) & (CAND[:, 6] == CAND[m[0], 6]))[0]
                       if i != m[0]]
    elif len(m) == 0:
        # 主方案（WEN1）的站位按 5 位小数记录，与网格点差 < 1 m；西站离地 270 m 不在 50 m 档位上（精修所得）。
        # 按实际坐标建虚拟行；同一水平网格点（2e-5°，约 2 m 内）上的其他离地高度仍作"原站同位抬高或降低"
        mh = np.nonzero((np.abs(CAND[:, 0] - t['lon']) < 2e-5) & (np.abs(CAND[:, 1] - t['lat']) < 2e-5))[0]
        t['grid'] = False
        t['ci'] = len(CAND)
        t['rc'] = (int(CAND[mh[0], 5]), int(CAND[mh[0], 6])) if len(mh) else (-1, -1)
        t['twin'] = [int(i) for i in mh if abs(CAND[i, 3] - t['agl']) < 1e-9]      # 同位同高的网格点（即原站本身）
        t['samexy'] = [int(i) for i in mh if abs(CAND[i, 3] - t['agl']) >= 1e-9]
        CAND = np.vstack([CAND, np.array([[t['pos'][0], t['pos'][1], t['pos'][2], t['agl'],
                                           t['pos'][2] - t['agl'], t['rc'][0], t['rc'][1]]], dtype=CAND.dtype)])
        VIRT[t['ci']] = nm
    else:
        stop('三站在候选表中定位失败', dict(站=nm, 匹配=m.tolist()))
SUMMARY['站位与候选网格'] = OrderedDict(
    (nm, dict(坐标与候选行逐位相同=ST[nm]['grid'], 同一水平网格点上有同高候选=bool(ST[nm]['twin']),
              同位其他离地高度候选数=len(ST[nm]['samexy']), 离地高度m=ST[nm]['agl'])) for nm in ORDER)
TWIN_CI = {i for nm in ORDER for i in ST[nm]['twin']}
if VIRT:
    log('  按实际坐标建虚拟行的站（覆盖位直接计算）：', '、'.join(VIRT.values()),
        '；其中同一网格点上有同高候选的：', '、'.join(nm for nm in ORDER if ST[nm]['twin']) or '无')
ROWS = fetch_rows([ST[nm]['ci'] for nm in ORDER if ST[nm]['grid']] + [i for nm in ORDER for i in ST[nm]['samexy']])
for _ci in VIRT:
    ROWS[_ci] = comm.link_bits(CAND[[_ci], :3], PN, comm.L_TR)[0]
bits_ok = True
for nm in ORDER:
    rb = comm.link_bits(CAND[[ST[nm]['ci']], :3], PN, comm.L_TR)[0]
    bits_ok &= bool(np.array_equal(rb, ROWS[ST[nm]['ci']]))
if not bits_ok:
    stop('三站缓存行与 common.comm.link_bits 重算不一致', {})
log('  三站缓存行与 link_bits 重算逐位一致')
NEED_W = pack_bool(NEED_B, NW)
RW = {nm: ROWS[ST[nm]['ci']] for nm in ORDER}
EXW, EXB = {}, {}
for nm in ORDER:
    oth = np.zeros(NW, np.uint64)
    for o in ORDER:
        if o != nm:
            oth |= RW[o]
    EXW[nm] = RW[nm] & ~oth & NEED_W
    EXB[nm] = comm.bits_to_bool(EXW[nm], NPT)
ANY3 = RW['北站'] | RW['东站'] | RW['西站']
n_need = popcnt(NEED_W)
n_none = popcnt(NEED_W & ~ANY3)
n_multi = n_need - n_none - sum(popcnt(EXW[nm]) for nm in ORDER)
EX_INFO = OrderedDict()
for nm in ORDER:
    idx = np.nonzero(EXB[nm])[0]
    by = OrderedDict()
    for li in PLEG[idx]:
        g = leg_group(LEGS[li])
        by[g] = by.get(g, 0) + 1
    EX_INFO[nm] = dict(个数=int(len(idx)), 按航段归属=dict(sorted(by.items())))
SUMMARY['独占需求点'] = OrderedDict(需求点总数=int(n_need), 三站都覆盖不到=int(n_none), 被两站及以上覆盖=int(n_multi),
                               各站=EX_INFO,
                               口径='relay_cov.npz 中直连不可用的需求采样点（O01 往返与水平距离 ≤ 6 km 的服务区间航段，巡航每 30 m、垂直每 10 m 取 1 点并保留端点与直连切换点）')
log(f"  需求点 {n_need}，三站都覆盖不到 {n_none}，独占：" + '，'.join(f"{nm} {EX_INFO[nm]['个数']}" for nm in ORDER))

# ---------------------------------------------------------------- 全分辨率独占点（O01 往返航段，10 m / 5 m）
EXF = {}
for nm in ORDER:
    pts, lab = [], []
    for s in RELAY_SITES:
        if not len(NEED[s]):
            continue
        oth = np.any([COVF[s][o] for o in ORDER if o != nm], axis=0)
        m = COVF[s][nm] & ~oth
        pts.append(NEED[s][m])
        lab += [s] * int(m.sum())
    EXF[nm] = (np.concatenate(pts) if pts else np.zeros((0, 3)), np.array(lab))

# ============================================================================ 3. 规则 2：备用站位
log('规则 2：流式计算 42264 个候选对各站独占点的覆盖个数')
CNT = {nm: np.zeros(len(CAND), np.int64) for nm in ORDER}
for r0, blk in iter_bits():
    for nm in ORDER:
        CNT[nm][r0:r0 + len(blk)] = np.bitwise_count(blk & EXW[nm]).sum(axis=1)
for _ci in VIRT:                   # 虚拟行（不在网格上的站）不在 npz 位矩阵中，单独计数
    for nm in ORDER:
        CNT[nm][_ci] = int(np.bitwise_count(ROWS[_ci] & EXW[nm]).sum())
for nm in ORDER:
    assert CNT[nm][ST[nm]['ci']] == EX_INFO[nm]['个数']
log('  计算全部候选的回传余量与水平距离')
LB = comm.path_loss_many(CAND[:, :3], np.asarray(comm.G01, float)[None, :])[0]
BHM = comm.L_RG - LB
n_bad_bh = int((BHM[:NC] < -TOL).sum())   # 只数网格候选
STATION_CI = {ST[nm]['ci'] for nm in ORDER}


def cand_info(ci, nm, row=None, rank=None, kind='备用站位'):
    """候选 ci 作为站 nm 的备用（或抬高原站）时的各项指标。"""
    lon, lat, zh, agl = (float(x) for x in CAND[ci, :4])
    pos = (lon, lat, zh)
    ex_n = EX_INFO[nm]['个数']
    d = OrderedDict(站=nm, 类别=kind, 名次=rank, 候选序号=int(ci), 经度=round(lon, 6), 纬度=round(lat, 6),
                    离地高度m=agl, 悬停海拔m=r2(zh), 覆盖独占点个数=int(CNT[nm][ci]), 独占点总数=ex_n,
                    覆盖率pct=r2(100.0 * CNT[nm][ci] / ex_n) if ex_n else None,
                    回传余量dB=r2(BHM[ci]), 回传可用_复核=bool(comm.backhaul_ok(pos)),
                    与原站水平距离m=r1(hdist(ST[nm]['lon'], ST[nm]['lat'], lon, lat)))
    if row is not None:
        rb = comm.bits_to_bool(row, NPT)
        miss = np.nonzero(EXB[nm] & ~rb)[0]
        by = OrderedDict()
        for li in PLEG[miss]:
            g = leg_group(LEGS[li])
            by[g] = by.get(g, 0) + 1
        d['漏掉的独占点_按航段归属'] = dict(sorted(by.items()))
        d['漏掉的服务区'] = sorted(by)          # O01 往返航段记服务区；服务区间航段记"起点→终点"
    hv = OrderedDict()
    for s in EXCL[nm]:
        ok = bool(comm.access_ok_many(np.array([HOVER[s]]), pos)[0])
        L, b, D = comm.path_loss(HOVER[s], pos)
        hv[s] = dict(可覆盖=ok, 接入余量dB=r2(comm.L_TR - L), 遮挡=int(b), 三维距离m=r1(D), 原站接入余量dB=r2(HMAR[s][nm]))
    d['独占交接悬停点'] = hv
    d['独占交接悬停点全部覆盖'] = all(v['可覆盖'] for v in hv.values())
    PF, lab = EXF[nm]
    if len(PF):
        okf = comm.access_ok_many(PF, pos)
        d['全分辨率独占点覆盖率pct'] = r2(100.0 * okf.mean())
        d['全分辨率漏点服务区'] = sorted(set(lab[~okf].tolist()))
    rp = relay_path(lon, lat, agl)
    d['单架次最长服务s'] = r1(max_serve_time(lon, lat, agl))
    d['去程s'] = r1(rp.t_out)
    d['往返飞行能耗kWh'] = round(rp.E_fly, 4)
    d['pos'] = pos
    return d


BACKUP, RAISE = OrderedDict(), OrderedDict()
for nm in ORDER:
    ex_ids = STATION_CI | TWIN_CI | set(ST[nm]['samexy'])
    ids = np.array([i for i in range(NC) if i not in ex_ids])
    dist = hdist_arr(ST[nm]['lon'], ST[nm]['lat'], CAND[ids, 0], CAND[ids, 1])
    order = np.lexsort((ids, dist, -BHM[ids], -CNT[nm][ids]))
    top = [int(ids[k]) for k in order[:2]]
    full = int((CNT[nm][ids] == EX_INFO[nm]['个数']).sum())
    BACKUP[nm] = dict(top=top, 候选池=int(len(ids)), 覆盖全部独占点的候选数=full,
                      最高覆盖率pct=r2(100.0 * CNT[nm][top[0]] / EX_INFO[nm]['个数']))
rows_top = fetch_rows([i for nm in ORDER for i in BACKUP[nm]['top']])
for nm in ORDER:
    BACKUP[nm]['info'] = [cand_info(ci, nm, rows_top[ci], rank=k + 1) for k, ci in enumerate(BACKUP[nm]['top'])]
    RAISE[nm] = [cand_info(ci, nm, ROWS[ci], kind='抬高或降低原站') for ci in
                 sorted(ST[nm]['samexy'], key=lambda i: CAND[i, 3])]
    RAISE[nm].insert(0, cand_info(ST[nm]['ci'], nm, ROWS[ST[nm]['ci']], kind='原站'))
    b = BACKUP[nm]['info']
    log(f"  {nm} 独占 {EX_INFO[nm]['个数']}：第 1 名 ({b[0]['经度']}, {b[0]['纬度']}) {b[0]['离地高度m']:.0f} m "
        f"覆盖 {b[0]['覆盖率pct']}% 回传 {b[0]['回传余量dB']} dB 距 {b[0]['与原站水平距离m']} m；"
        f"第 2 名 覆盖 {b[1]['覆盖率pct']}% 回传 {b[1]['回传余量dB']} dB")

# ============================================================================ 4. 规则 3：逐时刻检查（0.1 s 网格）
log('规则 3：生成 0.1 s 网格上的运输机位置')
SITE_IX = {s: i for i, s in enumerate(sc.SITES)}
STAGES = []
_K, _T, _P, _S, _KIND, _AREA, _STG = [], [], [], [], [], [], []
for i, ev in enumerate(EVS):
    segs = []
    for le in ev.legs:
        tr = comm.leg_track(le.frm, le.to)
        off = tr.offsets(ev.g) + le.t_dep
        area = le.to if le.to != 'O01' else le.frm
        bounds = ((le.t_dep, le.t_top), (le.t_top, le.t_desc), (le.t_desc, le.t_arr))
        for ph in range(3):
            m = tr.phase == ph
            t0, t1 = bounds[ph]
            assert abs(off[m][0] - t0) < 1e-6 and abs(off[m][-1] - t1) < 1e-6
            STAGES.append(f'{le.frm}-{le.to}{PH_NAME[ph]}')
            segs.append((t0, t1, ph, area, len(STAGES) - 1, off[m], tr.P[m]))
        if le.to != 'O01':
            s = le.to
            STAGES.append(f'{s}{PH_NAME[3]}')
            segs.append((ev.arrive[s], ev.depart[s], 3, s, len(STAGES) - 1, None, np.asarray(HOVER[s], float)))
    kmin = int(math.ceil(ev.takeoff * 10 - 1e-6))
    kmax = int(math.floor(ev.ret * 10 + 1e-6))
    k = np.arange(kmin, kmax + 1, dtype=np.int64)
    t = k / 10.0
    starts = np.array([sg[0] for sg in segs])
    sj = np.clip(np.searchsorted(starts, t, side='right') - 1, 0, len(segs) - 1)
    P = np.empty((len(t), 3))
    kind = np.empty(len(t), np.int8)
    area = np.empty(len(t), np.int16)
    stg = np.empty(len(t), np.int32)
    for j, (t0, t1, ph, ar, si, xs, Pm) in enumerate(segs):
        sel = sj == j
        if not sel.any():
            continue
        assert t[sel].min() >= t0 - 1e-6 and t[sel].max() <= t1 + 1e-6
        if ph == 3:
            P[sel] = Pm
        else:
            for c in range(3):
                P[sel, c] = np.interp(t[sel], xs, Pm[:, c])
        kind[sel], area[sel], stg[sel] = ph, SITE_IX[ar], si
    _K.append(k), _T.append(t), _P.append(P), _S.append(np.full(len(t), i, np.int16))
    _KIND.append(kind), _AREA.append(area), _STG.append(stg)
KS, TS, PS = np.concatenate(_K), np.concatenate(_T), np.concatenate(_P)
SI, KIND, AREA, STG = np.concatenate(_S), np.concatenate(_KIND), np.concatenate(_AREA), np.concatenate(_STG)
del _K, _T, _P, _S, _KIND, _AREA, _STG
NS = len(TS)
log(f'  网格点 {NS}（{NS * DT:.1f} s 飞行与交接）；直连判定')
DIR = comm.direct_ok_many(PS)
NEEDI = np.nonzero(~DIR)[0]
log(f'  需要中继的网格点 {len(NEEDI)}（{len(NEEDI) * DT:.1f} s）')

POS = OrderedDict((nm, ST[nm]['pos']) for nm in ORDER)
GEO = OrderedDict((nm, (ST[nm]['lon'], ST[nm]['lat'], ST[nm]['agl'])) for nm in ORDER)
for nm in ORDER:
    b = BACKUP[nm]['info'][0]
    POS['备用1_' + nm] = b['pos']
    GEO['备用1_' + nm] = (float(CAND[b['候选序号'], 0]), float(CAND[b['候选序号'], 1]), float(CAND[b['候选序号'], 3]))
ACC, BHOK = {}, {}
for key, pos in POS.items():
    a = np.zeros(NS, bool)
    a[NEEDI] = comm.access_ok_many(PS[NEEDI], pos)
    ACC[key] = a
    BHOK[key] = bool(comm.backhaul_ok(pos))
log('  各站与第 1 名备用站位的接入判定完成')


def label(key):
    return key.replace('备用1_', '') + '第 1 名备用站位' if key.startswith('备用1_') else key


def make_windows(assign):
    """assign：中继架次 → 位置键（None 表示取消）。沿用原服务时段与能源组件，逐架次用 eval_relay 检查可行性。"""
    wins, notes, energy, feas = [], [], {}, True
    for u in UAVS:
        free = 0.0
        for p in [q for q in PLAN if q['uav'] == u]:
            key = assign.get(p['rid'], p['st'])
            if key is None:
                continue
            lon, lat, agl = GEO[key]
            if key == p['st'] and p['start'] >= free - 1e-6:
                # 位置不变且原开始时刻可行：原样沿用冻结方案的时刻（建链完成、服务结束取结果表的值）
                e = eval_relay(lon, lat, agl, start=p['start'], serve_end=p['end'])
                ready, end = p['ready'], p['end']
            else:
                rp = relay_path(lon, lat, agl)
                s_nom = p['ready'] - sc.RELAY.link - rp.t_out - sc.RELAY.prep
                s = max(s_nom, 0.0, free)
                end = p['end']
                e = eval_relay(lon, lat, agl, start=s, serve_end=end)
                if e.serve_end_max < end - TOL:
                    notes.append(f"{p['rid']} 服务终点提前 {end - e.serve_end_max:.1f} s（能量）")
                    end = e.serve_end_max
                    e = eval_relay(lon, lat, agl, start=s, serve_end=end)
                if s - s_nom > 1e-6:
                    notes.append(f"{p['rid']} 服务起点推迟 {s - s_nom:.1f} s（{'周转' if free > s_nom else '0 s 起算'}）")
                ready = e.ready
            if ready >= end - TOL:
                notes.append(f"{p['rid']} 服务时段为空")
                feas = False
                continue
            feas &= bool(e.feasible)
            energy[p['rid']] = round(e.E, 4)
            wins.append(dict(rid=p['rid'], uav=u, key=key, ready=ready, end=end))
            free = e.ret + sc.RELAY.turn
    return wins, notes, energy, feas


def evaluate(wins, cc=True):
    """0.1 s 网格统计中断；cc=True 时另用 commcheck.comm_timeline 校核。"""
    cov = DIR.copy()
    for w in wins:
        if BHOK[w['key']]:
            cov |= ACC[w['key']] & (TS >= w['ready'] - TOL) & (TS <= w['end'] + TOL)
    out = ~cov
    res = OrderedDict()
    res['中断秒数'] = r1(out.sum() * DT)
    res['需中继秒数'] = r1(len(NEEDI) * DT)
    res['中断占需中继比例pct'] = r2(100.0 * out.sum() / len(NEEDI))
    aff = sorted({SIDS[i] for i in np.unique(SI[out])})
    res['受影响架次'] = aff
    area = OrderedDict()
    for s in sc.SITES:
        m = out & (AREA == SITE_IX[s])
        if m.any():
            area[s] = dict(中断s=r1(m.sum() * DT), 交接中断s=r1((m & (KIND == 3)).sum() * DT), 最早硬时限s=hard_dl(s),
                           架次=sorted({SIDS[i] for i in np.unique(SI[m])}))
    res['受影响服务区'] = area
    res['交接中断的服务区'] = [s for s, v in area.items() if v['交接中断s'] > 0]
    res['其中3600s硬时限'] = [s for s in area if hard_dl(s) is not None and hard_dl(s) <= 3600 + TOL]
    # 最长连续中断（同一架次内连续的网格点）
    best, cur, prev = 0, 0, None
    for i in np.nonzero(out)[0]:
        cur = cur + 1 if (prev is not None and SI[i] == SI[prev] and KS[i] == KS[prev] + 1) else 1
        best = max(best, cur)
        prev = i
    res['最长连续中断s'] = r1(best * DT)
    if cc:
        relays = [RelayWin(w['rid'], *POS[w['key']], w['ready'], w['end']) for w in wins]
        gap = 0.0
        for ev in EVS:
            gap += comm_timeline(ev, relays).gap
        res['comm_timeline中断秒数'] = r1(gap)
        res['两种算法之差s'] = r1(gap - out.sum() * DT)
    return res


def win_str(wins):
    return '；'.join(f"{w['rid']} {label(w['key'])} {w['ready']:.1f}–{w['end']:.1f}" for w in wins)


# ---------------------------------------------------------------- 情形
log('计算各情形（0.1 s 网格 + comm_timeline 校核）')
SC = OrderedDict()
_cache = {}


def run(name, assign, **meta):
    wins, notes, energy, feas = make_windows(assign)
    key = tuple((w['rid'], w['key'], round(w['ready'], 6), round(w['end'], 6)) for w in wins)
    if key not in _cache:
        _cache[key] = evaluate(wins)
    r = OrderedDict(meta)
    r['服务时段'] = win_str(wins)
    r['时段调整'] = '；'.join(notes)
    r['中继能耗kWh'] = energy
    r['中继计划可行'] = bool(feas)
    r.update(_cache[key])
    SC[name] = r
    log(f"  {name}：中断 {r['中断秒数']} s（校核 {r.get('comm_timeline中断秒数')} s），受影响架次 {len(r['受影响架次'])}，"
        f"服务区 {'、'.join(r['受影响服务区'])}")
    return r


BASE = run('基准（无失效）', {})
for nm in ORDER:
    run(f'单站失效：{nm}', {p['rid']: None for p in PLAN if p['st'] == nm}, 失效站=nm)
for nm in ORDER:
    run(f'单站失效：{nm}，改驻第 1 名备用站位', {p['rid']: '备用1_' + nm for p in PLAN if p['st'] == nm},
        失效站=nm, 备用站位='备用1_' + nm)
UAVF = OrderedDict()
for u in UAVS:
    sv = [v for v in UAVS if v != u][0]
    dead = {p['rid']: None for p in PLAN if p['uav'] == u}
    ra = run(f'单机失效：{u}，(a) 按原计划', dead, 失效中继机=u, 存活中继机=sv, 做法='(a) 按原计划飞', 驻留站=UAV_ST[sv])
    opts = []
    for k, nm in enumerate(ORDER):
        asg = dict(dead)
        asg.update({p['rid']: nm for p in PLAN if p['uav'] == sv})
        rb = run(f'单机失效：{u}，(b) 驻{nm}', asg, 失效中继机=u, 存活中继机=sv, 做法='(b) 单站驻留', 驻留站=nm)
        opts.append((rb['中断秒数'], len(rb['受影响架次']), k, nm))
    pick = min(opts)[3]
    for k, nm in enumerate(ORDER):
        SC[f'单机失效：{u}，(b) 驻{nm}']['入选'] = nm == pick
    UAVF[u] = dict(存活=sv, a=ra, b_pick=pick)

# ============================================================================ 5. 规则 4：单点依赖
log('规则 4：交接悬停点的候选池覆盖')
HP = np.array([HOVER[s] for s in RELAY_SITES])
HB = comm.bits_to_bool(comm.link_bits(CAND[:, :3], HP, comm.L_TR), len(RELAY_SITES))   # (42264, 12)，很小
SPD = OrderedDict()
for j, s in enumerate(RELAY_SITES):
    nm = HCOV[s][0] if len(HCOV[s]) == 1 else None
    ids = np.nonzero(HB[:, j] & (BHM >= -TOL))[0]
    other = np.array([i for i in ids if i not in STATION_CI and i not in TWIN_CI and
                      not (nm and (int(CAND[i, 5]), int(CAND[i, 6])) == ST[nm]['rc'])], dtype=np.int64)
    mar = comm.L_TR - comm.path_loss_many(CAND[other, :3], HP[j])[0] if len(other) else np.zeros(0)
    k = int(np.argmax(mar)) if len(other) else None
    bk = [bool(b['独占交接悬停点'].get(s, {}).get('可覆盖', False)) for b in BACKUP[nm]['info']] if nm else []
    spd = OrderedDict(服务区=s, 最早硬时限s=hard_dl(s), 三站中能覆盖交接的站=HCOV[s],
                      接入余量dB=r2(HMAR[s][nm]) if nm else None,
                      候选池中能覆盖的候选数_不含三站与原站同位=int(len(other)),
                      其中最大接入余量dB=r2(mar[k]) if k is not None else None,
                      该候选=(dict(经度=round(float(CAND[other[k], 0]), 6), 纬度=round(float(CAND[other[k], 1]), 6),
                                离地高度m=float(CAND[other[k], 3]), 回传余量dB=r2(BHM[other[k]]),
                                与原站水平距离m=r1(hdist(ST[nm]['lon'], ST[nm]['lat'], CAND[other[k], 0], CAND[other[k], 1]))
                                ) if k is not None and nm else None),
                      前2名备用站位能否覆盖=bk,
                      原站同位抬高后的接入余量dB={f"{int(c['离地高度m'])} m": c['独占交接悬停点'].get(s, {}).get('接入余量dB')
                                         for c in RAISE[nm]} if nm else {},
                      原站同位各高度的遮挡={f"{int(c['离地高度m'])} m": c['独占交接悬停点'].get(s, {}).get('遮挡')
                                    for c in RAISE[nm]} if nm else {},
                      第1名备用站位接入余量dB=(BACKUP[nm]['info'][0]['独占交接悬停点'].get(s, {}).get('接入余量dB')
                                       if nm else None))
    spd['单点依赖'] = bool(nm is not None and not any(bk))
    spd['接入余量不足1dB'] = bool(nm is not None and HMAR[s][nm] < 1.0)
    SPD[s] = spd

# ============================================================================ 6. 输出
log('写出结果文件')
# ---- station_failure_ext.csv：原表加两列
orig_all = rcsv(FAIL_CSV)
head = list(orig_all[0].keys()) + ['备用站位', '失效中断秒数']


def backup_text(nm):
    out = []
    for b in BACKUP[nm]['info']:
        t = (f"{'①②'[b['名次'] - 1]}({b['经度']:.5f}, {b['纬度']:.5f})，离地 {b['离地高度m']:.0f} m，"
             f"覆盖独占点 {b['覆盖率pct']:g}%，回传余量 {b['回传余量dB']:.2f} dB，距原站 {b['与原站水平距离m']:.0f} m")
        if b['覆盖率pct'] < 100:
            t += f"，漏 {'、'.join(b['漏掉的服务区'])}"
        out.append(t)
    return '；'.join(out)


rows = []
for r in orig_all:
    extra = ['', '']
    if r['组'] == MAIN_GROUP:
        nm = PAPER[r['失效站']]
        extra = [backup_text(nm), SC[f'单站失效：{nm}']['中断秒数']]
    rows.append([r[k] for k in orig_all[0].keys()] + extra)
wcsv('station_failure_ext.csv', head, rows)

# ---- uav_failure.csv
hdr = ['失效中继机', '失效机原驻站', '存活中继机', '做法', '驻留站', '入选', '存活机服务时段', '时段调整', '存活机能耗kWh',
       '中继计划可行', '中断秒数', '需中继秒数', '中断占需中继比例%', '受影响架次数', '受影响架次', '受影响服务区',
       '各区中断秒数', '各区最早硬时限s', '交接中断的服务区', '其中3600s硬时限的受影响服务区', '最长连续中断s',
       'comm_timeline中断秒数', '两种算法之差s']
rows = []
for name, r in SC.items():
    if not name.startswith('单机失效') and not name.startswith('基准'):
        continue
    u = r.get('失效中继机', '')
    area = r['受影响服务区']
    rows.append([u or '无', UAV_ST.get(u, ''), r.get('存活中继机', ''), r.get('做法', '基准'), r.get('驻留站', ''),
                 {True: '是', False: '否'}.get(r.get('入选'), ''), r['服务时段'], r['时段调整'],
                 '；'.join(f'{k}:{v}' for k, v in r['中继能耗kWh'].items()), '是' if r['中继计划可行'] else '否',
                 r['中断秒数'], r['需中继秒数'], r['中断占需中继比例pct'], len(r['受影响架次']), '、'.join(r['受影响架次']),
                 '、'.join(area), '；'.join(f"{s}:{v['中断s']}" for s, v in area.items()),
                 '；'.join(f"{s}:{dl_str(s)}" for s in area), '、'.join(r['交接中断的服务区']),
                 '、'.join(r['其中3600s硬时限']), r['最长连续中断s'], r['comm_timeline中断秒数'], r['两种算法之差s']])
wcsv('uav_failure.csv', hdr, rows)

# ---- backup_sites.csv
hdr = ['站', '类别', '名次', '候选序号', '经度', '纬度', '离地高度m', '悬停海拔m', '覆盖独占点个数', '独占点总数', '覆盖率%',
       '漏掉的服务区', '漏掉的独占点_按航段归属', '回传余量dB', '回传可用_复核', '与原站水平距离m', '独占交接悬停点全部覆盖',
       '独占交接悬停点接入余量dB', '全分辨率独占点覆盖率%', '全分辨率漏点服务区', '单架次最长服务s', '去程s', '往返飞行能耗kWh',
       '该站服务时段改驻此处的中断秒数']
rows = []
for nm in ORDER:
    for b in BACKUP[nm]['info'] + RAISE[nm]:
        mv = SC[f'单站失效：{nm}，改驻第 1 名备用站位']['中断秒数'] if (b['类别'] == '备用站位' and b['名次'] == 1) else ''
        if b['类别'] == '原站':
            mv = BASE['中断秒数']
        rows.append([nm, b['类别'], b['名次'] or '', b['候选序号'], b['经度'], b['纬度'], b['离地高度m'], b['悬停海拔m'],
                     b['覆盖独占点个数'], b['独占点总数'], b['覆盖率pct'], '、'.join(b.get('漏掉的服务区', [])),
                     '；'.join(f'{k}:{v}' for k, v in b.get('漏掉的独占点_按航段归属', {}).items()),
                     b['回传余量dB'], '是' if b['回传可用_复核'] else '否', b['与原站水平距离m'],
                     '是' if b['独占交接悬停点全部覆盖'] else '否',
                     '；'.join(f"{s}:{v['接入余量dB']}" for s, v in b['独占交接悬停点'].items()),
                     b.get('全分辨率独占点覆盖率pct', ''), '、'.join(b.get('全分辨率漏点服务区', [])),
                     b['单架次最长服务s'], b['去程s'], b['往返飞行能耗kWh'], mv])
wcsv('backup_sites.csv', hdr, rows)

# ---- summary.json


def clean(d):
    return {k: v for k, v in d.items() if k != 'pos'}


SUMMARY['复现核对'] = OrderedDict(
    通过=True,
    单站失效表=dict(结果='三站 × 6 项与原失效表所选站组的三行全部一致', 明细=chk_rows),
    三站缓存行与link_bits重算逐位一致=bits_ok,
    运输架次重建时刻最大差s=round(ev_dmax, 4),
    中继架次重建='建链完成、返回时刻差 ≤ 0.05 s，能耗差 ≤ 5e-5 kWh',
    回传不可用的候选数=n_bad_bh,
    基准中断秒数_网格=BASE['中断秒数'], 基准中断秒数_comm_timeline=BASE['comm_timeline中断秒数'])
SUMMARY['逐时刻检查口径'] = OrderedDict(
    时间步长s=DT, 网格点数=int(NS), 飞行与交接秒数=r1(NS * DT), 需中继秒数=r1(len(NEEDI) * DT),
    视线='common 精确法（逐像元），代替精细复核的 0.1 像元采样',
    有保障='直连可用，或处于服务期的中继回传与接入同时可用（口径 7.5）',
    受影响服务区归属='O01→S、S′→S、S 交接悬停、S→O01 计入 S')
SUMMARY['备用站位'] = OrderedDict(
    (nm, OrderedDict(独占点个数=EX_INFO[nm]['个数'], 候选池=BACKUP[nm]['候选池'],
                     覆盖全部独占点的候选数=BACKUP[nm]['覆盖全部独占点的候选数'],
                     前2名=[clean(b) for b in BACKUP[nm]['info']],
                     抬高或降低原站=[clean(b) for b in RAISE[nm]])) for nm in ORDER)
SUMMARY['单站失效'] = OrderedDict(
    (nm, OrderedDict(失去交接覆盖的服务区=EXCL[nm], 其中3600s=EXCL36[nm], 回传余量dB=r2(ST[nm]['bh']),
                     失效中断=SC[f'单站失效：{nm}'], 改驻第1名备用站位=SC[f'单站失效：{nm}，改驻第 1 名备用站位']))
    for nm in ORDER)
SUMMARY['单机失效'] = OrderedDict(
    (u, OrderedDict(原驻站=UAV_ST[u], 存活中继机=UAVF[u]['存活'], 存活机原驻站=UAV_ST[UAVF[u]['存活']],
                    a按原计划=UAVF[u]['a'], b单站驻留_入选站=UAVF[u]['b_pick'],
                    b各站=OrderedDict((nm, SC[f'单机失效：{u}，(b) 驻{nm}']) for nm in ORDER))) for u in UAVS)
SUMMARY['基准'] = BASE
SUMMARY['单点依赖'] = SPD
key_nums = OrderedDict()
for nm in ORDER:
    b1, b2 = BACKUP[nm]['info']
    key_nums[f'{nm}独占需求点'] = EX_INFO[nm]['个数']
    key_nums[f'{nm}备用1'] = (f"({b1['经度']:.5f}, {b1['纬度']:.5f})，离地 {b1['离地高度m']:.0f} m，覆盖 {b1['覆盖率pct']:g}%，"
                           f"回传 {b1['回传余量dB']:.2f} dB，距原站 {b1['与原站水平距离m']:.0f} m")
    key_nums[f'{nm}备用2'] = (f"({b2['经度']:.5f}, {b2['纬度']:.5f})，离地 {b2['离地高度m']:.0f} m，覆盖 {b2['覆盖率pct']:g}%，"
                           f"回传 {b2['回传余量dB']:.2f} dB，距原站 {b2['与原站水平距离m']:.0f} m")
    key_nums[f'{nm}失效中断s'] = SC[f'单站失效：{nm}']['中断秒数']
    key_nums[f'{nm}失效改驻备用1中断s'] = SC[f'单站失效：{nm}，改驻第 1 名备用站位']['中断秒数']
for u in UAVS:
    key_nums[f'{u}失效_a中断s'] = UAVF[u]['a']['中断秒数']
    pk = UAVF[u]['b_pick']
    key_nums[f'{u}失效_b入选站'] = pk
    key_nums[f'{u}失效_b中断s'] = SC[f'单机失效：{u}，(b) 驻{pk}']['中断秒数']
key_nums['需中继秒数'] = r1(len(NEEDI) * DT)
key_nums['单点依赖服务区'] = [s for s, v in SPD.items() if v['单点依赖']]
key_nums['接入余量不足1dB的独占交接'] = [f"{v['三站中能覆盖交接的站'][0]}→{s} {v['接入余量dB']} dB" for s, v in SPD.items()
                               if v['接入余量不足1dB']]
SUMMARY['论文用数'] = key_nums
json.dump(SUMMARY, open(OUT / 'summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
log('写出 summary.json')
pm = peak_mem_mb()
if pm:
    log(f'峰值工作集 {pm[0]:.0f} MB，峰值提交 {pm[1]:.0f} MB（只打印）')
print(json.dumps(key_nums, ensure_ascii=False, indent=1))
