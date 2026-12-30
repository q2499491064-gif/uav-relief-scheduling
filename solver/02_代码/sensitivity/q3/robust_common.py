# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 链路余量鲁棒选址：公共工具（只读调用 common/q3，不修改其文件）。

set_margin(m)：三条链路门限统一减 m dB（comm.L_TG / L_TR / L_RG 是模块级常量，common.comm 各判定函数在调用时读取），
               并清空依赖门限的缓存 comm.leg_direct（lru_cache）。多进程时每个子进程在 initializer 中再调用一次。
经 grep 核查：q2/*.py、q3/*.py、common/*.py、validate/*.py 中没有 `from common.comm import L_TR` 之类按值导入门限的写法，
其余模块都通过 comm 的函数（direct_ok_many / access_ok_many / backhaul_ok …）间接读取，故只需修补 comm 一个模块。
磁盘缓存：03_结果/q3/relay_cov.npz（主流程 m=0 的覆盖矩阵，q3.sites.load 读取）会绕过修补 → 本研究一律在
03_结果/sensitivity/q3/robust/cov/ 下重算；03_结果/common/direct_link_legs.npz 无任何代码读取。
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import math
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]            # 02_代码
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from common import comm  # noqa: E402
from common import scenario as sc  # noqa: E402

ROOT = CODE.parent
OUT = ROOT / '03_结果' / 'sensitivity' / 'q3' / 'robust'
COV_DIR = OUT / 'cov'
BASE = (float(sc.LINK.L_TG), float(sc.LINK.L_TR), float(sc.LINK.L_RG))     # 122 / 116 / 126
MARGIN = [0.0]


def set_margin(m: float):
    """三条门限统一收紧 m dB，并清空依赖门限的缓存。返回修补后的 (L_TG, L_TR, L_RG)。"""
    m = float(m)
    comm.L_TG = BASE[0] - m
    comm.L_TR = BASE[1] - m
    comm.L_RG = BASE[2] - m
    comm.leg_direct.cache_clear()
    # batch_q3.build 按站址元组缓存 StationSet（航段掩码依赖门限）→ 换门限时必须清空
    bq = sys.modules.get('q3.batch_q3')
    if bq is not None and hasattr(bq, '_SS'):
        bq._SS.clear()
    MARGIN[0] = m
    return comm.L_TG, comm.L_TR, comm.L_RG


def backhaul_margin(pos) -> float:
    """中继悬停点回传链路相对“原始”门限 126 dB 的余量 dB（与当前修补无关）。"""
    L, b, D = comm.path_loss(pos, sc.G01)
    return BASE[2] - L


def access_margin(p, r) -> float:
    L, b, D = comm.path_loss(p, r)
    return BASE[1] - L


def direct_margin(p) -> float:
    L, b, D = comm.path_loss(p, sc.G01)
    return BASE[0] - L


def selfcheck(verbose=True):
    """修补生效自检：已知点在当前门限下的判定。
    ① 正式方案 E 站 (109.27889, 23.03056, 离地 300 m) 回传余量 ≈ 1.10 dB：m < 1.10 可用，m ≥ 1.10 不可用；
    ② 正式方案 W 站回传余量 ≈ 12.1 dB。"""
    from q3.commprof import Station
    E = Station('E', 109.27889, 23.03056, 300.0)
    W = Station('W', 109.20444, 23.04500, 250.0)
    out = dict(m=MARGIN[0], L=(comm.L_TG, comm.L_TR, comm.L_RG),
               E_backhaul_margin=round(backhaul_margin(E.pos), 4), E_backhaul_ok=bool(comm.backhaul_ok(E.pos)),
               W_backhaul_margin=round(backhaul_margin(W.pos), 4), W_backhaul_ok=bool(comm.backhaul_ok(W.pos)))
    if verbose:
        print(f"[自检] m={out['m']}: 门限 L_TG/L_TR/L_RG = {out['L']}；E 站回传余量 {out['E_backhaul_margin']} dB → "
              f"backhaul_ok={out['E_backhaul_ok']}；W 站回传余量 {out['W_backhaul_margin']} dB → backhaul_ok={out['W_backhaul_ok']}",
              flush=True)
    exp = out['E_backhaul_margin'] >= MARGIN[0]
    assert out['E_backhaul_ok'] == exp, '门限修补未生效！'
    return out


def mem_mb():
    """(当前工作集, 峰值工作集, 私有提交量) MB（Windows psapi；失败返回 None）。"""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        p = PMC()
        p.cb = ctypes.sizeof(p)
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        fn = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if not fn(k32.GetCurrentProcess(), ctypes.byref(p), p.cb):
            return None
        return p.WorkingSetSize / 2 ** 20, p.PeakWorkingSetSize / 2 ** 20, p.PagefileUsage / 2 ** 20
    except Exception:
        return None


def avail_mb() -> float:
    """系统可用物理内存 MB。"""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        s = MS()
        s.dwLength = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.ullAvailPhys / 2 ** 20
    except Exception:
        return -1.0


def wait_mem(need=2500.0, step=300, max_wait=None):
    """可用内存低于 need MB 时每 step 秒复查一次（内存协调规则：低于 2500 MB 就再等 5 分钟）；默认无限等待。"""
    import time
    t0 = time.time()
    while True:
        a = avail_mb()
        if a >= need or a < 0:
            print(f'[内存] 可用 {a:.0f} MB', flush=True)
            return a
        if max_wait is not None and time.time() - t0 > max_wait:
            raise RuntimeError(f'可用内存 {a:.0f} MB 持续低于 {need:.0f} MB，放弃')
        print(f'[内存] {time.strftime("%H:%M:%S")} 可用 {a:.0f} MB < {need:.0f} MB，等待 {step}s …', flush=True)
        time.sleep(step)


def cpu_load() -> float:
    """Windows CPU 平均负载 %（PowerShell 不可用时返回 -1）。"""
    import subprocess
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command',
                            '(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average'],
                           capture_output=True, text=True, timeout=60)
        return float(r.stdout.strip())
    except Exception:
        return -1.0


def wait_cpu(limit=85.0, max_wait=900, step=60):
    import time
    t0 = time.time()
    while True:
        c = cpu_load()
        if c < limit or time.time() - t0 > max_wait:
            print(f'[CPU] 负载 {c:.0f}%', flush=True)
            return c
        print(f'[CPU] 负载 {c:.0f}% > {limit}%，等待 {step}s …', flush=True)
        time.sleep(step)
