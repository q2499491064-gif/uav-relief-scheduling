# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""子实例精确求解对照的公用部分：路径、实例读取、子实例场景替换、可用内存。

子实例场景替换必须在导入 q2、compare.q2_cpsat、compare.q2_lb 之前做：这些模块在导入时按 common.scenario 的
货箱、服务区与机队建立货箱类、W_TOTAL、槽数等常量。每个任务因此在独立进程中运行（worker.py）。
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]                                   # 02_代码
ROOT = CODE.parent
# 以下 JC01_* 环境变量只供冒烟测试（输出改到临时目录、缩短预算）；正式运行不设
OUT = Path(os.environ.get('JC01_OUT', ROOT / '03_结果' / 'compare' / 'q2_exact'))
PLAN = ROOT / '01_建模' / 'J-C01_子实例精确对照方案.md'
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

SEEDS = tuple(range(1, int(os.environ.get('JC01_NSEEDS', 10)) + 1))    # 方案第 3 节：种子 1–10
T0 = 0.3                                                 # 与 q2/compare_alns.py 相同
CP_BUDGET = float(os.environ.get('JC01_CP', 1200.0))     # 方案第 2 节：每例 20 min
CP_F1_CAP = 600.0                                        # F1 阶段至多 10 min，余下时间给 F2 阶段
CP_WORKERS = 4                                           # 方案第 2 节：4 线程


def load_instances():
    return json.loads((OUT / 'instances.json').read_text(encoding='utf-8'))['实例']


def get_instance(iid):
    for x in load_instances():
        if x['id'] == iid:
            return x
    raise KeyError(iid)


def run_dir(iid):
    return OUT / 'runs' / iid


def patch_scenario(inst):
    """把 common.scenario 替换为子实例（货箱、服务区）与缩放后的机队。返回 scenario 模块。"""
    from common import scenario as sc
    sites = set(inst['sites'])
    sc.BOXES = {b: bx for b, bx in sc.BOXES.items() if bx.site in sites}
    sc.BOX_IDS = [b for b in sc.BOX_IDS if b in sc.BOXES]
    sc.SITES = [s for s in sc.SITES if s in sites]
    sc.BOXES_BY_SITE = {s: [b for b in sc.BOX_IDS if sc.BOXES[b].site == s] for s in sc.SITES}
    for g in list(sc.TYPES):
        T = sc.TYPES[g]
        u, q = int(inst['U'][g]), int(inst['Q'][g])
        uavs = T.uavs[:u] if u <= len(T.uavs) else T.uavs + tuple(f'U{g}{k:02d}' for k in range(len(T.uavs) + 1, u + 1))
        bats = tuple(f'B{g}{k:02d}' for k in range(1, q + 1))            # 与原编号规则相同（前 q 组即原电池组）
        sc.TYPES[g] = replace(T, uavs=uavs, bats=bats)
    sc.UAVS = {x: g for g, T in sc.TYPES.items() for x in T.uavs}
    sc.BATTERIES = {g: list(T.bats) for g, T in sc.TYPES.items()}
    assert len(sc.BOX_IDS) == inst['n'], (len(sc.BOX_IDS), inst['n'])
    return sc


class _MEM(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]


def avail_gb():
    """可用物理内存（GB）；取不到时返回一个大数（不因此阻塞）。"""
    try:
        st = _MEM()
        st.dwLength = ctypes.sizeof(st)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullAvailPhys / 2 ** 30
    except Exception:
        return 99.0
