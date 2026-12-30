# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""运行环境记录：处理器、内存、操作系统、Python 与各依赖包的实际版本，并与 requirements.txt 逐一核对。

    cd 02_代码 && python -m validate.env_info        → 03_结果/validation/运行环境.json

只记录硬件型号、核数、内存容量与软件版本，不记录机器名、用户名和路径。Windows 下经 CIM 读取处理器与内存，
其他系统退回 platform 与 os 提供的信息（取不到的项记为 null）。"用时"类字段之外，同一台机器上重复运行结果相同。
"""
from __future__ import annotations

import json
import os
import platform
import struct
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from common import paths  # noqa: E402

OUT = paths.RESULTS / 'validation' / '运行环境.json'
PKGS = ('numpy', 'scipy', 'numba', 'llvmlite', 'openpyxl', 'ortools', 'pandas', 'matplotlib')


def cim(cls, props):
    """Windows：读取一个 CIM 类的若干属性（列表，每个实例一个字典）；取不到返回 []。"""
    if os.name != 'nt':
        return []
    ps = ('[Console]::OutputEncoding = [Text.Encoding]::UTF8; '
          f'@(Get-CimInstance {cls} | Select-Object {",".join(props)}) | ConvertTo-Json -Compress')
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, timeout=60)
        x = json.loads(r.stdout.decode('utf-8-sig').strip() or '[]')
    except Exception:                                      # noqa: BLE001
        return []
    return x if isinstance(x, list) else [x]


def main():
    cpu = cim('Win32_Processor', ['Name', 'NumberOfCores', 'NumberOfLogicalProcessors'])
    mem = cim('Win32_PhysicalMemory', ['Capacity'])
    cs = cim('Win32_ComputerSystem', ['TotalPhysicalMemory'])
    osx = cim('Win32_OperatingSystem', ['Caption', 'Version', 'OSArchitecture'])
    gib = 2 ** 30
    proc = dict(型号=(cpu[0]['Name'].strip() if cpu else (platform.processor() or None)),
                处理器个数=len(cpu) or None,
                物理核数=(sum(int(c['NumberOfCores']) for c in cpu) if cpu else None),
                逻辑核数=(sum(int(c['NumberOfLogicalProcessors']) for c in cpu) if cpu else os.cpu_count()))
    memory = dict(安装容量_GB=(round(sum(int(m['Capacity']) for m in mem) / gib, 1) if mem else None),
                  系统可用总量_GB=(round(int(cs[0]['TotalPhysicalMemory']) / gib, 1) if cs else None))
    osinfo = dict(名称=(osx[0]['Caption'].strip() if osx else platform.system()),
                  版本=(osx[0]['Version'] if osx else platform.version()),
                  位数=(osx[0]['OSArchitecture'] if osx else platform.machine()))
    vers = {}
    for p in PKGS:
        try:
            vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            vers[p] = None
    try:
        from scipy.optimize._highspy import _core as hc
        highs = f'{hc.HIGHS_VERSION_MAJOR}.{hc.HIGHS_VERSION_MINOR}.{hc.HIGHS_VERSION_PATCH}'
    except Exception:                                      # noqa: BLE001
        highs = None
    req = {}
    rq = CODE / 'requirements.txt'
    if rq.exists():
        for ln in rq.read_text(encoding='utf-8').splitlines():
            if '==' in ln and not ln.lstrip().startswith('#'):
                k, v = (x.strip() for x in ln.split('==', 1))
                req[k] = dict(要求=v, 实际=vers.get(k) if k in vers else _ver(k), 一致=(vers.get(k) if k in vers else _ver(k)) == v)
    out = dict(说明='本机运行环境（只含硬件型号、核数、内存容量与软件版本；不含机器名、用户名和路径）',
               处理器=proc, 内存=memory, 操作系统=osinfo,
               Python=dict(版本=platform.python_version(), 实现=platform.python_implementation(),
                           位数=struct.calcsize('P') * 8),
               依赖包版本=vers, HiGHS_scipy内置=highs,
               requirements核对=dict(逐项=req, 全部一致=bool(req) and all(v['一致'] for v in req.values())),
               生成时刻=time.strftime('%Y-%m-%d %H:%M:%S'))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in out.items() if k != '说明'}, ensure_ascii=False, indent=1))
    print('→', OUT)


def _ver(p):
    try:
        return metadata.version(p)
    except metadata.PackageNotFoundError:
        return None


if __name__ == '__main__':
    main()
