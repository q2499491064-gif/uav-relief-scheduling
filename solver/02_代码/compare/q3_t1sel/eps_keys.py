# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题三主方案（W/E/N1 站组、换站方案 1）T1 选定时 ε 阶段的两个数（7.5.2 节）。只读运行存档，不求解。

当时的候选：粗扫（scan、scan2、scan3）、加长复算（q3_main）与 ε 阶段（stage2）的全部解（含存档），即 ε 阶段之后、
定下长跑 T1 之前已有的解；每个解按现行公共模块重新精确评价（与合并池同一算法：q3.select_merged._work）。
    F2*        这些候选的最小 F2；F2 带为 F2 ≤ (1+δ)·F2*，δ = 1%
    C3000      ε 阶段在 T1 = 3000 s 上、F2 带内联合完成时间最短的解
    C4000      ε 阶段在 T1 = 4000 s 上全部解的联合完成时间最小值（不论是否在 F2 带内）
键名 q3.t1sel.eps.*（与论文数字文件 numbers_q3 的 q3.t1sel.c/d/oth/r/b 不重名）。
另给表 7-1 表注的预算键 q3.t1sel.budget.*：定 T1 之前的粗扫、加密、加长复算（scan、scan2、scan3、q3_main）与
ε 阶段（stage2）的运行次数与运行秒（各运行记录的用时之和），及其与表 7-1 一体化方法（M-INT）全部运行秒之比。
输出：03_结果/compare/q3_t1sel/keys.json（"键"为论文显示值，"原值"为未舍入值；显示值按十进制四舍五入由原值一次舍入）。

    python compare/q3_t1sel/eps_keys.py
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from decimal import ROUND_HALF_UP, Decimal  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import paths  # noqa: E402

R = paths.RESULTS
OUT = R / 'compare' / 'q3_t1sel'
KINDS = ('scan', 'scan2', 'scan3', 'q3_main', 'stage2')
DELTA = 0.01


def hu(x, nd):
    """十进制四舍五入（ROUND_HALF_UP）到 nd 位小数"""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def nm(k):
    if k.startswith('int_T1_'):
        return f'q3.joint.int_T1.{k[7:]}'
    if k.startswith('ic_'):
        return f'q3.joint.ic_T1.{k[3:]}'
    return f'q3.t1sel.budget.{k[7:]}' if k.startswith('budget_') else f'q3.t1sel.eps.{k}'


def main():
    from q3.select_merged import _work, items
    its = [x for x in items() if x['group'] == 'WEN1' and x['kind'] in KINDS]
    by = defaultdict(list)
    for it in its:
        by[it['spec']].append(it)
    res = [x for spec, lst in by.items() for x in _work((spec, lst))]
    ok = [x for x in res if x['ok'] and x['F1'] <= 1e-9]
    f2s = min(x['F2'] for x in ok)
    lim = (1 + DELTA) * f2s
    eps = [x for x in ok if x['kind'] == 'stage2']
    c3 = min((x for x in eps if x['spec'][1] == 3000.0 and x['F2'] <= lim + 1e-9), key=lambda x: (x['Cmax'], x['N'], x['E']))
    c4 = min((x for x in eps if x['spec'][1] == 4000.0), key=lambda x: (x['Cmax'], x['N'], x['E']))
    b4 = [x for x in ok if x['spec'] == ('P1', 4000.0) and x['F2'] <= lim + 1e-9]
    raw = {'F2star': f2s, 'band_hi': lim, 'n_cand': len(ok), 'n_stage2': len(eps),
           'C3000': c3['Cmax'], 'C3000_F2': c3['F2'], 'C4000': c4['Cmax'], 'C4000_F2': c4['F2'],
           'band_C4000': min(x['Cmax'] for x in b4) if b4 else None}
    keys = {'F2star': hu(f2s, 1), 'band_hi': hu(lim, 1), 'n_cand': str(len(ok)), 'n_stage2': str(len(eps)),
            'C3000': hu(c3['Cmax'], 1), 'C3000_F2': hu(c3['F2'], 1), 'C4000': hu(c4['Cmax'], 1),
            'C4000_F2': hu(c4['F2'], 1), 'band_C4000': hu(raw['band_C4000'], 1) if b4 else ''}
    runs = R / 'q3' / 'runs'
    used = [runs / f'{k}.json' for k in KINDS]
    bud = [r for k in KINDS for r in json.loads((runs / f'{k}.json').read_text(encoding='utf-8'))
           if not r['spec'][0].partition('@')[2]]                  # 只计 W/E/N1 组（组名为空）
    fj = R / 'compare' / 'q3_joint' / 'runs.json'
    used.append(fj)
    int_s = sum(r.get('time') or 0.0 for r in json.loads(fj.read_text(encoding='utf-8')) if r['method'] == 'M-INT')
    bs = sum(r.get('time') or 0.0 for r in bud)
    raw.update(budget_n=len(bud), budget_runsec=bs, budget_int_runsec=int_s, budget_ratio=bs / int_s)
    keys.update(budget_n=str(len(bud)), budget_runsec=hu(bs, 1), budget_int_runsec=hu(int_s, 1), budget_ratio=hu(bs / int_s, 1))
    from q3.compare_q3 import GROUP_CFG                            # 表 7-1 一体化搜索（M-INT）与迭代协调（M-IC）的 T1 网格
    grid = sorted(GROUP_CFG['']['grid'])
    steps = {round(b - a, 6) for a, b in zip(grid, grid[1:])}
    assert len(steps) == 1, grid
    raw.update(int_T1_lo=grid[0], int_T1_hi=grid[-1], int_T1_step=steps.pop(), int_T1_n=len(grid))
    keys.update({k: hu(raw[k], 0) for k in ('int_T1_lo', 'int_T1_hi', 'int_T1_step')}, int_T1_n=str(len(grid)))
    # 迭代协调（M-IC，q3/methods.py 的 iterative）：从网格中点起步；每轮按当前 T1 求解运输 sub_time 秒，再把 T1 改为
    # "换站前的站最后被单独需要的时刻 + 余量"并向上取整；运输方案不可行时 T1 加一个步长；T1 不变、到时限或到轮数上限时停止
    import inspect
    import re
    from q3 import methods as qm
    src = inspect.getsource(qm.iterative)
    sig = inspect.signature(qm.iterative).parameters
    pat = {'margin': r'demand_T1\(prob, sch, family\) \+ ([\d.]+)', 'round': r'math\.ceil\(newT / ([\d.]+)\) \* \1',
           'up': r'T1 = T1 \+ ([\d.]+)'}
    got = {k: re.findall(v, src) for k, v in pat.items()}
    assert all(len(v) == 1 for v in got.values()) and 'T1 = grid[len(grid) // 2]' in src, got
    ic = dict(T1_start=grid[len(grid) // 2], margin=float(got['margin'][0]), round=float(got['round'][0]),
              up=float(got['up'][0]), sub_time=float(sig['sub_time'].default), max_iter=int(sig['max_iter'].default))
    raw.update({f'ic_{k}': v for k, v in ic.items()})
    keys.update({f'ic_{k}': (str(v) if isinstance(v, int) else hu(v, 0)) for k, v in ic.items()})
    out = {'说明': '问题三主方案 T1 选定时 ε 阶段的两个数（7.5.2 节）与表 7-1 表注的预算（D-083：定 T1 之前的粗扫、加密、加长复算与 ε 阶段，只计 W/E/N1 组；运行秒为各运行记录的用时之和；ratio 为其与表 7-1 一体化方法全部运行秒之比）；'
                 'q3.joint.int_T1.*：表 7-1 一体化搜索（M-INT）在 W/E/N1 组换站方案 1 上的 T1 网格（q3/compare_q3.py 的 GROUP_CFG，单位 s）；'
                 'q3.joint.ic_T1.*：迭代协调（M-IC，q3/methods.py 的 iterative）的 T1 更新规则——从该网格中点 T1_start 起步，每轮按当前 T1 求解运输 sub_time 秒，'
                 '再把 T1 改为换站前的站最后被单独需要的时刻加 margin、向上取整到 round 的倍数；运输方案不可行时 T1 加 up；T1 不变、到时限或满 max_iter 轮时停止。候选为当时已有的粗扫、加长复算与 ε 阶段的全部解（含存档），'
                 '按现行公共模块重新精确评价；键名 q3.t1sel.eps.*；F2 带为 F2 ≤ 1.01·F2*。C3000：ε 阶段 T1 = 3000 s 上 F2 带内联合完成时间最短的解；'
                 'C4000：ε 阶段 T1 = 4000 s 上全部解的联合完成时间最小值；band_C4000：T1 = 4000 s 上 F2 带内全部候选（各来源）的联合完成时间最小值',
           '生成时间': time.strftime('%Y-%m-%d %H:%M:%S'),
           '输入SHA256': {p.relative_to(R).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in used},
           '来源': {'q3.t1sel.eps.C3000': c3['src'], 'q3.t1sel.eps.C4000': c4['src']},
           '原值': {nm(k): v for k, v in raw.items()},
           '键': {nm(k): v for k, v in keys.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'keys.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({'来源': out['来源'], '键': out['键']}, ensure_ascii=False, indent=1))
    print('写出', OUT / 'keys.json')


if __name__ == '__main__':
    main()
