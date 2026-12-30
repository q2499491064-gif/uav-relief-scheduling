# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题一最优性证据：按问题一主程序的原有调用逐一重解全部模式化整数规划（scipy.optimize.milp，HiGHS 分支定界），
记录每次求解的状态、最优值、对偶界、相对间隙与节点数，并把重算得到的各表与 03_结果/q1 的结果文件逐项比对；
另用逐服务区动态规划（q1/q1_dp_check.py）独立核对各种优先级的字典序最优值。

    cd 02_代码 && python -m validate.q1_certificate        → 03_结果/validation/q1_certificate.json

只读：不改 q1/ 的代码，也不写 03_结果/q1（结果表在内存中生成后只用于比对）。
覆盖的调用与 q1/run_q1.py、q1/run_q1_rho.py 相同：
    rho = 0.2：支付表（6 种字典序，含推荐方案 N > T > E）、非支配解（epsilon-约束枚举）、
               给定架次数的最小 E 与最小 T、加权扫描、单一机型、各服务区权衡；
    多档 rho：非支配解（分区分解，rho = 0.20、0.25、0.30、0.33、0.35）、rho 扫描（0.05～0.45，步长 0.01）、
              各服务区推荐方案的精确分段与突变点。
状态码按 scipy.optimize.milp：0 为证得最优，2 为证得不可行（epsilon-约束枚举在不可行处结束，属正常）。
"用时_s"与"生成时刻"是运行记录字段，每次运行会不同。
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import contextlib
import csv
import io
import json
import math
import platform
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_CODE))
sys.path.insert(0, str(_CODE / 'q1'))

from common import paths  # noqa: E402

OUT = paths.RESULTS / 'validation' / 'q1_certificate.json'
Q1RES = paths.RESULTS / 'q1'
ORDERS = [('N', 'T', 'E'), ('N', 'E', 'T'), ('T', 'N', 'E'), ('T', 'E', 'N'), ('E', 'N', 'T'), ('E', 'T', 'N')]
DP_RHOS = (0.20, 0.25, 0.30, 0.33, 0.35)
GAP_TOL = 1e-6           # 证得最优的相对间隙判定容差（HiGHS 数值容差量级）

LOG = []                 # 每次 milp 调用一条
SECTION = ['']
CAPTURED = {}            # 文件名 → (表头, 行)


def _wrap(milp0):
    def milp(c, *a, **kw):
        t0 = time.perf_counter()
        res = milp0(c, *a, **kw)
        fun = None if res.fun is None else float(res.fun)
        bound = getattr(res, 'mip_dual_bound', None)
        LOG.append(dict(节=SECTION[0], 状态码=int(res.status), 最优值=fun,
                        对偶界=None if bound is None or (isinstance(bound, float) and math.isnan(bound)) else float(bound),
                        相对间隙=None if getattr(res, 'mip_gap', None) is None else float(res.mip_gap),
                        节点数=None if getattr(res, 'mip_node_count', None) is None else int(res.mip_node_count),
                        用时_s=time.perf_counter() - t0))
        return res
    return milp


def _capture(name, header, rows):
    CAPTURED[name] = (list(header), [list(r) for r in rows])


def _as_strings(header, rows):
    """按 csv.writer 的写法转成字符串，与读文件得到的字符串逐项比较。"""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(rows)
    return list(csv.reader(io.StringIO(buf.getvalue())))


def compare_file(name):
    header, rows = CAPTURED[name]
    new = _as_strings(header, rows)
    old = list(csv.reader(open(Q1RES / name, encoding='utf-8-sig', newline='')))
    diff = [i for i in range(max(len(new), len(old))) if i >= len(new) or i >= len(old) or new[i] != old[i]]
    out = dict(文件=f'03_结果/q1/{name}', 行数=len(old) - 1, 一致=not diff)
    if diff:
        out['不一致的行'] = [dict(行=i, 重算=new[i] if i < len(new) else None, 文件=old[i] if i < len(old) else None)
                         for i in diff[:5]]
        out['不一致行数'] = len(diff)
    return out


def stats(recs):
    st = Counter(r['状态码'] for r in recs)
    opt = [r for r in recs if r['状态码'] == 0]
    gaps = [r['相对间隙'] for r in opt if r['相对间隙'] is not None]
    both = [r for r in opt if r['最优值'] is not None and r['对偶界'] is not None]
    bd = [abs(r['最优值'] - r['对偶界']) / max(1.0, abs(r['最优值'])) for r in both]
    ad = [abs(r['最优值'] - r['对偶界']) for r in both]
    nodes = [r['节点数'] for r in opt if r['节点数'] is not None]
    return dict(求解次数=len(recs), 状态分布={str(k): v for k, v in sorted(st.items())},
                证得最优=st.get(0, 0), 证得不可行=st.get(2, 0), 其他状态=len(recs) - st.get(0, 0) - st.get(2, 0),
                最大相对间隙=max(gaps) if gaps else None, 相对间隙大于0的求解数=sum(g > 0 for g in gaps),
                最优值与对偶界的最大相对差=max(bd) if bd else None, 最优值与对偶界的最大绝对差=max(ad) if ad else None,
                最大节点数=max(nodes) if nodes else None, 用时合计_s=round(sum(r['用时_s'] for r in recs), 2))


def main():
    t_start = time.time()
    import numpy as np
    import scipy
    import q1_core
    q1_core.milp = _wrap(q1_core.milp)                 # Q1Model.solve 调用时按模块全局名取 milp
    with contextlib.redirect_stdout(io.StringIO()):
        import run_q1 as R
        import run_q1_rho as RR
        import q1_dp_check
    R.write_csv = _capture
    RR.write_csv = _capture
    from q1_core import Q1Model

    sections, files = [], []

    def run(sec, fn, *a):
        SECTION[0] = sec
        n0 = len(LOG)
        with contextlib.redirect_stdout(io.StringIO()):
            r = fn(*a)
        sections.append(dict(节=sec, **stats(LOG[n0:])))
        return r

    M = Q1Model(R.RHO)
    res, ideal, nadir = run('rho = 0.2：支付表（6 种字典序）', R.payoff, M)
    files.append(compare_file('q1_payoff.csv'))
    pay_log = [r for r in LOG if r['节'].startswith('rho = 0.2：支付表')]
    payoff_detail = []
    for k, od in enumerate(R.ORDERS):
        v, _ = res[''.join(od)]
        payoff_detail.append(dict(优先级=' > '.join(od), N=v['N'], T=round(v['T'], 4), E=round(v['E'], 4),
                                  A架次=v['NA'], B架次=v['NB'], C架次=v['NC'],
                                  各级=[dict(目标=o, **{kk: (round(vv, 6) if isinstance(vv, float) else vv)
                                                      for kk, vv in rec.items() if kk != '节'})
                                        for o, rec in zip(od, pay_log[3 * k:3 * k + 3])]))
    v_rec = M.values(res[''.join(R.REC_ORDER)][1])
    n_lo = int(ideal['N'])
    n_hi = max(v['N'] for v, _ in res.values()) + 3
    allpts, nd = run('rho = 0.2：非支配解（epsilon-约束枚举）', R.pareto, M, n_lo, n_hi)
    _capture('q1_pareto.csv', ['序号', 'N', 'E_kWh', 'T_s', '纯飞行时间_s', 'A架次', 'B架次', 'C架次', '是否推荐方案'],
             [[i + 1, p['N'], R.r4(p['E']), round(p['T'], 1), round(p['F'], 1), p['NA'], p['NB'], p['NC'],
               '是' if (p['N'] == v_rec['N'] and abs(p['E'] - v_rec['E']) < 1e-7 and abs(p['T'] - v_rec['T']) < 1e-4) else '']
              for i, p in enumerate(nd)])
    files.append(compare_file('q1_pareto.csv'))
    run('rho = 0.2：给定架次数的最小 E、最小 T', R.eps_curves, M, n_lo, n_hi)
    files.append(compare_file('q1_eps_curves.csv'))
    run('rho = 0.2：加权扫描', R.weighted, M, ideal, nadir)
    files.append(compare_file('q1_weighted.csv'))
    run('rho = 0.2：单一机型', R.single_type)
    files.append(compare_file('q1_single_type.csv'))
    run('rho = 0.2：各服务区权衡', R.area_tradeoff)
    files.append(compare_file('q1_area_tradeoff.csv'))
    run('多档 rho：非支配解（分区分解）', R.pareto_multi_rho)
    files.append(compare_file('q1_pareto_multi_rho.csv'))
    run('rho 扫描 0.05～0.45（推荐 N>T>E、能耗最优 E>N>T、T>N>E）', RR.grid_scan)
    files.append(compare_file('q1_rho_sensitivity.csv'))
    run('rho 精确分段与突变点（各服务区）', RR.exact_breakpoints)
    files.append(compare_file('q1_rho_area_intervals.csv'))
    files.append(compare_file('q1_rho_breakpoints.csv'))

    summ = json.load(open(Q1RES / 'q1_summary.json', encoding='utf-8'))
    rec_file = summ['recommended']
    rec_ok = (rec_file['N'] == v_rec['N'] and abs(rec_file['E'] - round(v_rec['E'], 4)) < 1e-9
              and abs(rec_file['T'] - round(v_rec['T'], 4)) < 1e-9
              and all(rec_file[k] == v_rec[k] for k in ('NA', 'NB', 'NC')))

    SECTION[0] = '动态规划独立核对'
    dp = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for rho in DP_RHOS:
            dp[f'{rho:.2f}'] = q1_dp_check.check(rho, orders=tuple(ORDERS))
    dp_ok = all(v < 1e-6 for v in dp.values())

    try:
        from scipy.optimize._highspy import _core as hc
        highs = f'{hc.HIGHS_VERSION_MAJOR}.{hc.HIGHS_VERSION_MINOR}.{hc.HIGHS_VERSION_PATCH}'
    except Exception:                                  # noqa: BLE001
        highs = '未取到'
    try:                                               # scipy 未开放的 HiGHS 选项取默认值，照实记录
        h = hc._Highs()
        highs_tol = {k: h.getOptionValue(k)[1] for k in ('mip_abs_gap', 'mip_feasibility_tolerance')}
    except Exception:                                  # noqa: BLE001
        highs_tol = '未取到'
    main_log = [r for r in LOG if r['节'] != '动态规划独立核对']
    allst = stats(main_log)
    out = dict(
        说明=('问题一模式化整数规划的最优性证据。按问题一主程序的原有调用逐一重解（scipy.optimize.milp，HiGHS 分支定界，'
            'mip_rel_gap = 0，time_limit = 300 s），记录每次求解的状态、最优值、对偶界、相对间隙与节点数；'
            '重算的各表与 03_结果/q1 的结果文件逐项比对；另用逐服务区动态规划独立核对字典序最优值。'),
        结论=dict(全部求解证得最优或证得不可行=allst['其他状态'] == 0,
                证得最优的求解相对间隙均在判定容差内=(allst['最大相对间隙'] or 0.0) <= GAP_TOL,
                重算各表与结果文件一致=all(f['一致'] for f in files),
                推荐方案与q1_summary一致=rec_ok,
                动态规划核对一致=dp_ok),
        版本=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, HiGHS=highs),
        求解设置=dict(mip_rel_gap=0.0, time_limit_s=300, 字典序逐级容差=q1_core.TOL,
                    状态码='0 证得最优；2 证得不可行（epsilon-约束枚举的终止条件）；其他为未证毕',
                    HiGHS默认容差=highs_tol, 间隙判定容差=GAP_TOL,
                    间隙说明=('mip_rel_gap = 0 时 HiGHS 仍按数值容差判定收敛（scipy 未开放的选项取 HiGHS 默认值，'
                            '见"HiGHS默认容差"），个别求解的相对间隙不严格为 0；结论按相对间隙不超过"间隙判定容差"判定')),
        推荐方案=dict(优先级=' > '.join(R.REC_ORDER), rho=R.RHO, 模式数=len(M.pats), 需求行数=int(M.A.shape[0]),
                  N=v_rec['N'], T=round(v_rec['T'], 4), E=round(v_rec['E'], 4),
                  A架次=v_rec['NA'], B架次=v_rec['NB'], C架次=v_rec['NC'], 与q1_summary一致=rec_ok),
        支付表逐级=payoff_detail,
        全部求解汇总=allst,
        分节汇总=sections,
        结果文件比对=files,
        动态规划独立核对=dict(说明='逐服务区动态规划精确求字典序最优（q1/q1_dp_check.py），与整数规划逐级最优值比较；'
                                '每档 rho 取 15 个服务区 × 6 种优先级中的最大偏差', 最大偏差=dp, 一致=dp_ok),
        生成时刻=time.strftime('%Y-%m-%d %H:%M:%S'), 用时_s=round(time.time() - t_start, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(dict(结论=out['结论'], 全部求解汇总=allst, 版本=out['版本'], 用时_s=out['用时_s']),
                     ensure_ascii=False, indent=1))
    for f in files:
        print(('一致  ' if f['一致'] else '不一致') + ' ' + f['文件'])
    print('→', OUT)


if __name__ == '__main__':
    main()
