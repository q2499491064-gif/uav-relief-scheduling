# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""M3 集合划分数学启发式（候选架次池 + CP-SAT 精确选列与排程）一键运行入口。

    cd 02_代码
    python compare/q2_cpsat/run.py --final                       # 正式版：自有池 ∪ ALNS/NSGA-II 池，δ = 1%
    python compare/q2_cpsat/run.py --delta 0 --name merged_d0    # 纯字典序对照（δ = 0）
    python compare/q2_cpsat/run.py --no-ext --name own           # 只用自有池（池规模对比）
    python compare/q2_cpsat/run.py --level small --no-ext --name small   # 基线 + 单站（小池，调通用）
    python compare/q2_cpsat/run.py --pool-extra ../03_结果/compare/q2_alns/pool.json --stage-time 60,300,120,60,60

参数：
    --pool-extra   额外的池文件（ALNS 格式 pool.json / archives.json / solution.json）、sorties.csv 或目录，可多个
    --stage-time   全局 CP-SAT 各阶段限时（s）：1 个数表示全部相同，或 5 个数依次对应 F1,F2,Cmax,N,E
    --lns-time     各阶段在全局求解之前的集合划分 LNS 限时（s），格式同上；0 表示不用
    --delta        容差字典序：F2 阶段后把 F2 ≤ F2* 放宽为 F2 ≤ (1+δ)F2*，再依次优化 Cmax→N→E（缺省只放宽 F2；逐层放宽见 --tol-layers）
    --level        full（默认）| small
    --no-ext       不自动扫描 03_结果/compare/q2_alns、q2_nsga2
    --workers      CP-SAT 线程数（≤ 8）
    --name         运行名；结果写入 03_结果/compare/q2_cpsat/runs/<name>/；--final 时同时复制到上层目录
输出（CSV 均为 UTF-8-BOM）：stages.csv、metrics.json、pool_stats.csv、archive.csv、solution.json、
    best/（结果表 + 校验报告.md）；上层 runs_summary.csv 汇总全部运行。
"""
from __future__ import annotations

import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):   # 必须在 import numpy 之前（省内存）
    os.environ.setdefault(_v, '1')

import argparse  # noqa: E402
import csv  # noqa: E402
import ctypes  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from common import paths  # noqa: E402
from compare.q2_cpsat import lns as L  # noqa: E402
from compare.q2_cpsat import model as M  # noqa: E402
from compare.q2_cpsat import pool as P  # noqa: E402
from q2.output import write_transport  # noqa: E402
from validate.check_all import check_q2  # noqa: E402

OUT = CODE.parent / '03_结果' / 'compare' / 'q2_cpsat'
STAGE_NAMES = {'F1': 'F1 加权延迟（w·s）', 'F2': 'F2 加权平均送达时刻（s）', 'Cmax': 'Cmax 全部完成时刻（s）',
               'N': 'N 架次数', 'E': 'E 总能耗（kWh）'}
LB_KEY = '池内下界（忽略时间约束的集合划分，仅对本池成立，不是全局下界）'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------------------- 内存守护
class _MS(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]


def avail_mb() -> float:
    try:
        ms = _MS()
        ms.dwLength = ctypes.sizeof(_MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return ms.ullAvailPhys / 2 ** 20
    except Exception:  # noqa: BLE001  非 Windows
        return 1e9


def mem_guard(min_mb=1536, max_wait=1800):
    t0 = time.time()
    while avail_mb() < min_mb and time.time() - t0 < max_wait:
        log(f'[内存] 空闲 {avail_mb():.0f} MB < {min_mb} MB，等待 20 s ...')
        time.sleep(20)


# ---------------------------------------------------------------------------- 工具
def write_csv(path, hdr, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)


def parse_times(s):
    v = [float(x) for x in str(s).split(',') if x.strip()]
    if len(v) == 1:
        v = v * len(M.STAGES)
    if len(v) != len(M.STAGES):
        raise SystemExit('限时参数需要 1 个或 5 个数')
    return dict(zip(M.STAGES, v))


def mdict(m):
    return {'pen': round(m.pen, 3), 'F1': round(m.F1, 3), 'F2': round(m.F2, 3), 'Cmax': round(m.Cmax, 1),
            'N': m.N, 'E': round(m.E, 4), 'nviol': m.nviol}


def real_metrics(model, sol):
    v = M.eval_int(model.cd, sol)
    return {k: round(M.to_real(k, v[k]), 4) for k in M.STAGES}


# ---------------------------------------------------------------------------- 字典序求解（LNS + 全局 CP-SAT）
def best_known(model, sol, known, bounds, st):
    """阶段热启动：在"当前解 + 全部已知方案（M0、ALNS、NSGA-II…）"中，取满足上一层上界、且按 (本层, 其后各层)
    字典序最好的一个（保证 M3 在每一层都不劣于输入方案）。返回 (解, 来源名)。"""
    order = list(M.STAGES[M.STAGES.index(st):])
    v = M.eval_int(model.cd, sol)
    best = (tuple(v[k] for k in order), sol, '上一阶段解')
    for name, cols in known.items():
        hs = model.hint_from(cols)
        if hs is None or model.check(hs):
            continue
        hs = model.shift(hs)
        hv = M.eval_int(model.cd, hs)
        if any(hv[k] > b for k, b in bounds.items()):
            continue
        key = tuple(hv[k] for k in order)
        if key < best[0]:
            best = (key, hs, name)
    return best[1], best[2]


def final_pick(model, sol, known, archive, bounds):
    """终选：本次运行的最终解、全部存档解、全部输入方案中，满足各阶段上界（F1、F2 带、Cmax、N、E）的都同样"最优"；
    其中按 (F2, Cmax, N, E) 取最好者作平局裁决（LNS 在本层平局时可能接受了上一层略差的等价解）。"""
    def ok(v):
        return all(v[k] <= b for k, b in bounds.items())

    v0 = M.eval_int(model.cd, sol)
    best = ((v0['F2'], v0['Cmax'], v0['N'], v0['E']), sol, '本次运行最终解')
    cands = [(f'输入方案 {n}', model.hint_from(c)) for n, c in known.items()]
    cands += [(f'存档解 {r[0]}（{r[1]}）', model.from_cols(r[7])) for r in archive.rows]
    for name, hs in cands:
        if hs is None or model.check(hs):
            continue
        hs = model.shift(hs)
        v = M.eval_int(model.cd, hs)
        if not ok(v):
            continue
        key = (v['F2'], v['Cmax'], v['N'], v['E'])
        if key < best[0]:
            best = (key, hs, name)
    return best[1], best[2]


def lex_solve(pool, hint_cols, H, times, lns_times, delta, workers, archive, t_ref, seed=0, known=None,
              tol_layers=('F2',)):
    """tol_layers：哪些层在求出最好值后放宽 (1+δ) 再进入下一层。('F2',) 为只放宽 F2 的单层容差；('F2','Cmax') 为逐层容差（正式规则）。"""
    known = known or {}
    model = M.M3Model(pool.list(), H, log=log)
    sol = model.hint_from(hint_cols)
    errs = model.check(sol)
    if errs:
        raise ValueError('热启动解不可行：' + '；'.join(errs[:5]))
    sol = model.shift(sol)
    f1_cap = M.eval_int(model.cd, sol)['F1']
    model.build(f1_cap)
    log(f'[模型] 列 {len(model.ucols)}、副本 {len(model.icols)}、延迟变量 {len(model.T)}'
        f'（{model.n_tight} 组延迟项因 F1 上界 {f1_cap / 10:.1f} 直接收紧为期望时间约束）')
    archive.add(model.to_cols(sol), '热启动', 0.0)
    bounds, recs = {}, []
    for st in M.STAGES:
        lstats = None
        src = '上一阶段解'
        if st != 'F1':
            sol, src = best_known(model, sol, known, bounds, st)
            if src != '上一阶段解':
                log(f'[热启动] 阶段 {st} 改用已知方案 {src}')
                archive.add(model.to_cols(sol), f'{st}·起点（输入方案）', time.time() - t_ref)
        lt = lns_times.get(st, 0)
        if lt > 0 and not (st == 'F1' and f1_cap == 0):
            mem_guard()
            best_cols, lstats = L.lns(model.to_cols(sol), pool, H, st, bounds, lt, sub_time=4.0, workers=workers,
                                      seed=seed * 100 + M.STAGES.index(st), archive=archive, log=log, t_ref=t_ref)
            lstats['用时_s'] = lt
            new_sol = model.from_cols(best_cols)
            if new_sol is None:                         # LNS 产生了新列：重建全局模型（上一层上界一并加回）
                model = M.M3Model(pool.list(), H, log=log)
                model.build(bounds.get('F1', f1_cap))
                for bst, b in bounds.items():
                    model.add_bound(bst, b)
                new_sol = model.from_cols(best_cols)
                log(f'[模型] LNS 新增列后重建：列 {len(model.ucols)}、副本 {len(model.icols)}')
            sol = model.shift(new_sol)
        mem_guard()
        if times.get(st, 0) > 0:
            sol, rec = model.solve_stage(st, sol, times[st], workers, seed=seed, archive=archive, t_ref=t_ref)
        else:                                           # 本阶段不做全局求解（例如角色 A 的 180 s 预算）
            v = M.eval_int(model.cd, sol)[st]
            rec = M.StageRec(st, '仅LNS', v, None, 0.0, M.to_real(st, v), None, '本阶段只做 LNS，未做全局 CP-SAT 求解')
            rec.hint_value = v
        rec.lns = lstats
        if src != '上一阶段解':
            rec.note = (rec.note + '；' if rec.note else '') + f'本阶段起点取自已知方案 {src}'
        b = rec.value
        if st in tol_layers and delta > 0:
            b = int(math.floor(rec.value * (1.0 + delta)))
            rec.note = (rec.note + '；' if rec.note else '') + f'后续阶段放宽为 {st} ≤ (1+{delta:g})·{st}*'
        bounds[st] = b
        model.add_bound(st, b)
        recs.append(rec)
    return model, sol, recs, bounds


# ---------------------------------------------------------------------------- 一次运行
def run_once(name, level='full', ext=True, extra=(), times=None, lns_times=None, delta=0.01, workers=8,
             lb_time=60.0, final=False, seed=0, role='', tol_layers=('F2',)):
    t_all = time.time()
    times = times or parse_times('60,180,90,60,60')
    lns_times = lns_times or parse_times('0,240,60,30,30')
    out = OUT / 'runs' / name
    out.mkdir(parents=True, exist_ok=True)
    log(f'==== M3 运行 {name}：level={level} ext={ext} extra={list(map(str, extra))} workers={workers} δ={delta} '
        f'全局限时={times} LNS 限时={lns_times}')
    t0 = time.time()
    pool, hints = P.build_pool(level, ext=ext, extra=extra, log=log)
    t_pool = time.time() - t0
    n_pool0 = len(pool)
    pool_rows0 = pool.stats_rows()

    # 时域：取热启动方案最晚返回时刻的 1.5 倍（不小于 12000 s）
    cm = max(max(S + c.p.dur for c, S in sol if c is not None) for sol in hints.values())
    H = M.up10(max(1.5 * cm, 12000.0))
    pre = M.M3Model(pool.list(), H, log=log)
    log(f'[模型] 列 {len(pre.ucols)}（因硬时限在 t=0 也无法满足而剔除 {pre.dropped}）、含同列副本的变量组 '
        f'{len(pre.icols)}、时域 {H / 10:.0f}s')

    # 热启动：各候选方案整数化后按字典序取最好
    cands = []
    for hn, sol_cols in hints.items():
        hs = pre.hint_from(sol_cols)
        if hs is None or pre.check(hs):
            log(f'[热启动] {hn}：无法整数化或不可行，跳过')
            continue
        v = M.eval_int(pre.cd, hs)
        cands.append((tuple(v[k] for k in M.STAGES), hn, sol_cols))
        log(f'[热启动] {hn}：' + ' '.join(f'{k}={M.to_real(k, v[k]):.2f}' for k in M.STAGES))
    cands.sort(key=lambda t: t[0])
    hint_v, hint_name, hint_cols = cands[0]
    hint_real = {k: round(M.to_real(k, v), 4) for k, v in zip(M.STAGES, hint_v)}
    log(f'[热启动] 采用 {hint_name}')

    # 下界：池内（忽略时间约束的集合划分）+ F2 资源松弛下界；同一池的结果缓存复用（角色 A 各种子共用）
    mem_guard()
    cache = OUT / 'runs' / f'lb_cache_{level}_{"ext" if ext or extra else "own"}_{len(pre.ucols)}.json'
    if cache.exists() and lb_time <= 0:
        cj = json.loads(cache.read_text(encoding='utf-8'))
        lbs, rlb = cj['lbs'], cj['rlb']
        log(f'[下界] 复用缓存 {cache.name}')
    else:
        lbs = M.pool_lower_bounds(pre.cols, time_limit=max(lb_time, 30.0), workers=workers, log=log)
        rlb = M.resource_relaxation_lb(pre.cols, time_limit=max(lb_time, 30.0), workers=workers, log=log)
        cache.write_text(json.dumps({'lbs': lbs, 'rlb': rlb}, ensure_ascii=False), encoding='utf-8')
    del pre

    # 字典序（LNS + 全局 CP-SAT）
    archive = M.Archive(H)
    t_ref = time.time()
    c_ref = time.process_time()
    model, sol, recs, bounds = lex_solve(pool, hint_cols, H, times, lns_times, delta, workers, archive, t_ref, seed,
                                         known=hints, tol_layers=tuple(tol_layers))
    t_solve = time.time() - t_ref
    cpu_solve = time.process_time() - c_ref
    sol, pick_src = final_pick(model, sol, hints, archive, bounds)
    if pick_src != '本次运行最终解':
        log(f'[终选] 满足全部阶段上界的解中按 (F2, Cmax, N, E) 平局裁决，改取 {pick_src}')

    # 具体化、编号分配、导出
    sorties = M.realize(model.cols, sol)
    sch_exact = M.assign_exact(sorties)
    sch_shift = M.assign_shift(sorties)
    sch, how = (sch_shift, '左移（统一解码器 q2.core.decode）') if M.lex_key(sch_shift.metrics) <= \
        M.lex_key(sch_exact.metrics) else (sch_exact, 'CP-SAT 开始时刻原样')
    used_src = {}
    for i in sol:
        for t in model.cols[i].src:
            used_src[t] = used_src.get(t, 0) + 1
    info = {
        '方法': 'M3 集合划分数学启发式（候选架次池 + CP-SAT 字典序分阶段选列与排程 + 集合划分 LNS）',
        '运行名': name,
        '池规模': len(model.ucols),
        'δ': delta,
        '选中架次来源': used_src,
        '导出时刻': how,
        '总用时_s': round(time.time() - t_all, 1),
    }
    best = out / 'best'
    if best.exists():
        shutil.rmtree(best)
    write_transport(sch, best, 'Q2-T', info)
    rep = check_q2(best, f'Q2 格式结果：{paths.rel(best)}')
    (best / '校验报告.md').write_text('# 校验报告\n\n' + rep.md(), encoding='utf-8')
    nerr = len(rep.errors)
    log(f'[校验] {"0 违例" if rep.ok else f"{nerr} 项违例：{rep.errors[:3]}"}')
    (out / 'solution.json').write_text(json.dumps(
        {g: [[p.g, list(p.route), {s: list(v) for s, v in p.loads.items()}]
             for p, S in sorted(sorties, key=lambda t: t[1]) if p.g == g] for g in 'ABC'},
        ensure_ascii=False), encoding='utf-8')
    archive.add(model.to_cols(sol), '最终', time.time() - t_ref)
    n_arch, n_nd = archive.write(out / 'archive.csv')
    write_csv(out / 'pool_stats.csv', ['来源', '机型', '站数', '列数'], pool.stats_rows())

    # stages.csv
    rows = []
    for r in recs:
        ls = r.lns or {}
        imp = sum(v for k, v in ls.items() if k.endswith('_improve'))
        rows.append([r.stage, STAGE_NAMES[r.stage], r.status, round(r.value_real, 4),
                     '' if r.bound is None else round(r.bound_real, 4),
                     '' if r.bound is None or r.value == 0 else round((r.value - r.bound) / max(abs(r.value), 1), 6),
                     round(M.to_real(r.stage, r.hint_value), 4), r.time, r.cpu, times.get(r.stage, ''),
                     ls.get('用时_s', 0), ls.get('iters', 0), imp, ls.get('new_cols', 0), r.note])
    write_csv(out / 'stages.csv', ['阶段', '目标', '状态', '目标值', '下界', '相对间隙', '全局求解热启动值', '全局用时_s',
                                   '全局CPU_s', '全局限时_s', 'LNS限时_s', 'LNS迭代', 'LNS改进次数', 'LNS新增列',
                                   '备注'], rows)

    fm = json.loads((best / 'metrics.json').read_text(encoding='utf-8'))
    res = {
        '方法': info['方法'],
        '运行名': name,
        '角色': role,
        '种子': seed,
        '生成时间': time.strftime('%Y-%m-%d %H:%M:%S'),
        '池': {'规模': len(model.ucols), '初始规模': n_pool0, 'LNS 新增列': len(model.ucols) - n_pool0,
              '剔除': model.dropped, '含副本变量组': len(model.icols), '分布': pool.summary(),
              '构造用时_s': round(t_pool, 1), '选中架次来源': used_src, '初始池统计': pool_rows0},
        '模型': {'时域_s': H / 10, '延迟变量': len(model.T), '时间单位': '0.1 s', '全局阶段限时_s': times,
                 'LNS限时_s': lns_times, 'workers': workers, 'δ（容差字典序）': delta, '容差层': list(tol_layers),
                 '字典序': ('F1 → F2 → Cmax → N → E；' + '、'.join(f'{x} 阶段后放宽为 {x} ≤ (1+δ)·{x}*' for x in tol_layers)
                           + ('（口径 v1.6 逐层容差）' if 'Cmax' in tol_layers else '（口径 v1.4）'))
                 if delta > 0 else 'F1 → F2 → Cmax → N → E（纯字典序）'},
        '热启动': {'来源': hint_name, '模型口径指标': hint_real},
        '阶段': [{'阶段': r.stage, '状态': r.status, '值': r.value_real,
                '下界': r.bound_real if r.bound is not None else None, '全局用时_s': r.time, '全局CPU_s': r.cpu,
                'LNS': r.lns, '上界约束（模型单位，供后续阶段）': bounds.get(r.stage)} for r in recs],
        'CP-SAT 模型口径最终值': real_metrics(model, sol),
        'CP-SAT 开始时刻原样导出指标': mdict(sch_exact.metrics),
        '左移后指标': mdict(sch_shift.metrics),
        '导出方案': how,
        '最终指标': {**mdict(sch.metrics), '准时率': fm.get('准时率')},
        'F1': round(sch.metrics.F1, 3),
        'F2': round(sch.metrics.F2, 3),
        'F2下界': {
            'CP-SAT F2 阶段最好界_s': next((r.bound_real for r in recs if r.stage == 'F2'), None),
            '资源松弛下界': rlb,
            '说明': 'CP-SAT 的界来自全局模型（本池）的线性松弛与累积约束传播，只比资源松弛下界略高：'
                    '两者都主要反映"每箱最快单箱直飞"的物理下限，几乎没有计入无人机/电池数量与充电周转造成的排队，'
                    '因此与可行解之间的大差距主要是下界太松，而不是解太差（这一界只作参考，不宜称为最优性间隙）。'},
        LB_KEY: {'最少架次数': lbs['N'], '最小总能耗_kWh': lbs['E']},
        '存档': {'文件': paths.rel(out / 'archive.csv'), '可行解数（pen=0 且 F1=0，左移后去重）': n_arch, '四维非支配解数': n_nd},
        '校验': {'通过': rep.ok, '违例数': nerr, '报告': paths.rel(best / '校验报告.md')},
        '求解用时_s': round(t_solve, 1),
        '求解CPU_s': round(cpu_solve, 1),
        '总用时_s': round(time.time() - t_all, 1),
    }
    (out / 'metrics.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    m = sch.metrics
    log(f'==== {name} 完成：N={m.N} F1={m.F1:.1f} F2={m.F2:.3f} Cmax={m.Cmax:.1f} E={m.E:.4f} '
        f'校验{"通过" if rep.ok else "失败"}，存档 {n_arch} 解（非支配 {n_nd}），总用时 {time.time() - t_all:.0f}s')
    if final:
        publish(name)
    update_summary()
    return res


def publish(name):
    """把某次运行复制为上层正式结果（stages.csv、metrics.json、pool_stats.csv、archive.csv、solution.json、best/）。"""
    src = OUT / 'runs' / name
    for f in ('stages.csv', 'metrics.json', 'pool_stats.csv', 'archive.csv', 'solution.json'):
        if (src / f).exists():
            shutil.copy2(src / f, OUT / f)
    if (OUT / 'best').exists():
        shutil.rmtree(OUT / 'best')
    shutil.copytree(src / 'best', OUT / 'best')
    log(f'[发布] runs/{name} -> {OUT}')


ROLE_OF = {'own': 'A（长时单次）', 'merged_d0': 'B（短时）', 'merged': 'B（短时）'}


def update_summary():
    """汇总全部运行：runs_summary.csv（角色 A/B/C 每次运行一行）。
    A = 自建池 + M0 热启动的独立运行（与 M1、M2 同协议：每个随机种子 180 s）；
    B = 自建池 ∪ ALNS 池 ∪ NSGA-II 池的重组优化（以已知最好解热启动，δ = 0 与 δ = 1%）；
    C = 排程子问题精确检验（固定架次集合，见 subproblem_check.csv）。"""
    rows = []
    for d in sorted((OUT / 'runs').glob('*/metrics.json')):
        j = json.loads(d.read_text(encoding='utf-8'))
        if '存档' not in j:          # 早期调试运行（旧格式）不汇总
            continue
        f = j['最终指标']
        st = {s['阶段']: s for s in j['阶段']}

        def fmt(v):
            return '' if v is None else (round(v, 4) if isinstance(v, float) else v)
        # N、E 的下界取"CP-SAT 阶段界"与"池内集合划分下界（忽略时间）"中的较大者（两者对本池都成立）
        nb = max([x for x in (st.get('N', {}).get('下界'), j[LB_KEY]['最少架次数']['value']) if x is not None],
                 default=None)
        eb = max([x for x in (st.get('E', {}).get('下界'), j[LB_KEY]['最小总能耗_kWh']['value']) if x is not None],
                 default=None)
        dl = j['模型']['δ（容差字典序）']
        layers = j['模型'].get('容差层', ['F2'] if dl > 0 else [])
        rows.append([j['运行名'], j.get('角色') or ROLE_OF.get(j['运行名'], ''), j.get('种子', ''),
                     j['池']['初始规模'], j['池']['规模'], f'{dl:g}（{",".join(layers)}）' if dl > 0 else '0',
                     j['热启动']['来源'],
                     j['热启动']['模型口径指标']['F2'], f['pen'], f['F1'], f['F2'], f['Cmax'], f['N'], f['E'],
                     '/'.join(st[k]['状态'] if k in st else '' for k in M.STAGES),
                     '/'.join(str(fmt(st[k]['下界'])) if k in st else '' for k in M.STAGES), fmt(nb), fmt(eb),
                     j['F2下界']['资源松弛下界']['解析式_s'], fmt(j[LB_KEY]['最少架次数']['value']),
                     fmt(j[LB_KEY]['最小总能耗_kWh']['value']), j['存档']['可行解数（pen=0 且 F1=0，左移后去重）'],
                     j['求解用时_s'], j.get('求解CPU_s', ''), j['总用时_s'], j['校验']['违例数'], paths.rel(d.parent),
                     j['生成时间']])
    for d in sorted((OUT / 'runs').glob('*/best_*/metrics.json')):       # 存档方案单独导出（export_pick.py）
        j = json.loads(d.read_text(encoding='utf-8'))
        rows.append([f'{d.parent.parent.name}/{d.parent.name}', 'B（存档方案导出）', '', '', '', '', '',
                     '', 0.0, j['F1_加权延迟'], j['F2_加权平均送达时刻_s'], j['Cmax_s'], j['架次数'], j['总能耗_kWh'],
                     f'存档行 {j.get("存档行")}（{j.get("存档阶段")}）', '', '', '', '', '', '', '', '', '', '', '',
                     paths.rel(d.parent), j.get('生成时间', '')])
    sub = OUT / 'subproblem_check.csv'
    if sub.exists():
        with open(sub, encoding='utf-8-sig', newline='') as fh:
            for r in csv.DictReader(fh):
                if r['状态'] == '未做':
                    continue
                dp_ok = 'OPTIMAL' in (r['DP状态'] or '')
                bnd = (f'DP 精确最优：F2={r["DP_F2_s"]}，Cmax={r["CP-SAT_Cmax_s"]}' if dp_ok else
                       f'CP-SAT 界：F2≥{r["F2下界_s"]}；Cmax≥{r["Cmax下界_s"]}')
                rows.append([r['对象'], 'C（排程子问题精确检验）', '', '', '', '', '解码器', r['解码器F2_s'], 0, 0,
                             r['DP_F2_s'] or r['CP-SAT_F2_s'], r['CP-SAT_Cmax_s'], r['架次数'], '',
                             f'CP-SAT {r["状态"]} / DP {"OPTIMAL" if dp_ok else "-"}', bnd, '', '',
                             '', '', '', '', r['用时_s'], r['CPU_s'], '', '', 'subproblem_check.csv', r['结论']])
    write_csv(OUT / 'runs_summary.csv', ['运行名', '角色', '种子', '初始池规模', '最终池规模', 'δ', '热启动', '热启动F2_s',
                                         'pen', 'F1', 'F2_s', 'Cmax_s', 'N', 'E_kWh', '各阶段状态(F1/F2/Cmax/N/E)',
                                         '各阶段CP-SAT下界(F1/F2/Cmax/N/E)', 'N下界(取大)', 'E下界(取大)_kWh',
                                         '资源松弛下界_s', '池内下界_N', '池内下界_E_kWh', '存档解数', '求解墙钟_s',
                                         '求解CPU_s', '总用时_s', '校验违例数', '结果目录', '生成时间'], rows)
    seeds_summary()


def seeds_summary():
    """角色 A 各种子汇总（与 M1、M2 的 seeds.csv / compare 统计同口径）：
    rep = 容差字典序（δ=1%）选出的最终方案；lex = 该种子存档中按 (F2, Cmax, N, E) 字典序最好的方案。"""
    import statistics as stt
    rows, rep, lex = [], {k: [] for k in ('F2', 'Cmax', 'N', 'E')}, {k: [] for k in ('F2', 'Cmax', 'N', 'E')}
    wall, cpu = [], []
    for d in sorted((OUT / 'runs').glob('A_seed*/metrics.json')):
        j = json.loads(d.read_text(encoding='utf-8'))
        f = j['最终指标']
        best_lex = None
        with open(d.parent / 'archive.csv', encoding='utf-8-sig', newline='') as fh:
            for r in csv.DictReader(fh):
                key = (float(r['F2']), float(r['Cmax']), int(r['N']), float(r['E']))
                if best_lex is None or key < best_lex:
                    best_lex = key
        st = '/'.join(s['状态'] for s in j['阶段'])
        rows.append([j['种子'], j['求解用时_s'], j.get('求解CPU_s', ''), f['F2'], f['Cmax'], f['N'], f['E'],
                     *best_lex, st, j['存档']['可行解数（pen=0 且 F1=0，左移后去重）'], j['存档']['四维非支配解数'],
                     j['校验']['违例数']])
        for k, v in zip(('F2', 'Cmax', 'N', 'E'), (f['F2'], f['Cmax'], f['N'], f['E'])):
            rep[k].append(v)
        for k, v in zip(('F2', 'Cmax', 'N', 'E'), best_lex):
            lex[k].append(v)
        wall.append(j['求解用时_s'])
        cpu.append(j.get('求解CPU_s') or 0.0)
    if not rows:
        return
    write_csv(OUT / 'seeds_A.csv', ['seed', 'wall_s', 'cpu_s', 'rep_F2', 'rep_Cmax', 'rep_N', 'rep_E', 'lex_F2',
                                    'lex_Cmax', 'lex_N', 'lex_E', 'stages', 'archive_n', 'archive_nd', 'violations'], rows)
    out = []
    for kind, dd in (('rep', rep), ('lex', lex)):
        for k, v in dd.items():
            out.append(['M3_CP-SAT(A)', kind, k, round(stt.mean(v), 4), round(stt.stdev(v), 4) if len(v) > 1 else 0.0,
                        min(v), round(stt.median(v), 4), max(v), len(v)])
    out.append(['M3_CP-SAT(A)', 'budget', 'wall_s', round(stt.mean(wall), 2), round(stt.stdev(wall), 2) if len(wall) > 1
                else 0.0, min(wall), round(stt.median(wall), 2), max(wall), len(wall)])
    out.append(['M3_CP-SAT(A)', 'budget', 'cpu_s', round(stt.mean(cpu), 2), round(stt.stdev(cpu), 2) if len(cpu) > 1
                else 0.0, min(cpu), round(stt.median(cpu), 2), max(cpu), len(cpu)])
    write_csv(OUT / 'stats_A.csv', ['method', 'kind', 'metric', 'mean', 'std', 'min', 'median', 'max', 'n'], out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pool-extra', nargs='*', default=[], help='额外池文件 / sorties.csv / 目录')
    ap.add_argument('--stage-time', default='60,180,90,60,60', help='全局 CP-SAT 各阶段限时 s（1 个或 5 个数）')
    ap.add_argument('--lns-time', default='0,240,60,30,30', help='各阶段 LNS 限时 s（1 个或 5 个数）')
    ap.add_argument('--delta', type=float, default=0.01, help='容差字典序 δ（F2 阶段后放宽比例）')
    ap.add_argument('--level', default='full', choices=['full', 'small'])
    ap.add_argument('--no-ext', action='store_true', help='不自动合并 ALNS / NSGA-II 的池')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--lb-time', type=float, default=60.0)
    ap.add_argument('--seed', type=int, default=0, help='CP-SAT random_seed 与 LNS 随机种子')
    ap.add_argument('--role', default='', help='运行角色标签（A / B / …），写入 metrics.json 与 runs_summary.csv')
    ap.add_argument('--name', default=None)
    ap.add_argument('--final', action='store_true', help='复制为上层正式结果')
    ap.add_argument('--summary-only', action='store_true', help='只重建 runs_summary.csv')
    ap.add_argument('--tol-layers', default='F2', help='放宽 (1+δ) 的层：F2（只放宽 F2）或 F2,Cmax（逐层容差，正式规则）')
    a = ap.parse_args()
    if a.summary_only:
        update_summary()
        return
    workers = max(1, min(8, a.workers))
    name = a.name or ('merged' if not a.no_ext or a.pool_extra else f'own_{a.level}')
    mem_guard()
    run_once(name, a.level, not a.no_ext, [Path(x) for x in a.pool_extra], parse_times(a.stage_time),
             parse_times(a.lns_time), a.delta, workers, a.lb_time, a.final, a.seed, a.role,
             [x.strip() for x in a.tol_layers.split(',') if x.strip()])


if __name__ == '__main__':
    main()
