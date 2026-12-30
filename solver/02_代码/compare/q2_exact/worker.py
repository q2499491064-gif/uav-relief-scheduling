# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""子实例精确对照的单个任务。每个任务一个独立进程：先替换 common.scenario 为子实例，再导入求解模块。

    python worker.py alns  <实例> <种子>   ALNS 一个种子（与 q2/compare_alns.py 同协议）→ runs/<实例>/alns_sXX.json
    python worker.py exact <实例>          完全枚举列 + CP-SAT 证字典序最优 + 复核 + 下界 → runs/<实例>/exact.json
    python worker.py known <实例>          全规模资源不限算例：逐箱单独直飞的已知最优解 → runs/<实例>/known.json

只读调用 q2、compare/q2_cpsat（M3 模型、subcheck）、compare/q2_lb（slot_lb），不改这些代码。
抽样规则与停机规则在运行前冻结。
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_v] = '1'
import itertools
import json
import math
import statistics
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_exact import (CP_BUDGET, CP_F1_CAP, CP_WORKERS, SEEDS, T0, get_instance, patch_scenario,  # noqa: E402
                          run_dir)

TOL = 1e-6
ORDER = ('F1', 'F2', 'Cmax', 'N', 'E')


def jdump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def met(m):
    return dict(pen=m.pen, F1=m.F1, F2=m.F2, Cmax=m.Cmax, N=m.N, E=m.E)


# ============================================================================ ALNS（同协议）
def task_alns(inst, seed):
    patch_scenario(inst)
    from q2.alns import ALNS
    from q2.construct import construct
    from q2.objective import Objective
    obj = Objective(mode='lex', order=ORDER, name='main')
    a = ALNS(obj, seed=seed)
    k_hi = int(inst['k_hi'])
    if k_hi < 12:                                  # 方案第 3 节唯一改动：破坏规模原为 randint(3, 12)，上限取箱数
        a._k = (lambda r=a.rng: r.randint(3, k_hi))
    t0 = time.time()
    t_lim = float(os.environ.get('JC01_TALNS', inst['t_alns']))          # JC01_TALNS 只供冒烟测试
    best = a.run(construct(), iters=10 ** 9, time_limit=t_lim, T0=T0, verbose=False)
    m = best.metrics
    sol = {g: [[p.g, list(p.route), {s: list(v) for s, v in p.loads.items()}] for p in best.seqs[g]] for g in best.seqs}
    return dict(status='ok', task='alns', id=inst['id'], seed=seed, t_limit=t_lim, k_hi=k_hi, T0=T0,
                iters=a.iters_done, time=round(time.time() - t0, 2), cpu=round(a.cpu, 2), n_dec=a.n_dec,
                levels=list(best.levels), metrics=met(m), missing=m.missing, sol=sol, history=a.history)


def load_alns(inst, C):
    """读 10 个种子的结果，用统一解码器重算并核对指标；返回 [(记录, seqs, Schedule)]。"""
    out = []
    for s in SEEDS:
        r = json.loads((run_dir(inst['id']) / f'alns_s{s:02d}.json').read_text(encoding='utf-8'))
        assert r['status'] == 'ok', (inst['id'], s)
        seqs = {g: [C.Sortie(x[0], tuple(x[1]), x[2]) for x in lst] for g, lst in r['sol'].items()}
        sch = C.decode(seqs)
        mm, rm = sch.metrics, r['metrics']
        r['_decode_ok'] = bool(abs(mm.F1 - rm['F1']) < TOL and abs(mm.F2 - rm['F2']) < TOL and abs(mm.pen - rm['pen']) < TOL
                               and mm.N == rm['N'] and mm.missing == 0)
        out.append((r, seqs, sch))
    return out


def first_hit_time(r, f1s, f2s):
    for h in r['history']:
        if h[3] <= TOL and h[4] <= f1s + TOL and h[5] <= f2s + TOL:
            return h[1]
    return None


def alns_vs_opt(runs, f1s, f2s, proven, low1, low2):
    """10 个种子对照已证最优。f1s、f2s：模型整数最优值换回实数；low1、low2：F1、F2 真最优的下端
    （模型把交付时刻向上取到 0.1 s，F2 至多高估 0.1 s，F1 至多高估 0.1·Σw）。
    命中：罚为 0，且 F1 ≤ f1s、F2 ≤ f2s。疑似错误（方案第 6 节）：已证最优时，ALNS 的 F1 低于 low1，
    或 F1 不劣而 F2 低于 low2。"""
    rows = []
    for r, _, sch in runs:
        m = sch.metrics
        hit = bool(m.pen <= TOL and m.F1 <= f1s + TOL and m.F2 <= f2s + TOL)
        sus = bool(proven and m.pen <= TOL and ((m.F1 <= f1s + TOL and m.F2 < low2 - TOL) or m.F1 < low1 - TOL))
        rows.append(dict(seed=r['seed'], pen=m.pen, F1=m.F1, F2=m.F2, Cmax=m.Cmax, N=m.N, E=m.E, iters=r['iters'],
                         命中=hit, F1更差=bool(m.F1 > f1s + TOL),
                         F2相对差距=max(0.0, (m.F2 - f2s) / f2s) if f2s else None,
                         首次达到最优_s=first_hit_time(r, f1s, f2s) if hit else None,
                         用时_s=r['time'], 解码核对=r['_decode_ok'], 疑似优于已证最优=sus))
    f2 = sorted(x['F2'] for x in rows)
    hits = [x for x in rows if x['命中']]
    t_hit = [x['首次达到最优_s'] for x in hits if x['首次达到最优_s'] is not None]
    return dict(逐种子=rows, F2最好=f2[0], F2中位=statistics.median(f2), F2最差=f2[-1], 命中种子数=len(hits),
                最好种子命中=bool(hits), F1更差种子数=sum(x['F1更差'] for x in rows),
                最大F2相对差距=max(x['F2相对差距'] for x in rows),
                首次达到最优_s_中位=statistics.median(t_hit) if t_hit else None,
                首次达到最优_s_最大=max(t_hit) if t_hit else None,
                疑似优于已证最优=any(x['疑似优于已证最优'] for x in rows), 解码核对=all(x['解码核对'] for x in rows))


# ============================================================================ 完全枚举列
def enumerate_cols(sc, C, P):
    """每个"机型 × 访问顺序 × 各类箱数（每站至少 1 箱）"组合，质量体积可行的用 P.make_col 构造，保留可行者；
    同一"机型 + 各类箱数"的不同访问顺序之间做支配剪枝（往返时长、电池占用、能耗、各类货箱交付偏移都不劣）。
    预筛：某访问顺序在"每站只卸最轻的 1 箱"时能耗已超限，则任何装载都超限（能耗随各站卸货质量单调不减），跳过。"""
    from common.sortie import TOL_E, sortie_profile

    def site_opts(s, Qg, Vg):
        ks = P.SITE_CLS[s]
        out = []
        for cnt in itertools.product(*[range(P.MULT[k] + 1) for k in ks]):
            if not any(cnt):
                continue
            mass = sum(P.MASS[k] * c for k, c in zip(ks, cnt))
            vol = sum(P.VOL[k] * c for k, c in zip(ks, cnt))
            if mass <= Qg + 1e-9 and vol <= Vg + 1e-9:
                out.append((tuple((k, c) for k, c in zip(ks, cnt) if c), mass, vol))
        return out

    def vec(c, cnt):
        off = {s: o for s, o in zip(c.p.route, c.p.offs)}
        return (c.p.dur, c.p.dur + c.p.chg, c.p.E) + tuple(off[P.SITE[k]] for k, _ in cnt)

    cols, groups = {}, {}
    st = dict(尝试=0, 预筛剪掉的顺序=0, 可行=0, 支配剪掉=0)
    for g in C.TYPES:
        Tg = sc.TYPES[g]
        opts = {s: site_opts(s, Tg.Q, Tg.V) for s in sc.SITES}
        mmin = {s: min(P.MASS[k] for k in P.SITE_CLS[s]) for s in sc.SITES}
        for r in range(1, len(sc.SITES) + 1):
            for combo in itertools.combinations(sc.SITES, r):
                if any(not opts[s] for s in combo):
                    continue
                perms = [pm for pm in itertools.permutations(combo)
                         if sortie_profile(g, pm, [mmin[s] for s in pm], [1] * r)[0] <= Tg.cap + TOL_E]
                st['预筛剪掉的顺序'] += math.factorial(r) - len(perms)
                if not perms:
                    continue

                def rec(i, acc, mass, vol):
                    if i == len(combo):
                        yield acc
                        return
                    for items, ms, vs in opts[combo[i]]:
                        if mass + ms <= Tg.Q + 1e-9 and vol + vs <= Tg.V + 1e-9:
                            yield from rec(i + 1, acc + items, mass + ms, vol + vs)

                for items in rec(0, (), 0.0, 0.0):
                    cnt = tuple(sorted(items))
                    group = []
                    for pm in perms:
                        st['尝试'] += 1
                        c = P.make_col(g, pm, cnt)
                        if c is not None:
                            group.append(c)
                    if not group:
                        continue
                    st['可行'] += len(group)
                    if len(group) > 1:
                        vs = [vec(c, cnt) for c in group]
                        keep = [c for i, c in enumerate(group)
                                if not any(j != i and all(x <= y + 1e-9 for x, y in zip(vs[j], vs[i]))
                                           and (vs[j] != vs[i] or j < i) for j in range(len(group)))]
                        st['支配剪掉'] += len(group) - len(keep)
                        group = keep
                    groups[(g, cnt)] = group
                    for c in group:
                        cols[c.key] = c
    st['列数'] = len(cols)
    return cols, groups, st, vec


# ============================================================================ 精确求解
def task_exact(inst):
    sc = patch_scenario(inst)
    from q2 import core as C
    from compare.q2_cpsat import pool as P
    from compare.q2_cpsat import model as M
    from compare.q2_cpsat import subcheck as SUB
    from compare.q2_lb import slot_lb as L
    from common.energy import leg_energy
    res = dict(status='ok', task='exact', id=inst['id'], n=inst['n'], 货箱类数=P.NCLS, W_TOTAL=C.W_TOTAL, 错误=[])
    t_all = time.time()

    # ---- ALNS 10 个种子（统一解码器重算核对）
    runs = load_alns(inst, C)
    rbest, _, sbest = min(runs, key=lambda x: tuple(x[0]['levels']))
    if not all(r['_decode_ok'] for r, _, _ in runs):
        res['错误'].append('ALNS 结果与统一解码器重算不一致')

    # ---- 完全枚举列
    t1 = time.time()
    cols, groups, st, vec = enumerate_cols(sc, C, P)
    st['用时_s'] = round(time.time() - t1, 1)
    by = {}
    for c in cols.values():
        k = f'{c.g}{len(c.route)}'
        by[k] = by.get(k, 0) + 1
    st['按机型与站数'] = dict(sorted(by.items()))
    res['枚举'] = st
    log(f"{inst['id']}：{inst['n']} 箱 {P.NCLS} 类；枚举 {st['列数']} 列（尝试 {st['尝试']}，用时 {st['用时_s']} s）")

    # ---- 完全性核对：ALNS 各种子最好解的每个架次都应在列集中，或被同"机型 + 各类箱数"的某列支配
    cnt_in = cnt_dom = 0
    miss = []
    for r, seqs, _ in runs:
        for g, lst in seqs.items():
            for p in lst:
                c = P.col_from_loads(p.g, p.route, p.loads)
                if c is None:
                    miss.append(dict(seed=r['seed'], g=p.g, route=list(p.route), 原因='构造失败'))
                elif c.key in cols:
                    cnt_in += 1
                elif any(all(x <= y + 1e-9 for x, y in zip(vec(d, c.cnt), vec(c, c.cnt))) for d in groups.get((c.g, c.cnt), [])):
                    cnt_dom += 1
                else:
                    miss.append(dict(seed=r['seed'], g=p.g, route=list(p.route), cnt=[list(x) for x in c.cnt], 原因='不在列集且未被支配'))
    res['完全性核对'] = dict(在列集中=cnt_in, 被列集支配=cnt_dom, 缺失=miss)
    if miss:
        res['错误'].append(f'完全性核对：{len(miss)} 个 ALNS 架次不在列集中且未被支配')

    # ---- ALNS 最好解的列并入（热启动用；不影响完全性）
    sol_cols = []
    for pl in sbest.placed:
        c = P.col_from_loads(pl.sortie.g, pl.sortie.route, pl.sortie.loads)
        sol_cols.append((cols.setdefault(c.key, c), pl.S))
    cl = list(cols.values())

    # ---- CP-SAT：M3 模型，字典序 F1 → F2
    Hs = inst['n'] * max(c.p.dur + c.p.chg for c in cl)
    H = int(10 * Hs) + 10
    mdl = M.M3Model(cl, H, log=log)
    hint = mdl.hint_from(sol_cols)
    if hint is None:
        raise RuntimeError('ALNS 最好解无法放入模型')
    f1_hint = M.eval_int(mdl.cd, hint)['F1']
    mdl.build(f1_cap=f1_hint)
    res['模型'] = dict(列数=len(mdl.ucols), 副本数=len(mdl.cd), 时域_s=round(Hs, 1), 丢弃列=mdl.dropped,
                     热启动=dict((k, M.to_real(k, v)) for k, v in M.eval_int(mdl.cd, hint).items()))
    t_cp = time.time()
    sol, rec1 = mdl.solve_stage('F1', hint, min(CP_F1_CAP, CP_BUDGET), workers=CP_WORKERS)
    mdl.add_bound('F1', rec1.value)
    rem = max(60.0, CP_BUDGET - (time.time() - t_cp))
    sol, rec2 = mdl.solve_stage('F2', sol, rem, workers=CP_WORKERS)
    cp_time = time.time() - t_cp
    proven = rec1.status == 'OPTIMAL' and rec2.status == 'OPTIMAL'
    ev = M.eval_int(mdl.cd, sol)
    f1s, f2s = M.to_real('F1', ev['F1']), M.to_real('F2', ev['F2'])
    res['CP-SAT'] = dict(证毕=proven, 用时_s=round(cp_time, 1), 线程=CP_WORKERS,
                         阶段=[dict(阶段=r.stage, 状态=r.status, 值=r.value_real, 界=r.bound_real, 用时_s=r.time, 说明=r.note)
                             for r in (rec1, rec2)],
                         F1_模型=f1s, F2_模型=f2s, F2下界=M.to_real('F2', rec2.bound) if rec2.bound is not None else None)

    # ---- 复核：按真实时长与偏移重算（CP-SAT 开始时刻不动；再交统一解码器左移）
    sorties = M.realize(mdl.icols, sol)
    s_ex = M.assign_exact(sorties)
    s_sh = M.assign_shift(sorties)
    me, ms = s_ex.metrics, s_sh.metrics
    res['复核'] = dict(原开始时刻=met(me), 统一解码器=met(ms))
    if me.pen > TOL or me.missing or me.F2 > f2s + TOL or me.F2 < f2s - 0.1 - TOL or me.F1 > f1s + TOL:
        res['错误'].append('CP-SAT 解按真实值重算与模型值不符')
    if (ms.pen, ms.F1, ms.F2) > (me.pen + TOL, me.F1 + TOL, me.F2 + TOL):
        res['错误'].append('统一解码器左移后变差')
    # F2 真最优所在区间：[模型最优 − 0.1, 该解按真实值重算]（证毕时）
    low2 = f2s - 0.1
    res['F2区间'] = [low2, min(me.F2, ms.F2) if ms.F1 <= me.F1 + TOL else me.F2] if proven else None

    # ---- 子集动态规划复核（subcheck）：同一架次集合上的排程最优性
    seqs_cp = {g: [p for p, S in sorted([x for x in sorties if x[0].g == g], key=lambda x: x[1])] for g in C.TYPES}
    try:
        sub = SUB.check_one(inst['id'], seqs_cp, time_limit=60.0, workers=CP_WORKERS, log=log, cross=False)
        dp = sub.get('DP')
        res['子集DP'] = dict(适用=bool(f1s <= TOL), DP_F2=dp['F2'] if dp else None,
                           每型CP_SAT_F2=sub['CP-SAT']['F2'], 每型CP_SAT状态=sub['CP-SAT']['状态'],
                           说明='F1 = 0 时 DP 与 M3 求同一问题，F2 应一致；F1 > 0 时 DP 只按 F2（不计 F1），其值应 ≤ M3 的 F2')
        if dp:
            if f1s <= TOL and dp['F2'] < me.F2 - 1e-6:
                res['错误'].append('子集 DP 的 F2 优于 M3 最优（F1 = 0）')
            if f1s > TOL and dp['F2'] > me.F2 + 1e-6:
                res['错误'].append('子集 DP 的 F2 劣于 M3 解（F1 > 0）')
        # 同一架次集合上按机型分解的字典序 CP-SAT（F1 → F2）证毕时，F2 应与 M3 一致（两者都取 0.1 s 网格，差 < 0.1 s）
        if sub['CP-SAT']['状态'] == 'OPTIMAL' and abs(sub['CP-SAT']['F2'] - me.F2) >= 0.1:
            res['错误'].append('按机型分解的 CP-SAT 与 M3 的 F2 相差 0.1 s 以上')
    except Exception as e:                                             # 复核失败不影响主结果，如实记录
        res['子集DP'] = dict(适用=bool(f1s <= TOL), 异常=repr(e))

    # ---- 下界 (2-17)、(2-18)（compare/q2_lb/slot_lb，不改）
    t2 = time.time()
    Pl = L.params('none')
    rr = 0.0
    for b in L.BOX:
        rr += b.pri * min(Pl[g]['direct'][b.site] for g in L.G
                          if b.w <= Pl[g]['Q'] + 1e-9 and b.v <= Pl[g]['V'] + 1e-9
                          and leg_energy(g, 'O01', b.site, b.w) + leg_energy(g, b.site, 'O01', 0.0) <= sc.TYPES[g].cap + 1e-9)
    rr /= L.W_TOTAL
    mi = L.solve_milp(L.build(Pl), 120)
    res['下界'] = dict(LB_2_17=rr, LB_2_18=mi['dual'], LB_2_18_状态=mi['status'], LB_2_18_原始=mi['primal'],
                     用时_s=round(time.time() - t2, 1))

    # ---- ALNS 对照
    res['最好种子'] = rbest['seed']
    res['ALNS对照'] = alns_vs_opt(runs, f1s, f2s, proven, f1s - 0.1 * C.W_TOTAL, low2)
    res['比值'] = dict(最优_比_2_18=f2s / mi['dual'] if mi['dual'] else None, 最优_比_2_17=f2s / rr if rr else None)
    if res['ALNS对照']['疑似优于已证最优']:
        res['错误'].append('ALNS 优于已证最优 0.1 s 以上（方案第 6 节：疑似错误，停机上报）')
    res['总用时_s'] = round(time.time() - t_all, 1)
    return res


# ============================================================================ 全规模资源不限：已知最优
def task_known(inst):
    sc = patch_scenario(inst)
    from q2 import core as C
    from compare.q2_lb import slot_lb as L
    from common.energy import leg_energy
    seqs = {g: [] for g in C.TYPES}
    for b in sc.BOX_IDS:
        bx = sc.BOXES[b]
        s = bx.site
        best = None
        for g in C.TYPES:
            p = C.Sortie(g, (s,), {s: [b]})
            if p.feasible and p.offs[0] <= bx.hard_dl + 1e-9 and (best is None or p.offs[0] < best.offs[0] - 1e-12):
                best = p
        seqs[best.g].append(best)
    sch = C.decode(seqs)
    m = sch.metrics
    Pl = L.params('none')
    rr = sum(b.pri * min(Pl[g]['direct'][b.site] for g in L.G
                         if b.w <= Pl[g]['Q'] + 1e-9 and b.v <= Pl[g]['V'] + 1e-9
                         and leg_energy(g, 'O01', b.site, b.w) + leg_energy(g, b.site, 'O01', 0.0) <= sc.TYPES[g].cap + 1e-9)
             for b in L.BOX) / L.W_TOTAL
    res = dict(status='ok', task='known', id=inst['id'], n=inst['n'], 已知最优=met(m), LB_2_17=rr,
               说明='资源不限时每箱由单箱直飞的最快可行机型在 t = 0 起飞，每箱送达时刻都取到各自的最小值，'
                   '故 F1、F2 同时最优（字典序最优）；F2 应等于 (2-17) = 1000.46 s')
    runs = []
    for s in SEEDS:
        r = json.loads((run_dir(inst['id']) / f'alns_s{s:02d}.json').read_text(encoding='utf-8'))
        seqs_r = {g: [C.Sortie(x[0], tuple(x[1]), x[2]) for x in lst] for g, lst in r['sol'].items()}
        sr = C.decode(seqs_r)
        mm, rm = sr.metrics, r['metrics']
        r['_decode_ok'] = bool(abs(mm.F1 - rm['F1']) < TOL and abs(mm.F2 - rm['F2']) < TOL and mm.missing == 0)
        runs.append((r, seqs_r, sr))
    res['ALNS对照'] = alns_vs_opt(runs, m.F1, m.F2, True, m.F1, m.F2)
    res['错误'] = [] if abs(m.F2 - rr) < 1e-6 and m.pen <= TOL else ['已知最优解与 (2-17) 不符']
    if res['ALNS对照']['疑似优于已证最优']:
        res['错误'].append('ALNS 优于已知最优（疑似错误）')
    return res


def main():
    kind, iid = sys.argv[1], sys.argv[2]
    inst = get_instance(iid)
    rd = run_dir(iid)
    if kind == 'alns':
        seed = int(sys.argv[3])
        out = rd / f'alns_s{seed:02d}.json'
    else:
        out = rd / f'{kind}.json'
    t0 = time.time()
    try:
        res = {'alns': lambda: task_alns(inst, int(sys.argv[3])), 'exact': lambda: task_exact(inst),
               'known': lambda: task_known(inst)}[kind]()
    except Exception as e:
        res = dict(status='error', task=kind, id=iid, error=repr(e), traceback=traceback.format_exc())
        log(res['traceback'])
    res['墙钟_s'] = round(time.time() - t0, 1)
    jdump(out, res)
    log(f'{kind} {iid} {sys.argv[3] if kind == "alns" else ""} → {out.name}：{res["status"]}，{res["墙钟_s"]} s')


if __name__ == '__main__':
    main()
