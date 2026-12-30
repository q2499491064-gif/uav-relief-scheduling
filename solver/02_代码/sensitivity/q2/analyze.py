# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 灵敏度分析：由 runs.jsonl 生成汇总表（CSV 一律 UTF-8-BOM）。

口径（写进图注）：灵敏度基线是固定 15000 次迭代的 ALNS（3 个种子），与主方案（03_结果/q2，全候选池选出）来自
不同的解池；灵敏度报告的是**同预算下的相对变化量，不是最优值本身**。

    runs.csv            逐次运行：组别、对象、参数值、配置、种子、pen/F1/F2/Cmax/N/E、各机型架次数、迭代/评价次数、墙钟/CPU 时间
    summary.csv         每个配置（按作图序列展开，基线点在各序列中重复出现并标记）：单调包络、δ=1% 代表解（按
                        逐层容差）、δ=0 纯字典序最优、3 种子中位数与极差、相对基线变化
    envelope.csv        单调包络明细：各配置的包络解来自哪个配置/种子、候选数、比本配置自身最好解改进多少
    noise.csv           噪声带：基线 3 个种子的 F2、极差、标准差；全部配置的合并组内标准差
    marginal.csv        资源边际价值：电池 / 无人机每增加 1 单位时 F2（包络、δ0、δ1、中位）、Cmax、E、N 的变化与显著性
    elasticity.csv      充电时间缩放与 ρ 的弧弹性、基线处中心弹性（包络、δ0、δ1、中位）
    asymptote.csv       资源渐近线：全机型电池 +2、电池不限、全机型无人机 +1；F2 下界画两条线：资源松弛 1000.5 s、
                        时间槽松弛 1631.8 s（基线资源），另附逐配置时间槽下界（compare/q2_lb 的 lb_by_config）；池内下界 1060.7 s 只注明不画
    binding.csv         主方案（03_结果/q2）、各配置包络解与代表解中，各机型架次开工时刻由电池还是无人机决定（瓶颈诊断）
    delta_subpool_*     δ 灵敏度的**子池示例**（13 / 82 个候选，F2* 与正式候选解集的不同），不进论文图；
                        正式 δ 灵敏度以 03_结果/q2/metrics.json 的"δ灵敏度"为准（2228 个候选）
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):      # 数值库单线程
    os.environ.setdefault(_v, "1")

import csv  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
from pathlib import Path  # noqa: E402

import sens_patch as P  # noqa: E402

METRICS = ('pen', 'F1', 'F2', 'Cmax', 'N', 'E')
TYPES = P.TYPES
DELTAS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)
DELTA_MAIN = 0.01
ROOT = P.CODE.parent
LB = [('资源松弛下界', 1000.5, '01_建模/Q2_模型.md 式 (2-17)：每箱由最快可行机型单独直飞、从 t=0 出发（全局下界，作图画这一条水平线）')]
# 仅作说明、不画线：M3 只能从候选架次池选列时的界，不是全局下界
LB_POOL = ('CP-SAT 池内下界（仅对候选池成立）', 1060.7,
           '03_结果/compare/q2_cpsat/runs/test_own/metrics.json：M3 的 F2 阶段只能从 6782 列候选架次池中选列时的界，不是全局下界，不画线')
LB_SLOT = ('时间槽松弛下界（基线资源）', 1631.8,
           '01_建模/Q2_模型.md 式 (2-18)；03_结果/compare/q2_lb/lb_result.json：HiGHS 900 s 对偶界 1631.824 s（全局有效下界，对应基线资源）')
LB_BY_CFG = ROOT / '03_结果' / 'compare' / 'q2_lb' / 'lb_by_config.csv'     # 各配置的时间槽下界（60 s 对偶界，compare/q2_lb），只读
ALNS_SEEDS = ROOT / '03_结果' / 'compare' / 'q2_alns' / 'seeds.csv'          # 只读
ALNS_SOLS = ROOT / '03_结果' / 'compare' / 'q2_alns' / 'solutions.json'      # 只读
MAIN_DIR = ROOT / '03_结果' / 'q2'                                             # 正式主方案，只读
SUBPOOL_NOTE = '子池示例（不进论文图）：候选只有 M1 10 种子 + 本实验解，F2* 与正式口径不同；正式 δ 灵敏度见 03_结果/q2/metrics.json（2228 个候选）'
CAVEAT = '灵敏度基线为固定 15000 次迭代的 ALNS（3 种子），与主方案来自不同解池；报告的是同预算下的相对变化量，不是最优值本身'


# ------------------------------------------------------------------ 读取与选解
def load_runs(out_dir: Path) -> list:
    """读 runs.jsonl；同一 (配置, 种子, 限时, T0, 迭代预算) 只保留最后一条成功记录。"""
    p = Path(out_dir) / 'runs.jsonl'
    if not p.exists():
        return []
    keep = {}
    for line in p.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get('status') == 'ok':
                keep[(r['cfg'], r['seed'], r['tlim'], r['T0'], r.get('iters_max'))] = r
    return list(keep.values())


def tol_layers(items, delta, get=lambda x: x['metrics']):
    """逐层容差字典序的中间结果：
    1. 在 pen=0 且 F1=F1* 的解中求 F2*，保留 F2 ≤ (1+δ)F2*；
    2. 在其中求 Cmax*，保留 Cmax ≤ (1+δ)Cmax*；
    3. 在其中按 N → E 字典序取优（N 为整数层，不设容差）。δ = 0 即纯字典序。
    返回 (选中项, F2*, 第 1 层保留数, Cmax*, 第 2 层保留数)；没有 pen=0 的解时退化为纯字典序（罚→F1→F2→Cmax→N→E）。
    items 的顺序只用于完全平局。"""
    ms = [(get(x), x) for x in items]
    feas = [(m, x) for m, x in ms if m['pen'] <= 1e-9]
    if not feas:
        return min(ms, key=lambda t: tuple(t[0][k] for k in METRICS))[1], None, 0, None, 0
    f1 = min(m['F1'] for m, _ in feas)
    c = [(m, x) for m, x in feas if m['F1'] <= f1 + 1e-9]
    f2 = min(m['F2'] for m, _ in c)
    c = [(m, x) for m, x in c if m['F2'] <= (1.0 + delta) * f2 + 1e-9]
    n1 = len(c)
    cm = min(m['Cmax'] for m, _ in c)
    c = [(m, x) for m, x in c if m['Cmax'] <= (1.0 + delta) * cm + 1e-9]
    sel = min(c, key=lambda t: (t[0]['N'], t[0]['E'], t[0]['F2'], t[0]['Cmax']))[1]
    return sel, f2, n1, cm, len(c)


def tol_lex(items, delta, get=lambda x: x['metrics']):
    """逐层容差字典序选出的解，见 tol_layers。"""
    return tol_layers(items, delta, get)[0]


def best_of(rs):
    """代表解（δ = 1%）。"""
    return tol_lex(sorted(rs, key=lambda r: r['seed']), DELTA_MAIN)


def _csv(path: Path, hdr, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)


def _r(x, nd=3):
    return None if x is None or x == '' else round(float(x), nd)


def cfg_table() -> dict:
    return {c['id']: c for c in P.build_configs(list(P.GROUPS))}


def _flat(r) -> dict:
    d = {k: r['metrics'][k] for k in METRICS}
    d.update({f'N_{g}': r['n_type'][g] for g in TYPES})
    d.update(n_late=r['n_late'], stops=r['stops'], seed=r['seed'])
    return d


def stats_by_cfg(recs) -> dict:
    by = {}
    for r in recs:
        by.setdefault(r['cfg'], []).append(r)
    out = {}
    for cid, rs in by.items():
        rs.sort(key=lambda r: r['seed'])
        r0, r1 = tol_lex(rs, 0.0), tol_lex(rs, DELTA_MAIN)
        med = {k: statistics.median(r['metrics'][k] for r in rs) for k in METRICS}
        med.update({f'N_{g}': statistics.median(r['n_type'][g] for r in rs) for g in TYPES})
        f2 = [r['metrics']['F2'] for r in rs]
        cm = [r['metrics']['Cmax'] for r in rs]
        out[cid] = dict(n=len(rs), n_feas=sum(r['metrics']['pen'] <= 1e-9 for r in rs), d0=_flat(r0), d1=_flat(r1),
                        med=med, F2_min=min(f2), F2_max=max(f2), C_min=min(cm), C_max=max(cm),
                        iters=statistics.median(r['iters'] for r in rs),
                        n_eval=statistics.median(r.get('n_eval', 0) for r in rs),
                        cpu=statistics.median(r.get('cpu', 0.0) for r in rs), rec=r1, rec0=r0, runs=rs)
    return out


def _meta(cfg):
    if cfg['id'] == 'base':
        return '基线', '-', '-'
    return cfg['group_cn'], ('A/B/C' if cfg['obj'] == 'ABC' else cfg['obj']), cfg['value']


def _budget(r) -> str:
    it = r.get('iters_max') or 0
    return f'{it} 次迭代' if it and it < 10 ** 8 else f'{r["tlim"]:g} s 墙钟'


def seqs_from_sol(sol) -> dict:
    from q2.core import Sortie
    return {g: [Sortie(x[0], tuple(x[1]), {s: tuple(v) for s, v in x[2].items()}) for x in sol.get(g, [])]
            for g in TYPES}


# ------------------------------------------------------------------ 单调包络与噪声带
def dominated(c1, c2) -> bool:
    """c1 ≼ c2：c1 各机型电池、无人机都不多于 c2，充电不快于 c2，ρ 不低于 c2（资源更少或约束更紧）。"""
    return (all(c1['bat'][g] <= c2['bat'][g] for g in TYPES) and all(c1['uav'][g] <= c2['uav'][g] for g in TYPES)
            and c1['chg'] >= c2['chg'] - 1e-12 and c1['rho'] >= c2['rho'] - 1e-12)


def envelope(recs, cfgs) -> tuple:
    """单调包络 F2_env(c)：把所有 c′ ≼ c 的配置（含 c 本身）求得的全部解，在 c 的参数下用同一解码器重新解码，取 F2 最优（δ0）。
    依据（列表调度的资源单调性，本文推导）：同一架次序列，无人机/电池更多或充电更快时，每个架次的开工时刻都不会更晚
    （对排序后的"无人机空闲时刻""电池充满时刻"向量逐步归纳即可证明）；ρ 更低时原架次仍可行、解码结果不变。
    所以 c′ 的解在 c 下可行且 F2、Cmax 都不增。候选集沿任一方向增加资源时只增不减，包络值因此沿每条序列单调不增。
    沿单条序列时它就是 F2_env(k) = min(本档, 所有更低档)；这里还同时纳入了其他"资源不多于 c"的配置的解。
    返回 ({配置: 包络信息}, 重解码次数, 违例列表)；违例列表用于在运行时检验上述单调性（应为空）。"""
    from q2.core import decode
    by = {}
    for r in recs:
        by.setdefault(r['cfg'], []).append(r)
    env, n_dec, viol = {}, 0, []
    try:
        for cid, c in cfgs.items():
            if cid not in by:
                continue
            srcs = [s for s in cfgs if s in by and dominated(cfgs[s], c)]
            P.apply(c)
            cands = []
            for s in srcs:
                for r in sorted(by[s], key=lambda r: r['seed']):
                    m = decode(seqs_from_sol(r['sol'])).metrics
                    n_dec += 1
                    rm = r['metrics']
                    if m.ninf or m.missing or m.pen > 1e-9:
                        viol.append(f'{s}/s{r["seed"]} → {cid}：不可行（ninf={m.ninf}, missing={m.missing}, pen={m.pen:.1f}）')
                        continue
                    if s == cid and (abs(m.F2 - rm['F2']) > 1e-6 or abs(m.Cmax - rm['Cmax']) > 1e-6):
                        viol.append(f'{s}/s{r["seed"]}：同配置重解码与求解记录不一致')
                    if m.F2 > rm['F2'] + 1e-6 or m.Cmax > rm['Cmax'] + 1e-6:
                        viol.append(f'{s}/s{r["seed"]} → {cid}：F2 {rm["F2"]:.3f}→{m.F2:.3f}，Cmax {rm["Cmax"]:.1f}→{m.Cmax:.1f}')
                    cands.append(dict(pen=m.pen, F1=m.F1, F2=m.F2, Cmax=m.Cmax, N=m.N, E=m.E, src=s, seed=r['seed'],
                                      F2_src=rm['F2'], sol=r['sol']))
            cands.sort(key=lambda x: (x['src'] != cid, x['seed']))          # 完全平局时优先本配置
            b = tol_lex(cands, 0.0, get=lambda x: x)
            from sens_worker import binding
            env[cid] = dict(best=b, n=len(cands), n_other=sum(1 for x in cands if x['src'] != cid), srcs=srcs,
                            binding=binding(seqs_from_sol(b['sol'])))           # 在 c 的补丁环境下诊断
    finally:
        P.restore()
    return env, n_dec, viol


def lb_by_config() -> dict:
    """逐配置时间槽下界（compare/q2_lb，MILP 对偶界，60 s），{配置: 下界 s}；文件不存在时返回空。"""
    if not LB_BY_CFG.exists():
        return {}
    with open(LB_BY_CFG, encoding='utf-8-sig', newline='') as f:
        return {r['配置']: float(r['下界_MILP对偶界_s']) for r in csv.DictReader(f) if r.get('下界_MILP对偶界_s')}


def noise_stats(st) -> dict:
    fb = [r['metrics']['F2'] for r in st['base']['runs']]
    ss = df = 0.0
    for a in st.values():
        xs = [r['metrics']['F2'] for r in a['runs']]
        if len(xs) > 1:
            mu = sum(xs) / len(xs)
            ss += sum((x - mu) ** 2 for x in xs)
            df += len(xs) - 1
    return dict(base_f2=fb, base_sd=statistics.stdev(fb), base_range=max(fb) - min(fb),
                pooled_sd=(ss / df) ** 0.5 if df else None, df=int(df),
                med_range=statistics.median(a['F2_max'] - a['F2_min'] for a in st.values()))


# ------------------------------------------------------------------ δ 灵敏度子池示例（不进论文图）
def delta_candidates(st) -> list:
    """基础候选：M1 ALNS 10 种子（compare/q2_alns，只读）+ 本实验基线 3 种子。"""
    cands = []
    sols = {}
    if ALNS_SOLS.exists():
        for e in json.loads(ALNS_SOLS.read_text(encoding='utf-8')):
            sols[int(e['seed'])] = e
    if ALNS_SEEDS.exists():
        with open(ALNS_SEEDS, encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                e = sols.get(int(r['seed']))
                m = e['metrics'] if e else {k: float(r[k]) for k in METRICS}
                cands.append(dict(src=f'M1 ALNS（compare/q2_alns，{float(r["time_s"]):g} s）', cfg='M1',
                                  seed=int(r['seed']), budget=f'{float(r["time_s"]):g} s 墙钟', pen=float(m['pen']),
                                  F1=float(m['F1']), F2=float(m['F2']), Cmax=float(m['Cmax']), N=int(m['N']),
                                  E=float(m['E']), sol=e['sol'] if e else None))
    for r in (st.get('base') or {}).get('runs', []):
        m = r['metrics']
        cands.append(dict(src=f'灵敏度基线（本实验，{_budget(r)}）', cfg='base', seed=r['seed'], budget=_budget(r),
                          pen=m['pen'], F1=m['F1'], F2=m['F2'], Cmax=m['Cmax'], N=m['N'], E=m['E'], sol=r['sol']))
    return cands


def cross_candidates(recs) -> list:
    """跨配置复用：各灵敏度配置的解（可行架次 + 优先序列）放到基线参数下用同一解码器重新解码；
    只保留全部架次在基线参数下可行、无缺箱且 pen = 0 的。"""
    from q2.core import decode
    P.apply(P.base_config())
    out = []
    try:
        for r in sorted(recs, key=lambda r: (r['cfg'], r['seed'])):
            if r['cfg'] == 'base':
                continue
            m = decode(seqs_from_sol(r['sol'])).metrics
            if m.ninf or m.missing or m.pen > 1e-9:
                continue
            out.append(dict(src=f'跨配置复用（{r["cfg"]} 的解按基线参数重新解码）', cfg=r['cfg'], seed=r['seed'],
                            budget=_budget(r), pen=m.pen, F1=m.F1, F2=m.F2, Cmax=m.Cmax, N=m.N, E=m.E, sol=r['sol']))
    finally:
        P.restore()
    return out


def _nondom(c, cands):
    return c['pen'] <= 1e-9 and not any(
        o['pen'] <= 1e-9 and o['F1'] <= c['F1'] + 1e-9 and o['F2'] <= c['F2'] and o['Cmax'] <= c['Cmax']
        and (o['F2'] < c['F2'] or o['Cmax'] < c['Cmax']) for o in cands if o is not c)


def write_delta_subpool(out_dir: Path, st, recs):
    for old in ('delta_tradeoff.csv', 'delta_candidates.csv', 'delta_selected.json'):     # 旧文件名（已改为子池示例）
        (out_dir / old).unlink(missing_ok=True)
    basec = delta_candidates(st)
    if not basec:
        return []
    cross = cross_candidates(recs)
    sets = [('基础子池：M1 10 种子 + 本实验基线 3 种子', basec), ('扩展子池：再加跨配置复用解', basec + cross)]
    sel_rows, sel_json, chosen = [], [], {}
    for name, cands in sets:
        cmin = min(c['Cmax'] for c in cands if c['pen'] <= 1e-9)
        for d in DELTAS:
            c, f2s, n1, cms, n2 = tol_layers(cands, d, get=lambda x: x)
            chosen.setdefault(id(c), []).append(f'{name[:2]}{100 * d:g}%')
            sel_rows.append([SUBPOOL_NOTE, name, f'{100 * d:g}', c['src'], c['cfg'], c['seed'], c['budget'],
                             _r(c['F2'], 3), _r(c['Cmax'], 1), c['N'], _r(c['E'], 4), _r(f2s, 3), _r((1 + d) * f2s, 3),
                             n1, _r(cms, 1), _r((1 + d) * cms, 1), n2, len(cands),
                             _r(100 * (c['F2'] / f2s - 1), 2), _r(c['Cmax'] - cmin, 1)])
            if c['sol'] is not None:
                sel_json.append(dict(set=name, delta=d, src=c['src'], cfg=c['cfg'], seed=c['seed'], budget=c['budget'],
                                     metrics={k: c[k] for k in METRICS}, sol=c['sol']))
    _csv(out_dir / 'delta_subpool_tradeoff.csv',
         ['口径说明', '候选集', 'δ_%', '选中方案来源', '来源配置', '种子', '计算预算', 'F2_s', 'Cmax_s', 'N', 'E_kWh',
          '子池F2*_s', 'F2上限(1+δ)F2*_s', 'F2层保留数', 'Cmax*_s（F2层内）', 'Cmax上限(1+δ)Cmax*_s', 'Cmax层保留数',
          '候选总数', 'F2相对子池F2*退化%', 'Cmax高出子池最小Cmax_s'], sel_rows)
    (out_dir / 'delta_subpool_selected.json').write_text(json.dumps(sel_json, ensure_ascii=False), encoding='utf-8')
    rows = []
    for c in basec + cross:
        in_base = any(c is x for x in basec)
        rows.append([SUBPOOL_NOTE, ('基础子池' if in_base else '扩展子池'), c['src'], c['cfg'], c['seed'], c['budget'],
                     _r(c['pen'], 1), _r(c['F1'], 3), _r(c['F2'], 3), _r(c['Cmax'], 1), c['N'], _r(c['E'], 4),
                     int(in_base and _nondom(c, basec)), int(_nondom(c, basec + cross)), ' '.join(chosen.get(id(c), []))])
    _csv(out_dir / 'delta_subpool_candidates.csv',
         ['口径说明', '候选集', '来源', '来源配置', '种子', '计算预算', 'pen', 'F1', 'F2_s', 'Cmax_s', 'N', 'E_kWh',
          'F2-Cmax非支配_基础子池', 'F2-Cmax非支配_扩展子池', '被选中的δ'], rows)
    return sel_rows


# ------------------------------------------------------------------ 主汇总
def write_all(out_dir: Path, recs=None, verbose=True) -> dict:
    out_dir = Path(out_dir)
    recs = load_runs(out_dir) if recs is None else recs
    if not recs:
        raise SystemExit(f'{out_dir / "runs.jsonl"} 中没有成功的运行记录')
    cfgs = cfg_table()
    st = stats_by_cfg(recs)
    order = [c for c in cfgs if c in st]
    base = st.get('base')
    lbc = lb_by_config()

    # ---------------------------------------------------------------- 单调包络（附到 st[cid]['env']）
    env, n_dec, viol = envelope(recs, cfgs)
    if viol:
        raise AssertionError('单调性检验不通过：' + '；'.join(viol[:10]))
    for cid, e in env.items():
        b = e['best']
        st[cid]['env'] = dict(F2=b['F2'], Cmax=b['Cmax'], N=b['N'], E=b['E'], pen=b['pen'], F1=b['F1'],
                              src=b['src'], seed=b['seed'])
    rows, sel = [], []
    for cid in order:
        grp, obj, val = _meta(cfgs[cid])
        e, a = env[cid], st[cid]
        b = e['best']
        rows.append([grp, obj, val, cid, _r(a['d0']['F2'], 3), _r(b['F2'], 3), _r(b['F2'] - a['d0']['F2'], 3),
                     b['src'], b['seed'], _r(b['F2_src'], 3), _r(b['Cmax'], 1), b['N'], _r(b['E'], 4), e['n'], e['n_other'],
                     ' '.join(s for s in e['srcs'] if s != cid)])
        if b['src'] != cid:
            sel.append(dict(cfg=cid, src=b['src'], seed=b['seed'], metrics={k: b[k] for k in METRICS}, sol=b['sol']))
    _csv(out_dir / 'envelope.csv',
         ['组别', '对象', '参数值', '配置', '本配置3种子最好F2_δ0_s', 'F2_包络_s', '包络相对本配置改进_s', '包络解来源配置',
          '来源种子', '来源配置下原F2_s', 'Cmax_包络_s', 'N_包络', 'E_包络_kWh', '候选数', '其中来自其他配置',
          '提供候选的其他配置（资源不多于本配置）'], rows)
    (out_dir / 'envelope_selected.json').write_text(json.dumps(sel, ensure_ascii=False), encoding='utf-8')

    nz = noise_stats(st) if base else None
    band = nz['base_sd'] if nz else 0.0
    if nz:
        _csv(out_dir / 'noise.csv', ['指标', '值', '说明'], [
            ['基线3种子F2_s', ' / '.join(f'{x:.3f}' for x in nz['base_f2']), '种子 1、2、3'],
            ['基线F2极差_s', _r(nz['base_range'], 2), ''],
            ['基线F2标准差_s（噪声带）', _r(nz['base_sd'], 2), '样本标准差；marginal.csv 中 |ΔF2_包络| 小于它标"不显著"'],
            ['全部配置合并组内标准差_s', _r(nz['pooled_sd'], 2), f'29 个配置 × 3 种子，自由度 {nz["df"]}；参考'],
            ['各配置3种子F2极差中位数_s', _r(nz['med_range'], 2), '参考'],
            ['单调包络重解码次数', n_dec, '每次都检验了"资源更多→F2、Cmax 不增"，违例 0'],
            ['口径', CAVEAT, '写进图注']])

    # ---------------------------------------------------------------- runs.csv
    rows = []
    for cid in order:
        grp, obj, val = _meta(cfgs[cid])
        for r in st[cid]['runs']:
            m = r['metrics']
            rows.append([grp, obj, val, cid, r['seed'], _r(m['pen'], 1), _r(m['F1'], 3), _r(m['F2'], 3), _r(m['Cmax'], 1),
                         m['N'], _r(m['E'], 4), *[r['n_type'][g] for g in TYPES], m['nviol'], r['n_late'],
                         _r(r['stops'] / m['N'], 3), int(r is st[cid]['rec']), int(r is st[cid]['rec0']),
                         r['iters'], r.get('iters_max', ''), int(r['iters'] < (r.get('iters_max') or 0)),
                         r.get('n_eval', ''), r['time'], r.get('cpu', ''), r.get('wall', ''),
                         r.get('cpu_job', ''), _r(r['init']['F2'], 3), _r(r['init']['Cmax'], 1), r['init']['N']])
    _csv(out_dir / 'runs.csv',
         ['组别', '对象', '参数值', '配置', '种子', 'pen_硬时限违约s', 'F1', 'F2_s', 'Cmax_s', 'N', 'E_kWh', 'N_A', 'N_B', 'N_C',
          '硬时限违约箱数', '延迟箱数', '平均每架次站数', '是否代表解δ1%', '是否F2最优δ0', '迭代数', '迭代预算',
          '触及墙钟上限', '解码评价次数', 'ALNS墙钟_s', 'ALNS_CPU_s', '作业墙钟_s', '作业CPU_s', '初始解F2_s',
          '初始解Cmax_s', '初始解N'], rows)

    # ---------------------------------------------------------------- summary.csv（按序列展开）
    groups = [g for g in P.GROUPS if any(cfgs[c]['group'] == g for c in order)]
    ser = [s for s in P.series(groups) if any(cid in st for _, cid in s['points'])]

    def rel(x, y):
        return _r(100.0 * (x - y) / y, 2) if (base and y) else None

    def srow(grp_cn, obj, v, cid):
        a = st[cid]
        d1, d0, m, en = a['d1'], a['d0'], a['med'], a['env']
        b1, b0, bm, be = (base['d1'], base['d0'], base['med'], base['env']) if base else ({}, {}, {}, {})
        return [grp_cn, obj, v, int(cid == 'base'), cid, a['n'], a['n_feas'],
                _r(en['F2'], 3), _r(en['Cmax'], 1), en['N'], _r(en['E'], 4), f'{en["src"]}/s{en["seed"]}',
                d1['seed'], _r(d1['pen'], 1), _r(d1['F1'], 3), _r(d1['F2'], 3), _r(d1['Cmax'], 1), d1['N'], _r(d1['E'], 4),
                d1['N_A'], d1['N_B'], d1['N_C'], d1['n_late'],
                d0['seed'], _r(d0['pen'], 1), _r(d0['F1'], 3), _r(d0['F2'], 3), _r(d0['Cmax'], 1), d0['N'], _r(d0['E'], 4),
                _r(m['pen'], 1), _r(m['F1'], 3), _r(m['F2'], 3), _r(m['Cmax'], 1), m['N'], _r(m['E'], 4),
                _r(a['F2_min'], 3), _r(a['F2_max'], 3), _r(a['C_min'], 1), _r(a['C_max'], 1),
                rel(en['F2'], be.get('F2')), rel(d0['F2'], b0.get('F2')), rel(d1['F2'], b1.get('F2')),
                rel(m['F2'], bm.get('F2')), rel(d1['Cmax'], b1.get('Cmax')), rel(m['Cmax'], bm.get('Cmax')),
                rel(d1['E'], b1.get('E')), _r(lbc.get(cid), 2), _r(en['F2'] / lbc[cid], 3) if cid in lbc else None,
                int(a['iters']), int(a['n_eval']), _r(a['cpu'], 1)]

    rows = []
    for s in ser:
        for v, cid in s['points']:
            if cid in st:
                rows.append(srow(s['group_cn'], 'A/B/C' if s['obj'] == 'ABC' else s['obj'], v, cid))
    asym = [c for c in P.COMBOS if c in st]
    if asym:
        if base:
            rows.append(srow(P.GROUPS['asym'][0], '基线', 'A6/B4/C4 组电池，A4/B2/C2 架', 'base'))
        for cid in asym:
            rows.append(srow(P.GROUPS['asym'][0], P.COMBOS[cid][0], P.COMBOS[cid][1], cid))
    _csv(out_dir / 'summary.csv',
         ['组别', '对象', '参数值', '是否基线', '配置', '种子数', '无违约种子数',
          'F2_包络_s', 'Cmax_包络_s', 'N_包络', 'E_包络_kWh', '包络解来源',
          '代表解种子_δ1%', 'pen_δ1', 'F1_δ1', 'F2_δ1_s', 'Cmax_δ1_s', 'N_δ1', 'E_δ1_kWh', 'N_A_δ1', 'N_B_δ1', 'N_C_δ1',
          '延迟箱数_δ1', 'F2最优种子_δ0', 'pen_δ0', 'F1_δ0', 'F2_δ0_s', 'Cmax_δ0_s', 'N_δ0', 'E_δ0_kWh',
          'pen_中位', 'F1_中位', 'F2_中位_s', 'Cmax_中位_s', 'N_中位', 'E_中位_kWh',
          'F2_种子最小_s', 'F2_种子最大_s', 'Cmax_种子最小_s', 'Cmax_种子最大_s',
          'F2_包络_相对基线包络%', 'F2_δ0_相对基线%', 'F2_δ1_相对基线%', 'F2_中位_相对基线%', 'Cmax_δ1_相对基线%',
          'Cmax_中位_相对基线%', 'E_δ1_相对基线%', '时间槽下界_本配置_s', 'F2_包络/时间槽下界',
          '迭代数_中位', '解码评价次数_中位', 'ALNS_CPU_s_中位'], rows)

    # ---------------------------------------------------------------- marginal.csv（资源边际价值）
    rows, marg = [], []
    for s in ser:
        if s['group'] not in ('bat', 'uav'):
            continue
        unit = '组电池' if s['group'] == 'bat' else '架无人机'
        res = f"{s['obj']} 型{'电池' if s['group'] == 'bat' else '无人机'}"
        pts = [(v, cid) for v, cid in s['points'] if cid in st]
        for (v1, c1), (v2, c2) in zip(pts, pts[1:]):
            if v2 != v1 + 1:
                continue
            pos = ('基线→基线+1' if v1 == s['base_value'] else '基线−1→基线' if v2 == s['base_value'] else '')
            a1, a2 = st[c1], st[c2]
            d = dict(res=res, obj=s['obj'], group=s['group'], v1=v1, v2=v2, pos=pos)
            for k in ('F2', 'Cmax', 'E', 'N', 'pen', 'F1'):
                for w in ('env', 'd0', 'd1', 'med'):
                    d[f'{k}_{w}'] = a2[w][k] - a1[w][k]
            d['sig'] = '显著' if abs(d['F2_env']) >= band else '不显著'
            marg.append(d)
            rows.append([res, s['obj'], unit, v1, v2, pos, _r(d['F2_env'], 2), d['sig'], _r(band, 1),
                         _r(d['Cmax_env'], 1), d['N_env'], _r(d['E_env'], 4),
                         _r(d['F2_d0'], 2), _r(d['F2_d1'], 2), _r(d['F2_med'], 2),
                         _r(d['Cmax_d0'], 1), _r(d['Cmax_d1'], 1), _r(d['Cmax_med'], 1),
                         _r(d['E_d0'], 4), _r(d['E_d1'], 4), _r(d['E_med'], 4),
                         d['N_d1'], _r(d['pen_d1'], 1), _r(d['F1_d1'], 2),
                         _r(100 * d['F2_env'] / base['env']['F2'], 2) if base else None,
                         _r(100 * d['F2_med'] / base['med']['F2'], 2) if base else None])
    _csv(out_dir / 'marginal.csv',
         ['资源', '机型', '单位', '从', '到', '位置', 'ΔF2_包络_s', '显著性（|ΔF2_包络| 对比噪声带）', '噪声带_基线F2标准差_s',
          'ΔCmax_包络解_s', 'ΔN_包络解', 'ΔE_包络解_kWh', 'ΔF2_δ0_s', 'ΔF2_δ1_s', 'ΔF2_中位_s',
          'ΔCmax_δ0_s', 'ΔCmax_δ1_s', 'ΔCmax_中位_s', 'ΔE_δ0_kWh', 'ΔE_δ1_kWh', 'ΔE_中位_kWh',
          'ΔN_δ1', 'Δpen_δ1_s', 'ΔF1_δ1', 'ΔF2_包络_占基线%', 'ΔF2_中位_占基线%'], rows)

    # ---------------------------------------------------------------- elasticity.csv（充电时间、ρ）
    rows, elas = [], []
    ks = [(k, w) for k in ('F2', 'Cmax', 'E', 'N') for w in ('env', 'd0', 'd1', 'med')]
    for s in ser:
        if s['group'] not in ('chg', 'rho'):
            continue
        pts = [(float(v), st[cid]) for v, cid in s['points'] if cid in st]
        for (x1, a1), (x2, a2) in zip(pts, pts[1:]):
            row = [s['group_cn'], f'{x1:g}→{x2:g}', '弧弹性（中点公式）']
            for k, w in ks:
                y1, y2 = a1[w][k], a2[w][k]
                row.append(_r(((y2 - y1) / ((y1 + y2) / 2)) / ((x2 - x1) / ((x1 + x2) / 2)), 3) if y1 + y2 else None)
            rows.append(row)
        x0 = float(s['base_value'])
        lo = [p for p in pts if p[0] < x0 - 1e-12]
        hi = [p for p in pts if p[0] > x0 + 1e-12]
        c0 = [p for p in pts if abs(p[0] - x0) < 1e-12]
        if lo and hi and c0:
            (xl, al), (xh, ah), (_, a0) = lo[-1], hi[0], c0[0]
            row = [s['group_cn'], f'{xl:g}↔{xh:g}（基线 {x0:g}）', '基线处中心弹性']
            e_c = {}
            for k, w in ks:
                e_c[(k, w)] = ((ah[w][k] - al[w][k]) / a0[w][k]) / ((xh - xl) / x0)
                row.append(_r(e_c[(k, w)], 3))
            rows.append(row)
            elas.append(dict(group=s['group'], e=e_c))
    wn = {'env': '包络', 'd0': 'δ0', 'd1': 'δ1', 'med': '中位'}
    _csv(out_dir / 'elasticity.csv', ['参数', '区间', '类型'] + [f'{k}_{wn[w]}' for k, w in ks], rows)

    # ---------------------------------------------------------------- asymptote.csv（资源渐近线与下界）
    if base:
        rows = []
        fbe, fbm = base['env']['F2'], base['med']['F2']
        for cid in ['base'] + [c for c in P.COMBOS if c in st] + [c for c in ('uav_A5', 'uav_B3', 'uav_C3') if c in st]:
            c, a = cfgs[cid], st[cid]
            name = '基线' if cid == 'base' else P.COMBOS[cid][0] if cid in P.COMBOS else f'{c["obj"]} 型无人机 +1（单机型）'
            en = a['env']
            row = [cid, name, '/'.join(f'{g}{c["bat"][g]}' for g in TYPES), '/'.join(f'{g}{c["uav"][g]}' for g in TYPES),
                   _r(en['F2'], 3), _r(a['d0']['F2'], 3), _r(a['med']['F2'], 3), _r(en['Cmax'], 1), en['N'], _r(en['E'], 4),
                   f'{en["src"]}/s{en["seed"]}', _r(en['F2'] - fbe, 2), _r(a['med']['F2'] - fbm, 2)]
            lbs = LB_SLOT[1]
            row += [_r(en['F2'] - LB[0][1], 1), _r(100 * (fbe - en['F2']) / (fbe - LB[0][1]), 1),
                    _r(en['F2'] - lbs, 1), _r(100 * (fbe - en['F2']) / (fbe - lbs), 1),
                    _r(lbc.get(cid), 2), _r(en['F2'] - lbc[cid], 1) if cid in lbc else None,
                    _r(en['F2'] / lbc[cid], 3) if cid in lbc else None, int(a['iters']), int(a['n_eval']), '']
            rows.append(row)
        pad = [''] * 10
        for tag, (name, lb, src) in (('LB_画线', LB[0]), ('LB_画线', LB_SLOT)):
            rows.append([tag, name, '', '', lb, '', '', '', '', '', '', _r(lb - fbe, 2), *pad, src])
        name, lb, src = LB_POOL
        rows.append(['LB_不画', name, '', '', lb, '', '', '', '', '', '', '', *pad, src])
        _csv(out_dir / 'asymptote.csv',
             ['配置', '说明', '电池组数', '无人机架数', 'F2_包络_s', 'F2_δ0_s', 'F2_中位_s', 'Cmax_包络解_s', 'N_包络解',
              'E_包络解_kWh', '包络解来源', 'ΔF2_包络_相对基线_s', 'ΔF2_中位_相对基线_s',
              'F2_包络−资源松弛下界1000.5_s', '基线至1000.5的缺口闭合%', 'F2_包络−时间槽下界1631.8_s',
              '基线至1631.8的缺口闭合%', '时间槽下界_本配置_s（60 s 对偶界）', 'F2_包络−本配置时间槽下界_s',
              'F2_包络/本配置时间槽下界', '迭代数_中位', '解码评价次数_中位', '备注/来源'], rows)

    # ---------------------------------------------------------------- binding.csv（资源约束诊断）
    rows = []
    mp_ = MAIN_DIR / 'solution.json'
    if mp_.exists():                                  # 正式主方案（03_结果/q2，只读）在基线参数下的诊断
        from sens_worker import binding
        P.restore()
        mj = json.loads(mp_.read_text(encoding='utf-8'))
        bd = binding(seqs_from_sol(mj['sol'] if 'sol' in mj else mj))
        src = (mj.get('meta') or {}).get('方案来源', '')
        for g in TYPES:
            x = bd[g]
            rows.append(['基线', f'主方案（03_结果/q2，{src}）', '-', 'main', '主方案', '-', g, x['n'], x['n_bat'],
                         x['n_uav'], x['n'] - x['n_bat'] - x['n_uav'], x['wait_bat'], x['wait_uav']])
    for kind in ('包络解', '代表解δ1'):
        for cid in order:
            grp, obj, val = _meta(cfgs[cid])
            if kind == '包络解':
                bd, src = env[cid]['binding'], f'{env[cid]["best"]["src"]}/s{env[cid]["best"]["seed"]}'
            else:
                bd, src = st[cid]['rec']['binding'], f'{cid}/s{st[cid]["d1"]["seed"]}'
            for g in TYPES:
                x = bd[g]
                rows.append([grp, obj, val, cid, kind, src, g, x['n'], x['n_bat'], x['n_uav'],
                             x['n'] - x['n_bat'] - x['n_uav'], x['wait_bat'], x['wait_uav']])
    _csv(out_dir / 'binding.csv',
         ['组别', '对象', '参数值', '配置', '解', '解来源（配置/种子）', '机型', '架次数', '电池约束架次', '无人机约束架次',
          '无等待架次', '电池等待合计_s', '无人机等待合计_s'], rows)

    dsel = write_delta_subpool(out_dir, st, recs)
    if verbose:
        print(f'汇总完成：{len(recs)} 次运行、{len(st)} 个配置；单调包络重解码 {n_dec} 次、单调性违例 0；'
              f'噪声带（基线 F2 标准差）{band:.1f} s → {out_dir}', flush=True)
    return dict(stats=st, marginal=marg, elasticity=elas, cfgs=cfgs, delta=dsel, env=env, noise=nz)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(P.RESULT_DIR))
    write_all(Path(ap.parse_args().out))
