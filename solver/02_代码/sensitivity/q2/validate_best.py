# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 灵敏度分析：在与求解相同的补丁环境下，用独立校验器（validate/check_all.py 的 check_q2 → check_transport
+ check_metrics）校验全部运行的最优解（每个配置 × 每个种子）。
输出 validate/<配置>/s<种子>/（sorties、deliveries、battery_usage、metrics.json、校验报告.md）与 validation.csv；
validation.csv 标出各配置的代表解（逐层容差，δ = 1%）与 F2 最优解（δ = 0）。
另加一项独立复核：校验器条目文字固定写"返航 SOC ≥ 20%"，实际判定用的是补丁后的 ρ，这里直接比较最低返航 SOC 与 ρ。

对照试验（默认开启）：把若干"放宽型"补丁配置的代表解放到原参数环境下重校验，应当检出违例，
以此证明补丁确实作用到了校验器所用的数据上（补丁环境下的"通过"不是在原参数下碰巧通过）。
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):      # 数值库单线程
    os.environ.setdefault(_v, "1")

import csv  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import sens_patch as P  # noqa: E402
from analyze import DELTA_MAIN, load_runs, seqs_from_sol as _seqs, tol_lex  # noqa: E402

from q2.core import decode  # noqa: E402
from q2.output import write_transport  # noqa: E402
from validate.check_all import check_q2  # noqa: E402

# 需重点说明的代表性配置（每组最极端、最可能出问题的配置）
REPRESENTATIVE = ('bat_A4', 'bat_B2', 'bat_C2', 'uav_B1', 'uav_C1', 'chg_1.50', 'rho_0.30', 'bat_inf', 'uav_all+1')
CONTROLS = ('chg_0.50', 'bat_A8', 'uav_A5', 'rho_0.15', 'uav_all+1')   # 放宽型补丁：原参数下应检出违例


def _check_foreign(out_dir: Path, entries, sub, kind, title, verbose=True) -> list:
    """把其他来源的解在指定配置的补丁环境下重新解码、写结果表并校验（δ 子池示例选解、单调包络解共用）。
    entries: [{cfg_env: 目标配置 id, tag: 目录名, src_desc: 说明, sol, metrics}]"""
    rows = []
    cfgs = {c['id']: c for c in P.build_configs(list(P.GROUPS))}
    for e in entries:
        c = cfgs[e['cfg_env']]
        desc = P.apply(c)
        sch = decode(_seqs(e['sol']))
        m = sch.metrics
        same = (abs(m.F2 - e['metrics']['F2']) < 1e-6 and abs(m.Cmax - e['metrics']['Cmax']) < 1e-6
                and m.N == e['metrics']['N'])
        d = out_dir / 'validate' / sub / e['tag']
        write_transport(sch, d, 'Q2-T', {'来源': e['src_desc'], '校验环境配置': e['cfg_env'], '补丁': desc})
        rep = check_q2(d, f'{title}：{e["src_desc"]}（{e["cfg_env"]} 的补丁环境：{desc}）')
        (d / '校验报告.md').write_text('# 校验报告\n\n' + rep.md(), encoding='utf-8')
        n_items, n_fail = len(rep.items), sum(1 for ok, _ in rep.items if not ok)
        soc_min = min(pl.sortie.soc for pl in sch.placed)
        soc_ok = soc_min >= c['rho'] - 1e-9
        errs = rep.errors + ([] if soc_ok else [f'最低返航 SOC {soc_min:.4f} < ρ={c["rho"]}'])
        rows.append(dict(cfg=f'{e["cfg_env"]}←{e["tag"]}', seed=e.get('seed', ''), is_rep='', is_d0='', focus=0,
                         kind=kind, items=n_items + 1, fail=n_fail + (not soc_ok), same=same, rho=c['rho'],
                         soc_min=round(100 * soc_min, 2), uavs=','.join(sorted({pl.uav for pl in sch.placed})),
                         bats=','.join(sorted({pl.bat for pl in sch.placed})), errors=' | '.join(errs)[:2000],
                         desc=e['src_desc']))
        if verbose:
            print(f'[{kind[:6]}] {e["cfg_env"]:10s} ← {e["tag"]:22s} {n_items - n_fail}/{n_items} 项通过  '
                  f'SOC≥ρ：{soc_ok}  指标复现={same}', flush=True)
    P.restore()
    return rows


def validate_delta(out_dir: Path, verbose=True) -> list:
    """δ 子池示例选出的方案（含跨配置复用解），在基线参数环境下重新解码并校验。"""
    p = out_dir / 'delta_subpool_selected.json'
    if not p.exists():
        return []
    ents, seen = [], set()
    for e in json.loads(p.read_text(encoding='utf-8')):
        key = (e['cfg'], e['seed'])
        if key in seen:
            continue
        seen.add(key)
        ents.append(dict(cfg_env='base', tag=f'{e["cfg"]}_s{e["seed"]}', seed=e['seed'], src_desc=e['src'],
                         sol=e['sol'], metrics=e['metrics']))
    return _check_foreign(out_dir, ents, 'delta_subpool', 'δ 子池示例选解：基线参数环境', 'Q2 δ 子池示例选出的方案', verbose)


def validate_envelope(out_dir: Path, verbose=True) -> list:
    """单调包络解中来自其他（资源更少 / 约束更紧）配置的解，在目标配置的补丁环境下重新解码并校验。"""
    p = out_dir / 'envelope_selected.json'
    if not p.exists():
        return []
    ents = [dict(cfg_env=e['cfg'], tag=f'{e["src"]}_s{e["seed"]}', seed=e['seed'],
                 src_desc=f'单调包络：{e["src"]} 种子 {e["seed"]} 的解', sol=e['sol'], metrics=e['metrics'])
            for e in json.loads(p.read_text(encoding='utf-8'))]
    return _check_foreign(out_dir, ents, 'envelope', '包络解：目标配置补丁环境', 'Q2 单调包络解', verbose)


def validate(out_dir: Path, which=None, control=True, verbose=True) -> list:
    out_dir = Path(out_dir)
    recs = load_runs(out_dir)
    cfgs = {c['id']: c for c in P.build_configs(list(P.GROUPS))}
    by = {}
    for r in recs:
        by.setdefault(r['cfg'], []).append(r)
    ids = [c for c in cfgs if c in by and (which is None or c in which)]
    rows, rep_dir = [], {}
    for cid in ids:
        rs = sorted(by[cid], key=lambda r: r['seed'])
        r1, r0 = tol_lex(rs, DELTA_MAIN), tol_lex(rs, 0.0)
        desc = P.apply(cfgs[cid])                              # 同一配置的各种子共用一个补丁环境
        rho = cfgs[cid]['rho']
        for r in rs:
            sch = decode(_seqs(r['sol']))
            m = sch.metrics
            same = (abs(m.F2 - r['metrics']['F2']) < 1e-6 and abs(m.Cmax - r['metrics']['Cmax']) < 1e-6
                    and m.N == r['metrics']['N'] and abs(m.E - r['metrics']['E']) < 1e-9)
            d = out_dir / 'validate' / cid / f's{r["seed"]}'
            write_transport(sch, d, 'Q2-T', {'灵敏度配置': cid, '补丁': desc, '种子': r['seed'], '迭代预算': r.get('iters_max'), '墙钟上限_s': r['tlim'],
                                             '代表解_δ1%': r is r1, 'F2最优_δ0': r is r0})
            rep = check_q2(d, f'Q2 灵敏度配置 {cid} 种子 {r["seed"]}（补丁环境：{desc}）')
            (d / '校验报告.md').write_text('# 校验报告\n\n' + rep.md(), encoding='utf-8')
            n_items, n_fail = len(rep.items), sum(1 for ok, _ in rep.items if not ok)
            soc_min = min(pl.sortie.soc for pl in sch.placed)
            soc_ok = soc_min >= rho - 1e-9
            errs = rep.errors + ([] if soc_ok else [f'最低返航 SOC {soc_min:.4f} < ρ={rho}'])
            rows.append(dict(cfg=cid, seed=r['seed'], is_rep=int(r is r1), is_d0=int(r is r0),
                             focus=int(cid in REPRESENTATIVE), kind='补丁环境', items=n_items + 1,
                             fail=n_fail + (not soc_ok), same=same, rho=rho, soc_min=round(100 * soc_min, 2),
                             uavs=','.join(sorted({pl.uav for pl in sch.placed})),
                             bats=','.join(sorted({pl.bat for pl in sch.placed})),
                             errors=' | '.join(errs)[:2000], desc=desc))
            if r is r1:
                rep_dir[cid] = d
            if verbose:
                print(f'[校验] {cid:10s} s{r["seed"]}{"*" if r is r1 else " "} {n_items - n_fail}/{n_items} 项通过  '
                      f'最低返航SOC {100 * soc_min:.2f}% ≥ ρ={rho:g}：{soc_ok}  指标复现={same}  '
                      f'{"" if rep.ok else rep.errors[:2]}', flush=True)
    P.restore()
    if control:
        for cid in CONTROLS:
            d = rep_dir.get(cid)
            if d is None:
                continue
            P.restore()                                          # 原参数环境
            rep = check_q2(d, f'Q2 对照：{cid} 的代表解放在原参数环境下校验（应检出违例）')
            (d / '对照校验_原参数.md').write_text('# 对照校验（原参数环境）\n\n' + rep.md(), encoding='utf-8')
            n_items, n_fail = len(rep.items), sum(1 for ok, _ in rep.items if not ok)
            failed = [t for ok, t in rep.items if not ok]
            rows.append(dict(cfg=cid, seed=d.name[1:], is_rep=1, is_d0='', focus=int(cid in REPRESENTATIVE),
                             kind='对照：原参数环境', items=n_items, fail=n_fail, same='', rho=0.2, soc_min='', uavs='',
                             bats='', errors=' | '.join(failed)[:2000], desc='原参数（未打补丁）'))
            if verbose:
                print(f'[对照] {cid:10s} 原参数环境下 {n_fail}/{n_items} 项不通过（预期 > 0）：{failed[:3]}', flush=True)
    P.restore()
    if which is None:
        rows += validate_envelope(out_dir, verbose)
        rows += validate_delta(out_dir, verbose)
    P.restore()
    with open(out_dir / 'validation.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['配置', '种子', '是否代表解δ1%', '是否F2最优δ0', '代表性配置', '校验环境', '校验项数', '不通过项数',
                    '与求解指标一致', 'ρ', '最低返航SOC%', '使用的无人机', '使用的电池', '不通过明细', '补丁说明'])
        for r in rows:
            w.writerow([r['cfg'], r['seed'], r['is_rep'], r['is_d0'], r['focus'], r['kind'], r['items'], r['fail'],
                        r['same'], r['rho'], r['soc_min'], r['uavs'], r['bats'], r['errors'], r['desc']])
    return rows


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(P.RESULT_DIR))
    ap.add_argument('--only', default='', help='逗号分隔的配置 id；缺省校验全部')
    ap.add_argument('--no-control', action='store_true')
    a = ap.parse_args()
    validate(Path(a.out), [x for x in a.only.split(',') if x] or None, control=not a.no_control)
