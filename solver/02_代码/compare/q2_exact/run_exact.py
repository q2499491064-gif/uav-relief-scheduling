# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""子实例精确求解对照的驱动：按线程预算调度全部任务，汇总出表，最后写结束标记 _done.json。

任务：
  alns   每个实例 × 种子 1–10，各 1 线程（全规模算例的 10 个种子排在最后）
  exact  每个子实例 1 个，4 线程（CP-SAT），等该实例 10 个 ALNS 种子都完成后才开始
  known  全规模资源不限算例的已知最优解，1 线程
调度：同时占用的线程数 ≤ --slots（默认 16，加驱动本身 ≤ 17）；可用内存 < --mem-min GB 时不再启动新任务。
已就绪的 exact 任务优先；排不下时先等线程空出，不插入 ALNS 任务。
停机规则（运行前冻结）：任何实例触发"ALNS 优于已证最优 0.1 s 以上"，即停止启动新任务，等在跑的任务结束后停机，
_done.json 的状态记为"疑似错误停机"，待查明原因。
断点续跑：结果文件已存在且状态为 ok 的任务跳过（--fresh 则全部重跑）。

用法：python run_exact.py [--slots 16] [--mem-min 2.0] [--fresh] [--only-summary] [--dry]
输出：03_结果/compare/q2_exact/ 下 runs/<实例>/*.json、*.log，per_instance.csv，tier_table.csv，summary.json，
      run_log.txt，_done.json
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_v] = '1'
import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_exact import CP_BUDGET, CP_WORKERS, HERE, OUT, PLAN, SEEDS, avail_gb, load_instances, run_dir  # noqa: E402

WORKER = HERE / 'worker.py'
DONE = OUT / '_done.json'
LOG = OUT / 'run_log.txt'
TOL = 1e-6                                                        # 与 worker.py 的判定容差相同


def log(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def jread(p):
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return None


class Task:
    def __init__(self, kind, inst, seed=None, slots=1, prio=0, deps=(), timeout=600):
        self.kind, self.inst, self.seed, self.slots, self.prio = kind, inst, seed, slots, prio
        self.deps, self.timeout = list(deps), timeout
        self.name = f"{kind}:{inst['id']}" + (f':s{seed:02d}' if seed else '')
        self.out = run_dir(inst['id']) / (f'alns_s{seed:02d}.json' if kind == 'alns' else f'{kind}.json')
        self.logf = self.out.with_suffix('.log')
        self.state = 'wait'                   # wait / run / ok / fail / skip
        self.proc = None
        self.t0 = None

    def argv(self):
        a = [sys.executable, str(WORKER), self.kind, self.inst['id']]
        return a + [str(self.seed)] if self.seed else a


def build_tasks(insts):
    tasks = []
    for x in insts:
        if x['id'] == 'FULL-INF':
            al = [Task('alns', x, s, 1, prio=0, timeout=x['t_alns'] + 600) for s in SEEDS]
            tasks += al + [Task('known', x, None, 1, prio=5, deps=al, timeout=900)]
        else:
            al = [Task('alns', x, s, 1, prio=10 * x['tier'], timeout=x['t_alns'] + 300) for s in SEEDS]
            tasks += al + [Task('exact', x, None, CP_WORKERS, prio=100 + x['tier'], deps=al, timeout=CP_BUDGET + 2400)]
    return tasks


def run(tasks, slots, mem_min):
    for t in tasks:
        r = jread(t.out)
        if r and r.get('status') == 'ok':
            t.state = 'ok'
    todo = [t for t in tasks if t.state == 'wait']
    log(f'任务 {len(tasks)} 个，已完成跳过 {len(tasks) - len(todo)} 个；线程预算 {slots}，可用内存下限 {mem_min} GB')
    stop = False
    last_mem_note = 0.0
    while True:
        running = [t for t in tasks if t.state == 'run']
        for t in running:
            rc = t.proc.poll()
            if rc is None and time.time() - t.t0 > t.timeout:
                t.proc.kill()
                t.proc.wait()
                rc = -9
                log(f'超时强停 {t.name}（{t.timeout:.0f} s）')
            if rc is None:
                continue
            r = jread(t.out)
            t.state = 'ok' if (rc == 0 and r and r.get('status') == 'ok') else 'fail'
            dt = time.time() - t.t0
            if t.state == 'ok' and t.kind in ('exact', 'known'):
                cp = r.get('CP-SAT', {})
                al = r.get('ALNS对照', {})
                log(f"完成 {t.name}（{dt:.0f} s）：证毕={cp.get('证毕', '—')} F2*={cp.get('F2_模型', r.get('已知最优', {}).get('F2'))} "
                    f"ALNS 命中 {al.get('命中种子数')}/10 错误={r.get('错误')}")
                if al.get('疑似优于已证最优'):
                    stop = True
                    log(f'!!! {t.name} 触发方案第 6 节（ALNS 优于已证最优 0.1 s 以上）：停止启动新任务')
            else:
                log(f"{'完成' if t.state == 'ok' else '失败'} {t.name}（{dt:.0f} s，返回码 {rc}）"
                    + ('' if t.state == 'ok' else f"：{(r or {}).get('error', '无结果文件')}"))
        for t in tasks:                                       # 依赖失败的任务不再运行
            if t.state == 'wait' and any(d.state in ('fail', 'skip') for d in t.deps):
                t.state = 'skip'
                log(f'跳过 {t.name}（依赖任务失败）')
        running = [t for t in tasks if t.state == 'run']
        waiting = [t for t in tasks if t.state == 'wait']
        if not running and (not waiting or stop):
            break
        if not stop:
            used = sum(t.slots for t in running)
            ready = sorted([t for t in waiting if all(d.state == 'ok' for d in t.deps)], key=lambda t: -t.prio)
            for t in ready:
                if used + t.slots > slots and used > 0:
                    break                                     # 排不下就等，不让低优先级任务插队
                gb = avail_gb()
                if gb < mem_min:
                    if time.time() - last_mem_note > 300:
                        log(f'可用内存 {gb:.2f} GB < {mem_min} GB，暂不启动新任务（在跑 {len(running)} 个）')
                        last_mem_note = time.time()
                    break
                t.out.parent.mkdir(parents=True, exist_ok=True)
                t.proc = subprocess.Popen(t.argv(), cwd=str(HERE), stdout=open(t.logf, 'w', encoding='utf-8'),
                                          stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING='utf-8'))
                t.state, t.t0 = 'run', time.time()
                used += t.slots
                running.append(t)
                if t.kind != 'alns':
                    log(f'启动 {t.name}（占 {t.slots} 线程；在用 {used}/{slots}；可用内存 {gb:.1f} GB）')
        time.sleep(1.0)
    return stop


# ============================================================================ 汇总
def summarize(insts):
    rows, detail = [], []
    for x in insts:
        if x['id'] == 'FULL-INF':
            continue
        r = jread(run_dir(x['id']) / 'exact.json')
        if not r or r.get('status') != 'ok':
            rows.append(dict(实例=x['id'], 档=x['tier'], 箱数=x['n'], 机队=x['fleet'], 状态='未完成'))
            continue
        cp, al, lb = r['CP-SAT'], r['ALNS对照'], r['下界']

        def rd(x, k):
            return '' if x is None else round(x, k)
        # 未证毕时报告上下界：下界取 CP-SAT 的界与 (2-17)、(2-18) 中最大者，三者对子实例都成立。
        # CP-SAT 的界是模型值（0.1 s 网格、偏移向上取整），对真实 F2 须减 0.1 s 才是下界
        cpb = cp['F2下界'] - 0.1 if cp['F2下界'] is not None else None
        lbs = [(v, s) for v, s in ((cpb, 'CP-SAT'), (lb['LB_2_18'], '(2-18)'), (lb['LB_2_17'], '(2-17)')) if v is not None]
        blb, blb_src = max(lbs, key=lambda z: z[0]) if lbs else (None, '')
        # 已知最好解：ALNS 各种子与 CP-SAT 解（真实值重算）中字典序 (F1, F2) 最小者
        rc = r['复核']['原开始时刻']
        cands = [(s_['F1'], s_['F2']) for s_ in al['逐种子'] if not s_.get('pen')] + ([(rc['F1'], rc['F2'])] if not rc.get('pen') else [])
        bk = min(cands, key=lambda z: (round(z[0], 6), z[1])) if cands else None
        # 未证毕时逐种子对照已知最好解（不用"命中"：命中是对 CP-SAT 所得解的模型值判的）
        ok_s = [s_ for s_ in al['逐种子'] if not s_.get('pen')]
        reach = sum(round(s_['F1'], 6) <= round(bk[0], 6) and s_['F2'] <= bk[1] + TOL for s_ in ok_s) if bk else 0
        ab = min(ok_s, key=lambda s_: (round(s_['F1'], 6), s_['F2'])) if ok_s else None
        ab_gap = (100 * (ab['F2'] - bk[1]) / bk[1] if ab and bk and round(ab['F1'], 6) == round(bk[0], 6) else None)
        sg = [100 * (s_['F2'] - bk[1]) / bk[1] for s_ in ok_s if bk and round(s_['F1'], 6) == round(bk[0], 6)]
        sg_max = max(sg) if sg and len(sg) == len(al['逐种子']) else None   # 有种子 F1 更差或被罚时不给单一百分比
        rows.append(dict(
            实例=x['id'], 档=x['tier'], 服务区='、'.join(x['sites']), 箱数=x['n'], 机队=x['fleet'], 状态='完成',
            列数=r['枚举']['列数'], 证毕=int(cp['证毕']), CP_SAT用时_s=cp['用时_s'],
            F1阶段=cp['阶段'][0]['状态'], F2阶段=cp['阶段'][1]['状态'],
            最优F1=round(cp['F1_模型'], 3), 最优F2_模型=round(cp['F2_模型'], 3),
            最优解架次数=r['复核']['原开始时刻']['N'], 最优解Cmax=round(r['复核']['原开始时刻']['Cmax'], 1),
            F2下端=round(cp['F2_模型'] - 0.1, 3) if cp['证毕'] else '',
            F2界=round(cp['F2下界'], 3) if cp['F2下界'] is not None else '',
            ALNS_F2最好=round(al['F2最好'], 3), ALNS_F2中位=round(al['F2中位'], 3), ALNS_F2最差=round(al['F2最差'], 3),
            命中种子数=al['命中种子数'], F1更差种子数=al['F1更差种子数'],
            最大F2相对差距_pct=round(100 * al['最大F2相对差距'], 3),
            首次达到最优_s_中位=al['首次达到最优_s_中位'], LB_2_17=rd(lb['LB_2_17'], 3), LB_2_18=rd(lb['LB_2_18'], 3),
            最优比2_18=rd(r['比值']['最优_比_2_18'], 4), 最优比2_17=rd(r['比值']['最优_比_2_17'], 4),
            最好下界=rd(blb, 3), 最好下界来源=blb_src,
            未证时ALNS对界差距_pct=(rd(100 * (al['F2最好'] - blb) / blb, 3) if not cp['证毕'] and blb else ''),
            未证时已知最好F2=(rd(bk[1], 3) if not cp['证毕'] and bk else ''),
            未证时最好解比下界=(rd(bk[1] / blb, 4) if not cp['证毕'] and bk and blb else ''),
            未证时达到已知最好种子数=(reach if not cp['证毕'] else ''),
            未证时ALNS最好比已知最好高_pct=(rd(ab_gap, 4) if not cp['证毕'] else ''),
            未证时种子比已知最好最大高_pct=(rd(sg_max, 4) if not cp['证毕'] else ''),
            完全性缺失=len(r['完全性核对']['缺失']), 子集DP=('适用' if r.get('子集DP', {}).get('适用') else '仅F2参考'),
            错误='；'.join(r['错误'])))
        detail.append(r)
    with open(OUT / 'per_instance.csv', 'w', newline='', encoding='utf-8-sig') as f:
        keys = list(dict.fromkeys(k for rw in rows for k in rw))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # 按档 × 机队汇总（论文小表的数据）
    tab = []
    done = [rw for rw in rows if rw.get('状态') == '完成']
    for t in (1, 2, 3, None):
        for fam in ('主族', '电池共享族', None):
            sel = [rw for rw in done if (t is None or rw['档'] == t) and (fam is None or rw['机队'] == fam)]
            if not sel or (t is None and fam is not None):
                continue
            pv = [rw for rw in sel if rw['证毕']]
            ns = [rw['箱数'] for rw in sel]
            tab.append(dict(档='全部' if t is None else t, 箱数=f'{min(ns)}–{max(ns)}', 机队='全部' if fam is None else fam,
                            实例数=len(sel), 证毕数=len(pv),
                            种子命中=f"{sum(rw['命中种子数'] for rw in pv)}/{10 * len(pv)}",
                            最好种子命中实例=f"{sum(rw['命中种子数'] > 0 for rw in pv)}/{len(pv)}",
                            全部种子命中实例=f"{sum(rw['命中种子数'] == 10 for rw in pv)}/{len(pv)}",
                            最大F2相对差距_pct=max((rw['最大F2相对差距_pct'] for rw in pv), default=''),
                            最优比2_18_最小=min((rw['最优比2_18'] for rw in pv if rw['最优比2_18'] != ''), default=''),
                            最优比2_18_最大=max((rw['最优比2_18'] for rw in pv if rw['最优比2_18'] != ''), default=''),
                            未证实例ALNS对界最大差距_pct=max((rw['未证时ALNS对界差距_pct'] for rw in sel
                                                     if not rw['证毕'] and rw['未证时ALNS对界差距_pct'] != ''), default=''),
                            # 证不完的例子单列：只报"已知最好解 / 最好下界"与下界来源，不进命中率
                            未证数=len(sel) - len(pv),
                            未证_最好解比下界_最小=min((rw['未证时最好解比下界'] for rw in sel if not rw['证毕'] and rw['未证时最好解比下界'] != ''), default=''),
                            未证_最好解比下界_最大=max((rw['未证时最好解比下界'] for rw in sel if not rw['证毕'] and rw['未证时最好解比下界'] != ''), default=''),
                            未证_下界来源='、'.join(f'{k}×{v}' for k, v in Counter(rw['最好下界来源'] for rw in sel if not rw['证毕']).most_common()),
                            未证_ALNS达到已知最好实例=f"{sum(rw['未证时达到已知最好种子数'] > 0 for rw in sel if not rw['证毕'])}/{len(sel) - len(pv)}",
                            未证_种子达到已知最好=f"{sum(rw['未证时达到已知最好种子数'] for rw in sel if not rw['证毕'])}/{10 * (len(sel) - len(pv))}",
                            列数_最大=max(rw['列数'] for rw in sel)))
    with open(OUT / 'tier_table.csv', 'w', newline='', encoding='utf-8-sig') as f:
        if tab:
            w = csv.DictWriter(f, fieldnames=list(tab[0]))
            w.writeheader()
            w.writerows(tab)
    full = jread(run_dir('FULL-INF') / 'known.json')
    fs = None
    if full and full.get('status') == 'ok':
        a = full['ALNS对照']
        fs = dict(已知最优F2=full['已知最优']['F2'], LB_2_17=full['LB_2_17'], 命中种子数=a['命中种子数'],
                  F2最好=a['F2最好'], F2中位=a['F2中位'], F2最差=a['F2最差'], 最大F2相对差距=a['最大F2相对差距'],
                  首次达到最优_s_中位=a['首次达到最优_s_中位'], 错误=full['错误'])
    errs = [f"{rw['实例']}：{rw['错误']}" for rw in done if rw.get('错误')]
    summ = dict(方案=str(PLAN.relative_to(PLAN.parents[1])), 子实例数=len(rows), 完成=len(done),
                证毕=sum(rw['证毕'] for rw in done), 按档=tab, 全规模资源不限=fs, 错误=errs,
                疑似优于已证最优=[rw['实例'] for rw, d in zip(done, detail) if d['ALNS对照']['疑似优于已证最优']])
    (OUT / 'summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding='utf-8')
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--slots', type=int, default=16)
    ap.add_argument('--mem-min', type=float, default=2.0)
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--only-summary', action='store_true')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    insts = load_instances()
    if a.only_summary:
        print(json.dumps(summarize(insts), ensure_ascii=False, indent=1))
        return
    tasks = build_tasks(insts)
    if a.dry:
        for t in sorted(tasks, key=lambda t: -t.prio):
            print(t.name, t.slots, t.prio, len(t.deps), ' '.join(t.argv()[1:]))
        return
    if DONE.exists():
        DONE.unlink()
    if a.fresh:
        for t in tasks:
            if t.out.exists():
                t.out.unlink()
    t0 = time.time()
    status = '异常'
    stop = False
    summ = {}
    try:
        log(f'子实例精确对照开跑：{len(insts)} 个实例（含全规模算例），线程预算 {a.slots}')
        stop = run(tasks, a.slots, a.mem_min)
        summ = summarize(insts)
        bad = [t.name for t in tasks if t.state in ('fail', 'skip', 'wait')]
        status = '疑似错误停机' if stop else ('完成' if not bad and not summ.get('错误') else '完成但有失败或错误')
        log(f"结束：{status}；失败/跳过/未跑 {len(bad)} 个 {bad[:10]}；子实例证毕 {summ.get('证毕')}/{summ.get('子实例数')}")
    except Exception as e:
        log(f'驱动异常：{e!r}')
        raise
    finally:
        DONE.write_text(json.dumps(dict(状态=status, 结束时刻=time.strftime('%Y-%m-%d %H:%M:%S'),
                                        用时_min=round((time.time() - t0) / 60, 1), 疑似错误停机=stop,
                                        摘要=summ.get('按档')), ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
