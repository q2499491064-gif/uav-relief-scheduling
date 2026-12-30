# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 参数灵敏度与资源瓶颈分析：一键运行（求解 → 汇总 → 补丁环境下校验）。

    cd 02_代码\\sensitivity\\q2
    python run.py --groups all --seeds 3                        # 全量：29 个配置 × 3 种子 × 15000 次迭代（约 120 s/次）
    python run.py --groups rho --only rho_0.30 --seeds 1 --iters 3750 --out <目录>   # 小实验（约 30 s）
    python run.py --analyze-only                                # 只由 runs.jsonl 重新汇总与校验

预算：每次运行固定 15000 次 ALNS 迭代（--iters；本机实测约合 120 s），--time 为墙钟安全上限（缺省 900 s，正常不会触及）。
原因：测试机上同时运行其他任务，负载波动很大，按 120 s 墙钟限时试跑时同为 120 s 的运行迭代数在 9.6k–22.7k（中位 14.9k） 之间（差 2.4 倍），
差距与要测的效应同量级；跨算法比较协议规定"机器负载不同时，以评价次数作为公平预算的依据"。固定迭代数时 ALNS 的温度按
迭代进度下降（frac = it/iters），同一种子的结果与机器负载无关、可逐位复现（已验证两个独立进程结果与评价次数完全相同）。
如需按墙钟限时，可用 --iters 1000000000 --time 120。

组别（--groups，逗号分隔）：bat 电池库存、uav 无人机数量、chg 充电时间缩放、rho 返航安全余量、
asym 资源渐近线（全机型电池各 +2、电池不限 99 组、全机型无人机各 +1），all 为全部；
基线配置只跑一次，各组共用。种子为 1..--seeds；目标为字典序 罚→F1→F2→Cmax→N→E（与 M1 ALNS 相同，T0 = 0.3）；
各配置的代表解按逐层容差字典序（F2、Cmax 两层各 δ = 1%，再按 N→E）从各种子中选出，
同时保留 δ = 0（纯字典序）的结果。
每个作业在独立的新子进程中运行（spawn，max_tasks_per_child=1）：子进程内打补丁、清缓存、construct() 重新构造初始解、
运行 ALNS，互不干扰。进程数 ≤ 4；每次提交作业前用 PowerShell 查询 FreePhysicalMemory：
低于 1.5 GB 时并行度降到 2，低于 1.0 GB 时降到 1，低于 0.6 GB 时暂停提交、等待内存释放。
结果逐条追加到 runs.jsonl，中断后重新运行同一命令即可从断点继续（--fresh 则重跑）。
每次运行记录墙钟时间、CPU 时间（time.process_time）、迭代次数与解码评价次数。
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):      # 数值库单线程（须在一切 import 之前）
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import ctypes  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from pathlib import Path  # noqa: E402

import sens_patch as P  # noqa: E402
import sens_worker  # noqa: E402

MAX_PROCS = 4
MEM_LOW_MB = 1500.0          # 低于此值：并行度降到 2
MEM_ONE_MB = 1000.0          # 低于此值：并行度降到 1（单个作业进程约 250 MB）
MEM_WAIT_MB = 600.0          # 低于此值：暂停提交新作业，等待内存释放


def free_mb() -> float:
    """空闲物理内存 MB（PowerShell Get-CimInstance Win32_OperatingSystem 的 FreePhysicalMemory）。"""
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command',
                            '(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory'],
                           capture_output=True, text=True, timeout=60)
        return int(r.stdout.strip().splitlines()[-1]) / 1024.0
    except Exception:                                   # 退而求其次：GlobalMemoryStatusEx
        class MS(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return ms.ullAvailPhys / 1024.0 ** 2


class Log:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, msg: str):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'
        print(line, flush=True)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def run_jobs(jobs, out_dir: Path, procs: int, log: Log):
    """动态提交：每次提交前检查空闲内存决定允许的并行度；完成一个写一条 runs.jsonl。"""
    runs_path = out_dir / 'runs.jsonl'
    pending = list(jobs)
    running = {}
    t0 = time.time()
    n_done = 0
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=procs, mp_context=ctx, max_tasks_per_child=1) as ex:
        while pending or running:
            waited = 0
            while pending:
                f = free_mb()
                cap = (procs if f >= MEM_LOW_MB else min(2, procs) if f >= MEM_ONE_MB else 1 if f >= MEM_WAIT_MB
                       else 0)
                if cap == 0 and not running:
                    if waited < 10:                     # 无作业在跑且内存很紧：等待，最多 10 次后单进程硬跑
                        log(f'空闲内存 {f:.0f} MB < {MEM_WAIT_MB:.0f} MB，等待 60 s')
                        time.sleep(60)
                        waited += 1
                        continue
                    cap = 1
                if len(running) >= cap:
                    if cap < procs:
                        log(f'空闲内存 {f:.0f} MB，并行度限制为 {cap}')
                    break
                cfg, seed = pending[0][0], pending[0][1]
                fut = ex.submit(sens_worker.job, pending.pop(0))
                running[fut] = (cfg['id'], seed)
                log(f'提交 {cfg["id"]} seed={seed}（空闲内存 {f:.0f} MB，运行中 {len(running)}，待提交 {len(pending)}）')
            if not running:
                continue
            done, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for fut in done:
                cid, seed = running.pop(fut)
                try:
                    rec = fut.result()
                except Exception as e:                  # 子进程崩溃
                    rec = dict(cfg=cid, seed=seed, status='error', error=repr(e))
                with open(runs_path, 'a', encoding='utf-8') as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
                n_done += 1
                if rec.get('status') == 'ok':
                    m = rec['metrics']
                    log(f'完成 {cid} seed={seed}：pen={m["pen"]:.0f} F1={m["F1"]:.0f} F2={m["F2"]:.1f} '
                        f'Cmax={m["Cmax"]:.1f} N={m["N"]} E={m["E"]:.3f} 迭代={rec["iters"]} 评价={rec["n_eval"]} '
                        f'CPU={rec["cpu"]:.0f}s（{n_done}/{n_done + len(running) + len(pending)}，'
                        f'已用 {time.time() - t0:.0f} s）')
                else:
                    log(f'失败 {cid} seed={seed}：{rec.get("error")}')


def main(argv=None):
    ap = argparse.ArgumentParser(description='Q2 参数灵敏度与资源瓶颈分析')
    ap.add_argument('--groups', default='all', help='bat,uav,chg,rho,asym 或 all')
    ap.add_argument('--seeds', type=int, default=3, help='种子 1..n')
    ap.add_argument('--time', type=float, default=900.0, help='每次 ALNS 墙钟安全上限 s（固定迭代预算时不应触及）')
    ap.add_argument('--procs', type=int, default=MAX_PROCS, help=f'进程数（≤ {MAX_PROCS}）')
    ap.add_argument('--T0', type=float, default=0.3, help='ALNS 初始温度（与 M1 对比实验相同）')
    ap.add_argument('--iters', type=int, default=15000, help='每次运行的 ALNS 迭代预算（缺省 15000，约合本机 120 s）')
    ap.add_argument('--only', default='', help='只跑这些配置 id（逗号分隔），如 base,rho_0.30')
    ap.add_argument('--out', default=str(P.RESULT_DIR))
    ap.add_argument('--fresh', action='store_true', help='忽略已有 runs.jsonl，全部重跑（旧文件改名备份）')
    ap.add_argument('--analyze-only', action='store_true')
    ap.add_argument('--no-validate', action='store_true')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / 'run_log.txt')
    procs = max(1, min(a.procs, MAX_PROCS))

    if not a.analyze_only:
        groups = P.parse_groups(a.groups)
        cfgs = P.build_configs(groups)
        if a.only:
            only = {x.strip() for x in a.only.split(',') if x.strip()}
            cfgs = [c for c in cfgs if c['id'] in only]
        seeds = list(range(1, a.seeds + 1))
        runs_path = out / 'runs.jsonl'
        if a.fresh and runs_path.exists():
            runs_path.rename(out / f'runs_{time.strftime("%m%d_%H%M%S")}.jsonl.bak')
        done = set()
        if runs_path.exists():
            for line in runs_path.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get('status') == 'ok':
                        done.add((r['cfg'], r['seed'], r['tlim'], r['T0'], r.get('iters_max')))
        jobs = [(c, s, a.time, a.T0, a.iters) for c in cfgs for s in seeds
                if (c['id'], s, a.time, a.T0, a.iters) not in done]
        log(f'组别 {groups}；配置 {len(cfgs)} 个 × 种子 {seeds} × 迭代预算 {a.iters}（墙钟上限 {a.time:g} s）；'
            f'待运行 {len(jobs)} 个作业（已完成 {len(cfgs) * len(seeds) - len(jobs)} 个）；进程 ≤ {procs}；T0={a.T0}')
        if jobs:
            run_jobs(jobs, out, procs, log)

    import analyze
    analyze.write_all(out)
    if not a.no_validate:
        import validate_best
        rows = validate_best.validate(out)
        main_rows = [r for r in rows if r['kind'] == '补丁环境']
        bad = [f'{r["cfg"]}/s{r["seed"]}' for r in main_rows if r['fail'] or not r['same']]
        ctrl = [r for r in rows if r['kind'].startswith('对照')]
        dl = [r for r in rows if r['kind'].startswith('δ')]
        ev = [r for r in rows if r['kind'].startswith('包络')]
        log(f'补丁环境校验：{len(main_rows) - len(bad)}/{len(main_rows)} 个解（{len({r["cfg"] for r in main_rows})} 个配置 × '
            f'各种子）全部通过' + (f'；未通过：{bad}' if bad else '')
            + f'；对照（原参数环境）检出违例 {sum(1 for r in ctrl if r["fail"])}/{len(ctrl)}'
            + f'；包络解（目标配置补丁环境）通过 {sum(1 for r in ev if not r["fail"] and r["same"])}/{len(ev)}'
            + f'；δ 子池示例选解（基线参数）通过 {sum(1 for r in dl if not r["fail"] and r["same"])}/{len(dl)}')
    log('结束')


if __name__ == '__main__':
    sys.exit(main())
