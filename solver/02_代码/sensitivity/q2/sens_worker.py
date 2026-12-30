# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 灵敏度分析：单个（配置, 种子）作业，在独立子进程中运行（run.py 用 max_tasks_per_child=1，每个作业一个新进程）。

流程：打补丁（sens_patch.apply：复原 → 替换参数 → 清缓存 → 自检）→ construct() 重新构造初始解 →
ALNS(Objective('lex'), seed).run(...) → 返回指标、各机型架次数、最优解与资源约束诊断。
写法参照 q2/batch.py 的 _job（该文件只读、未改动）。
"""
from __future__ import annotations

import time
import traceback

import sens_patch as P

from common import scenario as sc
from q2.core import TYPES, ceil01, decode, decode_type

ORDER = ('F1', 'F2', 'Cmax', 'N', 'E')


def binding(seqs) -> dict:
    """按 q2.core.decode_type 的同一规则重放列表调度（只读），统计每个架次的开工时刻由哪类资源决定：
    电池约束：最早充满的电池晚于最早空闲的无人机（多 1 组电池，该架次最多可提前 t_b − t_u 开工）；
    无人机约束：最早空闲的无人机晚于最早充满的电池（多 1 架无人机，最多可提前 t_u − t_b）。
    两者相等（含 t = 0 的首批架次）不计入任何一类。"""
    out = {}
    for g in TYPES:
        T = sc.TYPES[g]
        uf = [0.0] * len(T.uavs)
        br = [0.0] * len(T.bats)
        nb = nu = 0
        wb = wu = 0.0
        starts = []
        for p in seqs[g]:
            iu = min(range(len(uf)), key=uf.__getitem__)
            ib = min(range(len(br)), key=br.__getitem__)
            tu, tb = uf[iu], br[ib]
            if tb > tu + 1e-9:
                nb += 1
                wb += tb - tu
            elif tu > tb + 1e-9:
                nu += 1
                wu += tu - tb
            S = ceil01(tu if tu > tb else tb)
            R = S + p.dur
            uf[iu] = R
            br[ib] = R + p.chg
            starts.append(S)
        ref = [s for s, _, _ in decode_type(g, seqs[g]).starts]
        assert len(ref) == len(starts) and all(abs(a - b) < 1e-9 for a, b in zip(starts, ref)), '重放与解码不一致'
        out[g] = dict(n=len(seqs[g]), n_bat=nb, n_uav=nu, wait_bat=round(wb, 1), wait_uav=round(wu, 1))
    return out


def _mdict(m) -> dict:
    return dict(pen=m.pen, F1=m.F1, F2=m.F2, Cmax=m.Cmax, N=m.N, E=m.E, nviol=m.nviol, ninf=m.ninf,
                missing=m.missing)


class _CountingDecode:
    """解码评价计数：包装 ALNS 实例的可替换钩子 self.decode_type（q2/alns.py 预留，行为不变）。
    一次计数 = 对一个机型的架次序列做一次列表调度解码（ALNS 的全部评价都经由该钩子）。"""

    def __init__(self, fn):
        self.fn = fn
        self.n = 0

    def __call__(self, *args, **kw):
        self.n += 1
        return self.fn(*args, **kw)


def job(args) -> dict:
    cfg, seed, tlim, T0, iters = args
    rec = dict(cfg=cfg['id'], seed=seed, tlim=tlim, T0=T0, iters_max=iters, status='ok')
    t_wall, c_wall = time.time(), time.process_time()
    try:
        rec['patch'] = P.apply(cfg)
        from q2.alns import ALNS
        from q2.construct import construct
        from q2.objective import Objective
        t0 = time.time()
        seqs = construct()                              # 每个配置都在补丁环境下重新构造初始解
        rec['t_construct'] = round(time.time() - t0, 2)
        rec['init'] = _mdict(decode(seqs).metrics)
        a = ALNS(Objective(mode='lex', order=ORDER, name='sens'), seed=seed)
        cnt = _CountingDecode(a.decode_type)
        a.decode_type = cnt
        c0 = time.process_time()
        best = a.run(seqs, iters=iters, time_limit=tlim, T0=T0, verbose=False)
        cpu = time.process_time() - c0
        m = best.metrics
        sch = decode(best.seqs)
        assert abs(sch.metrics.F2 - m.F2) < 1e-6 and abs(sch.metrics.Cmax - m.Cmax) < 1e-6
        rec.update(
            iters=a.iters_done, time=round(a.elapsed, 1), cpu=round(cpu, 1), n_eval=cnt.n,
            levels=list(best.levels), metrics=_mdict(m),
            n_type={g: len(best.seqs[g]) for g in TYPES},
            E_type={g: round(sum(p.E for p in best.seqs[g]), 6) for g in TYPES},
            stops=sum(len(p.route) for g in TYPES for p in best.seqs[g]),
            n_late=sum(1 for b, C in sch.deliver.items() if C > sc.BOXES[b].due + 1e-6),
            binding=binding(best.seqs),
            sol={g: [[p.g, list(p.route), {s: list(v) for s, v in p.loads.items()}] for p in best.seqs[g]]
                 for g in TYPES})
    except Exception as e:                              # 单个作业失败不影响其他作业
        rec.update(status='error', error=repr(e), trace=traceback.format_exc())
    rec['wall'] = round(time.time() - t_wall, 1)            # 作业墙钟（含补丁、构造、ALNS、诊断）
    rec['cpu_job'] = round(time.process_time() - c_wall, 1)
    return rec
