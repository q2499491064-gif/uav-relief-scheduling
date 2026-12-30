# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q3 求解入口：站址集 + 中继计划模板 + 通信感知 ALNS。

    python -m q3.run_q3 test          # 单进程短跑自检
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import scenario as sc  # noqa: E402
from common.relay import eval_relay  # noqa: E402

from q2.construct import construct  # noqa: E402
from q2.core import ceil01  # noqa: E402
from q2.objective import Objective  # noqa: E402

from q3.commprof import Station, StationSet  # noqa: E402
from q3.joint import Q3Problem, RelayPlan, RelaySortie, make_alns, relay_totals  # noqa: E402

STATIONS = {
    'W': Station('W', 109.20444, 23.04500, 270.0),     # 离地 250 → 270 m，消除 T012 擦山脊的微缝隙（通信精细复核）
    'E': Station('E', 109.27889, 23.03056, 300.0),
    'N1': Station('N1', 109.24444, 23.06389, 200.0),
    'Np': Station('Np', 109.19111, 23.06722, 200.0),
}


def plan_P1(ss, T1, st_W=0, st_E=1, st_N=2):
    """P1：R01 全程 W；R02 先 E（服务到 T1），返航周转后去 N。"""
    E = ss.st[st_E]
    evE = eval_relay(E.lon, E.lat, E.agl, 0.0, T1)
    s2 = ceil01(evE.ret + sc.RELAY.turn)          # 中继开始时刻一律取 0.1 s 网格（导出精确）
    return RelayPlan([RelaySortie('R01', st_W, 0.0), RelaySortie('R02', st_E, 0.0, T1), RelaySortie('R02', st_N, s2)])


def finalize(prob, best, out_dir, extra=None):
    """解码 → 压缩中继窗 → 用压缩后的计划重新解码（开始时刻不变）→ 输出并返回指标。"""
    from q3.output_q3 import write_q3
    from q3.postproc import best_compress
    prob = Q3Problem(prob.ss, prob.plan)            # 精确解码（不用联合 Cmax 代理）
    sch = prob.decode(best.seqs)
    plan2 = best_compress(prob, sch, max(pl.R for pl in sch.placed))
    prob2 = Q3Problem(prob.ss, plan2)
    sch2 = prob2.decode(best.seqs)
    assert [round(p.S, 3) for p in sch.placed] == [round(p.S, 3) for p in sch2.placed], '压缩后开始时刻变化'
    assert sch2.pen < 1e-6, sch2.pen
    return write_q3(prob2, plan2, sch2, out_dir, extra), prob2, sch2


def test(T1=4500.0, tlim=60, seed=1):
    ss = StationSet([STATIONS['W'], STATIONS['E'], STATIONS['N1']])
    plan = plan_P1(ss, T1)
    prob = Q3Problem(ss, plan)
    print('中继窗：', {ss.names[j]: [(round(a), round(b)) for a, b in w] for j, w in prob.windows.items()}, prob.relay_bad)
    obj = Objective(mode='lex', order=('F1', 'F2', 'Cmax', 'N', 'E'), name='q3')
    a = make_alns(prob, obj, seed)
    seqs = construct()
    t0 = time.time()
    best = a.run(seqs, iters=10 ** 9, time_limit=tlim, T0=0.3, verbose=False)
    m = best.metrics
    Er, Rr, Nr, bad = relay_totals(plan, ss)
    print(f'T1={T1} it={a.iters_done} {time.time() - t0:.0f}s pen={m.pen:.0f} F1={m.F1:.0f} F2={m.F2:.1f} '
          f'Cmax_T={m.Cmax:.0f} N={m.N} E_T={m.E:.3f} | 中继 E={Er:.3f} 返回={Rr:.0f} 架次={Nr}')
    from common import paths
    mm, prob2, sch2 = finalize(prob, best, paths.RESULTS / 'q3' / 'test', {'方法': '通信感知 ALNS（自检）'})
    print({k: mm[k] for k in ('F1_加权延迟', 'F2_加权平均送达时刻_s', 'Cmax_s', '运输Cmax_s', '中继最晚返回_s',
                              '总能耗_kWh', '中继能耗_kWh', '运输架次数', '中继架次数', '通信中断总时长_s', '保障者切换次数')})
    return prob, best


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'test'
    if what == 'test':
        test()
