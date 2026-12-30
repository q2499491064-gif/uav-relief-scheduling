# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""通信精细复核的修复工具：保持运输方案（solution.json 的架次序列）不变，只改某站离地高度，在余量 m 下重建并复核。

    python robust_rebuild.py <源目录名 如 m2> <新目录名> <m> [--agl W=270 E=285 ...] [--no-validate]
重建流程同 q3.rebuild：batch_q3.build(spec) → Q3Problem → run_q3.finalize（解码 + 中继窗压缩 + write_q3）。
若新站点使某些架次通信不可行，finalize 的断言会失败（此时换别的高度）。
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robust_common as rc  # noqa: E402
import robust_q3 as rq  # noqa: E402


def rebuild(src, dst, m, agl=None, validate=True):
    from q2.core import Sortie
    from q3.batch_q3 import build
    from q3.joint import Q3Problem
    from q3.run_q3 import finalize
    js = json.loads((rc.OUT / src / 'solution.json').read_text(encoding='utf-8'))
    st = {k: list(v) for k, v in js['stations'].items()}
    for k, h in (agl or {}).items():
        st[k][3] = float(h)
    st = {k: tuple(v) for k, v in st.items()}
    rc.set_margin(m)
    rc.selfcheck()
    rq.patch_stations(st)
    ss, plan = build(tuple(js['spec']))
    prob = Q3Problem(ss, plan)

    class _B:
        seqs = {g: [Sortie(p[0], tuple(p[1]), {s: tuple(v) for s, v in p[2].items()}) for p in lst]
                for g, lst in js['sol'].items()}
    bad = [p for g in _B.seqs for p in _B.seqs[g] if not prob.ok(p)]
    if bad:
        raise RuntimeError(f'{len(bad)} 个运输架次在新站点下航段不可保障：{[(p.g, p.route) for p in bad][:5]}')
    meta = dict(js.get('meta', {}))
    meta['站点'] = {k: list(v) for k, v in st.items()}
    meta['重建自'] = src
    out = rc.OUT / dst
    mm, prob2, sch2 = finalize(prob, _B(), out, meta)
    (out / 'solution.json').write_text(json.dumps({'spec': js['spec'], 'meta': meta, 'sol': js['sol'],
                                                   'stations': {k: list(v) for k, v in st.items()}}, ensure_ascii=False),
                                       encoding='utf-8')
    print(f'[{dst}] 重建：' + str({k: mm[k] for k in ('F2_加权平均送达时刻_s', 'Cmax_s', '总能耗_kWh', '中继能耗_kWh',
                                                     '运输架次数', '中继架次数', '通信中断总时长_s')}), flush=True)
    if validate:
        rq.validate(m, out)
    return mm


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('m', type=float)
    ap.add_argument('--agl', nargs='*', default=[])
    ap.add_argument('--no-validate', action='store_true')
    a = ap.parse_args()
    ag = dict(x.split('=') for x in a.agl)
    rebuild(a.src, a.dst, a.m, ag, not a.no_validate)
