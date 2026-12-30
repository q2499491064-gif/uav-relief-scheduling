# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""P1 结构级别不可行时的动态探索：对给定三站（缺省取 sites_m{m}.json 中 ESS 静态覆盖的回传余量最优三站），
遍历 6 种角色排列（W 全程 / E 前段至 T1 / N1 换站后）× 更宽的 T1 网格，用 robust_screen 做动态筛查
（各服务区单站架次按可行起飞集最早出发能否赶上硬时限；必要条件）。通过者再交给 robust_q3 做 ALNS 实测。

    python robust_explore.py <m> [--T1 1000 1250 ... 4500] [--tag X] [--triple 名:经,纬,离地 ×3]
输出 03_结果/sensitivity/q3/robust/sites/explore_m{m}{tag}.json
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robust_common as rc  # noqa: E402
import robust_screen as rs  # noqa: E402


def explore(m, triple, T1s, tag=''):
    names = list(triple)
    res = []
    for perm in itertools.permutations(names, 3):
        st = {'W': (perm[0],) + tuple(triple[perm[0]]), 'E': (perm[1],) + tuple(triple[perm[1]]),
              'N1': (perm[2],) + tuple(triple[perm[2]])}
        r = rs.screen(m, st, 'P1', T1s, verbose=False)
        ok = [t for t, v in r.get('T1', {}).items() if v['pass_']]
        worst = {t: v['bad_sites'] for t, v in r.get('T1', {}).items()}
        nbad = min((len(v) for v in worst.values()), default=99)
        res.append(dict(W=perm[0], E=perm[1], N1=perm[2], pass_T1=ok, min_bad_sites=nbad,
                        bad_by_T1=worst, reason=r.get('reason', '')))
        print(f'   W={perm[0]} E={perm[1]} N1={perm[2]}：' + (f'通过 T1={ok}' if ok else
                                                           f'不通过（最少 {nbad} 个服务区赶不上：'
                                                           f'{min(worst.values(), key=len) if worst else r.get("reason")}）'),
              flush=True)
    out = dict(m=m, triple={k: list(v) for k, v in triple.items()}, T1=list(T1s), results=res,
               any_pass=any(x['pass_T1'] for x in res))
    (rc.OUT / 'sites').mkdir(parents=True, exist_ok=True)
    (rc.OUT / 'sites' / f'explore_m{m:g}{tag}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                                encoding='utf-8')
    return out


def triple_from_sites(m, step=4, key='cover_ESS'):
    js = json.loads((rc.OUT / 'sites' / f'sites_m{m:g}_s{step}.json').read_text(encoding='utf-8'))
    sts = js[key]['stations']
    return {f'S{i + 1}': (s['lon'], s['lat'], s['agl']) for i, s in enumerate(sts)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('m', type=float)
    ap.add_argument('--T1', type=float, nargs='+', default=[1000.0 + 250.0 * i for i in range(15)])
    ap.add_argument('--tag', default='')
    ap.add_argument('--triple', nargs='*', default=None)
    ap.add_argument('--step', type=int, default=4)
    a = ap.parse_args()
    if a.triple:
        tri = {}
        for x in a.triple:
            k, v = x.split(':')
            tri[k] = tuple(float(u) for u in v.split(','))
    else:
        tri = triple_from_sites(a.m, a.step)
    print(f'[m={a.m}] 三站：{tri}', flush=True)
    rc.wait_mem(2500)
    o = explore(a.m, tri, a.T1, a.tag)
    print('any_pass =', o['any_pass'])
