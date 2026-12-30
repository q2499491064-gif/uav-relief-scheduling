# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""衰落余量附查：只按最好链路、不计分集的期望中断是否偏保守。

fade_margin.py 的口径（A）：每秒只看最优余量 M，中断概率 Q(M/σ)。它有两处简化，方向相反：
  - 不计分集（直连与各在服务中继任一可用即不断）→ 高估中断；
  - 中继路径只衰落一次（取两跳余量的较小者）而不是两跳各自衰落 → 低估中断。
这里在同一逐秒轨迹上另算三种口径，看两者合起来的方向（各链路、各跳的衰落彼此独立，各秒独立）：
  B 只按最好链路，但中继两跳各自衰落；
  C 选择分集：直连与全部在服务中继任一可用即不断，中继两跳各自衰落；
  D 选择分集，每条中继路径只衰落一次。
数据与 fade_margin.py 相同：runpy 重跑 02_代码/sensitivity/q3/link_margin.py（问题三冻结方案，输出写临时目录）。

用法：python diversity_check.py
输出：03_结果/sensitivity/fade_margin/diversity_check.json
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_v] = '1'
import contextlib
import io
import json
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / '02_代码' / 'sensitivity' / 'q3' / 'link_margin.py'
Q3 = ROOT / '03_结果' / 'q3'
OUT = ROOT / '03_结果' / 'sensitivity' / 'fade_margin'
SIGMAS = (4.0, 8.0)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        argv0 = sys.argv
        sys.argv = [str(SCRIPT), str(Q3), tmp]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                g = runpy.run_path(str(SCRIPT), run_name='__main__')
        finally:
            sys.argv = argv0
    loss, L0 = g['loss'], g['LOBS0']
    best0, who0, n = g['best0'], g['who0'], g['n']
    md = g['L_TG'] - loss(g['Dd'], g['bd'], L0)                    # 直连余量
    hops = []                                                      # 每架中继：(在服务掩码, 接入余量, 回传余量)
    for rl, (m, Da, ba) in zip(g['relays'], g['acc']):
        ma = np.full(n, -np.inf)
        ma[m] = g['L_TR'] - loss(Da[m], ba[m], L0)
        hops.append((m, ma, float(g['L_RG'] - loss(rl['Db'], rl['bb'], L0))))
    # 与 link_margin 的最优余量逐秒一致
    chk = md.copy()
    for m, ma, mb in hops:
        chk = np.where(m, np.maximum(chk, np.minimum(ma, mb)), chk)
    assert np.array_equal(chk, best0)
    nlink = 1 + sum(m.astype(int) for m, _, _ in hops)             # 每秒可选链路数（直连 + 在服务中继）
    relay = g['state'] == '中继'                                    # 中继保障的时段（直连不可用、由中继保障的秒）
    out = dict(数据=dict(方案='问题三冻结方案（03_结果/q3）', 逐秒采样点=int(n),
                       有两条及以上可选链路的秒数=int((nlink >= 2).sum()), 中继保障的秒数=int(relay.sum()),
                       说明='各链路、各跳、各秒的阴影衰落彼此独立，N(0, σ²)（dB）'), sigma={})
    for s in SIGMAS:
        q = lambda x: norm.sf(x / s)                               # 单跳中断概率 Q(M/σ)；M = -inf 时为 1
        pA = q(best0)
        pB = q(md).copy()
        pC = q(md).copy()
        pD = q(md).copy()
        for k, (m, ma, mb) in enumerate(hops):
            path2 = 1 - (1 - q(ma)) * (1 - q(mb))                  # 两跳各自衰落
            path1 = q(np.minimum(ma, mb))                          # 路径只衰落一次
            pB = np.where(who0 == k, path2, pB)
            pC = np.where(m, pC * path2, pC)
            pD = np.where(m, pD * path1, pD)
        rec = {}
        for key, p in (('A_最好链路_单次衰落（fade_margin 口径）', pA), ('B_最好链路_两跳各自衰落', pB),
                       ('C_选择分集_两跳各自衰落', pC), ('D_选择分集_单次衰落', pD)):
            rec[key] = dict(期望中断秒数=round(float(p.sum()), 1), 期望中断占比=round(float(p.mean()), 4),
                            期望中断占比_百分数一位=f'{100 * p.mean():.1f}',
                            其中中继保障时段=round(float(p[relay].sum()), 1),
                            中继保障时段所占份额=round(float(p[relay].sum() / p.sum()), 4))
        out['sigma'][f'{s:g}'] = rec
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'diversity_check.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
