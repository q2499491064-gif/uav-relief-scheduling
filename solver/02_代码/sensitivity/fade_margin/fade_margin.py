# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""链路余量换算为中断概率：对数正态阴影衰落（简化版）。

数据：问题三冻结方案（03_结果/q3，站址见该目录 stations.csv）的逐秒最优余量，与
      03_结果/sensitivity/q3/link_margin_1s.csv 同源。本脚本用 runpy 重跑 02_代码/sensitivity/q3/link_margin.py
      （输出写临时目录，不改动 03_结果/sensitivity/q3）取全精度余量，并核对：
        ① 四舍五入到 2 位小数后与 link_margin_1s.csv 逐行一致（CSV 只有 2 位小数，门限附近计数会差几秒，故用全精度）；
        ② 按 margin_curve.csv 的 m 网格计数，与该文件逐行一致；
        ③ sensitivity/q3/summary.json 的结果目录为 03_结果/q3，逐秒采样点数相同。
      robust/m0_ALLgroup/margin_check/ 下的同名文件是鲁棒性研究的另一个方案，不用。
模型（假设，写进论文时须注明）：
  - 各秒阴影衰落 X ~ N(0, σ²)（dB），各秒彼此独立；该秒中断 ⇔ 余量 M + X < 0，概率 Q(M/σ) = Φ(−M/σ)。
  - M 取该秒的最优余量：直连余量，或在服务期中继的 min(接入余量, 回传余量)，取其中最大者。
    即只按最好的一条链路计，不计多条链路的分集增益，也不计中继两跳各自衰落。
  - σ 取 3GPP TR 38.901 表 7.4.1-1 农村宏小区（RMa）的 4 dB（视距，断点距离以内）与 8 dB（非视距）两档。
另给：单秒中断概率为 10%、5% 时所需的衰落余量 z·σ（z = Φ⁻¹(0.90) = 1.2816，Φ⁻¹(0.95) = 1.6449），
      以及门限统一收紧到该余量时的中断秒数与占比（即最优余量 < z·σ 的秒）。

用法：python fade_margin.py
输出：03_结果/sensitivity/fade_margin/summary.json
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_v] = '1'                                           # 单线程、单进程
import contextlib
import csv
import io
import json
import runpy
import sys
import tempfile
from pathlib import Path

from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / '02_代码' / 'sensitivity' / 'q3' / 'link_margin.py'
Q3 = ROOT / '03_结果' / 'q3'
SENS = ROOT / '03_结果' / 'sensitivity' / 'q3'
OUT = ROOT / '03_结果' / 'sensitivity' / 'fade_margin'
SIGMAS = (4.0, 8.0)
PS = (0.10, 0.05)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        argv0 = sys.argv
        sys.argv = [str(SCRIPT), str(Q3), tmp]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                g = runpy.run_path(str(SCRIPT), run_name='__main__')
        finally:
            sys.argv = argv0
    M, sid, tt, state = g['best0'], g['sid'], g['tt'], g['state']
    n = len(M)
    # 核对 ①②③
    rows = list(csv.DictReader(open(SENS / 'link_margin_1s.csv', encoding='utf-8-sig')))
    assert len(rows) == n, (len(rows), n)
    ok1 = all(r['运输架次编号'] == s and int(r['时刻（s）']) == int(round(t)) and float(r['最优余量（dB）']) == float(f'{m:.2f}')
              for r, s, t, m in zip(rows, sid, tt, M))
    curve = list(csv.DictReader(open(SENS / 'margin_curve.csv', encoding='utf-8-sig')))
    ok2 = all(int(c['中断秒数']) == int((M < float(c['m'])).sum()) for c in curve)
    ss = json.loads((SENS / 'summary.json').read_text(encoding='utf-8'))
    ok3 = Path(ss['结果目录']).as_posix().endswith('03_结果/q3') and int(ss['逐秒采样点']) == n
    assert ok1 and ok2 and ok3, (ok1, ok2, ok3)
    relay = state == '中继'
    out = dict(
        数据=dict(方案='问题三冻结方案（03_结果/q3，站址见该目录 stations.csv）', 逐秒采样点=n, 运输架次数=int(len(set(sid))),
                直连秒数=int((state == '直连').sum()), 中继秒数=int(relay.sum()), 最小余量_dB=round(float(M.min()), 4),
                核对='全精度余量四舍五入到 2 位后与 sensitivity/q3/link_margin_1s.csv 逐行一致；按 margin_curve.csv 的 m 网格计数'
                   '逐行一致；sensitivity/q3/summary.json 的结果目录为 03_结果/q3、采样点数相同'),
        sigma={},
        说明=('假设各秒阴影衰落独立同分布 N(0, σ²)（dB）；单秒中断概率 Q(M/σ)，M 为该秒最优余量（不计分集增益、不计中继两跳'
            '各自衰落）；σ 取 3GPP TR 38.901 表 7.4.1-1 RMa 视距 4 dB、非视距 8 dB。"余量不足"指最优余量 < z·σ，与门限统一收紧'
            ' z·σ dB 时的中断秒相同。'),
    )
    for s in SIGMAS:
        p = norm.sf(M / s)                                          # Q(M/σ)
        rec = dict(期望中断秒数=round(float(p.sum()), 1), 期望中断秒数_取整=f'{p.sum():.0f}', 期望中断占比=round(float(p.mean()), 4),
                   期望中断占比_百分数一位=f'{100 * p.mean():.1f}',
                   其中直连秒=round(float(p[~relay].sum()), 1), 其中中继秒=round(float(p[relay].sum()), 1),
                   中继秒的平均中断概率=round(float(p[relay].mean()), 4) if relay.any() else None)
        for q in PS:
            z = float(norm.isf(q))
            fm = z * s
            bad = M < fm
            rec[f'单秒中断概率{int(round(q * 100))}%'] = dict(
                z=round(z, 4), 衰落余量_dB=round(fm, 2), 衰落余量_dB_一位=f'{fm:.1f}', 余量不足的秒数=int(bad.sum()),
                占比=round(float(bad.mean()), 4),
                占比_百分数一位=f'{100 * bad.mean():.1f}', 受影响架次数=int(len(set(sid[bad]))))
        out['sigma'][f'{s:g}'] = rec
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
