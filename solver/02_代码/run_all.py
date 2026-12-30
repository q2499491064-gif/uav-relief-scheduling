# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""一键复现：公共模块自检 → 预计算 → Q1 → Q2 → Q3 → Q4 → 导出结果提交 xlsx → 独立约束校验（Q1–Q4 与 xlsx）。

    cd 02_代码                   # 在程序包根目录下执行
    python run_all.py            # 全流程（Q2/Q3 全部实验按默认限时，需数小时；进程池 ≤ 8）
    python run_all.py --quick    # 快速复现：只用已保存的解重新生成全部结果表并校验（约 3 分钟）
    python run_all.py --only q1 q2   # 完整模式只从头重做所选各问（公共自检与预计算总会执行；问题三依赖问题二的结果，问题四依赖问题三）

随机算法均固定种子；--quick 模式从 03_结果/*/solution.json 读取已求得的方案，逐表重算并校验。
站址定义：Q3 主方案（W/E/N1 组）的站址见 q3/run_q3.py 的 STATIONS；稳健备选方案所用的 ALL 组站址
由程序包自带的 q3/alt_stations.json 给出（两种模式都优先读它）；完整模式会由选址模型重新生成
03_结果/compare/q3_sites/alt_stations.json 并与之比对（应一致）。
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = dict(os.environ, PYTHONIOENCODING='utf-8')


def step(name, args):
    t0 = time.time()
    print(f'\n===== {name} =====', flush=True)
    r = subprocess.run([sys.executable, *args], cwd=HERE, env=ENV)
    print(f'----- {name}：{"完成" if r.returncode == 0 else "失败(返回码 %d)" % r.returncode}，用时 {time.time() - t0:.0f}s')
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--only', nargs='+', choices=('q1', 'q2', 'q3', 'q4'),
                    help='只跑这几问（公共自检与预计算总会执行）；不是四问全跑时不导出 xlsx，校验只查所选各问')
    a = ap.parse_args()
    want = set(a.only or ('q1', 'q2', 'q3', 'q4'))
    every = len(want) == 4
    ok = True
    ok &= step('common 单元测试（与参考值对齐）', ['-m', 'common.tests.test_align'])
    ok &= step('公共预计算（航段表、直连、G01 地平线、覆盖网格）', ['-m', 'common.precompute'])
    if 'q1' in want and (HERE / 'q1' / 'run_q1.py').exists():
        ok &= step('问题一：最大安全载荷与组批方案', ['q1/run_q1.py'])
    if a.quick:
        if 'q2' in want:
            ok &= step('问题二：由已保存方案重建结果表', ['-m', 'q2.rebuild'])
        if 'q3' in want:
            ok &= step('问题三：由已保存方案重建结果表', ['-m', 'q3.rebuild'])
    else:
        if 'q2' in want:
            # 问题二：阶段 1（字典序多种子）→ 目标体系实验 → 选主方案 → 最终长跑（阶段 2，ε 约束）→ 重选（最终长跑的解并入候选）
            ok &= step('问题二：ALNS 对比实验（10 种子 × 180 s）', ['-m', 'q2.compare_alns'])
            ok &= step('问题二：目标体系实验（13 次运行）', ['-m', 'q2.experiments_v2', 'runs'])
            ok &= step('问题二：选主方案（逐层容差 δ=1%）', ['-m', 'q2.experiments_v2', 'final'])
            ok &= step('问题二：最终长跑（4 种子 × 900 s，ε 约束）', ['-m', 'q2.experiments_v2', 'final_long'])
            ok &= step('问题二：重选主方案', ['-m', 'q2.experiments_v2', 'final'])
        if 'q3' in want:
            # 问题三：覆盖预计算 → 站址选择 → 计划族扫描 → 长跑 → 第二阶段 → 选主方案 → 对比实验 → 最终长跑 → 重选
            ok &= step('问题三：中继候选覆盖预计算', ['-m', 'q3.coverage'])
            ok &= step('问题三：站址选择对比', ['-m', 'q3.site_select'])
            ok &= step('问题三：替代站址组角色分配（写 alt_stations.json，并与程序包自带版本比对）', ['-m', 'q3.site_select', 'alt'])
            for tag in ('scan', 'scan2', 'scan3'):
                ok &= step(f'问题三：中继计划族扫描 {tag}', ['-m', 'q3.batch_q3', tag])
            ok &= step('问题三：计划族扫描汇总', ['-m', 'q3.batch_q3', 'plan_scan'])
            ok &= step('问题三：第一阶段长跑（P1 × T1 × 2 种子 × 600 s）', ['-m', 'q3.batch_q3', 'main'])
            ok &= step('问题三：第二阶段（ε 约束，联合 Cmax）', ['-m', 'q3.batch_q3', 'stage2', '4', '4'])
            ok &= step('问题三：选主方案（联合指标，δ=1%）', ['-m', 'q3.batch_q3', 'select'])
            ok &= step('问题三：三方法对比（10 种子 × 180 s）', ['-m', 'q3.compare_q3'])
            ok &= step('问题三：通信代价（与 Q2 同预算）', ['-m', 'q3.batch_q3', 'commcost'])
            ok &= step('问题三：方法汇总与 HV', ['-m', 'q3.compare_q3', 'hv'])
            ok &= step('问题三：最终长跑第 1 轮（4 种子 × 900 s）', ['-m', 'q3.batch_q3', 'final', '4'])
            ok &= step('问题三：重选主方案（更新 F2*）', ['-m', 'q3.batch_q3', 'select'])
            ok &= step('问题三：最终长跑第 2 轮（以新 F2* 重跑 ε 阶段）', ['-m', 'q3.batch_q3', 'final', '4', 'final2'])
            ok &= step('问题三：重选主方案', ['-m', 'q3.batch_q3', 'select'])
            ok &= step('问题三：最终长跑第 3 轮', ['-m', 'q3.batch_q3', 'final', '4', 'final3'])
            ok &= step('问题三：重选主方案（W/E/N1 站址组）', ['-m', 'q3.batch_q3', 'select'])
            # 站址裁决（同预算筛选 → 两阶段确认 → T1 裁决）：替代站组在同一流程下比较，ALL 组胜 → 主站组改为 ALL 组 + P7
            ALL, ESS = 'P7@ALL-cover3_min_energy', 'P7@ESS-cover3_min_energy'
            ok &= step('问题三：站址三组同预算筛选（P1, T1=3000）', ['-m', 'q3.batch_q3', 'altsites', '3'])
            ok &= step('问题三：站址组 × 计划族 P1–P7 × T1 必要条件扫描', ['-m', 'q3.batch_q3', 'feas_scan'])
            ok &= step('问题三：必要条件通过点的 ALNS 验证', ['-m', 'q3.batch_q3', 'feas_verify', '4'])
            ok &= step('问题三：各组最好可行点同预算重跑', ['-m', 'q3.batch_q3', 'altsites2', '5', f'{ALL}:1700',
                                                     f'{ALL}:2100', f'{ESS}:1800', f'{ESS}:2100', 'P7:1600'])
            ok &= step('问题三：站址筛选裁决', ['-m', 'q3.batch_q3', 'site_decide'])
            ok &= step('问题三：站址确认实验（两阶段同种子）', ['-m', 'q3.batch_q3', 'confirm', '8'])
            ok &= step('问题三：ALL 组 P7 的 T1 粗扫', ['-m', 'q3.batch_q3', 'runspecs', 'scanA', '8', '120', '1',
                                                   *[f'{ALL}:{t}' for t in (1200, 1300, 1400, 1500, 1600, 1800, 1900, 2000, 2100)]])
            ok &= step('问题三：ALL 组 P7 的 T1 精扫', ['-m', 'q3.batch_q3', 'runspecs', 'fineA', '8', '600', '2',
                                                   *[f'{ALL}:{t}' for t in (1400, 1600, 1700, 2000)]])
            ok &= step('问题三：T1=1300 补测', ['-m', 'q3.batch_q3', 'runspecs', 'fineA13', '2', '600', '2', f'{ALL}:1300'])
            ok &= step('问题三：T1 裁决', ['-m', 'q3.batch_q3', 't1_decide'])
            ok &= step('问题三：ALL 组主方案', ['-m', 'q3.batch_q3', 'selectA'])
            ok &= step('问题三：ALL 组最终长跑第 1 轮', ['-m', 'q3.batch_q3', 'final', '4', 'finalA'])
            ok &= step('问题三：ALL 组三方法对比（P7 网格）', ['-m', 'q3.compare_q3', '--group', 'ALL', '--procs', '4'])
            ok &= step('问题三：ALL 组重选', ['-m', 'q3.batch_q3', 'selectA'])
            ok &= step('问题三：ALL 组最终长跑第 2 轮', ['-m', 'q3.batch_q3', 'final', '4', 'finalA2'])
            ok &= step('问题三：M-FIX / 通信代价（ALL 组 P7，10 种子 × 180 s）', ['-m', 'q3.batch_q3', 'commcostA', '4', '1400'])
            ok &= step('问题三：方法汇总与 HV（ALL 组）', ['-m', 'q3.compare_q3', 'hv', 'ALL'])
            ok &= step('问题三：ALL 组主方案（并集）', ['-m', 'q3.batch_q3', 'selectA'])
            # 第 3 版：两组正式流程的全部解并成一个候选池，按现行模块重新评价后按 7.6 节规则选主方案（选出 W/E/N1 组的解）。
            # 前提：两组各自冻结时的三方法快照（03_结果/q3/frozen_cmp_runs.json；ALL 组主方案目录备份在 03_结果/_backup/q3_ALL_P7_T1400/）
            ok &= step('问题三：合并候选池选主方案（δ=1%）', ['-m', 'q3.select_merged', '--write'])
            # 表 7-1：在所选站组（W/E/N1、换站方案 1）上单线程重跑三方法与分解法（M-FIX 取 commcostW，不并入候选池）
            ok &= step('问题三：表 7-1 分解法（P1，T1=3000，10 种子 × 180 s）', ['-m', 'q3.batch_q3', 'commcostW', '2'])
            ok &= step('问题三：表 7-1 三方法对比（10 种子 × 180 s）', ['-m', 'q3.compare_q3', '--tlim', '180', '--seeds', '10',
                                                            '--procs', '2'])
            ok &= step('问题三：表 7-1 方法汇总与 HV', ['-m', 'q3.compare_q3', 'hv'])
    if 'q4' in want and (HERE / 'q4').exists() and any((HERE / 'q4').glob('run_q4*.py')):
        script = sorted((HERE / 'q4').glob('run_q4*.py'))[0]
        ok &= step('问题四：任务分区与资源配置', [str(script.relative_to(HERE))])
    if every:                      # 只跑部分问题时结果表不全，不导出 xlsx
        ok &= step('导出结果提交 xlsx', ['-m', 'export.fill_template'])
    ok &= step('独立约束校验（Q1–Q4 与结果提交 xlsx 逐格核对）' if every else f'独立约束校验（{"、".join(sorted(want))}）',
               ['-m', 'validate.check_all', *([] if every else sorted(want))])
    print('\n全部完成' if ok else '\n存在失败步骤，请查看上方输出')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
