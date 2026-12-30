# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 主程序：构造可行基线 →（ALNS 改进）→ 输出 03_结果/q2/。

    cd 02_代码 && python -m q2.run_q2 [--baseline]
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402

from q2.construct import construct  # noqa: E402
from q2.core import decode  # noqa: E402
from q2.output import write_transport  # noqa: E402

OUT = paths.RESULTS / 'q2'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', action='store_true', help='只输出构造基线')
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    t0 = time.time()
    seqs = construct()
    sch = decode(seqs)
    info = {'求解器': '构造基线（事件驱动贪心派遣）', '用时_s': round(time.time() - t0, 1)}
    m = write_transport(sch, Path(a.out), 'Q2-T', info)
    print({k: v for k, v in m.items() if k != '硬时限违约'})


if __name__ == '__main__':
    main()
