# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""由已保存方案 03_结果/q3/solution.json 重建 Q3 全部结果表（快速复现用）。"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402

from q2.core import Sortie  # noqa: E402
from q3.batch_q3 import build  # noqa: E402
from q3.joint import Q3Problem  # noqa: E402
from q3.run_q3 import finalize  # noqa: E402


def main(d=None):
    d = Path(d) if d else paths.RESULTS / 'q3'
    js = json.loads((d / 'solution.json').read_text(encoding='utf-8'))
    ss, plan = build(tuple(js['spec']))
    prob = Q3Problem(ss, plan)

    class _B:
        seqs = {g: [Sortie(p[0], tuple(p[1]), {s: tuple(v) for s, v in p[2].items()}) for p in lst]
                for g, lst in js['sol'].items()}
    m, _, _ = finalize(prob, _B(), d, js.get('meta', {}))
    print('Q3 重建：', {k: m[k] for k in ('F2_加权平均送达时刻_s', 'Cmax_s', '总能耗_kWh', '运输架次数', '中继架次数',
                                        '通信中断总时长_s')})


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
