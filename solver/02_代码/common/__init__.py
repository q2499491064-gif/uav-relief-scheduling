# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""2026 研究生数模 D 题公共计算模块：全部几何、能耗、时间、充电、通信计算的唯一实现。

用法（在 02_代码 下的任意脚本中）：
    import sys; sys.path.insert(0, '<项目根>/02_代码')
    from common import scenario as sc
    from common.geo import leg_geom, hdist, seg_maxdem, los_blocked
    from common.energy import L_eq, leg_time, leg_energy, roundtrip_energy, roundtrip_time, max_payload
    from common.sortie import eval_sortie
    from common.charge import t_chg, t_chg_type
    from common.relay import eval_relay
    from common.comm import direct_ok, access_ok, backhaul_ok, path_loss
详见 README.md。
"""

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
__version__ = '1.0'
CONVENTION = '统一计算口径 v1.2'
