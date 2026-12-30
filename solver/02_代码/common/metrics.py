# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""配送指标。

    delivery_metrics({box: C_b})   -> dict：F1 加权延迟、F2 加权平均送达时刻、准时率、硬时限违约等
"""
from __future__ import annotations

from . import scenario as sc

TOL_T = 1e-6     # s


def delivery_metrics(deliver: dict) -> dict:
    """deliver: {货箱编号: 交付完成时刻 C_b}，须覆盖全部 80 箱。"""
    missing = [b for b in sc.BOX_IDS if b not in deliver]
    extra = [b for b in deliver if b not in sc.BOXES]
    F1 = F1p = W = 0.0
    on_time = 0
    hard_viol = []
    max_late = 0.0
    for b, C in deliver.items():
        if b not in sc.BOXES:
            continue
        bx = sc.BOXES[b]
        late = max(0.0, C - bx.due)
        F1 += bx.pri * late
        F1p += bx.pri * C
        W += bx.pri
        on_time += late <= TOL_T
        max_late = max(max_late, late)
        if C > bx.hard_dl + TOL_T:
            hard_viol.append((b, C, bx.hard_dl))
    n = len(deliver) - len(extra)
    return {
        'F1': F1,                                  # Σ w_b·max(0, C_b − D_b)
        'F2': F1p / W if W > 0 else 0.0,           # Σ w_b·C_b / Σ w_b
        'F1_prime': F1p,                           # Σ w_b·C_b
        'on_time_rate': on_time / n if n else 0.0,
        'n_late': n - on_time,
        'max_late': max_late,
        'hard_violations': hard_viol,
        'missing': missing,
        'extra': extra,
        'last_delivery': max(deliver.values()) if deliver else 0.0,
    }
