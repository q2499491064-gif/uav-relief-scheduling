# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""电池 / 能源组件两阶段充电时间。

注：任一运输架次至少往返最近服务区一次，E_p/E_use ≥ 2·d_min/L0 > 0.2，故返航 SOC < 0.8 < 0.9，
恒处于快速阶段，t_chg = T_full·(0.2778 + 0.7222·E_p/E_use) 关于架次能耗线性。本函数仍按完整两段式实现（中继能源组件
及灵敏度分析中 SOC 可能 ≥ 0.9）。
"""
from __future__ import annotations

from . import scenario as sc


def t_chg(s: float, T_full: float) -> float:
    """任务结束 SOC 为 s（小数）时充至 100% 所需时间 s。
    0≤s<0.9：T_full·[0.65·(0.9−s)/0.9 + 0.35]；0.9≤s≤1：T_full·0.35·(1−s)/0.1。"""
    if s < -1e-12 or s > 1 + 1e-12:
        raise ValueError(f'SOC 越界: {s}')
    s = min(max(s, 0.0), 1.0)
    if s < 0.90:
        return T_full * (0.65 * (0.90 - s) / 0.90 + 0.35)
    return T_full * 0.35 * (1.0 - s) / 0.10


def t_chg_type(kind: str, s: float) -> float:
    """kind: 'A'/'B'/'C'（运输电池）或 'R'（中继能源组件）。"""
    return t_chg(s, sc.T_FULL[kind])
