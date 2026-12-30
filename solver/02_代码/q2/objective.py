# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""可配置目标：三种模式统一表示为"字典序层级元组"，供 ALNS 比较与模拟退火接受。

- lex      ：(罚, order[0], order[1], ...)；默认 order = F1 → F2 → Cmax → N → E
- weighted ：(罚, Σ w_k·(m_k − ideal_k)/(nadir_k − ideal_k), 其余按 order 作平局裁决)
- eps      ：(罚, Σ ε 超限量/尺度, target, 其余按 order)，即 min target s.t. m_k ≤ ε_k
罚 = 硬时限违约秒数之和（+ 缺箱/不可行架次的大数罚）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

METRICS = ('F1', 'F2', 'Cmax', 'N', 'E')
# 模拟退火的层级尺度（"1 个单位的相对变化"）
SCALE = {'pen': 1.0, 'F1': 500.0, 'F2': 60.0, 'Cmax': 600.0, 'N': 2.0, 'E': 3.0, 'J': 0.02, 'epsv': 0.02}


@dataclass
class Objective:
    mode: str = 'lex'
    order: tuple = ('F1', 'F2', 'Cmax', 'N', 'E')
    weights: dict = field(default_factory=dict)
    ideal: dict = field(default_factory=dict)
    nadir: dict = field(default_factory=dict)
    eps: dict = field(default_factory=dict)
    target: str = 'F2'
    name: str = ''

    def levels(self, m) -> tuple:
        if self.mode == 'lex':
            return (m.pen,) + tuple(m.get(k) for k in self.order)
        if self.mode == 'weighted':
            J = 0.0
            for k, w in self.weights.items():
                lo, hi = self.ideal.get(k, 0.0), self.nadir.get(k, 1.0)
                J += w * (m.get(k) - lo) / max(hi - lo, 1e-9)
            return (m.pen, J) + tuple(m.get(k) for k in self.order)
        if self.mode == 'eps':
            v = sum(max(0.0, m.get(k) - e) / SCALE[k] for k, e in self.eps.items())
            return (m.pen, v, m.get(self.target)) + tuple(m.get(k) for k in self.order if k != self.target)
        raise ValueError(self.mode)

    def scales(self) -> tuple:
        if self.mode == 'lex':
            return (SCALE['pen'],) + tuple(SCALE[k] for k in self.order)
        if self.mode == 'weighted':
            return (SCALE['pen'], SCALE['J']) + tuple(SCALE[k] for k in self.order)
        return (SCALE['pen'], SCALE['epsv'], SCALE[self.target]) + tuple(SCALE[k] for k in self.order
                                                                          if k != self.target)

    def surrogate(self, lv) -> float:
        """标量代理（仅用于 regret 排序）：层级按 10^-3 递减加权。"""
        sc_ = self.scales()
        return sum(x / s * 1e-3 ** i for i, (x, s) in enumerate(zip(lv, sc_)))

    def describe(self) -> str:
        if self.mode == 'lex':
            return '字典序：罚→' + '→'.join(self.order)
        if self.mode == 'weighted':
            return '归一化加权：' + '+'.join(f'{w:g}·{k}' for k, w in self.weights.items())
        return f'ε-约束：min {self.target} s.t. ' + ', '.join(f'{k}≤{v:g}' for k, v in self.eps.items())


def first_diff(a: tuple, b: tuple, scales: tuple, rtol=1e-9):
    """返回 (层级下标, 归一化差值 (a-b)/scale)；完全相同返回 (None, 0)。"""
    for i, (x, y, s) in enumerate(zip(a, b, scales)):
        if abs(x - y) > rtol * s:
            return i, (x - y) / s
    return None, 0.0


def better(a: tuple, b: tuple, scales: tuple) -> bool:
    i, d = first_diff(a, b, scales)
    return i is not None and d < 0


def select_tol(ms, delta=0.01, key=('Cmax', 'N', 'E'), delta_c=None):
    """逐层容差字典序：pen=0 且 F1 最小的解中
        ① 求 F2*，保留 F2 ≤ (1+δ)·F2*；② 在其中求 key[0]*（默认 Cmax），保留 key[0] ≤ (1+δc)·key[0]*（δc 缺省 = δ）；
        ③ 按 key[1:]（默认 N → E，N 为整数不设容差）字典序取最优，再以 key[0]、F2 裁决平局。
    ms 为指标字典列表（Q3 传联合 Cmax、N、E）。返回 (下标, F2*)；没有 pen=0 的解时返回 (None, None)。"""
    dc = delta if delta_c is None else delta_c
    ok = [i for i, m in enumerate(ms) if m['pen'] <= 1e-9]
    if not ok:
        return None, None
    f1 = min(ms[i]['F1'] for i in ok)
    ok = [i for i in ok if ms[i]['F1'] <= f1 + 1e-9]
    f2s = min(ms[i]['F2'] for i in ok)
    band = [i for i in ok if ms[i]['F2'] <= (1 + delta) * f2s + 1e-9]
    k0 = key[0]
    cs = min(ms[i][k0] for i in band)
    band = [i for i in band if ms[i][k0] <= (1 + dc) * cs + 1e-9]
    rnd = {'Cmax': 3, 'E': 6, 'F2': 4, 'F1': 4}
    return min(band, key=lambda i: tuple(round(ms[i][k], rnd.get(k, 9)) for k in (*key[1:], k0, 'F2'))), f2s
