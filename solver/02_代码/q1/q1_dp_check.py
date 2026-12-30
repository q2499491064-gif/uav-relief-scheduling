# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""独立验证：用动态规划精确求解单服务区字典序最优组批，与 IP 结果对比。

对服务区 s，状态为剩余需求向量 v（0<=v<=d），
    f(v) = lexmin_{x<=v, x 可行} [ c(x) + f(v-x) ]，f(0)=0，
其中 c(x) 为按优先级排列的 (N, T, E) 或 (E, N, T) 等目标向量。
字典序与向量加法相容，故上式对字典序最优是精确的。状态数 prod(d_k+1) <= 324。
"""
from functools import lru_cache
from itertools import product

from q1_core import Q1Model, enum_patterns, deliverable_demand, SITES

KEY = {'N': lambda p: 1, 'T': lambda p: p['T'], 'E': lambda p: p['E']}
RND = {'N': 0, 'T': 6, 'E': 9}


def dp_lex(s, rho, order):
    d, _ = deliverable_demand(s, rho)
    pats = enum_patterns(s, rho, d)

    def cost(p):
        return tuple(KEY[o](p) for o in order)

    def cmp_key(v):
        return tuple(round(a, RND[o]) for a, o in zip(v, order))

    @lru_cache(maxsize=None)
    def f(v):
        if sum(v) == 0:
            return tuple(0.0 for _ in order)
        best = None
        for p in pats:
            x = p['x']
            if any(xi > vi for xi, vi in zip(x, v)):
                continue
            rest = f(tuple(vi - xi for vi, xi in zip(v, x)))
            if rest is None:
                continue
            tot = tuple(a + b for a, b in zip(cost(p), rest))
            if best is None or cmp_key(tot) < cmp_key(best):
                best = tot
        return best

    return f(tuple(d))


def check(rho=0.2, orders=(('N', 'T', 'E'), ('E', 'N', 'T'), ('T', 'E', 'N'))):
    worst = 0.0
    for s in SITES:
        M = Q1Model(rho, [s])
        for order in orders:
            y = M.lex(order)
            v_ip = tuple(M.value(y, o) for o in order)
            v_dp = dp_lex(s, rho, order)
            diff = max(abs(a - b) for a, b in zip(v_ip, v_dp))
            worst = max(worst, diff)
            assert diff < 1e-5, (s, order, v_ip, v_dp)
    return worst


if __name__ == '__main__':
    for rho in (0.20, 0.30, 0.35):
        print(f"rho={rho}: IP 与 DP 字典序最优值最大偏差 {check(rho):.2e}")
