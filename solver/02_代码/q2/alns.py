# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""Q2 自适应大邻域搜索（ALNS）。

解：{g: [Sortie]}（各机型的架次序列，顺序即列表调度优先级）；评价：列表调度解码 + 可配置目标（objective.py）。
破坏算子：随机、最差（加权延迟/加权送达时刻）、相关（Shaw：站距 + 时限）、整架次、整站、机型尾部。
修复算子：贪心插入（随机序 / 紧迫序）、regret-2 插入、按站成组插入。
局部算子：架次序列重定位、架次换机型、站序重排、同型架次合并。
接受准则：分层模拟退火（在第一个有差异的目标层上按 exp(-Δ/T) 接受）。
算子权重按段自适应（σ = 33/13/9/0，反应系数 0.2）。随机种子固定，可复现。
"""
from __future__ import annotations

import itertools
import math
import random
import time
from dataclasses import dataclass, field

from common import scenario as sc
from common.geo import leg_geom

from .core import TYPES, Sortie, combine, decode_type, quick_cap_ok, urgency
from .objective import Objective, better, first_diff

MAX_STOPS = 4
NEAR = 4500.0            # 站插入邻近半径 m


def _near(s, route):
    return min(leg_geom(r, s).d for r in route) <= NEAR


@dataclass
class State:
    seqs: dict
    parts: dict
    levels: tuple = ()
    metrics: object = None

    def copy(self):
        return State({g: list(v) for g, v in self.seqs.items()}, dict(self.parts), self.levels, self.metrics)


class ALNS:
    def __init__(self, obj: Objective, seed=0, log_every=0):
        self.obj = obj
        self.scales = obj.scales()
        self.rng = random.Random(seed)
        self.log_every = log_every
        self.destroys = [self.d_random, self.d_worst, self.d_related, self.d_sortie, self.d_site, self.d_tail]
        self.repairs = [self.r_greedy_rand, self.r_greedy_urg, self.r_regret, self.r_site_group]
        self.locals = [self.l_relocate, self.l_type_change, self.l_route_perm, self.l_merge]
        self.w_d = [1.0] * len(self.destroys)
        self.w_r = [1.0] * len(self.repairs)
        self.w_l = [1.0] * len(self.locals)
        self.history = []            # 每段一条：(it, t, T, best 各层级..., cur F2)
        self.pool = {}               # 架次池：被接受解中出现过的不同架次 key -> Sortie
        self.pool_cap = 20000
        # 可替换钩子（Q3 通信感知解码用）：机型解码函数、架次可行性判定
        self.decode_type = decode_type
        self.ok = lambda p: p.feasible
        # 外部非支配存档：空间 (F2, Cmax, N, E)，只收 pen=0 且 F1=0 的完整解
        self.archive = []            # [(vec, seqs)]
        self.archive_cap = 400
        # 预算记录（跨算法比较协议）：机型级解码次数（完整解解码 = 3 次）、墙钟与 CPU 时间
        self.n_dec = 0
        self.elapsed = 0.0
        self.cpu = 0.0

    def _dec(self, g, seq):
        self.n_dec += 1
        return self.decode_type(g, seq)

    # ------------------------------------------------------------------ 评价
    def evaluate(self, st: State, changed=TYPES):
        for g in changed:
            st.parts[g] = self._dec(g, st.seqs[g])
        missing = len(sc.BOXES) - sum(p.n for g in TYPES for p in st.seqs[g])
        st.metrics = combine(st.parts, missing)
        st.levels = self.obj.levels(st.metrics)
        return st

    def _lv_with(self, st, g, seq):
        """把机型 g 的序列替换为 seq 后的层级（不修改 st；缺箱数不计入以便比较插入位置）。"""
        parts = dict(st.parts)
        parts[g] = self._dec(g, seq)
        return self.obj.levels(combine(parts, 0)), parts[g]

    # ------------------------------------------------------------------ 工具
    def _locate(self, st):
        loc = {}
        for g in TYPES:
            for i, p in enumerate(st.seqs[g]):
                for b in p.boxes():
                    loc[b] = (g, i)
        return loc

    def _remove(self, st, boxes):
        """从解中移除货箱（原地），返回受影响机型集合。"""
        loc = self._locate(st)
        by = {}
        for b in boxes:
            by.setdefault(loc[b], []).append(b)
        changed = set()
        for (g, i), bl in by.items():
            p = st.seqs[g][i]
            rm = set(bl)
            loads = {s: tuple(x for x in p.loads[s] if x not in rm) for s in p.route}
            route = tuple(s for s in p.route if loads[s])
            st.seqs[g][i] = Sortie(g, route, loads) if route else None
            changed.add(g)
        for g in changed:
            st.seqs[g] = [p for p in st.seqs[g] if p is not None]
        return changed

    def _box_contrib(self, st):
        """每箱对目标的贡献（用于"最差"破坏）。"""
        out = {}
        for g in TYPES:
            for p, (S, _, _) in zip(st.seqs[g], st.parts[g].starts):
                for k, s in enumerate(p.route):
                    C = S + p.offs[k]
                    for b in p.loads[s]:
                        bx = sc.BOXES[b]
                        out[b] = bx.pri * max(0.0, C - bx.due) * 10 + bx.pri * C * 0.01 + 1e4 * max(0.0, C - bx.hard_dl)
        return out

    # ------------------------------------------------------------------ 破坏
    def _k(self):
        return self.rng.randint(3, 12)

    def d_random(self, st):
        return self.rng.sample(sc.BOX_IDS, self._k())

    def d_worst(self, st):
        c = self._box_contrib(st)
        order = sorted(c, key=c.get, reverse=True)
        k, out = self._k(), []
        while len(out) < k and order:
            i = int(len(order) * self.rng.random() ** 3)
            out.append(order.pop(i))
        return out

    def d_related(self, st):
        seed = self.rng.choice(sc.BOX_IDS)
        s0, d0 = sc.BOXES[seed].site, sc.BOXES[seed].due

        def rel(b):
            bx = sc.BOXES[b]
            dd = 0.0 if bx.site == s0 else leg_geom(s0, bx.site).d / 1000.0
            return dd + abs(bx.due - d0) / 3600.0 + 0.3 * self.rng.random()
        return sorted(sc.BOX_IDS, key=rel)[:self._k()]

    def d_sortie(self, st):
        allp = [(g, p) for g in TYPES for p in st.seqs[g]]
        if not allp:
            return []
        wts = [1.0 + 2.0 * (1.0 - p.mass / sc.TYPES[g].Q) for g, p in allp]
        out = []
        for _ in range(self.rng.randint(1, 3)):
            g, p = self.rng.choices(allp, wts)[0]
            out += p.boxes()
        return list(dict.fromkeys(out))

    def d_site(self, st):
        s = self.rng.choice(sc.SITES)
        out = list(sc.BOXES_BY_SITE[s])
        if len(out) < 6:
            out += list(sc.BOXES_BY_SITE[self.rng.choice(sc.SITES)])
        return list(dict.fromkeys(out))

    def d_tail(self, st):
        g = self.rng.choice([g for g in TYPES if st.seqs[g]] or TYPES)
        out = []
        for p in st.seqs[g][-self.rng.randint(1, 3):]:
            out += p.boxes()
        return out

    # ------------------------------------------------------------------ 插入
    def _candidates(self, st, bl):
        """货箱组 bl（同一站）的全部插入候选：(g, 新序列)。"""
        s = sc.BOXES[bl[0]].site
        w = sum(sc.BOXES[b].w for b in bl)
        v = sum(sc.BOXES[b].v for b in bl)
        for g in TYPES:
            seq = st.seqs[g]
            for i, p in enumerate(seq):
                if not quick_cap_ok(g, p.mass + w, p.vol + v):
                    continue
                if s in p.route:
                    loads = dict(p.loads)
                    loads[s] = loads[s] + tuple(bl)
                    q = Sortie(g, p.route, loads)
                    if self.ok(q):
                        yield g, seq[:i] + [q] + seq[i + 1:]
                elif len(p.route) < MAX_STOPS and _near(s, p.route):
                    loads = dict(p.loads)
                    loads[s] = tuple(bl)
                    for j in range(len(p.route) + 1):
                        q = Sortie(g, p.route[:j] + (s,) + p.route[j:], loads)
                        if self.ok(q):
                            yield g, seq[:i] + [q] + seq[i + 1:]
            q = Sortie(g, (s,), {s: tuple(bl)})
            if self.ok(q):
                for i in range(len(seq) + 1):
                    yield g, seq[:i] + [q] + seq[i:]

    def _best_insert(self, st, bl, want_regret=False):
        best = second = None
        for g, seq in self._candidates(st, bl):
            lv, part = self._lv_with(st, g, seq)
            if best is None or better(lv, best[0], self.scales):
                second = best
                best = (lv, g, seq, part)
            elif want_regret and (second is None or better(lv, second[0], self.scales)):
                second = (lv, g, seq, part)
        return best, second

    def _apply(self, st, ins):
        lv, g, seq, part = ins
        st.seqs[g] = seq
        st.parts[g] = part

    def _insert_all(self, st, groups, regret=False):
        groups = list(groups)
        if not regret:
            for bl in groups:
                best, _ = self._best_insert(st, bl)
                if best is None:
                    return False
                self._apply(st, best)
            return True
        while groups:
            scored = []
            for idx, bl in enumerate(groups):
                best, second = self._best_insert(st, bl, want_regret=True)
                if best is None:
                    return False
                r = (self.obj.surrogate(second[0]) - self.obj.surrogate(best[0])) if second else 1e18
                scored.append((r, idx, best))
            r, idx, best = max(scored, key=lambda x: x[0])
            self._apply(st, best)
            groups.pop(idx)
        return True

    def r_greedy_rand(self, st, boxes):
        boxes = list(boxes)
        self.rng.shuffle(boxes)
        return self._insert_all(st, [[b] for b in boxes])

    def r_greedy_urg(self, st, boxes):
        return self._insert_all(st, [[b] for b in sorted(boxes, key=urgency)])

    def r_regret(self, st, boxes):
        if len(boxes) > 8:           # 控制耗时：先按紧迫序插入多余部分
            boxes = sorted(boxes, key=urgency)
            if not self._insert_all(st, [[b] for b in boxes[8:]]):
                return False
            boxes = boxes[:8]
        return self._insert_all(st, [[b] for b in boxes], regret=True)

    def r_site_group(self, st, boxes):
        by = {}
        for b in sorted(boxes, key=urgency):
            by.setdefault(sc.BOXES[b].site, []).append(b)
        groups = []
        for s, bl in by.items():
            # 尝试整组；若整组无可行候选则拆成单箱
            if any(True for _ in self._candidates(st, bl)):
                groups.append(bl)
            else:
                groups += [[b] for b in bl]
        self.rng.shuffle(groups)
        return self._insert_all(st, groups)

    # ------------------------------------------------------------------ 局部算子（直接产生邻解）
    def l_relocate(self, st):
        gs = [g for g in TYPES if len(st.seqs[g]) >= 2]
        if not gs:
            return False
        g = self.rng.choice(gs)
        seq = st.seqs[g]
        i = self.rng.randrange(len(seq))
        base = seq[:i] + seq[i + 1:]
        best = None
        for j in range(len(seq)):
            if j == i:
                continue
            cand = base[:j] + [seq[i]] + base[j:]
            lv, part = self._lv_with(st, g, cand)
            if best is None or better(lv, best[0], self.scales):
                best = (lv, g, cand, part)
        self._apply(st, best)
        return True

    def l_type_change(self, st):
        allp = [(g, i) for g in TYPES for i in range(len(st.seqs[g]))]
        if not allp:
            return False
        g, i = self.rng.choice(allp)
        p = st.seqs[g][i]
        best = None
        for h in TYPES:
            if h == g or not quick_cap_ok(h, p.mass, p.vol):
                continue
            q = Sortie(h, p.route, p.loads)
            if not self.ok(q):
                continue
            seq_g = st.seqs[g][:i] + st.seqs[g][i + 1:]
            parts = dict(st.parts)
            parts[g] = self._dec(g, seq_g)
            for j in range(len(st.seqs[h]) + 1):
                seq_h = st.seqs[h][:j] + [q] + st.seqs[h][j:]
                parts[h] = self._dec(h, seq_h)
                lv = self.obj.levels(combine(parts, 0))
                if best is None or better(lv, best[0], self.scales):
                    best = (lv, h, seq_g, seq_h, parts[g], parts[h])
        if best is None:
            return False
        lv, h, seq_g, seq_h, pg, ph = best
        st.seqs[g], st.seqs[h] = seq_g, seq_h
        st.parts[g], st.parts[h] = pg, ph
        return True

    def l_route_perm(self, st):
        allp = [(g, i) for g in TYPES for i, p in enumerate(st.seqs[g]) if len(p.route) >= 2]
        if not allp:
            return False
        g, i = self.rng.choice(allp)
        p = st.seqs[g][i]
        best = None
        for perm in itertools.permutations(p.route):
            q = Sortie(g, perm, p.loads)
            if not self.ok(q):
                continue
            seq = st.seqs[g][:i] + [q] + st.seqs[g][i + 1:]
            lv, part = self._lv_with(st, g, seq)
            if best is None or better(lv, best[0], self.scales):
                best = (lv, g, seq, part)
        if best is None:
            return False
        self._apply(st, best)
        return True

    def l_merge(self, st):
        gs = [g for g in TYPES if len(st.seqs[g]) >= 2]
        if not gs:
            return False
        g = self.rng.choice(gs)
        seq = st.seqs[g]
        i, j = sorted(self.rng.sample(range(len(seq)), 2))
        a, b = seq[i], seq[j]
        if not quick_cap_ok(g, a.mass + b.mass, a.vol + b.vol):
            return False
        loads = dict(a.loads)
        for s in b.route:
            loads[s] = loads.get(s, ()) + b.loads[s]
        sites = list(dict.fromkeys(a.route + b.route))
        if len(sites) > MAX_STOPS:
            return False
        best = None
        for perm in itertools.permutations(sites):
            q = Sortie(g, perm, loads)
            if not self.ok(q):
                continue
            cand = seq[:i] + [q] + seq[i + 1:j] + seq[j + 1:]
            lv, part = self._lv_with(st, g, cand)
            if best is None or better(lv, best[0], self.scales):
                best = (lv, g, cand, part)
        if best is None:
            return False
        self._apply(st, best)
        return True

    # ------------------------------------------------------------------ 非支配存档
    def _archive_add(self, st):
        m = st.metrics
        if m.pen > 1e-9 or m.F1 > 1e-9:
            return
        v = (round(m.F2, 6), round(m.Cmax, 3), int(m.N), round(m.E, 6))
        keep = []
        for u, sq in self.archive:
            if all(a <= b for a, b in zip(u, v)):          # 已被存档中的解支配（或相同）
                return
            if not all(a <= b for a, b in zip(v, u)):
                keep.append((u, sq))
        keep.append((v, {g: list(x) for g, x in st.seqs.items()}))
        if len(keep) > self.archive_cap:                    # 超限时按 F2 保留（主目标）
            keep.sort(key=lambda x: x[0])
            keep = keep[:self.archive_cap]
        self.archive = keep

    # ------------------------------------------------------------------ 主循环
    def run(self, init_seqs, iters=5000, time_limit=300.0, T0=0.03, T_end=0.0005, p_local=0.35, seg=50,
            verbose=True):
        cur = self.evaluate(State({g: list(init_seqs.get(g, [])) for g in TYPES}, {}))
        best = cur.copy()
        t0 = time.time()
        c0 = time.process_time()
        sd = [0.0] * len(self.destroys); nd = [0] * len(self.destroys)
        sr = [0.0] * len(self.repairs); nr = [0] * len(self.repairs)
        sl = [0.0] * len(self.locals); nl = [0] * len(self.locals)
        it = 0
        while it < iters and time.time() - t0 < time_limit:
            it += 1
            frac = min(1.0, max(it / iters, (time.time() - t0) / time_limit))
            T = T0 * (T_end / T0) ** frac
            cand = cur.copy()
            if self.rng.random() < p_local:
                kind = 'l'
                li = self.rng.choices(range(len(self.locals)), self.w_l)[0]
                ok = self.locals[li](cand)
                if ok:
                    self.evaluate(cand, ())
            else:
                kind = 'dr'
                di = self.rng.choices(range(len(self.destroys)), self.w_d)[0]
                ri = self.rng.choices(range(len(self.repairs)), self.w_r)[0]
                boxes = self.destroys[di](cand)
                ch = self._remove(cand, boxes)
                self.evaluate(cand, ch)
                ok = self.repairs[ri](cand, boxes)
                if ok:
                    self.evaluate(cand, ())
            score = 0.0
            accepted = False
            if ok and cand.metrics.missing == 0:
                self._archive_add(cand)
                i, d = first_diff(cand.levels, cur.levels, self.scales)
                if better(cand.levels, best.levels, self.scales):
                    best = cand.copy()
                    cur = cand
                    score = 33.0
                    accepted = True
                elif i is not None and d < 0:
                    cur = cand
                    score = 13.0
                    accepted = True
                elif i is None or self.rng.random() < math.exp(-d / max(T, 1e-12)):
                    cur = cand
                    score = 9.0
                    accepted = True
            if accepted and len(self.pool) < self.pool_cap:
                for g in TYPES:
                    for p in cur.seqs[g]:
                        self.pool.setdefault(p.key, p)
            if kind == 'l':
                sl[li] += score; nl[li] += 1
            else:
                sd[di] += score; nd[di] += 1
                sr[ri] += score; nr[ri] += 1
            if it % seg == 0:
                for w, s_, n_ in ((self.w_d, sd, nd), (self.w_r, sr, nr), (self.w_l, sl, nl)):
                    for k in range(len(w)):
                        if n_[k]:
                            w[k] = 0.8 * w[k] + 0.2 * max(s_[k] / n_[k], 0.5)
                        s_[k] = 0.0
                        n_[k] = 0
                m = best.metrics
                self.history.append((it, round(time.time() - t0, 2), T, m.pen, m.F1, m.F2, m.Cmax, m.N, m.E,
                                     cur.metrics.F2, cur.metrics.Cmax))
                if verbose and self.log_every and it % self.log_every == 0:
                    print(f'[{self.obj.name}] it={it} t={time.time() - t0:.0f}s T={T:.4f} best pen={m.pen:.0f} '
                          f'F1={m.F1:.0f} F2={m.F2:.1f} Cmax={m.Cmax:.0f} N={m.N} E={m.E:.3f}', flush=True)
        self.iters_done = it
        self.elapsed = time.time() - t0
        self.cpu = time.process_time() - c0
        return best
