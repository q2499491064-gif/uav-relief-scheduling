# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""问题四（任务分区与资源配置）独立复核 —— probe

只依据论文第 8 章（及第 4 章式 eq:occupy、假设 13）的定义从零实现，
不 import、不读取 02_代码 下的任何文件。

第一阶段（独立计算，只读输入）：
  03_结果/q3/sorties.csv         运输架次：开始 S_p、返回 R_p、电池充满 F_p、访问服务区
  03_结果/q3/relay_sorties.csv   中继架次：开始 S_r、下一架次最早开始 (=R_r+T_turn)、组件充满 F_r
  03_结果/q3/comm_phases.csv     各运输架次各通信阶段的保障方式与中继架次编号（直连优先记录）
  03_结果/q3/comm_status_1s.csv  逐秒保障记录（仅作对照口径）
  D题/数据/无人机应急物资运输基础数据/*.xlsx   库存、T_turn、服务区坐标
第二阶段（对照，读取团队结果）：
  03_结果/q4/q4_units.csv, q4_partition.csv, q4_group_detail.csv, q4_metrics.json,
  partition_K2.csv, partition_K3.csv, q4_cv_sensitivity.csv
  04_论文/latex/numbers/numbers_q4.json (+ numbers_q4__w4.json)：论文 \\val{q4.*} 取值
    （提交的程序包不含论文源文件，此时跳过这一项，其余照常比对）

时刻一律换成整数 0.1 s（表值均为 1 位小数），区间端点比较精确无浮点误差。
用法：python indep_check_q4.py              （两阶段）
      python indep_check_q4.py --no-compare  （只跑第一阶段）
退出码：第二阶段有不符项时为 1，否则为 0（打包审计按退出码判定）。
"""
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path

T0 = time.perf_counter()

ROOT = str(Path(__file__).resolve().parents[2])      # 项目根目录（probe 的上两级），不写死本机路径
Q3 = os.path.join(ROOT, "03_结果", "q3")
Q4 = os.path.join(ROOT, "03_结果", "q4")
DATA = os.path.join(ROOT, "D题", "数据", "无人机应急物资运输基础数据")
LATEX = os.path.join(ROOT, "04_论文", "latex")

TYPES = ["UA", "UB", "UC", "BA", "BB", "BC", "RU", "RE"]
TR_TYPES = TYPES[:6]
TNAME = {"UA": "A型运输无人机", "UB": "B型运输无人机", "UC": "C型运输无人机",
         "BA": "A型电池组", "BB": "B型电池组", "BC": "C型电池组",
         "RU": "中继无人机", "RE": "中继能源组件"}
PHR = {"UA": "A 型运输机", "UB": "B 型运输机", "UC": "C 型运输机", "BA": "A 型电池",
       "BB": "B 型电池", "BC": "C 型电池", "RU": "中继无人机", "RE": "中继能源组件"}
CBAR = 0.5
CS = (0.2, 0.3, 0.5, 0.7, 1.0, math.inf)          # 均衡上限灵敏度
ALT = ("n", "E", "box", "mass")                    # 8.4.1 节的四种对照口径


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ds(x):
    """表值 (s, 1 位小数) -> 整数 0.1 s；断言确为 1 位小数。"""
    v = float(x) * 10.0
    r = int(round(v))
    assert abs(v - r) < 1e-6, x
    return r


def half_up(x):
    return int(math.floor(x + 0.5))


# ---------------------------------------------------------------- 附件数据
def xlsx_rows(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = [list(r) for r in wb.worksheets[0].iter_rows(values_only=True)]
    wb.close()
    return rows


def block_after(rows, pred):
    """返回满足 pred 的表头行，及其后直到首列为空为止的各行。"""
    for i, r in enumerate(rows):
        if pred(r):
            out = []
            for rr in rows[i + 1:]:
                if rr is None or rr[0] is None or str(rr[0]).strip() == "":
                    break
                out.append(rr)
            return r, out
    raise KeyError("header not found")


def load_stock():
    rows = xlsx_rows(os.path.join(DATA, "运输无人机数据.xlsx"))
    _, uavs = block_after(rows, lambda r: r[0] == "无人机编号")
    _, bats = block_after(rows, lambda r: len(r) > 1 and r[1] == "共享电池组总数（组）")
    stock = {"UA": 0, "UB": 0, "UC": 0}
    for r in uavs:
        stock["U" + str(r[1]).strip()] += 1
    for r in bats:
        stock["B" + str(r[0]).strip()] = int(r[1])
    rows = xlsx_rows(os.path.join(DATA, "中继无人机数据.xlsx"))
    hdr, prm = block_after(rows, lambda r: r[0] == "机型编号")
    t_turn = float(prm[0][hdr.index("架次周转时间（s）")])
    _, rus = block_after(rows, lambda r: r[0] == "中继无人机编号")
    _, res = block_after(rows, lambda r: len(r) > 1 and r[1] == "共享能源组件总数（组）")
    stock["RU"] = len(rus)
    stock["RE"] = int(res[0][1])
    rows = xlsx_rows(os.path.join(DATA, "调度中心与服务区.xlsx"))
    _, o = block_after(rows, lambda r: r[0] == "调度中心编号")
    o01 = (float(o[0][2]), float(o[0][3]))
    _, sa = block_after(rows, lambda r: r[0] == "服务区编号")
    coords = {str(r[0]).strip(): (float(r[2]), float(r[3])) for r in sa}
    return {t: stock[t] for t in TYPES}, t_turn, coords, o01


# ---------------------------------------------------------------- 问题三发布表
def load_q3(t_turn):
    notes = []
    tr = []
    for r in read_csv(os.path.join(Q3, "sorties.csv")):
        sites = [s for s in r["访问服务区顺序"].split("-") if s.startswith("S")]
        p = dict(id=r["架次编号"], g=r["机型编号"].strip(), S=ds(r["开始时刻（s）"]),
                 R=ds(r["返回O01时刻（s）"]), F=ds(r["电池充满时刻（s）"]), sites=sites,
                 dur_col=ds(r["往返时间（s）"]), chg=ds(r["充电时长（s）"]),
                 E=float(r["架次能耗（kWh）"]), box=int(r["箱数"]), mass=float(r["总质量（kg）"]))
        if p["R"] - p["S"] != p["dur_col"]:
            notes.append(f"{p['id']}: 返回-开始 != 往返时间列")
        if p["R"] + p["chg"] != p["F"]:
            notes.append(f"{p['id']}: 返回+充电时长={(p['R'] + p['chg']) / 10:.1f} "
                         f"!= 电池充满时刻 {p['F'] / 10:.1f}")
        tr.append(p)
    rl = []
    turn = ds(t_turn)
    for r in read_csv(os.path.join(Q3, "relay_sorties.csv")):
        q = dict(id=r["中继架次编号"], site=r["站名"], S=ds(r["开始时刻（s）"]),
                 R=ds(r["返回O01时刻（s）"]), nxt=ds(r["下一架次最早开始（s）"]),
                 F=ds(r["组件充满时刻（s）"]), chg=ds(r["充电时长（s）"]))
        if q["R"] + turn != q["nxt"]:
            notes.append(f"{q['id']}: 返回+T_turn != 下一架次最早开始")
        if q["R"] + q["chg"] != q["F"]:
            notes.append(f"{q['id']}: 返回+充电时长 != 组件充满时刻")
        rl.append(q)
    ids = {p["id"] for p in tr}
    rids = {q["id"] for q in rl}
    relays_of = {p["id"]: set() for p in tr}
    zero_rows = 0
    for r in read_csv(os.path.join(Q3, "comm_phases.csv")):
        pid = r["运输架次编号"]
        assert pid in ids, pid
        a, b = ds(r["开始时刻（s）"]), ds(r["结束时刻（s）"])
        mode = r["保障方式"].strip()
        if mode == "中继":
            rid = r["中继架次编号"].strip()
            assert rid in rids, rid
            zero_rows += b <= a
            relays_of[pid].add(rid)
        else:
            assert mode == "直连", mode
    if zero_rows:
        notes.append(f"comm_phases 中零/负时长的中继行 {zero_rows} 条")
    relays_1s = {p["id"]: set() for p in tr}
    for r in read_csv(os.path.join(Q3, "comm_status_1s.csv")):
        if r["保障方式"].strip() == "中继":
            relays_1s[r["运输架次编号"]].add(r["中继架次编号"].strip())
    return tr, rl, relays_of, relays_1s, notes


# ---------------------------------------------------------------- 最大重叠数
def omega_sweep(iv):
    """半开区间 [a,b) 的最大重叠数：事件扫描，同一时刻先结束后开始。"""
    ev = []
    for a, b in iv:
        if b > a:
            ev.append((a, 1))
            ev.append((b, -1))
    ev.sort()                       # (t,-1) 排在 (t,+1) 之前
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def omega_left(iv):
    """式 (q4_omega) 右端：只在左端点处计数。"""
    iv = [(a, b) for a, b in iv if b > a]
    return max((sum(1 for a, b in iv if a <= ak < b) for ak, _ in iv), default=0)


def omega(iv):
    w1, w2 = omega_sweep(iv), omega_left(iv)
    assert w1 == w2, (w1, w2, iv)
    return w1


def first_peak(iv):
    """(峰值, 首个达到峰值的基本段, 从该段起连续保持峰值的时段)；基本段 = 相邻事件时刻之间。"""
    iv = [(a, b) for a, b in iv if b > a]
    if not iv:
        return None
    ts = sorted({x for a, b in iv for x in (a, b)})
    seg = [(t0, t1, sum(1 for a, b in iv if a <= t0 < b)) for t0, t1 in zip(ts[:-1], ts[1:])]
    m = max(c for _, _, c in seg)
    assert m == omega(iv)
    i = next(k for k, s in enumerate(seg) if s[2] == m)
    j = i
    while j + 1 < len(seg) and seg[j + 1][2] == m:
        j += 1
    return m, (seg[i][0], seg[i][1]), (seg[i][0], seg[j][1])


def cv(ws):
    k = len(ws)
    m = sum(ws) / k
    return math.sqrt(sum((w - m) ** 2 for w in ws) / k) / m


# ---------------------------------------------------------------- 原子单元
def atomic_units(tr, all_sites):
    parent = {s: s for s in all_sites}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in tr:
        for s in p["sites"][1:]:
            a, b = find(p["sites"][0]), find(s)
            if a != b:
                parent[max(a, b)] = min(a, b)
    comp = {}
    for s in all_sites:
        comp.setdefault(find(s), []).append(s)
    return sorted((sorted(v) for v in comp.values()), key=lambda u: u[0])


# ---------------------------------------------------------------- 模型
class Model:
    """bat_end: 'F' = 电池占用到“电池充满时刻”列（论文口径）；'Rchg' = 返回+充电时长列（对照）。
    relay_src: 'phases' = comm_phases.csv（论文口径）；'1s' = comm_status_1s.csv（对照）。"""

    def __init__(self, bat_end="F", relay_src="phases"):
        self.stock, self.t_turn, self.coords, self.o01 = load_stock()
        self.tr, self.rl, rel_ph, rel_1s, self.notes = load_q3(self.t_turn)
        self.rel_ph, self.rel_1s = rel_ph, rel_1s
        self.relays_of = rel_ph if relay_src == "phases" else rel_1s
        self.bat_end = bat_end
        self.rel = {q["id"]: q for q in self.rl}
        self.sites = sorted(self.coords)
        self.units = atomic_units(self.tr, self.sites)
        self.unit_of_site = {s: i for i, u in enumerate(self.units) for s in u}
        self.unit_of_sortie = {}
        for p in self.tr:
            us = {self.unit_of_site[s] for s in p["sites"]}
            assert len(us) == 1
            self.unit_of_sortie[p["id"]] = us.pop()
        self.cache = {}
        lon0, lat0 = self.o01      # 局部平面投影（km），仅用于第四键 Comp
        k = 6371.0088 * math.pi / 180.0
        self.xy = {s: ((lo - lon0) * k * math.cos(math.radians(lat0)), (la - lat0) * k)
                   for s, (lo, la) in self.coords.items()}
        self.Wall = sum(p["R"] - p["S"] for p in self.tr) / 10.0

    def intervals(self, sorties, relays):
        iv = {}
        for g in "ABC":
            ps = [p for p in sorties if p["g"] == g]
            iv["U" + g] = [(p["S"], p["R"]) for p in ps]
            iv["B" + g] = [(p["S"], p["F"] if self.bat_end == "F" else p["R"] + p["chg"])
                           for p in ps]
        rs = [self.rel[r] for r in sorted(relays)]
        iv["RU"] = [(q["S"], q["nxt"]) for q in rs]
        iv["RE"] = [(q["S"], q["F"]) for q in rs]
        return iv

    def group(self, units):
        key = frozenset(units)
        if key in self.cache:
            return self.cache[key]
        ps = [p for p in self.tr if self.unit_of_sortie[p["id"]] in key]
        relays = set().union(*[self.relays_of[p["id"]] for p in ps]) if ps else set()
        iv = self.intervals(ps, relays)
        sites = [s for u in sorted(key) for s in self.units[u]]      # 按单元顺序
        pts = [self.xy[s] for s in sites]
        cx = sum(x for x, _ in pts) / len(pts)
        cy = sum(y for _, y in pts) / len(pts)
        g = dict(units=key, sites=sites, sorties=[p["id"] for p in ps], relays=sorted(relays),
                 iv=iv, need={t: omega(iv[t]) for t in TYPES},
                 W=sum(p["R"] - p["S"] for p in ps) / 10.0,
                 w_alt=dict(n=len(ps), E=sum(p["E"] for p in ps),
                            box=sum(p["box"] for p in ps), mass=sum(p["mass"] for p in ps)),
                 comp=sum(math.hypot(x - cx, y - cy) for x, y in pts) / len(pts))
        self.cache[key] = g
        return g

    def peaks(self, g):
        if "peak" not in g:
            g["peak"] = {t: first_peak(g["iv"][t]) for t in TYPES}
        return g["peak"]

    def evaluate(self, blocks):
        gs = sorted((self.group(b) for b in blocks), key=lambda g: g["sites"][0])  # G1,G2,… 按最小服务区
        tot_t = {t: sum(g["need"][t] for g in gs) for t in TYPES}
        gap_t = {t: max(0, tot_t[t] - self.stock[t]) for t in TYPES}
        Ws = [g["W"] for g in gs]
        alts = {k: cv([g["w_alt"][k] for g in gs]) for k in ALT}
        alts["W"] = cv(Ws)
        return dict(groups=gs, tot_t=tot_t, gap_t=gap_t, total=sum(tot_t.values()),
                    gap=sum(gap_t.values()), cv=alts["W"], alts=alts,
                    max_share=max(Ws) / sum(Ws), comp=max(g["comp"] for g in gs))

    def decompose(self, ev, N1):
        """命题 8-2：冗余 = 错峰损失 + 副本损失（逐类）。"""
        stag, copy = {}, {}
        for t in TYPES:
            m_sum = omega([x for g in ev["groups"] for x in g["iv"][t]])   # max_tau sum_m f_m
            stag[t] = ev["tot_t"][t] - m_sum
            copy[t] = m_sum - N1[t]
        allr = [set(g["relays"]) for g in ev["groups"]]
        ncopy = sum(len(r) for r in allr) - len(set().union(*allr))
        return stag, copy, ncopy


# ---------------------------------------------------------------- 划分枚举
def partitions_exact(n, K):
    """n 个元素划为恰好 K 个非空块：限制增长串 (restricted growth string)。"""
    a = [0] * n

    def rec(i, m):
        if i == n:
            if m == K:
                yield tuple(a)
            return
        for v in range(min(m + 1, K)):
            m2 = max(m, v + 1)
            if m2 + (n - i - 1) < K:
                continue
            a[i] = v
            yield from rec(i + 1, m2)

    yield from rec(1, 1)


def stirling2(n, K):
    return sum((-1) ** j * math.comb(K, j) * (K - j) ** n for j in range(K + 1)) // math.factorial(K)


def lexkey(ev):
    return (ev["gap"], ev["total"], ev["cv"], ev["comp"])


def pkey_sites(ev):
    return frozenset(frozenset(g["sites"]) for g in ev["groups"])


def fmt_part(ev):
    return " | ".join("{" + ",".join(s[1:] for s in g["sites"]) + "}" for g in ev["groups"])


def pareto_flags(evs):
    """(Gap,总量,CV) 与 (Gap,CV) 两种非支配标记（最小化，弱支配且至少一项严格）。"""
    A = {}
    for e in evs:
        k = (e["gap"], e["total"])
        A[k] = min(A.get(k, math.inf), e["cv"])
    B = {k: min([v for k2, v in A.items() if k2[0] <= k[0] and k2[1] <= k[1] and k2 != k],
                default=math.inf) for k in A}
    p3 = [not (A[(e["gap"], e["total"])] < e["cv"] or B[(e["gap"], e["total"])] <= e["cv"])
          for e in evs]
    Ag = {}
    for e in evs:
        Ag[e["gap"]] = min(Ag.get(e["gap"], math.inf), e["cv"])
    Bg = {g: min([v for g2, v in Ag.items() if g2 < g], default=math.inf) for g in Ag}
    p2 = [not (Ag[e["gap"]] < e["cv"] or Bg[e["gap"]] <= e["cv"]) for e in evs]
    return p3, p2


def enumerate_K(M, K):
    n = len(M.units)
    t1 = time.perf_counter()
    rows = []
    for rgs in partitions_exact(n, K):
        blocks = [frozenset(i for i, v in enumerate(rgs) if v == j) for j in range(K)]
        ev = M.evaluate(blocks)
        rows.append(dict(rgs=rgs, blocks=blocks, ev=ev, key=pkey_sites(ev)))
    dt = time.perf_counter() - t1
    return rows, dt


# ================================================================ 第一阶段
def phase1():
    M = Model()
    OUT = dict(M=M)
    print("=" * 78)
    print("第一阶段：独立计算（仅读问题三发布表与附件）")
    print("库存:", M.stock, " T_turn =", M.t_turn, "s")
    print("表内一致性检查:", "全部一致" if not M.notes else f"{len(M.notes)} 处不一致")
    for s in M.notes:
        print("   ", s)
    print(f"运输架次 {len(M.tr)} 个, 中继架次 {len(M.rl)} 个")
    same_1s = all(M.rel_ph[k] == M.rel_1s[k] for k in M.rel_ph)
    print("各运输架次的中继集合（comm_phases）与逐秒记录一致:", same_1s)
    OUT["same_1s"] = same_1s

    n = len(M.units)
    print(f"\n原子单元 n = {n}:")
    for i, u in enumerate(M.units):
        g = M.group({i})
        nd = g["need"]
        print(f"   u{i + 1:<2} {{{','.join(u)}}}  架次 {len(g['sorties'])}  W={g['W']:.1f}s "
              f"({100 * g['W'] / M.Wall:.2f}%)  单独需求 " + " ".join(str(nd[t]) for t in TYPES)
              + f"  relays={g['relays']}")
    n_multi = sum(1 for u in M.units if len(u) >= 2)
    big = max(range(n), key=lambda i: M.group({i})["W"])
    smax = M.group({big})["W"] / M.Wall
    print(f"   多服务区单元 {n_multi} 个；最大单元占运输机占用时长 {100 * smax:.4f}%  (W 合计 {M.Wall:.1f} s)")
    OUT.update(n_units=n, n_multi=n_multi, smax=smax, big=big)

    e1 = M.evaluate([frozenset(range(n))])
    N1 = e1["tot_t"]
    OUT["N1"], OUT["K1"] = N1, e1
    pk1 = M.peaks(e1["groups"][0])["UA"]
    print("\nK=1 需求:", N1, " 合计", e1["total"], " 缺口", e1["gap"])
    print(f"   K=1 A 型运输机峰值 {pk1[0]}：首个基本段 [{pk1[1][0] / 10:.1f}, {pk1[1][1] / 10:.1f})，"
          f"连续保持到 {pk1[2][1] / 10:.1f} s")

    Mb = Model(bat_end="Rchg")        # 对照：电池占用到 返回+充电时长
    Mr = Model(relay_src="1s")        # 对照：中继集合取逐秒记录
    res = {}
    for K in (2, 3):
        rows, dt = enumerate_K(M, K)
        evs = [r["ev"] for r in rows]
        p3, p2 = pareto_flags(evs)
        for r, a, b in zip(rows, p3, p2):
            r["p3"], r["p2"] = a, b
            r["ev"]["red"] = r["ev"]["total"] - sum(N1.values())
        srt = sorted(rows, key=lambda r: lexkey(r["ev"]))
        for i, r in enumerate(srt):
            r["rank"] = i + 1
        ties_all = sum(1 for a, b in zip(srt, srt[1:])
                       if lexkey(a["ev"])[:2] == lexkey(b["ev"])[:2]
                       and abs(a["ev"]["cv"] - b["ev"]["cv"]) <= 1e-12)
        feas = [r for r in srt if r["ev"]["cv"] <= CBAR]
        best = feas[0]
        k0 = lexkey(best["ev"])
        same_gt = [r for r in feas if (r["ev"]["gap"], r["ev"]["total"]) == k0[:2]]
        minres = srt[0]
        balanced = min(rows, key=lambda r: (r["ev"]["cv"], r["ev"]["gap"], r["ev"]["total"]))
        sens = {c: next((r for r in srt if r["ev"]["cv"] <= c), None) for c in CS}
        # (Gap, CV) 前沿与拐点（min-max 归一化；欧氏 = L2 最小，Das/NBI = 到两端点连线最远 = L1 最小）
        fr = {}
        for r in rows:
            if r["p2"]:
                k = (r["ev"]["gap"], r["ev"]["cv"])
                if k not in fr or lexkey(r["ev"]) < lexkey(fr[k]["ev"]):
                    fr[k] = r
        front = [fr[k] for k in sorted(fr)]
        g0, g1 = front[0]["ev"]["gap"], front[-1]["ev"]["gap"]
        c0 = min(r["ev"]["cv"] for r in front)
        c1 = max(r["ev"]["cv"] for r in front)

        def nrm(r):
            return ((r["ev"]["gap"] - g0) / (g1 - g0), (r["ev"]["cv"] - c0) / (c1 - c0))

        knee2 = min(front, key=lambda r: math.hypot(*nrm(r)))
        knee1 = min(front, key=lambda r: sum(nrm(r)))
        front_next = max((r for r in front if r["ev"]["gap"] < best["ev"]["gap"]),
                         key=lambda r: r["ev"]["gap"], default=None)
        # 对照口径
        diff_b = diff_r = 0
        for r in rows:
            eb, er = Mb.evaluate(r["blocks"]), Mr.evaluate(r["blocks"])
            diff_b += eb["tot_t"] != r["ev"]["tot_t"]
            diff_r += er["tot_t"] != r["ev"]["tot_t"]
        near = sorted(rows, key=lambda r: abs(r["ev"]["cv"] - CBAR))[:3]

        print("\n" + "-" * 78)
        print(f"K={K}: 分区数 {len(rows)} (S({n},{K})={stirling2(n, K)})，CV<=0.5 可行 {len(feas)}，"
              f"枚举+评价 {dt * 1000:.0f} ms")
        print(f"   全部分区中前三键 (Gap,总量,CV) 完全相同的相邻对: {ties_all}")
        print(f"   字典序最优: {fmt_part(best['ev'])}")
        print(f"   (Gap, 总量, CV, Comp) = ({k0[0]}, {k0[1]}, {k0[2]:.12f}, {k0[3]:.4f} km)")
        print(f"   与最优同 (Gap,总量) 的可行分区 {len(same_gt)} 个:")
        for r in same_gt[:4]:
            e = r["ev"]
            print(f"      CV={e['cv']:.6f} Comp={e['comp']:.4f} 替代口径 CV n/E/box/mass="
                  + "/".join(f"{e['alts'][k]:.3f}" for k in ALT) + f"  {fmt_part(e)}")
        print("   可行分区按 (Gap,总量,CV) 前 5:")
        for r in feas[:5]:
            e = r["ev"]
            print(f"      Gap={e['gap']} 总量={e['total']} CV={e['cv']:.6f}  {fmt_part(e)}")
        stag, copy, ncopy = M.decompose(best["ev"], N1)
        best["dec"] = (stag, copy, ncopy)
        show_eval(M, best["ev"], stag, copy, ncopy)
        print(f"   资源最省端点: Gap={minres['ev']['gap']} 总量={minres['ev']['total']} "
              f"CV={minres['ev']['cv']:.6f}  {fmt_part(minres['ev'])}")
        print(f"   最均衡端点:   Gap={balanced['ev']['gap']} 总量={balanced['ev']['total']} "
              f"CV={balanced['ev']['cv']:.6f}  {fmt_part(balanced['ev'])}")
        print("   均衡上限灵敏度 c -> (Gap, 总量, CV):  " + "；".join(
            f"{c}: ({s['ev']['gap']}, {s['ev']['total']}, {s['ev']['cv']:.4f})" for c, s in sens.items()))
        print(f"   (Gap,CV) 前沿 {len(front)} 点: " + "、".join(
            f"({r['ev']['gap']}, {r['ev']['cv']:.3f})" for r in front))
        print(f"   非支配数 (Gap,总量,CV) {sum(p3)}，(Gap,CV) {sum(p2)}")
        print(f"   拐点[欧氏]: Gap={knee2['ev']['gap']} CV={knee2['ev']['cv']:.4f}；"
              f"拐点[Das/NBI]: Gap={knee1['ev']['gap']} CV={knee1['ev']['cv']:.4f}")
        if front_next:
            print(f"   前沿上缺口更小的相邻点: Gap={front_next['ev']['gap']} 总量={front_next['ev']['total']} "
                  f"CV={front_next['ev']['cv']:.6f}")
        print(f"   对照口径：电池占用改到“返回+充电时长”，需求变化的分区 {diff_b} 个；"
              f"中继集合改用逐秒记录，需求变化的分区 {diff_r} 个")
        print("   CV 最接近 0.5 的分区: " + "；".join(
            f"CV={r['ev']['cv']:.6f} Gap={r['ev']['gap']} 总量={r['ev']['total']}" for r in near))
        res[K] = dict(rows=rows, srt=srt, feas=feas, best=best, minres=minres, balanced=balanced,
                      sens=sens, front=front, knee2=knee2, knee1=knee1, front_next=front_next,
                      same_gt=same_gt, ties_all=ties_all, diff_b=diff_b, diff_r=diff_r, near=near,
                      count=len(rows), nfeas=len(feas), t_ms=dt * 1000,
                      bykey={r["key"]: r for r in rows})
        for fld in ("minres", "balanced"):
            r = res[K][fld]
            r["dec"] = M.decompose(r["ev"], N1)
    OUT["res"] = res
    OUT["lb3"] = (3 * smax - 1) / math.sqrt(2)
    print(f"\n命题 8-3 下界（K=3）: (3 s_max - 1)/sqrt(2) = {OUT['lb3']:.6f}")
    print(f"第一阶段用时 {time.perf_counter() - T0:.2f} s")
    return OUT


def show_eval(M, ev, stag, copy, ncopy, ind="   "):
    print(f"{ind}各组（UA UB UC | BA BB BC | RU RE）:")
    for i, g in enumerate(ev["groups"]):
        nd = g["need"]
        print(f"{ind}   G{i + 1} {{{','.join(s[1:] for s in g['sites'])}}} 架次 {len(g['sorties'])} "
              f"占比 {100 * g['W'] / M.Wall:.4f}%  {nd['UA']} {nd['UB']} {nd['UC']} | "
              f"{nd['BA']} {nd['BB']} {nd['BC']} | {nd['RU']} {nd['RE']}  relays={g['relays']}")
    tt, gt = ev["tot_t"], ev["gap_t"]
    print(f"{ind}   需求合计 " + " ".join(f"{t}={tt[t]}" for t in TYPES) + f"  总量 {ev['total']}")
    print(f"{ind}   缺口     " + " ".join(f"{t}={gt[t]}" for t in TYPES) + f"  Gap {ev['gap']}")
    print(f"{ind}   冗余 {ev['red']} = 错峰 {sum(stag.values())} + 副本 {sum(copy.values())}；"
          f"多出中继副本 {ncopy}；CV={ev['cv']:.12f}；最大组/平均 "
          f"{max(g['W'] for g in ev['groups']) * len(ev['groups']) / M.Wall:.4f}")
    print(f"{ind}   替代口径 CV: " + ", ".join(f"{k}={ev['alts'][k]:.6f}" for k in ALT))


# ================================================================ 第二阶段
class Tally:
    def __init__(self, name):
        self.name, self.n, self.bad = name, 0, []

    def eq(self, label, mine, theirs):
        self.n += 1
        if mine != theirs:
            self.bad.append(f"{label}: 复核 {mine!r} / 团队 {theirs!r}")

    def near(self, label, mine, theirs, tol):
        self.n += 1
        try:
            ok = abs(float(mine) - float(theirs)) <= tol
        except (TypeError, ValueError):
            ok = False
        if not ok:
            self.bad.append(f"{label}: 复核 {mine!r} / 团队 {theirs!r} (容差 {tol:g})")

    def report(self, maxshow=30):
        print(f"  [{self.name}] 比对 {self.n} 项，不符 {len(self.bad)} 项")
        for s in self.bad[:maxshow]:
            print("      ", s)
        if len(self.bad) > maxshow:
            print(f"       ……另 {len(self.bad) - maxshow} 项")


def parse_part(s):
    return frozenset(frozenset(x.strip() for x in blk.split(",") if x.strip())
                     for blk in s.split("|") if blk.strip())


def relset(s):
    return {x.strip() for x in s.split(",") if x.strip()}


def cmp_group_fields(T, L, g, r, cols):
    """cols: 列名映射；逐组比对需求、架次数、占用时长、能耗、箱数、质量、中继集合。"""
    for t in TYPES:
        T.eq(f"{L} {t}", g["need"][t], int(r[cols[t]]))
    T.eq(f"{L} 架次数", len(g["sorties"]), int(float(r["运输架次数"])))
    T.near(f"{L} 占用时长", g["W"], r["运输机占用时长_s"], 0.05 + 1e-9)
    T.near(f"{L} 能耗", g["w_alt"]["E"], r["运输能耗_kWh"], 0.005 + 1e-9)
    T.near(f"{L} 箱数", g["w_alt"]["box"], r["箱数"], 1e-9)
    T.near(f"{L} 质量", g["w_alt"]["mass"], r["交付质量_kg"], 1e-6)


def cmp_units(M):
    T = Tally("q4_units.csv 单元单独需求")
    rows = read_csv(os.path.join(Q4, "q4_units.csv"))
    T.eq("单元数", len(M.units), len(rows))
    for r in rows:
        sites = frozenset(r["服务区"].split(","))
        us = [i for i, u in enumerate(M.units) if frozenset(u) == sites]
        if not us:
            T.eq(f"单元 {r['单元']}", None, sorted(sites))
            continue
        g = M.group({us[0]})
        L = "单元{" + ",".join(sorted(sites)) + "}"
        cmp_group_fields(T, L, g, r, {t: TNAME[t] + "(单独)" for t in TYPES})
        T.eq(f"{L} 中继", set(g["relays"]), relset(r["所需中继架次"]))
    return T


def cmp_partition(OUT):
    T = Tally("q4_partition.csv 主方案")
    rows = read_csv(os.path.join(Q4, "q4_partition.csv"))
    for K in (2, 3):
        rk = [r for r in rows if r["K（2或3）"].strip() == str(K)]
        best = OUT["res"][K]["best"]
        T.eq(f"K={K} 主方案分区 = 本复核字典序最优", best["key"], frozenset(
            frozenset(r["服务区列表"].split(",")) for r in rk))
        gmap = {frozenset(g["sites"]): (i, g) for i, g in enumerate(best["ev"]["groups"])}
        for r in rk:
            ig = gmap.get(frozenset(r["服务区列表"].split(",")))
            if ig is None:
                continue
            i, g = ig
            T.eq(f"K={K} {r['任务组编号']} 组号", f"G{i + 1}", r["任务组编号"])
            for t in TYPES:
                T.eq(f"K={K} {r['任务组编号']} {t}", g["need"][t], int(r[TNAME[t] + "数"]))
    return T


def cmp_group_detail(M, OUT):
    T = Tally("q4_group_detail.csv 主方案/两端点逐组")
    rows = read_csv(os.path.join(Q4, "q4_group_detail.csv"))
    for K in (2, 3):
        for lab, fld in (("主方案", "best"), ("资源最省端点", "minres"), ("最均衡端点", "balanced")):
            rk = [r for r in rows if r["K"].strip() == str(K) and r["方案"].startswith(lab)]
            mine = OUT["res"][K][fld]
            T.eq(f"K={K} {lab} 分区", mine["key"],
                 frozenset(frozenset(r["服务区"].split(",")) for r in rk))
            gmap = {frozenset(g["sites"]): g for g in mine["ev"]["groups"]}
            for r in rk:
                g = gmap.get(frozenset(r["服务区"].split(",")))
                if g is None:
                    continue
                L = f"K={K} {lab} {r['任务组']}"
                cmp_group_fields(T, L, g, r, TNAME)
                T.eq(f"{L} 中继", set(g["relays"]), relset(r["所需中继架次"]))
                pk = M.peaks(g)
                for t in TYPES:
                    s = "" if pk[t] is None else f"[{pk[t][1][0] / 10:.1f},{pk[t][1][1] / 10:.1f})"
                    T.eq(f"{L} {t} 峰值时段", s, r[TNAME[t] + "峰值时段"].strip())
    return T


def cmp_metrics(M, OUT):
    T = Tally("q4_metrics.json")
    d = json.load(open(os.path.join(Q4, "q4_metrics.json"), encoding="utf-8"))
    T.eq("n_units", OUT["n_units"], d["n_units"])
    T.eq("units", sorted(tuple(u) for u in M.units), sorted(tuple(sorted(u)) for u in d["units"]))
    T.eq("relay_sorties", sorted(M.rel), sorted(d["relay_sorties"]))
    T.eq("stock", M.stock, d["stock"])
    T.eq("need_K1", OUT["N1"], d["need_K1"])
    for K in (2, 3):
        dk, RK = d["K"][str(K)], OUT["res"][K]
        T.eq(f"K={K} n_partitions", RK["count"], dk["n_partitions"])
        T.eq(f"K={K} n_pareto", sum(r["p3"] for r in RK["rows"]), dk["n_pareto"])
        T.eq(f"K={K} n_front_gap_cv", sum(r["p2"] for r in RK["rows"]), dk["n_front_gap_cv"])
        T.eq(f"K={K} min_gap_any", min(r["ev"]["gap"] for r in RK["rows"]), dk["min_gap_any"])
        T.near(f"K={K} min_cv_any", min(r["ev"]["cv"] for r in RK["rows"]), dk["min_cv_any"], 1e-9)
        T.eq(f"K={K} main_equals_knee", RK["best"]["key"] == RK["knee2"]["key"], dk["main_equals_knee"])
        T.eq(f"K={K} main_equals_knee_nbi", RK["best"]["key"] == RK["knee1"]["key"],
             dk["main_equals_knee_nbi"])
        for name, fld in (("main", "best"), ("minres", "minres"), ("balanced", "balanced"),
                          ("knee", "knee2"), ("knee_nbi", "knee1")):
            tk = frozenset(frozenset(g) for g in dk[name]["groups"])
            T.eq(f"K={K} {name} 分区", RK[fld]["key"], tk)
            row = RK["bykey"].get(tk)
            if row is None:
                continue
            ev, L, x = row["ev"], f"K={K} {name}", dk[name]
            for t in TYPES:
                T.eq(f"{L} need.{t}", ev["tot_t"][t], x["need"][t])
                T.eq(f"{L} gap.{t}", ev["gap_t"][t], x["gap"][t])
                T.eq(f"{L} redundancy.{t}", ev["tot_t"][t] - OUT["N1"][t], x["redundancy"][t])
            T.eq(f"{L} gap_sum", ev["gap"], x["gap_sum"])
            T.eq(f"{L} total", ev["total"], x["total"])
            T.eq(f"{L} redundancy_sum", ev["red"], x["redundancy_sum"])
            T.near(f"{L} cv_uav_time", ev["cv"], x["cv_uav_time"], 1e-9)
            T.near(f"{L} max_share", ev["max_share"], x["max_share"], 1e-9)
            for k, kk in (("n", "sorties"), ("W", "uav_time"), ("E", "energy"), ("box", "boxes"),
                          ("mass", "mass")):
                T.near(f"{L} cv_all.{kk}", ev["alts"][k], x["cv_all"][kk], 1e-9)
        for meth, fld in (("★精确穷举[规则B]", "best"), ("CP-SAT分区模型[规则B]", "best"),
                          ("★精确穷举[规则A]", "minres"), ("CP-SAT分区模型[规则A]", "minres")):
            x = d["methods"].get(f"K{K}-{meth}")
            ev = RK[fld]["ev"]
            if x is None:
                T.eq(f"methods K{K}-{meth}", "存在", None)
                continue
            T.eq(f"methods K{K}-{meth} gap", ev["gap"], x["gap"])
            T.eq(f"methods K{K}-{meth} total", ev["total"], x["total"])
            T.near(f"methods K{K}-{meth} cv", ev["cv"], x["cv"], 1e-9)
    return T


def cmp_all_partitions(OUT, K):
    T = Tally(f"partition_K{K}.csv 全部分区")
    RK = OUT["res"][K]
    rows = read_csv(os.path.join(Q4, f"partition_K{K}.csv"))
    T.eq("行数", len(rows), RK["count"])
    seen, dcomp, labels = set(), 0.0, {}
    for r in rows:
        key = parse_part(r["分区(组间用|分隔)"])
        row = RK["bykey"].get(key)
        if row is None:
            T.eq("分区存在", None, r["分区(组间用|分隔)"])
            continue
        seen.add(key)
        ev, L = row["ev"], f"#{r['字典序名次']}"
        T.eq(L + " 字典序名次", row["rank"], int(r["字典序名次"]))
        T.eq(L + " 缺口", ev["gap"], int(r["缺口总量"]))
        T.eq(L + " 总量", ev["total"], int(r["资源总量"]))
        T.eq(L + " 冗余", ev["red"], int(r["冗余总量"]))
        T.near(L + " CV", ev["cv"], r["运输机占用时长CV"], 1e-9)
        T.near(L + " 最大组占比", ev["max_share"], r["最大组占比"], 1e-9)
        T.eq(L + " 满足CV≤0.5", ev["cv"] <= CBAR, r["满足CV≤0.5"].strip() == "是")
        T.eq(L + " Pareto(缺口,总量,CV)", row["p3"], r["Pareto(缺口,总量,CV)"].strip() == "是")
        T.eq(L + " Pareto(缺口,CV)", row["p2"], r["Pareto(缺口,CV)"].strip() == "是")
        for t in TYPES:
            T.eq(f"{L} {t}需求", ev["tot_t"][t], int(r[TNAME[t] + "需求"]))
            T.eq(f"{L} {t}缺口", ev["gap_t"][t], int(r[TNAME[t] + "缺口"]))
        for k, col in (("n", "CV_运输架次数"), ("W", "CV_运输机占用时长_s"), ("E", "CV_运输能耗_kWh"),
                       ("box", "CV_箱数"), ("mass", "CV_交付质量_kg")):
            T.near(f"{L} {col}", ev["alts"][k], r[col], 1e-9)
        dcomp = max(dcomp, abs(ev["comp"] - float(r["紧凑度_km"])))
        if r["选中方案"].strip():
            labels.setdefault(r["选中方案"].strip(), []).append(key)
        if r["前沿拐点"].strip():
            labels.setdefault("前沿拐点=" + r["前沿拐点"].strip(), []).append(key)
    T.eq("覆盖全部分区", len(seen), RK["count"])
    want = {"主方案": RK["best"]["key"], "资源最省端点": RK["minres"]["key"],
            "最均衡端点": RK["balanced"]["key"], "前沿拐点=": RK["knee2"]["key"]}
    for lab, keys in labels.items():
        for w, k in want.items():
            if lab.startswith(w):
                T.eq(f"标注“{lab}”的分区", k, keys[0] if len(keys) == 1 else keys)
    return T, dcomp, labels


def cmp_sens(OUT):
    T = Tally("q4_cv_sensitivity.csv")
    for r in read_csv(os.path.join(Q4, "q4_cv_sensitivity.csv")):
        K = int(r["K"])
        c = math.inf if r["CV上限"].strip() in ("∞", "inf") else float(r["CV上限"])
        s = OUT["res"][K]["sens"][c]
        L = f"K={K} c={r['CV上限']}"
        T.eq(L + " 分区", s["key"], parse_part(r["分区"]))
        T.eq(L + " 缺口", s["ev"]["gap"], int(r["缺口总量"]))
        T.eq(L + " 总量", s["ev"]["total"], int(r["资源总量"]))
        T.eq(L + " 冗余", s["ev"]["red"], int(r["冗余总量"]))
        T.near(L + " CV", s["ev"]["cv"], r["CV"], 1e-9)
        T.near(L + " 最大组占比", s["ev"]["max_share"], r["最大组占比"], 1e-9)
    return T


# ---------------------------------------------------------------- 论文数字 (numbers_q4.json)
def flatten(d, p=""):
    out = {}
    for k, v in d.items():
        kk = f"{p}.{k}" if p else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, kk))
        else:
            out[kk] = v
    return out


def bold(x):
    return f"**{x}**" if x > 0 else "0"


def paper_expect(M, OUT):
    """论文 \\val{q4.*} 中可由本复核独立给出的键 -> (类型, 值)。"""
    E, res, N1, st = {}, OUT["res"], OUT["N1"], M.stock

    def trip(d, ts):
        return "/".join(str(d[t]) for t in ts)

    E["n_units"] = ("int", OUT["n_units"])
    E["n_multi"] = ("int", OUT["n_multi"])
    E["n_single"] = ("int", OUT["n_units"] - OUT["n_multi"])
    E["n_sortie"] = ("int", len(M.tr))
    E["n_relay"] = ("int", len(M.rl))
    E["S.2"], E["S.3"] = ("int", res[2]["count"]), ("int", res[3]["count"])
    E["S15.2"], E["S15.3"] = ("int", stirling2(15, 2)), ("int", stirling2(15, 3))
    E["W_total"] = ("num", M.Wall)
    bg = M.group({OUT["big"]})
    E["big.sites"] = ("str", "、".join(M.units[OUT["big"]]))
    E["big.nsortie"] = ("int", len(bg["sorties"]))
    E["big.share"] = ("num", 100 * OUT["smax"])
    E["big.smax"] = ("num", OUT["smax"])
    for i, u in enumerate(M.units):
        g = M.group({i})
        E[f"unit.{i + 1}.sites"] = ("str", "、".join(u))
        E[f"unit.{i + 1}.nsortie"] = ("int", len(g["sorties"]))
        E[f"unit.{i + 1}.share"] = ("num", 100 * g["W"] / M.Wall)
        E[f"unit.{i + 1}.relays"] = ("str", ",".join(g["relays"]) or "—")
    for t in TYPES:
        E[f"stock.{t}"] = ("int", st[t])
        E[f"K1.{t}"] = ("int", N1[t])
    E["stock.U3"], E["stock.B3"] = ("str", trip(st, TYPES[:3])), ("str", trip(st, TYPES[3:6]))
    E["stock.total"] = ("int", sum(st.values()))
    E["K1.U3"], E["K1.B3"] = ("str", trip(N1, TYPES[:3])), ("str", trip(N1, TYPES[3:6]))
    E["K1.total"] = ("int", sum(N1.values()))
    E["K1.slack_RE"] = ("int", st["RE"] - N1["RE"])
    for K in (2, 3):
        RK = res[K]
        for fld, nm in (("best", "main"), ("minres", "minres"), ("balanced", "balanced")):
            ev = RK[fld]["ev"]
            stag, copy, ncopy = RK[fld]["dec"]
            p = f"K{K}.{nm}."
            for k, v in (("gap", ev["gap"]), ("total", ev["total"]), ("red", ev["red"]),
                         ("stag", sum(stag.values())), ("copy", sum(copy.values())),
                         ("ncopy", ncopy), ("ntype_gap", sum(ev["gap_t"][t] > 0 for t in TYPES)),
                         ("gap_tr", sum(ev["gap_t"][t] for t in TR_TYPES)),
                         ("gap_rel", ev["gap_t"]["RU"] + ev["gap_t"]["RE"]),
                         ("stag_tr", sum(stag[t] for t in TR_TYPES)),
                         ("copy_rel", copy["RU"] + copy["RE"])):
                E[p + k] = ("int", v)
            E[p + "cv"] = ("num", ev["cv"])
            E[p + "share"] = ("num", 100 * ev["max_share"])
            Ws = [g["W"] for g in ev["groups"]]
            if fld == "best":                     # 团队只对主方案给出这两个比值
                E[p + "ratio_avg"] = ("num", max(Ws) * K / sum(Ws))
                E[p + "ratio_bs"] = ("num", max(Ws) / min(Ws))
            E[p + "U3"], E[p + "B3"] = ("str", trip(ev["tot_t"], TYPES[:3])), ("str", trip(ev["tot_t"], TYPES[3:6]))
            E[p + "gU3"] = ("str", "/".join(bold(ev["gap_t"][t]) for t in TYPES[:3]))
            E[p + "gB3"] = ("str", "/".join(bold(ev["gap_t"][t]) for t in TYPES[3:6]))
            E[p + "gRU"], E[p + "gRE"] = ("str", bold(ev["gap_t"]["RU"])), ("str", bold(ev["gap_t"]["RE"]))
            for t in TYPES:
                E[p + "need." + t] = ("int", ev["tot_t"][t])
                E[p + "gapt." + t] = ("int", ev["gap_t"][t])
                E[p + "redt." + t] = ("int", ev["tot_t"][t] - N1[t])
                E[p + "stagt." + t] = ("int", stag[t])
                E[p + "copyt." + t] = ("int", copy[t])
            E[p + "gap_phr"] = ("str", "、".join(f"{PHR[t]} {ev['gap_t'][t]}" for t in TYPES
                                                if ev["gap_t"][t] > 0))
            for k, kk in (("n", "sorties"), ("W", "uav_time"), ("E", "energy"), ("box", "boxes"),
                          ("mass", "mass")):
                E[p + "cvall." + kk] = ("num", ev["alts"][k])
            E[p + "cvall_min"] = ("num", min(ev["alts"][k] for k in ALT))
            E[p + "cvall_max"] = ("num", max(ev["alts"][k] for k in ALT))
            E[p + "groups"] = ("partset", RK[fld]["key"])
        ev = RK["best"]["ev"]
        for i, g in enumerate(ev["groups"]):
            q = f"K{K}.G.G{i + 1}."
            E[q + "sites"] = ("str", "、".join(g["sites"]))
            E[q + "nsortie"] = ("int", len(g["sorties"]))
            E[q + "share"] = ("num", 100 * g["W"] / M.Wall)
            E[q + "relays"] = ("str", ",".join(g["relays"]))
            E[q + "nrelay"] = ("int", len(g["relays"]))
            for t in TYPES:
                E[q + t] = ("int", g["need"][t])
            E[q + "U3"], E[q + "B3"] = ("str", trip(g["need"], TYPES[:3])), ("str", trip(g["need"], TYPES[3:6]))
        # A 型运输机的错峰示例（8.6.3 节）
        pk1 = M.peaks(OUT["K1"]["groups"][0])["UA"]
        p = f"K{K}.main.ex."
        E[p + "pk"] = ("int", pk1[0])
        E[p + "a"], E[p + "b"] = ("int", half_up(pk1[1][0] / 10)), ("int", half_up(pk1[1][1] / 10))
        E[p + "stock"], E[p + "sum"] = ("int", st["UA"]), ("int", ev["tot_t"]["UA"])
        parts, peaks = [], []
        for i, g in enumerate(ev["groups"]):
            pk = M.peaks(g)["UA"]
            if pk is None:
                continue
            peaks.append(str(pk[0]))
            parts.append(f"G{i + 1} 的峰值 {pk[0]} 出现在 [{half_up(pk[1][0] / 10)}, "
                         f"{half_up(pk[1][1] / 10)}) s")
        E[p + "peaks"], E[p + "groups"] = ("str", "+".join(peaks)), ("str", "，".join(parts))
        # 资源最省端点中的小组
        mr = RK["minres"]["ev"]
        small = [g for g in mr["groups"] if g is not max(mr["groups"], key=lambda g: g["W"])]
        E[f"K{K}.minres.small_share"] = ("num", 100 * sum(g["W"] for g in small) / M.Wall)
        E[f"K{K}.minres.small_nsortie"] = ("int", sum(len(g["sorties"]) for g in small))
        E[f"K{K}.minres.small_g"] = ("partset_braces", frozenset(frozenset(g["sites"]) for g in small))
        if K == 2:
            E["K2.minres.small"] = ("str", "、".join(small[0]["sites"]))
        # 前沿、拐点、灵敏度、代价
        E[f"K{K}.n_feas"] = ("int", RK["nfeas"])
        E[f"K{K}.feas_pct"] = ("num", 100 * RK["nfeas"] / RK["count"])
        E[f"K{K}.n_front"] = ("int", len(RK["front"]))
        E[f"K{K}.n_pareto"] = ("int", sum(r["p3"] for r in RK["rows"]))
        E[f"K{K}.min_cv"] = ("num", min(r["ev"]["cv"] for r in RK["rows"]))
        E[f"K{K}.min_gap"] = ("int", min(r["ev"]["gap"] for r in RK["rows"]))
        E[f"K{K}.front"] = ("front", [(r["ev"]["gap"], r["ev"]["cv"]) for r in RK["front"]])
        if RK["front_next"]:
            fn = RK["front_next"]["ev"]
            E[f"K{K}.front_next.gap"], E[f"K{K}.front_next.total"] = ("int", fn["gap"]), ("int", fn["total"])
            E[f"K{K}.front_next.cv"] = ("num", fn["cv"])
        for fld, nm in (("knee2", "knee"), ("knee1", "knee_nbi")):
            kv = RK[fld]["ev"]
            E[f"K{K}.{nm}.gap"], E[f"K{K}.{nm}.total"] = ("int", kv["gap"]), ("int", kv["total"])
            E[f"K{K}.{nm}.cv"] = ("num", kv["cv"])
            E[f"K{K}.{nm}.groups"] = ("partset", RK[fld]["key"])
        b, mr, bl = RK["best"]["ev"], RK["minres"]["ev"], RK["balanced"]["ev"]
        E[f"K{K}.cost.d1gap"] = ("int", b["gap"] - mr["gap"])
        E[f"K{K}.cost.d1cv"] = ("num", mr["cv"] - b["cv"])
        E[f"K{K}.cost.r1"] = ("num", (mr["cv"] - b["cv"]) / (b["gap"] - mr["gap"]))
        E[f"K{K}.cost.d2gap"] = ("int", bl["gap"] - b["gap"])
        E[f"K{K}.cost.d2cv"] = ("num", b["cv"] - bl["cv"])
        E[f"K{K}.cost.r2"] = ("num", (b["cv"] - bl["cv"]) / (bl["gap"] - b["gap"]))
        for c in CS:
            lab = "inf" if c == math.inf else ("1" if c == 1.0 else str(c).replace(".", "_"))
            s = RK["sens"][c]["ev"]
            E[f"sens.K{K}.{lab}.gap"], E[f"sens.K{K}.{lab}.total"] = ("int", s["gap"]), ("int", s["total"])
            E[f"sens.K{K}.{lab}.cv"] = ("num", s["cv"])
        for m, fld in (("exactB", "best"), ("cpB", "best"), ("exactA", "minres"), ("cpA", "minres")):
            e = RK[fld]["ev"]
            E[f"m.K{K}.{m}.gap"], E[f"m.K{K}.{m}.total"] = ("int", e["gap"]), ("int", e["total"])
            E[f"m.K{K}.{m}.cv"] = ("num", e["cv"])
    E["lb.K3"] = ("num", OUT["lb3"])
    E["thr.K2smax"], E["thr.K2ratio"] = ("num", 1.5 / 2), ("num", 0.75 / 0.25)
    E["thr.K2avg"] = ("num", 1.5)
    E["thr.K3smax"] = ("num", (1 + 0.5 * math.sqrt(2)) / 3)
    E["thr.K3ratio"] = ("num", 1 + 0.5 * math.sqrt(2))
    b2, b3 = res[2]["best"]["ev"], res[3]["best"]["ev"]
    E["cmp23.dgap"], E["cmp23.dtotal"] = ("int", b3["gap"] - b2["gap"]), ("int", b3["total"] - b2["total"])
    E["cmp23.dred"] = ("int", b3["red"] - b2["red"])
    E["cmp23.red_ratio"] = ("num", b3["red"] / b2["red"])
    E["cmp23.only3"] = ("str", "、".join(PHR[t] for t in TYPES
                                        if b3["gap_t"][t] > 0 and b2["gap_t"][t] == 0))
    E["bal.feas2"] = ("num", 100 * res[2]["nfeas"] / res[2]["count"])
    E["bal.feas3"] = ("num", 100 * res[3]["nfeas"] / res[3]["count"])
    E["bal.n2"], E["bal.n3"] = ("int", res[2]["count"]), ("int", res[3]["count"])
    return E


def parse_groups_str(s):
    """'{S001、S002}｜{S003}' 或 '{S015}、{S010、S014}' -> frozenset(frozenset)。"""
    return frozenset(frozenset(x for x in re.split("[、,]", m) if x)
                     for m in re.findall(r"\{([^}]*)\}", s))


def check_paper(M, OUT):
    T = Tally("论文 numbers_q4.json（\\val{q4.*}）")
    nd = os.path.join(LATEX, "numbers")
    P = flatten(json.load(open(os.path.join(nd, "numbers_q4.json"), encoding="utf-8")))
    w4p = os.path.join(nd, "numbers_q4__w4.json")
    if os.path.exists(w4p):
        P.update(flatten(json.load(open(w4p, encoding="utf-8"))))
    used = set()
    for fn in os.listdir(os.path.join(LATEX, "sections")):
        if fn.endswith(".tex"):
            txt = open(os.path.join(LATEX, "sections", fn), encoding="utf-8").read()
            used |= set(re.findall(r"\\val\{q4\.([^}]+)\}", txt))
    E = paper_expect(M, OUT)
    missing, borderline = [], []
    n_used = 0
    for k, (kind, mine) in sorted(E.items()):
        tag = "（正文使用）" if k in used else ""
        n_used += k in used
        if k not in P:
            missing.append(k + tag)
            continue
        v = P[k]
        L = f"q4.{k}{tag}"
        if kind == "int":
            try:
                T.eq(L, mine, int(str(v)))
            except ValueError:
                T.eq(L, mine, v)
        elif kind == "num":
            s = str(v).strip()
            dec = len(s.split(".")[1]) if "." in s else 0
            half = 0.5 * 10 ** (-dec)
            try:
                diff = abs(mine - float(s))
            except ValueError:
                T.eq(L, mine, v)
                continue
            T.n += 1
            if diff > half + 1e-9:
                T.bad.append(f"{L}: 复核 {mine:.6f} 舍入后应为 {mine:.{dec}f} / 论文 {s}")
            elif abs(diff - half) < 1e-7:
                borderline.append(f"{L}: 复核 {mine!r} 恰在舍入边界, 论文 {s}")
        elif kind == "str":
            T.eq(L, mine, str(v))
        elif kind in ("partset", "partset_braces"):
            T.eq(L, mine, parse_groups_str(str(v)))
        elif kind == "front":
            pts = [(int(a), float(b)) for a, b in re.findall(r"\((\d+),\s*([\d.]+)\)", str(v))]
            T.n += 1
            ok = len(pts) == len(mine) and all(a == g and abs(b - c) <= 0.0005 + 1e-9
                                               for (a, b), (g, c) in zip(pts, mine))
            if not ok:
                T.bad.append(f"{L}: 复核 {[(g, round(c, 3)) for g, c in mine]} / 论文 {v}")
    unverified = sorted(k for k in used if k not in E)
    return T, missing, borderline, n_used, len(used), unverified


def phase2(OUT):
    M = OUT["M"]
    print("\n" + "=" * 78)
    print("第二阶段：与团队结果对照")
    tallies = [cmp_units(M), cmp_partition(OUT), cmp_group_detail(M, OUT), cmp_metrics(M, OUT)]
    dcomp = {}
    for K in (2, 3):
        T, dc, labels = cmp_all_partitions(OUT, K)
        tallies.append(T)
        dcomp[K] = dc
        print(f"  partition_K{K}.csv 中的标注: " + "；".join(
            f"{lab} x{len(v)}" for lab, v in labels.items()))
    tallies.append(cmp_sens(OUT))
    for T in tallies:
        T.report()
    print(f"  紧凑度 Comp 与团队的最大绝对差: K=2 {dcomp[2]:.4f} km, K=3 {dcomp[3]:.4f} km"
          f"（距离口径不同；前三键无并列，Comp 从未参与决胜）")
    npath = os.path.join(LATEX, "numbers", "numbers_q4.json")
    if os.path.exists(npath):
        mt = os.path.getmtime(npath)
        T, missing, borderline, n_used, n_used_all, unverified = check_paper(M, OUT)
        print(f"\n  numbers_q4.json 修改时间 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mt))}")
        T.report(60)
        print(f"  已复核的键中正文使用 {n_used} 个（正文共用 q4 键 {n_used_all} 个）；"
              f"复核表中有而 json 中缺的键 {len(missing)} 个: {missing}")
        if borderline:
            print("  舍入边界: " + "；".join(borderline))
        print(f"  正文使用但本复核未覆盖的键 {len(unverified)} 个: " + " ".join(unverified))
        tallies.append(T)
    else:                                           # 提交的程序包不含论文源文件
        print("\n  未找到 04_论文/latex/numbers/numbers_q4.json，跳过论文数字的比对")
    nbad = sum(len(t.bad) for t in tallies)
    ntot = sum(t.n for t in tallies)
    print(f"\n第二阶段合计：比对 {ntot} 项，不符 {nbad} 项")
    return nbad


if __name__ == "__main__":
    OUT = phase1()
    nbad = 0
    if "--no-compare" not in sys.argv:
        nbad = phase2(OUT)
    print(f"\n总用时 {time.perf_counter() - T0:.2f} s")
    sys.exit(1 if nbad else 0)
