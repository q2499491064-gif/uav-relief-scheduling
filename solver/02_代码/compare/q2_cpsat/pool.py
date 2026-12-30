# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""M3 集合划分数学启发式：候选架次池。

货箱类（交换论证）：同一服务区、同一物资类型、且优先系数 / 期望送达时间 / 硬时限都相同的货箱，
质量与体积也相同，在架次物理剖面、交付指标和全部约束中完全可以互换。按"货箱类"聚合后，
一个候选架次（列）由 (机型 g, 访问顺序 route, 各类箱数 cnt) 唯一确定；80 箱归并为 61 类。
集合划分约束 Σ_{c∋b} x_c = 1 相应写成 Σ_c a_{ck} x_c = m_k（m_k 为第 k 类的箱数），两者等价，
且消除了同类货箱互换带来的对称性（例如 S001 的 7 箱非首批饮用水）。

池的来源（src 标签）：
  base   构造基线 q2.construct.construct() 的全部架次
  s1     单站架次：各机型、各服务区全部可行的子多重集（完全枚举）
  s2     两站架次：站间距 ≤ R2；A/B 型完全枚举，C 型只保留"极大 + 装载率 ≥ 0.85"的组合
  s3     三站架次：A/B 型用"小批量菜单"，C 型用"首批/紧迫菜单"
  s4     四站架次：只含首批小批量（MED、MED+首批饮用水）的邻近服务区组合
  ext:*  外部池（ALNS pool.json、NSGA-II / ALNS 导出的 sorties.csv 等）
  nb     邻域补列（model.py 迭代时围绕当前最优解生成：合并、拆分、换型、单箱移动）
多站组合的访问顺序：枚举全部排列，保留能耗最低的可行排列；若"加权交付偏移最小"的排列不同，也一并保留。
所有列都用 q2.core.Sortie 构造，只保留 .feasible 的；按 (g, route, cnt) 去重。
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from common import scenario as sc  # noqa: E402
from common.geo import leg_geom  # noqa: E402
from q2.core import TYPES, Sortie  # noqa: E402

TOL = 1e-9
RESULTS = CODE.parent / '03_结果'


# ============================================================================ 货箱类
def _ckey(b):
    bx = sc.BOXES[b]
    return (bx.site, bx.cat, bx.pri, bx.due, bx.hard_dl)


CLS, CLS_BOXES, CLASS_OF = [], [], {}
for _b in sc.BOX_IDS:
    _k = _ckey(_b)
    if _k not in CLS:
        CLS.append(_k)
        CLS_BOXES.append([])
    CLS_BOXES[CLS.index(_k)].append(_b)
    CLASS_OF[_b] = CLS.index(_k)
NCLS = len(CLS)
SITE = [k[0] for k in CLS]
MULT = [len(v) for v in CLS_BOXES]
MASS = [sc.BOXES[v[0]].w for v in CLS_BOXES]
VOL = [sc.BOXES[v[0]].v for v in CLS_BOXES]
PRI = [sc.BOXES[v[0]].pri for v in CLS_BOXES]
DUE = [sc.BOXES[v[0]].due for v in CLS_BOXES]
HARD = [sc.BOXES[v[0]].hard_dl for v in CLS_BOXES]
CAT = [sc.BOXES[v[0]].cat for v in CLS_BOXES]
SITE_CLS = {s: sorted([k for k in range(NCLS) if SITE[k] == s], key=lambda k: (HARD[k], DUE[k], -PRI[k], k))
            for s in sc.SITES}


def dist(a, b):
    return 0.0 if a == b else leg_geom(a, b).d


# ============================================================================ 列
@dataclass(eq=False)
class Col:
    """候选架次（列）：机型、访问顺序、各类箱数；p 为用规范货箱编号构造的 Sortie（物理量与具体编号无关）。"""
    g: str
    route: tuple
    cnt: tuple               # ((类号, 箱数), ...) 按类号排序
    p: Sortie
    src: set = field(default_factory=set)

    @property
    def key(self):
        return (self.g, self.route, self.cnt)

    @property
    def W(self):             # 列内优先系数之和 Σ w_b
        return sum(PRI[k] * c for k, c in self.cnt)

    @property
    def wo(self):            # 加权交付偏移 Σ w_b·off_b（s）
        return sum(off * sum(w for w, _, _ in bd) for off, bd in zip(self.p.offs, self.p.bdata))

    @property
    def nstop(self):
        return len(self.route)

    def boxes_canon(self):
        return self.p.boxes()


def canon_loads(route, cnt):
    loads = {s: [] for s in route}
    for k, c in cnt:
        loads[SITE[k]] += CLS_BOXES[k][:c]
    return loads


def norm_cnt(d):
    """{类号: 箱数} -> 规范元组。"""
    return tuple(sorted((k, c) for k, c in d.items() if c))


def make_col(g, route, cnt):
    """构造列；不可行（含空站、箱数超过类库存）返回 None。"""
    route = tuple(route)
    if any(c > MULT[k] for k, c in cnt):
        return None
    sites = {SITE[k] for k, _ in cnt}
    if sites != set(route) or len(set(route)) != len(route):
        return None
    p = Sortie(g, route, canon_loads(route, cnt))
    return Col(g, route, cnt, p) if p.feasible else None


def cnt_of_boxes(boxes):
    return norm_cnt(Counter(CLASS_OF[b] for b in boxes))


def col_from_loads(g, route, loads):
    """由具体货箱构造列（外部池、构造基线等）；返回 None 表示不可行或非法。"""
    route = tuple(route)
    boxes = [b for s in route for b in loads.get(s, ())]
    if len(set(boxes)) != len(boxes) or any(sc.BOXES[b].site not in route for b in boxes):
        return None
    return make_col(g, route, cnt_of_boxes(boxes))


def best_orders(g, sites, cnt, both=True):
    """枚举 sites 的全部排列，返回 [能耗最低的可行列, (加权交付偏移最小的可行列)]。"""
    feas = []
    for perm in itertools.permutations(sites):
        c = make_col(g, perm, cnt)
        if c is not None:
            feas.append(c)
    if not feas:
        return []
    c1 = min(feas, key=lambda c: (c.p.E, c.p.dur))
    out = [c1]
    if both and len(feas) > 1:
        c2 = min(feas, key=lambda c: (c.wo, c.p.dur, c.p.E))
        if c2.route != c1.route:
            out.append(c2)
    return out


# ============================================================================ 池
class Pool:
    def __init__(self):
        self.cols = {}

    def add(self, col, src):
        if col is None:
            return False
        old = self.cols.get(col.key)
        if old is None:
            col.src = {src}
            self.cols[col.key] = col
            return True
        old.src.add(src)
        return False

    def extend(self, cols, src):
        return sum(self.add(c, src) for c in cols)

    def __len__(self):
        return len(self.cols)

    def __iter__(self):
        return iter(self.cols.values())

    def get(self, key):
        return self.cols.get(key)

    def list(self):
        return list(self.cols.values())

    # ------------------------------------------------------------------ 统计
    def stats_rows(self):
        rows = []
        by = defaultdict(Counter)
        for c in self:
            for tag in ['全部'] + sorted({t.rsplit(':', 1)[0] if t.startswith('ext:') else t for t in c.src}):
                by[tag][(c.g, c.nstop)] += 1
        for tag in by:
            for g in TYPES:
                for ns in (1, 2, 3, 4):
                    n = by[tag][(g, ns)]
                    if n:
                        rows.append([tag, g, ns, n])
                rows.append([tag, g, '合计', sum(by[tag][(g, ns)] for ns in (1, 2, 3, 4))])
            rows.append([tag, '合计', '合计', sum(by[tag].values())])
        return rows

    def summary(self):
        cnt = Counter((c.g, c.nstop) for c in self)
        return ' '.join(f'{g}{ns}:{cnt[(g, ns)]}' for g in TYPES for ns in (1, 2, 3, 4) if cnt[(g, ns)]) + \
            f' 共 {len(self)}'


# ============================================================================ 枚举
def site_subsets(g, s, max_mass=None, max_vol=None):
    """服务区 s 的全部非空子多重集（质量、体积不超过机型容量或给定上限）：[(cnt_dict, m, v)]。"""
    T = sc.TYPES[g]
    mq = T.Q if max_mass is None else min(T.Q, max_mass)
    mv = T.V if max_vol is None else min(T.V, max_vol)
    ks = SITE_CLS[s]
    out = []
    for cc in itertools.product(*[range(MULT[k] + 1) for k in ks]):
        if not any(cc):
            continue
        d = {k: c for k, c in zip(ks, cc) if c}
        m = sum(MASS[k] * c for k, c in d.items())
        v = sum(VOL[k] * c for k, c in d.items())
        if m <= mq + TOL and v <= mv + TOL:
            out.append((d, m, v))
    return out


def enum_single(pool, types=TYPES):
    n = 0
    for g in types:
        for s in sc.SITES:
            for d, m, v in site_subsets(g, s):
                n += pool.add(make_col(g, (s,), norm_cnt(d)), 's1')
    return n


def _maximal(g, sites, d, m, v):
    """是否已无法再多装 sites 中任一类的一箱（质量、体积、能耗任一排列可行即视为可加）。"""
    T = sc.TYPES[g]
    for s in sites:
        for k in SITE_CLS[s]:
            if d.get(k, 0) >= MULT[k] or m + MASS[k] > T.Q + TOL or v + VOL[k] > T.V + TOL:
                continue
            d2 = dict(d)
            d2[k] = d2.get(k, 0) + 1
            if best_orders(g, sites, norm_cnt(d2), both=False):
                return False
    return True


def enum_two(pool, g, radius, only_maximal=False, min_ratio=0.0):
    T = sc.TYPES[g]
    subs = {s: site_subsets(g, s) for s in sc.SITES}
    n = 0
    for s1, s2 in itertools.combinations(sc.SITES, 2):
        if dist(s1, s2) > radius:
            continue
        for a, ma, va in subs[s1]:
            for b, mb, vb in subs[s2]:
                m, v = ma + mb, va + vb
                if m > T.Q + TOL or v > T.V + TOL:
                    continue
                if max(m / T.Q, v / T.V) < min_ratio - 1e-12:
                    continue
                d = {**a, **b}
                cols = best_orders(g, (s1, s2), norm_cnt(d))
                if not cols:
                    continue
                if only_maximal and not _maximal(g, (s1, s2), d, m, v):
                    continue
                n += pool.extend(cols, 's2')
    return n


def _clusters(k, radius):
    """k 个服务区的组合，两两站距 ≤ radius。"""
    for comb in itertools.combinations(sc.SITES, k):
        if all(dist(a, b) <= radius for a, b in itertools.combinations(comb, 2)):
            yield comb


def _menu_small(g, s, cap):
    """小批量菜单：质量 ≤ cap 的全部子多重集。"""
    return site_subsets(g, s, max_mass=cap)


def _menu_urgent(g, s):
    """紧迫菜单（C 型多站用）：按紧迫度排序的前缀集合（先硬时限类，再按期望时间），以及"只送 MED"。"""
    T = sc.TYPES[g]
    ks = SITE_CLS[s]
    seq = [k for k in ks for _ in range(MULT[k])]         # 按紧迫度展开的箱序列
    out, seen = [], set()
    for i in range(1, len(seq) + 1):
        d = Counter(seq[:i])
        m = sum(MASS[k] * c for k, c in d.items())
        v = sum(VOL[k] * c for k, c in d.items())
        if m > T.Q + TOL or v > T.V + TOL:
            break
        key = norm_cnt(d)
        if key not in seen:
            seen.add(key)
            out.append((dict(d), m, v))
    med = {k: MULT[k] for k in ks if CAT[k] == 'MED'}
    if med and norm_cnt(med) not in seen:
        out.append((med, sum(MASS[k] * c for k, c in med.items()), sum(VOL[k] * c for k, c in med.items())))
    return out


def enum_multi(pool, g, k, radius, menu, min_ratio=0.0, tag=None):
    """k 站组合：各站装载取自 menu(g, s)，总质量/体积可行、装载率 ≥ min_ratio。"""
    T = sc.TYPES[g]
    tag = tag or f's{k}'
    menus = {}
    n = 0
    for comb in _clusters(k, radius):
        lists = []
        for s in comb:
            if s not in menus:
                menus[s] = menu(g, s)
            lists.append(menus[s])
        for parts in itertools.product(*lists):
            m = sum(x[1] for x in parts)
            v = sum(x[2] for x in parts)
            if m > T.Q + TOL or v > T.V + TOL or max(m / T.Q, v / T.V) < min_ratio - 1e-12:
                continue
            d = {}
            for x in parts:
                d.update(x[0])
            n += pool.extend(best_orders(g, comb, norm_cnt(d)), tag)
    return n


def _menu_first(g, s):
    """首批小批量菜单（四站用）：只送 MED；MED + 首批饮用水（硬时限类）。"""
    ks = SITE_CLS[s]
    out = []
    med = {k: MULT[k] for k in ks if CAT[k] == 'MED'}
    hard = {k: MULT[k] for k in ks if HARD[k] < float('inf')}
    for d in (med, hard):
        if d and all(norm_cnt(d) != norm_cnt(x[0]) for x in out):
            out.append((d, sum(MASS[k] * c for k, c in d.items()), sum(VOL[k] * c for k, c in d.items())))
    return out


# ============================================================================ 外部来源
def baseline_solution():
    """构造基线：返回 [(Col, S)]（S 为基线解码开始时刻）。"""
    from q2.construct import construct
    from q2.core import decode
    sch = decode(construct())
    return [(col_from_loads(pl.g, pl.sortie.route, pl.sortie.loads), pl.S) for pl in sch.placed]


def read_sorties_csv(path):
    """读取任一算法导出的 sorties.csv：返回 [(Col, S)]；不可行行跳过。"""
    out = []
    with open(path, encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            g = r['机型编号']
            route = tuple(x for x in r['访问服务区顺序'].split('-') if x != 'O01')
            boxes = [b.strip() for b in r['货箱编号列表'].split(',') if b.strip()]
            loads = defaultdict(list)
            for b in boxes:
                loads[sc.BOXES[b].site].append(b)
            c = col_from_loads(g, route, loads)
            if c is not None:
                out.append((c, float(r['开始时刻（s）'])))
    return out


def read_pool_json(path):
    """读取 ALNS 格式的 pool.json（[{g, route, loads, ...}]）：返回 [Col]。"""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(data, dict):                       # 兼容 {"pool": [...]} 之类的包装
        data = data.get('pool') or data.get('columns') or []
    out = []
    for e in data:
        try:
            c = col_from_loads(e['g'], e['route'], e['loads'])
        except (KeyError, TypeError):
            c = None
        if c is not None:
            out.append(c)
    return out


def seqs_from_json(data):
    """ALNS 方案 JSON（{g: [[g, route, loads], ...]} 或 {"meta":…, "sol": {...}}）-> {g: [Sortie]}（顺序即调度顺序）。"""
    if isinstance(data, dict) and 'sol' in data:
        data = data['sol']
    return {g: [Sortie(x[0], x[1], x[2]) for x in lst] for g, lst in data.items() if g in TYPES}


def load_solution_json(path):
    return seqs_from_json(json.loads(Path(path).read_text(encoding='utf-8')))


def seqs_to_hint(seqs):
    """{g: [Sortie]} -> [(Col, S)]：用统一解码器 q2.core.decode 得到开始时刻。"""
    from q2.core import decode
    sch = decode(seqs)
    return [(col_from_loads(pl.g, pl.sortie.route, pl.sortie.loads), pl.S) for pl in sch.placed]


def read_archives_json(path):
    """ALNS archives.json（[{seed, archive: [[指标], 方案], ...}]）-> 其中全部方案的列。"""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    out = []
    for e in data:
        for item in e.get('archive', []):
            sol = item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else item
            for g, lst in seqs_from_json(sol).items():
                out += [col_from_loads(p.g, p.route, p.loads) for p in lst]
    return [c for c in out if c is not None]


def external_sources(extra=(), auto=True):
    """发现其他算法的池与方案：auto=True 时自动扫描 03_结果/compare/q2_alns、q2_nsga2；extra 为额外的文件或目录。
    返回 dict：pool（ALNS 格式 pool*.json）、archive（archives.json）、solution（solution.json）、
    sorties（同目录没有 solution.json 的 sorties.csv）。"""
    cmp_ = RESULTS / 'compare'
    roots = [cmp_ / d for d in (('q2_alns', 'q2_nsga2') if auto else ()) if (cmp_ / d).exists()]
    found = {'pool': [], 'archive': [], 'solution': [], 'sorties': [], 'archive_csv': []}

    def scan_dir(root, archive_csv=False):
        found['pool'] += sorted(root.rglob('pool*.json'))
        found['archive'] += sorted(root.rglob('archives.json'))
        sols = sorted(root.rglob('solution.json'))
        found['solution'] += sols
        dirs = {s.parent for s in sols}
        found['sorties'] += [s for s in sorted(root.rglob('sorties.csv')) if s.parent not in dirs]
        if archive_csv:                                 # 只对显式指定的目录读取带"方案JSON"列的 archive.csv
            found['archive_csv'] += sorted(root.rglob('archive.csv'))

    for r in roots:
        scan_dir(r)
    main_sol = RESULTS / 'q2' / 'sorties.csv'           # 当前 Q2 主方案（定稿方案，自动作为热启动候选）
    if auto and main_sol.exists():
        found['sorties'].append(main_sol)
    for x in extra:
        x = Path(x)
        if x.is_dir():
            scan_dir(x, archive_csv=True)
        elif x.name == 'archive.csv':
            found['archive_csv'].append(x)
        elif x.name.startswith('archives') and x.suffix == '.json':
            found['archive'].append(x)
        elif x.suffix == '.json' and ('solution' in x.name):
            found['solution'].append(x)
        elif x.suffix == '.json':
            found['pool'].append(x)
        elif x.suffix == '.csv':
            found['sorties'].append(x)
    return found


# ============================================================================ 主入口
DEFAULT = dict(R2=5000.0, R2C=3500.0, A2_ratio=0.0, B2_ratio=0.7, C2_ratio=0.85, R3=4500.0, AB3_ratio=0.8,
               C3_ratio=0.6, R4=5000.0, three=True, four=True)


def build_pool(level='full', cfg=None, extra=(), ext=True, log=print):
    """level: 'small' = 基线 + 单站；'full' = 再加两站/三站/四站枚举。
    ext=True 时自动合并 03_结果/compare 下 ALNS / NSGA-II 的池与方案；extra 为额外的池文件或目录。
    返回 (pool, hints)；hints: {名称: [(Col, S)]}，来自构造基线与外部 sorties.csv（作热启动候选）。"""
    cfg = {**DEFAULT, **(cfg or {})}
    pool = Pool()
    hints = {}
    base = baseline_solution()
    hints['M0 构造基线'] = base
    log(f'[池] 基线架次 {pool.extend([c for c, _ in base], "base")}')
    log(f'[池] 单站完全枚举 +{enum_single(pool)}')
    if level != 'small':
        for g in ('A', 'B'):
            r = cfg[f'{g}2_ratio']
            log(f'[池] 两站 {g}（装载率 ≥ {r}，站距 ≤ {cfg["R2"] / 1000:.1f} km）'
                f'+{enum_two(pool, g, cfg["R2"], min_ratio=r)}')
        log(f'[池] 两站 C（极大且装载率 ≥ {cfg["C2_ratio"]}，站距 ≤ {cfg["R2C"] / 1000:.1f} km）'
            f'+{enum_two(pool, "C", cfg["R2C"], only_maximal=True, min_ratio=cfg["C2_ratio"])}')
        if cfg['three']:
            for g in ('A', 'B'):
                cap = sc.TYPES[g].Q - 6.0
                log(f'[池] 三站 {g}（小批量菜单，装载率 ≥ {cfg["AB3_ratio"]}）+'
                    f'{enum_multi(pool, g, 3, cfg["R3"], lambda gg, s, cap=cap: _menu_small(gg, s, cap), cfg["AB3_ratio"])}')
            log(f'[池] 三站 C（紧迫菜单，装载率 ≥ {cfg["C3_ratio"]}）'
                f'+{enum_multi(pool, "C", 3, cfg["R3"], _menu_urgent, cfg["C3_ratio"])}')
        if cfg['four']:
            for g in TYPES:
                log(f'[池] 四站 {g}（首批菜单）+{enum_multi(pool, g, 4, cfg["R4"], _menu_first, 0.0)}')
    found = external_sources(extra, auto=ext)

    def _rel(f):
        return f.relative_to(RESULTS) if RESULTS in f.parents else f

    def _tag(f, kind):
        rel = _rel(f)
        algo = rel.parts[1] if len(rel.parts) > 2 and rel.parts[0] == 'compare' else f.parent.name
        if 'alns' in f.name.lower():
            algo = 'q2_alns'                 # 例如本目录保存的首轮 ALNS 方案副本
        if rel.parts and rel.parts[0] == 'q2':         # Q2 主结果目录（主方案、ALNS 定稿运行）
            algo = 'q2' if len(rel.parts) == 2 else 'q2/' + '/'.join(rel.parts[1:-1])
        return f'ext:{algo}:{kind}'

    for pf in found['pool']:
        try:
            cols = read_pool_json(pf)
        except Exception as e:  # noqa: BLE001
            log(f'[池] 跳过 {pf}：{e}')
            continue
        log(f'[池] 外部池 {_rel(pf)}（{len(cols)} 列）+{pool.extend(cols, _tag(pf, "pool"))}')
    for af in found['archive']:
        try:
            cols = read_archives_json(af)
        except Exception as e:  # noqa: BLE001
            log(f'[池] 跳过 {af}：{e}')
            continue
        log(f'[池] 外部存档 {_rel(af)}（{len(cols)} 个架次）+{pool.extend(cols, _tag(af, "archive"))}')
    for sf in found['solution']:
        try:
            sol = seqs_to_hint(load_solution_json(sf))
        except Exception:  # noqa: BLE001
            sol = None
        if not sol or any(c is None for c, _ in sol):
            alt = sf.parent / 'sorties.csv'          # 非 ALNS 格式（如 NSGA-II 的染色体）：改读同目录的结果表
            if alt.exists() and alt not in found['sorties']:
                found['sorties'].append(alt)
                log(f'[池] {_rel(sf)} 不是 ALNS 方案格式，改读 {_rel(alt)}')
            else:
                log(f'[池] 跳过 {_rel(sf)}：无法解析')
            continue
        n = pool.extend([c for c, _ in sol], _tag(sf, 'solution'))
        hints[str(_rel(sf))] = sol
        log(f'[池] 外部方案 {_rel(sf)}（{len(sol)} 架次）+{n}')
    for af in found['archive_csv']:                 # 存档 CSV（每行一个方案，"方案JSON" 列为 ALNS 格式）
        n_sol = n_new = 0
        try:
            with open(af, encoding='utf-8-sig', newline='') as fh:
                for r in csv.DictReader(fh):
                    js = (r.get('方案JSON') or '').strip()
                    if not js:
                        continue
                    try:
                        sol = seqs_to_hint(seqs_from_json(json.loads(js)))
                    except Exception:  # noqa: BLE001
                        continue
                    if not sol or any(c is None for c, _ in sol):
                        continue
                    n_new += pool.extend([c for c, _ in sol], _tag(af, 'archive'))
                    hints[f'{_rel(af)}:archive{r.get("idx", n_sol)}'] = sol
                    n_sol += 1
        except Exception as e:  # noqa: BLE001
            log(f'[池] 跳过 {af}：{e}')
            continue
        log(f'[池] 外部存档方案 {_rel(af)}（{n_sol} 个方案）+{n_new}')
    for sf in found['sorties']:
        try:
            sol = read_sorties_csv(sf)
        except Exception as e:  # noqa: BLE001
            log(f'[池] 跳过 {sf}：{e}')
            continue
        if not sol:
            continue
        n = pool.extend([c for c, _ in sol], _tag(sf, 'solution'))
        hints[str(_rel(sf))] = sol
        log(f'[池] 外部方案 {_rel(sf)}（{len(sol)} 架次）+{n}')
    # 方案中的列以池中对象为准（共享 src 标签）
    for name, sol in hints.items():
        hints[name] = [(pool.get(c.key), S) for c, S in sol]
    log(f'[池] 合计 {pool.summary()}')
    return pool, hints


if __name__ == '__main__':
    import time
    t0 = time.time()
    lvl = sys.argv[1] if len(sys.argv) > 1 else 'full'
    P, H = build_pool(lvl)
    print(f'用时 {time.time() - t0:.1f}s')
