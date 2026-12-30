"""Re-solve Q4 from the published Q3 schedule, without the DEM or the original solver."""
import csv
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with (DATA / "q3" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def peak(intervals):
    # For [start,end), release the resource before assigning it at an equal timestamp.
    events = [(t, delta) for a, b in intervals for t, delta in ((a, 1), (b, -1))]
    current = highest = 0
    for _, delta in sorted(events):
        current += delta
        highest = max(highest, current)
    return highest


def partitions(units, k, groups=()):
    """Assign each unit to an existing group or the next new group, avoiding permutations."""
    if len(units) + len(groups) < k:
        return
    if not units:
        yield groups
        return
    first, tail = units[0], units[1:]
    for i, group in enumerate(groups):
        yield from partitions(tail, k, groups[:i] + (group | first,) + groups[i+1:])
    if len(groups) < k:
        yield from partitions(tail, k, groups + (first,))


def verify_partitions():
    schedule = rows("sorties.csv")
    relays = {r["中继架次编号"]: r for r in rows("relay_sorties.csv")}
    refs = defaultdict(set)
    for phase in rows("comm_phases.csv"):
        if phase["中继架次编号"]:
            refs[phase["运输架次编号"]].add(phase["中继架次编号"])
    result = json.loads((DATA / "q4/q4_metrics.json").read_text(encoding="utf-8"))
    stock = result["stock"]
    # Sites linked by one or more shared sorties must stay together.
    units = []
    for row in schedule:
        stops = row["访问服务区顺序"].split("-")[1:-1]
        row["site"] = stops[0]
        block = frozenset(stops)
        for unit in units.copy():
            if unit & block:
                block |= unit
                units.remove(unit)
        units.append(block)

    @lru_cache(None)
    def resources(group):
        intervals, required = defaultdict(list), set()
        seconds = 0
        for f in schedule:
            if f["site"] not in group:
                continue
            a, b = float(f["开始时刻（s）"]), float(f["返回O01时刻（s）"])
            seconds += b - a
            intervals["U" + f["机型编号"]].append((a, b))
            intervals["B" + f["机型编号"]].append((a, float(f["电池充满时刻（s）"])))
            required.update(refs[f["架次编号"]])
        for key in required:
            r = relays[key]
            a = float(r["开始时刻（s）"])
            intervals["RU"].append((a, float(r["下一架次最早开始（s）"])))
            intervals["RE"].append((a, float(r["组件充满时刻（s）"])))
        return seconds, [peak(intervals[k]) for k in stock]

    for k in (2, 3):
        best = None
        count = 0
        for groups in partitions(units, k):
            count += 1
            workloads, demands = zip(*(resources(g) for g in groups))
            mean = sum(workloads) / k
            cv = math.sqrt(sum((w-mean)**2 for w in workloads) / k) / mean
            if cv > 0.5:
                continue
            needs = [sum(column) for column in zip(*demands)]
            gap = sum(max(0, x-cap) for x, cap in zip(needs, stock.values()))
            score = (gap, sum(needs), round(cv, 10))
            if best is None or score < best:
                best = score
        expected = result["K"][str(k)]
        main = expected["main"]
        if (count != expected["n_partitions"] or
                best != (main["gap_sum"], main["total"], round(main["cv_uav_time"], 10))):
            raise ValueError(f"Q4 的 {k} 组最优目标与存档不符")
        print(f"Q4  分 {k} 组，遍历 {count} 种划分，最少缺 {best[0]} 件，共需 {best[1]} 件，CV {best[2]:.3f}。")


if __name__ == "__main__":
    verify_partitions()
