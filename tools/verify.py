"""Check archived tables with the Python standard library. Runs offline."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
START, END = "开始时刻（s）", "结束时刻（s）"
BACK, TAKEOFF = "返回O01时刻（s）", "起飞时刻（s）"
ENERGY, F2 = "架次能耗（kWh）", "F2_加权平均送达时刻_s"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def table(path):
    with (RESULTS / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read(path):
    return json.loads((RESULTS / path).read_text(encoding="utf-8-sig"))


def check_hash(path, expected):
    if path.name == "solution.json":
        path = ROOT / "solver" / "03_结果" / path.parent.name / path.name
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"文件校验失败 {path.name}")


def cargo(rows):
    return Counter(box for row in rows for box in row["货箱编号列表"].split(","))


def check_schedule(name, boxes):
    flights = table(f"{name}/sorties.csv")
    deliveries = table(f"{name}/deliveries.csv")
    metrics = read(f"{name}/metrics.json")
    relays = table("q3/relay_sorties.csv") if name == "q3" else []
    check(cargo(flights) == boxes == Counter(d["货箱编号"] for d in deliveries), f"{name} 货箱不一致")
    check(len(flights) == metrics["架次数"], f"{name} 架次数不一致")
    manifest = {b: f["架次编号"] for f in flights for b in f["货箱编号列表"].split(",")}
    resources = defaultdict(list)
    for row in flights + relays:
        transport = "架次编号" in row
        drone, pack, release, full = (
            ("无人机编号", "电池编号", BACK, "电池充满时刻（s）") if transport else
            ("中继无人机编号", "能源组件编号", "下一架次最早开始（s）", "组件充满时刻（s）")
        )
        check(float(row[START]) < float(row[TAKEOFF]) < float(row[BACK]) <= float(row[full]),
              f"{name} 时间顺序异常")
        resources[row[drone]].append((float(row[START]), float(row[release])))
        resources[row[pack]].append((float(row[START]), float(row[full])))
        check(float(row["返航SOC（%）"]) >= 20, f"{name} 返航余量低于 20%")
    for key, times in resources.items():
        times.sort()
        check(all(a[1] <= b[0] for a, b in zip(times, times[1:])), f"{name} {key} 占用重叠")
    on_time = weight = weighted = 0
    for d in deliveries:
        t, w = float(d["交付完成时刻（s）"]), float(d["应急优先系数"])
        check(manifest[d["货箱编号"]] == d["架次编号"], f"{name} 交付架次不匹配")
        check(not d["硬时限（s）"] or t <= float(d["硬时限（s）"]), f"{name} 超过硬时限")
        on_time += t <= float(d["期望送达时间（s）"])
        weighted += t * w
        weight += w
    # CSV uses 0.1 s per delivery and 0.0001 kWh per sortie. JSON uses unrounded inputs.
    check(abs(weighted / weight - metrics[F2]) <= 0.0505, f"{name} 加权送达时刻不一致")
    check(on_time / len(boxes) == metrics["准时率"], f"{name} 准时率不一致")
    all_flights = flights + relays
    check(max(float(f[BACK]) for f in all_flights) == metrics["Cmax_s"], f"{name} 完成时刻不一致")
    energy = sum(float(f[ENERGY]) for f in all_flights)
    check(abs(energy - metrics["总能耗_kWh"]) <= (len(all_flights) + 1) * 0.00005, f"{name} 能耗不一致")
    print(f'{name:14}  准时 {on_time}/{len(boxes)}   加权平均送达 {metrics[F2]:.2f} s'
          f'   总能耗 {metrics["总能耗_kWh"]:.4f} kWh')
    return metrics


def check_links():
    relays = {r["中继架次编号"]: r for r in table("q3/relay_sorties.csv")}
    by_id = defaultdict(list)
    phases = table("q3/comm_phases.csv")
    for p in phases:
        begin, end = float(p[START]), float(p[END])
        relay = p["中继架次编号"]
        check(begin < end and p["保障方式"] == ("中继" if relay else "直连"), "通信记录格式异常")
        if relay:
            r = relays[relay]
            check(float(r["建链完成时刻（s）"]) <= begin < end <= float(r["服务结束时刻（s）"]),
                  f"{relay} 超出服务窗口")
        by_id[p["运输架次编号"]].append((begin, end))
    for f in table("q3/sorties.csv"):
        key = f["架次编号"]
        at = float(f[TAKEOFF])
        for start, end in sorted(by_id.pop(key)):
            check(start == at, f"{key} 通信时段有缺口或重叠")
            at = end
        check(at == float(f[BACK]), f"{key} 缺少返程通信保障")
    check(not by_id, "通信表有未知架次")
    proof = read("validation/q3_interval/interval_check.json")
    for filename, digest in proof["输入SHA256"].items():
        check_hash(RESULTS / filename, digest)
    iv = proof["第一层_无中断"]
    check(iv["未证叶数"] == iv["反例叶数"] == 0, "原区间复核报告中有未证区间或反例")
    plans = [p for p in table("compare/q3_cover/counterfactual_plans.csv")
             if p["运输方案"] == "Q2冻结" and p["中继计划可行"] == "1"]
    best = min(int(p["中断秒数"]) for p in plans)
    check((len(plans), best) == (441, 200), "固定运输计划的对照结果有变动")
    print(f"固定 Q2 的 {len(plans)} 个可行中继计划最少中断 {best} s。Q3 的 {len(phases)} 段通信记录无时间缺口。")


def main():
    rows = table("q1/q1_batches.csv")
    boxes = cargo(rows)
    check(len(boxes) == sum(boxes.values()) == 80 and len(rows) == 18, "Q1 货箱或架次数异常")
    check(len({r["服务区编号"] for r in rows}) == 15, "Q1 未覆盖 15 个服务区")
    check(all(read("validation/q1_certificate.json")["结论"].values()), "Q1 证书有异常")
    print(f"Q1  单点往返 {len(rows)} 架次，覆盖 15 个服务区，每箱恰好安排一次。")
    for q in ("q2", "q3"):
        for filename, digest in read(f"{q}/FROZEN.json")["SHA256"].items():
            check_hash(RESULTS / q / filename, digest)
    base, tr, joint = (check_schedule(name, boxes) for name in ("compare/q2_m0", "q2", "q3"))
    print(f'Q2 较贪心基线的加权平均送达时刻降低 {1-tr[F2]/base[F2]:.1%}，'
          f'能耗降低 {1-tr["总能耗_kWh"]/base["总能耗_kWh"]:.1%}。')
    check_links()
    check(joint["通信中断总时长_s"] == 0, "联合计划存在中断")
    print(f'Q3 较 Q2 的加权平均送达时刻增加 {joint[F2]/tr[F2]-1:.2%}。')
    from partition import verify_partitions
    verify_partitions()
    print("公开表格核验通过。链路物理模型与原 52 项校验需另备赛题附件。")


if __name__ == "__main__":
    main()
