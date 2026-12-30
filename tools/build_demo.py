"""Build the static Pages dataset from published CSVs. No network or geodata files needed."""
import json
from verify import ROOT, table

# Geographic bounds of the 30 m DEM hillshade basemap (extracted from Paper Fig. 7-5).
MAP_BOUNDS = [109.159882, 109.292602, 22.996171, 23.088465]
DIRECT_HANDOFF_AREAS = {"S001", "S006", "S011"}


def parse_stops(arr_str, dep_str):
    arr = dict(item.split(":") for item in arr_str.split(";") if item)
    dep = dict(item.split(":") for item in dep_str.split(";") if item)
    return [[node, float(arr[node]), float(dep[node])] for node in arr]


def build():
    relays, flights, points = {}, {}, {}
    for r in table("q3/relay_sorties.csv"):
        relays[r["中继架次编号"]] = dict(
            code=r["中继架次编号"][3:],
            id=r["中继无人机编号"],
            pack=r["能源组件编号"],
            site=r["站名"],
            start=float(r["开始时刻（s）"]),
            takeoff=float(r["起飞时刻（s）"]),
            arrive=float(r["到达悬停点时刻（s）"]),
            ready=float(r["建链完成时刻（s）"]),
            end=float(r["服务结束时刻（s）"]),
            back=float(r["返回O01时刻（s）"]),
            next=float(r["下一架次最早开始（s）"]),
            full=float(r["组件充满时刻（s）"]),
            altitude=float(r["悬停海拔（m）"]),
            agl=float(r["悬停离地高度（m）"]),
            dem=float(r["悬停点地面DEM（m）"]),
            cruise=float(r["巡航海拔（m）"]),
            energy=float(r["架次能耗（kWh）"]),
            soc=float(r["返航SOC（%）"]),
        )

    for f in table("q3/sorties.csv"):
        key = f["架次编号"][3:]
        flights[key] = dict(
            uav=f["无人机编号"],
            model=f["机型编号"],
            battery=f["电池编号"],
            n=int(f["箱数"]),
            kg=float(f["总质量（kg）"]),
            vol=float(f["总体积（m³）"]),
            soc=float(f["返航SOC（%）"]),
            start=float(f["开始时刻（s）"]),
            takeoff=float(f["起飞时刻（s）"]),
            back=float(f["返回O01时刻（s）"]),
            full=float(f["电池充满时刻（s）"]),
            route=f["访问服务区顺序"].split("-"),
            stops=parse_stops(f["各站到达时刻（s）"], f["各站离开时刻（s）"]),
            energy=float(f["架次能耗（kWh）"]),
            med=0,
            hard=0,
            cargo=[],
            phases=[],
        )

    for p in table("q3/comm_phases.csv"):
        site = relays[p["中继架次编号"]]["site"] if p["中继架次编号"] else "G01"
        flights[p["运输架次编号"][3:]]["phases"].append(
            [float(p["开始时刻（s）"]), float(p["结束时刻（s）"]), site, p["通信阶段"]]
        )

    for row in table("q3/routes_geo.csv"):
        points[row["节点"]] = [float(row["经度"]), float(row["纬度"])]
    for row in table("q3/stations.csv"):
        points[row["站名"]] = [float(row["经度"]), float(row["纬度"])]

    areas = {
        k: dict(boxes=0, med=0, direct=(k in DIRECT_HANDOFF_AREAS), deliveries=[])
        for k in sorted(points)
        if k.startswith("S")
    }
    batches = {}
    cargo_summary = {}
    for box in table("q3/deliveries.csv"):
        fk = box["架次编号"][3:]
        area = box["服务区编号"]
        t = float(box["交付完成时刻（s）"])
        mtype = box["物资类型"]
        is_med = 1 if mtype == "医疗物资" else 0
        hard = float(box["硬时限（s）"]) if box["硬时限（s）"] else 0.0
        w = float(box["应急优先系数"])

        fl = flights[fk]
        fl["med"] += is_med
        if hard and (fl["hard"] == 0 or hard < fl["hard"]):
            fl["hard"] = hard
        ck = (fk, area, mtype)
        cargo_summary[ck] = cargo_summary.get(ck, 0) + 1

        areas[area]["boxes"] += 1
        areas[area]["med"] += is_med

        bk = (t, fk, area)
        if bk not in batches:
            batches[bk] = [0, 0, 0.0]
        batches[bk][0] += 1
        batches[bk][1] += is_med
        batches[bk][2] += w

    for (fk, area, mtype), cnt in sorted(cargo_summary.items()):
        flights[fk]["cargo"].append([area, mtype, cnt])

    deliveries = []
    for (t, fk, area), (cnt, med_cnt, w_sum) in sorted(batches.items()):
        deliveries.append([t, fk, area, cnt, med_cnt, round(w_sum, 1)])
        areas[area]["deliveries"].append([t, fk, cnt, med_cnt])

    data = dict(
        bounds=MAP_BOUNDS,
        flights=flights,
        relays=list(relays.values()),
        points=points,
        areas=areas,
        deliveries=deliveries,
    )
    return "const plan = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    (ROOT / "docs" / "plan.js").write_bytes(build().encode("utf-8"))
