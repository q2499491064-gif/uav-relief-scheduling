"""Build the static Pages dataset from published CSVs. No network or geodata files needed."""
import json
from verify import ROOT, table


def build():
    relays, flights, points = {}, {}, {}
    for r in table("q3/relay_sorties.csv"):
        relays[r["中继架次编号"]] = dict(
            id=r["中继无人机编号"], site=r["站名"], start=float(r["开始时刻（s）"]),
            ready=float(r["建链完成时刻（s）"]), end=float(r["服务结束时刻（s）"]),
            back=float(r["返回O01时刻（s）"]))
    for f in table("q3/sorties.csv"):
        flights[f["架次编号"][3:]] = dict(
            uav=f["无人机编号"], model=f["机型编号"], battery=f["电池编号"],
            n=int(f["箱数"]), kg=float(f["总质量（kg）"]), soc=float(f["返航SOC（%）"]),
            start=float(f["开始时刻（s）"]), takeoff=float(f["起飞时刻（s）"]),
            back=float(f["返回O01时刻（s）"]), route=f["访问服务区顺序"].split("-"),
            energy=float(f["架次能耗（kWh）"]), phases=[])
    for p in table("q3/comm_phases.csv"):
        site = relays[p["中继架次编号"]]["site"] if p["中继架次编号"] else "G01"
        flights[p["运输架次编号"][3:]]["phases"].append(
            [float(p["开始时刻（s）"]), float(p["结束时刻（s）"]), site, p["通信阶段"]])
    for row in table("q3/routes_geo.csv"):
        points[row["节点"]] = [float(row["经度"]), float(row["纬度"])]
    for row in table("q3/stations.csv"):
        points[row["站名"]] = [float(row["经度"]), float(row["纬度"])]
    data = dict(flights=flights, relays=list(relays.values()), points=points)
    return "const plan = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    (ROOT / "docs" / "plan.js").write_bytes(build().encode("utf-8"))
