# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""服务窗两端各留 Δ 秒重叠的代价（问题三冻结方案，只读）。

做法：运输方案不变；每个中继架次的服务窗向前、向后各延长 Δ 秒，即提前 Δ 起飞、推迟 Δ 返回。
  - 能耗：每架次多悬停 2Δ 秒，功率 = 悬停功率 + 通信载荷功率（附件 3），增加 2Δ·(P_h + P_com)/3600 kWh；
  - 可行：
      单架次能耗不超过能源组件可用上限；
      同一中继机相邻两架次之间，周转后的空余时间 ≥ 2Δ；
      首架次提前后开始时刻 ≥ 0；
  - 联合完成时间：max(运输完成时间, 中继最晚返回 + Δ)。
用法：python overlap_cost.py
输出：03_结果/compare/q3_cover/overlap_cost.json
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / '02_代码'))
from common import scenario as sc  # noqa: E402

Q3 = ROOT / '03_结果' / 'q3'
OUT = ROOT / '03_结果' / 'compare' / 'q3_cover'
DELTAS = (10, 30, 60)


def main():
    R = list(csv.DictReader(open(Q3 / 'relay_sorties.csv', encoding='utf-8-sig')))
    m = json.loads((Q3 / 'metrics.json').read_text(encoding='utf-8-sig'))
    P = sc.RELAY.Ph + sc.RELAY.Pcom
    by = {}
    for r in R:
        by.setdefault(r['中继无人机编号'], []).append(r)
    slack = []
    for u, lst in by.items():
        lst.sort(key=lambda r: float(r['开始时刻（s）']))
        for a, b in zip(lst, lst[1:]):
            slack.append(dict(中继机=u, 前架次=a['中继架次编号'], 后架次=b['中继架次编号'],
                              周转后空余_s=round(float(b['开始时刻（s）']) - float(a['下一架次最早开始（s）']), 1)))
    # Δ 的上限：逐项列出各约束给出的上限，取最小者（瓶颈）
    first = min(R, key=lambda r: float(r['开始时刻（s）']))
    heavy = max(R, key=lambda r: float(r['架次能耗（kWh）']))
    bounds = [dict(约束='首架次提前 Δ 起飞后开始时刻 ≥ 0', 中继架次=first['中继架次编号'], 一侧='服务窗前端（提前起飞）',
                   依据_s=round(float(first['开始时刻（s）']), 1), 上限_s=round(float(first['开始时刻（s）']), 1))]
    bounds += [dict(约束='同一中继机相邻两架次周转后空余 ≥ 2Δ', 中继架次=f"{s['前架次']}→{s['后架次']}",
                    一侧='前架次推迟返回与后架次提前起飞', 依据_s=s['周转后空余_s'], 上限_s=round(s['周转后空余_s'] / 2, 1))
               for s in slack]
    bounds.append(dict(约束='单架次能耗 + 2Δ·悬停功率 ≤ 能源组件可用上限', 中继架次=heavy['中继架次编号'], 一侧='两端合计',
                       依据_s=None, 上限_s=round((sc.RELAY.cap - float(heavy['架次能耗（kWh）'])) * 3600 / (2 * P), 1)))
    bn = min(bounds, key=lambda b: b['上限_s'])
    d_max = bn['上限_s']
    out = dict(方案='问题三冻结方案（03_结果/q3）', 服务时悬停功率_kW=P, 中继能耗_kWh=m['中继能耗_kWh'],
               运输完成时间_s=m['运输Cmax_s'], 中继最晚返回_s=m['中继最晚返回_s'], 相邻架次空余=slack,
               不改运输方案时Δ上限_s=round(d_max, 1), Δ上限来源=bounds, Δ上限瓶颈=bn, Δ={})
    for D in DELTAS:
        dE = 2 * D * P / 3600
        emax = max(float(r['架次能耗（kWh）']) for r in R) + dE
        out['Δ'][str(D)] = dict(每架次增加能耗_kWh=round(dE, 4), 共增加_kWh=round(len(R) * dE, 4),
                                占中继能耗_pct=round(100 * len(R) * dE / m['中继能耗_kWh'], 2),
                                单架次最大能耗_kWh=round(emax, 4), 能耗上限_kWh=round(sc.RELAY.cap, 2),
                                可行=bool(emax <= sc.RELAY.cap + 1e-9 and D <= d_max),
                                联合完成时间_s=round(max(m['运输Cmax_s'], m['中继最晚返回_s'] + D), 1))
    out['键'] = {'q3.overlap.dmax': f'{d_max:.1f}',
                'q3.overlap.dmax_sortie': bn['中继架次'],
                'q3.overlap.dmax_side': bn['一侧'],
                'q3.overlap.dmax_by': bn['约束'],
                'q3.overlap.first_start': f"{float(first['开始时刻（s）']):.1f}"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'overlap_cost.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
