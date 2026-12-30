# 复现指南

| 可用材料 | 可执行的验证 |
| --- | --- |
| 仅此仓库 | 在仓库根目录运行 `python tools/verify.py`，或直接用浏览器打开 `docs/index.html`。 |
| 另有 2026 年 D 题附件 | 重算 Q1 和 Q4，从已保存的方案恢复 Q2、Q3，导出工作簿并执行原 52 项校验。 |

## 1. 无附件核验

[公开版脚本](../tools/verify.py) 读取 [results](../results) 里的 CSV 和 JSON，核对同一批货箱在各个方案中的分配、按时率、加权平均送达时刻、能耗和资源使用时间。CSV 把时刻保留到 0.1 秒，逐架次能耗保留到 0.0001 kWh。脚本按舍入精度与由内部原值汇总的 JSON 对照。

- 对 Q3，逐架次从起飞排到返航，检查保障记录是否无缝、是否在中继的服务窗口内，并比对[区间复核记录](../results/validation/q3_interval/interval_check.json)中的输入文件摘要。地形遮挡与电波传播需在第二种环境中重算。
- 对 Q4，[独立枚举脚本](../tools/partition.py) 根据 Q3 的运输表和中继表合并共架次服务区，按左闭右开区间求各类资源最大重叠量。两组遍历 511 种，三组遍历 9,330 种，核对缺口、总量和运输机占用时长变异系数三项最优目标。原求解器另用空间紧凑度打破平局。
- 运行 `python tools/build_demo.py` 可从公开的 Q3 表重建 [plan.js](../docs/plan.js)。网页上的时间轴展示已保存的排程，灰色段表示地面准备和中继机往返、建链等非服务时段。线路图按当地经纬度近似投影，白线表示所选飞行路线，彩色方块表示使用的中继站。

## 2. 赛题环境

参赛环境为 Windows 11、Python 3.12。先准备原题附件。程序读取下列相对路径，附件在本仓库中被 Git 忽略。只需要五张基础表、一个高程文件和一份结果模板。

```text
solver/
├── 02_代码/
├── 03_结果/
│   ├── q2/solution.json
│   └── q3/solution.json
├── 独立核验/probe/
└── D题/
    ├── 结果提交模板.xlsx
    └── 数据/
        ├── 无人机应急物资运输基础数据/
        │   ├── 中继无人机数据.xlsx
        │   ├── 物资需求与配送时限.xlsx
        │   ├── 调度中心与服务区.xlsx
        │   ├── 运输无人机数据.xlsx
        │   └── 通信链路参数.xlsx
        └── 镇龙乡地理空间数据/镇龙乡及周边地理数据/数字高程模型数据（DEM）/镇龙乡及周边30米DEM.mat
```

从仓库根目录打开 PowerShell，建议在全新的工作副本中运行。

```powershell
py -3.12 -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PYTHONIOENCODING = "utf-8"
Set-Location solver/02_代码
& $python -m pip install -r requirements.txt
& $python run_all.py --quick
```

运行入口 [run_all.py](02_代码/run_all.py) 会先做公共模块测试、预计算，再依次重建四问结果并写到 `solver/03_结果/`。成功时最后一行显示“全部完成”。可查看 `校验报告.md` 和 `结果提交.xlsx`。核验程序不调用各问的搜索器，部分物理计算使用与求解器相同的公共模块。[逐项依赖](../results/validation/校验依赖表.md)

如需单独重跑约束校验和补充的区间复核，保持上面的工作目录不变。

```powershell
& $python -m validate.check_all
& $python sensitivity/q3_interval/interval_check.py
```

区间复核第一层检查是否始终存在至少一条链路，第二层检查指定链路和发布表的舍入边界。结果详见[区间复核报告](../results/validation/q3_interval/报告.md)。

## 3. 论文结果与历史实验

- [最终主方案](03_结果/q3/solution.json) 使用 W/E/N1 站组、P1 换站方案、T1 = 3000 s。早期算法文档称 ALL 组为“所选站组”，它在最后一次合并候选池后成为稳健备选。最终版本以[站址表](../results/q3/stations.csv)、[合并池汇总](../results/q3/pool_summary.json)和论文为准。
- Q2 与 Q3 的主方案分别来自各自候选池。先保证无延迟，再对加权平均送达时刻、任务完成时刻逐层放宽 1%，最后比较架次和能耗。README 中的增幅比较两套主方案。研究搜索稳定性时，请看[逐种子结果](../results/compare/q2_summary_seeds.csv)和[Q3 等时长比较](../results/compare/q3_joint/summary.csv)。
- 不带 `--quick` 的入口包含数小时的限时搜索，可能改写本地保存的方案。机器速度会影响迭代次数。原提交包未收录历史逐轮搜索记录与所有冻结快照，部分补充实验依赖这些文件。重现论文主表请使用上述快速流程。
- [程序索引](02_代码/README.md) 和[算法说明](02_代码/算法说明.md) 保留了开发阶段的方法与参数。选址整数规划使用 SciPy / HiGHS，OR-Tools CP-SAT 用于对比实验。参赛源文件内的 AI 辅助说明和论文第 44 条参考文献均保留。
