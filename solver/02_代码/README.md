# 程序包说明（2026 研究生数模 D 题）

> 公开版保留参赛脚本的目录结构。原始赛题附件须自行放入 `solver/D题/`。快速复现、历史实验依赖和版本差异见[复现指南](../README.md)。

## 1. 环境
- Windows 11 / Python 3.12；依赖见 `requirements.txt`（numpy、scipy[HiGHS]、numba、ortools、openpyxl、pandas、matplotlib）：
  ```
  pip install -r requirements.txt
  ```
- 数据：`D题/数据/`（原题附件，只读）。代码目录中含中文路径，全部用 pathlib 处理；终端输出前请设置 `PYTHONIOENCODING=utf-8`。
- 内存：单进程约 300 MB（DEM + 缓存）；并行实验的进程池上限为 8。
  - 全部入口脚本在 import numpy 之前把 OPENBLAS/OMP/MKL 线程数设为 1。
  - 否则每个进程要多预提交约 1.5 GB。

## 2. 一键复现
```
cd 02_代码                    # 在项目根目录下
python run_all.py --quick     # 约 3 分钟：单测 → 预计算 → Q1 → 由已保存方案重建 Q2/Q3 全部结果表 → Q4 → 导出 xlsx → 校验
python run_all.py             # 全流程重新搜索（全部实验按默认限时，需数小时；进程池 ≤ 8）
python run_all.py --only q1 q2   # 全流程只重做所选各问（q1–q4 任选；单测与预计算总会执行；问题三依赖问题二的结果，问题四依赖问题三）
```
`--only` 不是四问全选时不导出 xlsx，最后的校验只查所选各问、只打印，不改写 `03_结果/校验报告.md`。
随机算法都固定种子；由于限时搜索按运行时间截止，不同机器上迭代次数可能不同，最终采用的方案保存在 `03_结果/q2|q3/solution.json`，`--quick` 可逐位复现结果表。

## 3. 目录与脚本

| 路径 | 功能 |
|---|---|
| `common/` | **公共计算模块**（全部几何、能耗、时间、充电、通信计算的唯一实现），接口见 `common/README.md` |
| `common/scenario.py` | 读取全部附件数据（节点、货箱、机型、电池、中继、链路、DEM） |
| `common/geo.py` | WGS-84 局部平面距离、超覆盖像元遍历、航段几何、视线遮挡（numba） |
| `common/energy.py`、`sortie.py`、`charge.py`、`relay.py` | 航段时间/能耗、架次评估、两段式充电、中继架次 |
| `common/comm.py`、`commcheck.py` | 链路预算与可用性（批量/位矩阵）、航迹采样、通信状态时间轴 |
| `common/metrics.py` | F1/F2/准时率等指标 |
| `common/precompute.py` | 预计算 → `03_结果/common/`（航段表、直连、G01 地平线、直连覆盖网格） |
| `common/tests/test_align.py` | 17 项单元测试（与独立参考值、独立原型实现对齐） |
| `q1/` | 问题一 |
| `q2/core.py` | 架次对象（缓存物理剖面）、列表调度解码器、指标合成 |
| `q2/construct.py` | M0 构造基线（事件驱动贪心派遣） |
| `q2/alns.py`、`objective.py` | M1 ALNS（6 破坏 + 4 修复 + 4 局部算子、分层模拟退火、自适应权重、非支配存档）；三种目标模式 |
| `q2/compare_alns.py` | M0/M1 对比（10 种子 × 180 s）→ `03_结果/compare/q2_m0|q2_alns/` |
| `q2/experiments_v2.py` | 目标体系实验（支付表/ε-约束/加权，13 次运行）、最终方案（逐层容差字典序：F2 → Cmax 各 1% → N → E）、最终长时间求解 final_long |
| `q2/hv.py` | 超体积（min–max 归一化，4 维 Sobol 估计 + 2 维精确），跨算法多目标比较 |
| `q2/output.py`、`rebuild.py` | 结果表输出；由保存方案重建 |
| `q3/coverage.py` | 中继候选（42264）× 需求点覆盖预计算（位矩阵） |
| `q3/sites.py`、`site_select.py` | 站址分析；贪心 / 精确 ILP / MCLP 对比 → `03_结果/compare/q3_sites/` |
| `q3/commprof.py` | 站址集下航段保障节点掩码分段、可行开始时刻集合 |
| `q3/joint.py` | 中继计划、通信感知解码、ALNS 适配 |
| `q3/postproc.py` | 中继服务时段压缩 |
| `q3/batch_q3.py` | 中继计划族扫描（scan/scan2/scan3/scan4 → plan_scan.csv）、正式长时间求解（main）、第二阶段 ε（stage2）、通信代价（commcost/commcostA）、最终长时间求解（final）、按逐层容差字典序选推荐方案（select/selectA）→ `03_结果/q3/`；站址选定全流程：必要条件扫描（feas_scan）、ALNS 验证（feas_verify）、等时长筛选（altsites/altsites2 → site_decide）、验证实验（confirm）、T1 粗网格与细网格扫描（runspecs → t1_decide）；冻结锁（freeze）。计划族 `P1`–`P7`（论文中的换站方案 1～7），族名可带 `@替代站址组` |
| `q3/methods.py`、`compare_q3.py` | 联合调度三方法（两阶段 / 一体化 / 迭代协调）对比（10 种子 × 180 s，含 HV）→ `03_结果/compare/q3_joint/` |
| `q3/output_q3.py`、`rebuild.py` | Q3 结果表（中继架次、通信保障、逐秒状态、中继甘特等）；由保存方案重建 |
| `q4/` | 问题四 |
| `compare/` | 对比与分析代码（索引见 `compare/README.md`）：`q2_cpsat`（M3 CP-SAT）、`q2_nsga2`（M2）、`q2_lb`（下界）、`q3_cover`（站点覆盖、独占关系与单站失效 → `03_结果/compare/q3_cover/`） |
| `validate/check_all.py` | **独立约束校验**：只读结果表 + 原始数据，调用 common 重算全部约束 → `03_结果/校验报告.md`。覆盖 Q1（单点组批逐架次重算、最大安全载荷表、推荐方案指标）、Q2、Q3（运输、中继、通信、通信精细复核）、Q4（按问题四模型的计数规则由 Q3 时刻表独立重算原子单元、各组 8 类资源数、缺口与 CV，并穷举全部分区复核两种字典序规则（无均衡约束、均衡约束下）的最优性，不调用 q4 包），并核对结果提交.xlsx 各页逐格等于上述结果表；`python -m validate.check_all q1` 等只跑部分检查时只打印，不覆盖全局报告 |
| `validate/q1_certificate.py` | 问题一最优性证据：按主程序的原有调用逐一重解，记录求解状态、对偶界与间隙，重算的各表与 `03_结果/q1` 逐项比对 → `03_结果/validation/q1_certificate.json` |
| `validate/env_info.py` | 运行环境记录：处理器、内存、操作系统、Python 与各依赖包的实际版本，并与 `requirements.txt` 核对 → `03_结果/validation/运行环境.json` |
| `export/fill_template.py` | 写 `03_结果/结果提交.xlsx`（保留模板页与列头，Q3 增加运输架次、逐箱交付两页） |
| `算法说明.md` | 各算法伪代码、参数与依据 |

## 4. 主要输出（`03_结果/`）
- `common/`：`legs.csv`、`direct_link_*.npz/csv`、`g01_horizon.csv`、`direct_cover_grid.*`、`site_hover_link.csv`、`common_对齐报告.md`
- `q2/`：`sorties.csv`、`deliveries.csv`、`battery_usage.csv`、`metrics.json`、`pareto.csv`、`solution.json`、`runs/`
  - `runs/<运行名>.json`：含收敛曲线与存档；
  - `runs/<运行名>/seed<k>/`：逐种子留档，含 solution.json、四张表、archive.csv。
- `q3/`：`relay_sorties.csv`、`comm_phases.csv`、`comm_status_1s.csv`、`relay_gantt.csv`、`stations.csv`、`sorties.csv`、`deliveries.csv`、`battery_usage.csv`、`metrics.json`、`solution.json`、`relay_cov.npz`
  - `plan_scan.csv`：计划族 × T1 扫描，含不可行原因；
  - `candidates.csv`：推荐方案候选与 δ 规则标记；
  - `runs/<运行名>/seed<k>/`：逐种子留档。
- `compare/comm_cost.csv`：通信代价，Q2 与 Q3 同算法、等时长、同种子、同选择规则。
- Q3 优化模型的航迹采样步长为 1.5 m / 1.0 m（`q3/batch_q3.py` 的 DS_OPT/DZ_OPT；常规判定要求 ≤ 10 m）。
  - 中继站 W 离地 270 m（经精修），E 300 m，N1 200 m。
  - check_q3 的最后一项调用独立实现的通信精细复核 `sensitivity/q3/link_microgap.py`（检查说明 3.3 节），要求无保障采样点为 0。
- `compare/`：各问多算法对比数据
- `校验报告.md`、`结果提交.xlsx`

## 5. 单独运行
```
python -m common.tests.test_align          # 单测
python -m validate.check_all               # 校验全部
python -m validate.check_all q2dir <目录>   # 校验任意 Q2 格式结果目录（q3dir 同理）
python -m export.fill_template             # 导出 xlsx
python -m q2.experiments_v2 final          # Q2：从全部候选中按逐层容差字典序选推荐方案 → 03_结果/q2/
python -m q3.batch_q3 select               # Q3：同上（联合指标）→ 03_结果/q3/
python -m q3.batch_q3 plan_scan            # Q3：计划族扫描汇总 plan_scan.csv
python -m q3.batch_q3 feas_scan            # 站址组 × 换站方案 1～7 × T1 的必要条件扫描 → compare/q3_sites/plan_feas.csv
python -m q3.batch_q3 feas_verify 4        # 通过必要条件的点用 ALNS 验证 → plan_feas_verify.csv
python -m q3.batch_q3 site_decide          # 三组站址筛选（合并候选后按选择规则取优）→ site_decide.json
python -m q3.batch_q3 confirm 8            # 站址验证实验（两阶段，同种子并发）→ site_confirm.json
python -m q3.batch_q3 t1_decide            # 所选站组换站方案 7 的 T1 细网格扫描与选定 → t1_fine_ALL.json
python -m q3.batch_q3 selectA              # 所选站组的推荐方案（只收所选站组的来源）→ 03_结果/q3/
python -m q3.batch_q3 freeze <说明>         # 冻结：写 03_结果/q3/FROZEN.json，此后 select 拒绝运行（--force 除外）
python -m q3.compare_q3 --group ALL        # 三方法对比（所选站组 + 换站方案 7 的网格）；hv ALL 汇总 HV
```

## 6. 站址定义（程序包自带）
- 最终主方案使用 W/E/N1 站组、P1 换站方案，T1 = 3000 s。站位见 [stations.csv](../../results/q3/stations.csv)。第 7 节按开发时的称呼记录。
- `q3/alt_stations.json`：替代站址组的冻结定义，格式为 {组名: {角色 W/E/N: [经度, 纬度, 离地高度 m]}}。Q3 稳健备选方案用的站组（组名 `ALL`；站名 `W″`、`E″`、`N″`，论文依次称西站、东站、北站）即取自这里：
  - `W″` = (109.202222, 23.018333, 300)
  - `E″` = (109.264444, 23.005, 150)
  - `N″` = (109.265556, 23.058333, 250)
- 来源：选址分层模型第 3 层（`q3/site_select.py`）。
  - 在 ALL 需求点集（O01 往返航段 + ≤6 km 站间航段）上，求 ≤3 站全覆盖、往返飞行能耗最小的组合，用精确分支搜索 `cover3_exact`，结果写入 chosen_stations.csv；
  - 再由 `write_alt()` 按服务区悬停点覆盖，给三站分配 W/E/N 角色。
- 重新生成：
  ```
  python -m q3.coverage
  python -m q3.site_select
  python -m q3.site_select alt
  ```
  - 最后一步写出 `03_结果/compare/q3_sites/alt_stations.json`，并打印它与程序包版本是否一致。09-23 20:05 实测逐字节一致。
- 读取顺序：`q3.batch_q3.alt_stations()` 先读程序包版本，缺失时才读结果文件。因此 `run_all --quick` 需要 02_代码、独立核验、D题数据及模板与各题的 solution.json；`run_all` 完整模式会重新生成结果文件并与程序包版本比对。

## 7. 修正记录
- 09-23 19:20 `q3/methods.py::demand_T1`（迭代协调法 `M-IC` 的“割”：由运输方案反推换站时刻）：
  - 旧版按站名 `names.index('E')` 找 E 站，只有 P1 分支正确，其余计划族一律取 N 站。其中 P3（R01 先 W 后 N）本应取 W 站的最后需求时刻，取错了。
  - 新版按 build() 的固定站序 [W, E, N] 取站：`P1`/`P7` → E，`P3`/`P6` → W，`P2`/`P4`/`P5` → N，并支持 '族@替代站址组'。
  - 历史结果不受影响：旧的三方法对比（备选站组 W、E、N1，现备份于 03_结果/_backup/q3_joint_WEN1）只用了 P1 网格，走的是正确分支。
- 09-23 18:30 `q3/batch_q3.py::select`：三方法对比（cmp）的存档解可能来自其他 T1，改为按该运行最终计划重新精确评价后再并入候选解集。
- 09-23 18:25 `q3/batch_q3.py::feas_scan`：采用站址的 P2 须用 Np 站址集。首版误用 P1 的站址集，已修正并重跑。
