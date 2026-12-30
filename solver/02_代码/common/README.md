# common：公共计算模块（全部几何、能耗、时间、充电、通信计算的唯一实现）

所有几何、能耗、时间、充电、通信计算**只允许**调用本模块。
对齐测试：`cd 02_代码 && python -m common.tests.test_align`（16 项，报告写入 `03_结果/common/common_对齐报告.md`）。

## 导入

```python
import sys; sys.path.insert(0, '<项目根>/02_代码')     # 或 Path(__file__).resolve().parents[1]
from common import scenario as sc
```
首次导入约 1.5 s（读 5 个 xlsx 和 DEM）；numba 函数第一次编译后会缓存。

## scenario：数据（只读）

| 对象 | 说明 |
|---|---|
| `sc.NODES[id]` | `Node(id, name, lon, lat, z, z_op, pop)`；z 为 xlsx 海拔；z_op：O01=z，服务区=z+30 |
| `sc.SITES` | `['S001', …, 'S015']` |
| `sc.BOXES[box_id]` | `Box(id, site, cat, w, v, first, first_dl, due, pri, hard_dl)`；cat ∈ MED/WAT/FOD/HYG；`hard_dl` = min(首批截止(若首批), 期望送达(若医疗))，无硬时限为 `inf`；`.is_med` |
| `sc.BOX_IDS`、`sc.BOXES_BY_SITE[s]` | 80 箱编号（清单顺序）、各服务区货箱编号 |
| `sc.TYPES[g]` | `UAVType`：`m0 Q V vc L0 LF E rho prep load hb hk vu vd eta_up T_full uavs bats`，`.cap=(1-ρ)E` |
| `sc.UAVS` / `sc.BATTERIES` | `{'U01':'A',…}` / `{'A':['BA01'…'BA06'], 'B':[…4], 'C':[…4]}` |
| `sc.RELAY` | `RelayType`：`m vc Pc E rho prep link turn vu vd eta_up Ph Pcom h_max T_full uavs packs`，`.cap=2.56` |
| `sc.LINK` | 链路参数；`.L_TG=122 .L_TR=116 .L_RG=126` |
| `sc.DEM` | `.z`（1309×1486 float64）、`.xy(lon,lat)`、`.cell(lon,lat)->(r,c)`、`.elev(lon,lat)`、`.center(r,c)`、`.inside()` |
| `sc.G01` | `(lon, lat, 147.7)` |
| `sc.T_FULL` | `{'A':1800,'B':2400,'C':3000,'R':1800}` |

## geo：几何

```python
from common.geo import hdist, leg_geom, seg_maxdem, seg_cells, los_blocked, los_blocked_many, dist3
L = leg_geom('O01', 'S008')     # 缓存；LegGeom(a,b,d,maxdem,H,z_a,z_b,h_up,h_dn,n_cells)
L.d, L.H, L.h_up, L.h_dn        # 8079.03, 372.91, 245.21, 102.01
hdist(lon1, lat1, lon2, lat2)   # WGS-84 局部平面水平距离 m
seg_maxdem(lon1, lat1, lon2, lat2)       # 超覆盖遍历经过像元的最高 DEM
los_blocked((lon,lat,alt), (lon,lat,alt)) -> bool     # 精确法（逐像元平顶柱体）
los_blocked_many(P, Q) -> bool[n]                     # numba 并行批量版
```
超覆盖定义为"闭像元与闭线段相交"，恰过角点时相邻两像元都计入；240 条航段的像元集合与独立原型 probe 完全一致。

## energy：航段时间与能耗

```python
from common.energy import L_eq, leg_time, leg_phase_times, leg_energy, leg_energy_parts, climb_coef, \
    roundtrip_energy, roundtrip_time, max_payload
leg_time(g, a, b)                 # h+/v↑ + d/vc + h-/v↓
leg_phase_times(g, a, b)          # (爬升, 巡航, 下降) 时长
leg_energy(g, a, b, q)            # q 为该航段剩余载荷；q 可为 numpy 数组
roundtrip_energy(g, s, q)         # 单点往返（回程 q=0），q 可为数组
roundtrip_time(g, s, n)           # 准备+装载·n+去程+交接(hb+hk·n)+回程 = 结果表"往返时间"
max_payload(g, s, rho=None)       # rho 任取；空载也超限返回 NaN（NaN 与任何质量比较均为 False）
```

## sortie：运输架次

```python
from common.sortie import eval_sortie, sortie_energy, route_str, parse_route
ev = eval_sortie('B', ['S002', 'S012'],            # 也接受 'O01-S002-S012-O01'
                 {'S002': ['S002-MED-01', 'S002-WAT-01'], 'S012': ['S012-MED-01']},   # 也接受货箱列表
                 start=0.0, rho=None)
ev.feasible, ev.reasons            # True, []；不可行时给出原因（超载/超体积/能耗超限/货箱重复/不属于该站…）
ev.mass, ev.volume, ev.n, ev.E, ev.soc_end, ev.cap
ev.start, ev.takeoff, ev.arrive['S002'], ev.depart['S002'], ev.deliver['S002-MED-01'], ev.ret
ev.duration                        # R-S（往返时间）
ev.t_chg, ev.bat_ready             # 电池充满时刻 = ret + t_chg
ev.legs[k]                         # LegEval(frm,to,q,t_dep,t_top,t_desc,t_arr,E,E_hor,E_up,geom)
ev.route_str                       # 'O01-S002-S012-O01'
sortie_energy(g, route, {'S002': 17.0, 'S012': 3.0})   # 只给各站卸货质量的快速能耗
```
容差：质量 1e-9 kg、体积 1e-9 m³（避免 5×0.012 之类浮点累加误判）、能耗 1e-9 kWh。
交付完成时刻 = 该站交接结束时刻；返回时刻 = 降至 O01 地面。

## charge：充电

```python
from common.charge import t_chg, t_chg_type
t_chg(s, T_full)          # s 为小数 SOC
t_chg_type('A', s)        # 'A'/'B'/'C'/'R'
```

## relay：中继架次

```python
from common.relay import eval_relay, relay_path, earliest_ready, max_serve_time
ev = eval_relay(lon, lat, h_agl, start=0.0, serve_end=None)   # serve_end=None 取能量允许的最晚时刻
ev.path.z_h, ev.path.H_r, ev.path.t_out, ev.path.t_back, ev.path.E_fly
ev.takeoff, ev.arrive, ev.ready（建链完成=服务开始）, ev.serve_end, ev.ret, ev.E, ev.soc_end, ev.feasible
ev.serve_end_max, ev.uav_free（= ret+300）, ev.pack_ready（= ret+t_chg）, ev.pos（服务位置）
max_serve_time(lon, lat, h_agl)   # 单架次最长服务时长 s
```

## comm：通信

```python
from common import comm
comm.L_TG, comm.L_TR, comm.L_RG           # 122 / 116 / 126 dB
comm.path_loss(p, q) -> (L_path, b, D)
comm.direct_ok(p), comm.backhaul_ok(r), comm.access_ok(p, r), comm.relay_ok(p, r)
comm.direct_ok_many(P), comm.access_ok_many(P, r), comm.link_ok_many(P, Q, Lmax)   # 批量（距离剪枝 + numba）
tr = comm.leg_track('O01', 'S008')        # 航迹采样（垂直 ≤5 m、水平 ≤10 m），与机型无关
tr.phase (0 爬升/1 巡航/2 下降), tr.u, tr.lon, tr.lat, tr.alt, tr.P, tr.offsets(g)   # offsets 为相对航段出发时刻的时间
comm.leg_direct('O01', 'S008')            # 各采样点直连可用性（缓存）
comm.hover_pos('S008')                    # 交接悬停点 (lon, lat, z+30)
```

## metrics：配送指标

```python
from common.metrics import delivery_metrics
m = delivery_metrics({box_id: C_b, ...})   # F1, F2(=Σw·C/Σw), F1_prime, on_time_rate, hard_violations, missing ...
```

## 预计算结果（`03_结果/common/`）
- `legs.csv`：240 条有向航段几何量及各机型时间、能耗系数；
- `direct_link_*.npz` / `direct_link_summary.csv`：各航段沿航迹直连可用性；
- `g01_horizon.csv`、`direct_cover_grid.npz`：G01 地平线与直连覆盖（作图用）。
