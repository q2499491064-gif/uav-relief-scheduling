# compare：多算法对比实验

- q2_nsga2：Q2 多目标进化算法 NSGA-II，对比方法 M2。结果在 03_结果/compare/q2_nsga2/：best/ 为 δ = 1% 规则下的代表解，best_lex/ 为纯字典序最优解。
- q2_cpsat：Q2 集合划分数学启发式，对比方法 M3：架次池 + CP-SAT 精确选配与排程；含排程子问题的最优性检验 subcheck。
- q3_cover：Q3 站点覆盖、独占关系与单站失效（station_cover.py），以及站址筛选与验证实验的绘图数据（fig_confirm_data.py）；结果在 03_结果/compare/q3_cover/，列说明见该目录 README_station_cover.md。
- q2_lb：Q2 中 F2 的时间槽松弛下界（MILP + CP-SAT 交叉验证，含逐项去除分析）。
- 以上各算法只读调用 common、q2，结果写入 03_结果/compare/<同名目录>/。
- 相关的独立检验工具在 02_代码/sensitivity/q3/：
  - link_margin.py：Q3 逐秒链路余量与鲁棒性；
  - link_microgap.py：0.1 s 通信精细复核（检查说明 3.3 节）。
