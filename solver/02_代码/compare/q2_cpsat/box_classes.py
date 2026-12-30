# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""货箱类（引理"货箱类等价"的数据）：按 pool.py 的同一归类规则，把 80 箱归并为若干类，写出类数、归类依据与各类的货箱编号。

    cd 02_代码 && python -m compare.q2_cpsat.box_classes        → 03_结果/compare/q2_cpsat/box_classes.json

归类规则与 pool.py 的 _ckey 相同：同一服务区、同一物资类型，且应急优先系数、期望送达时间、硬时限都相同的货箱归为一类。
另核对同类货箱的质量与体积是否相同（交换论证的前提）。只读附件数据，无随机数，重复运行结果相同。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from common import paths  # noqa: E402
from common import scenario as sc  # noqa: E402
from compare.q2_cpsat import pool  # noqa: E402

OUT = paths.RESULTS / 'compare' / 'q2_cpsat' / 'box_classes.json'
CAT_CN = {'MED': '医疗物资', 'WAT': '饮用水', 'FOD': '食品', 'HYG': '卫生用品'}


def main():
    same_wv = all(len({(sc.BOXES[b].w, sc.BOXES[b].v) for b in bs}) == 1 for bs in pool.CLS_BOXES)
    classes = []
    for k, bs in enumerate(pool.CLS_BOXES):
        site, cat, pri, due, hard = pool.CLS[k]
        classes.append(dict(类=k + 1, 服务区=site, 物资类型=CAT_CN.get(cat, cat), 应急优先系数=pri, 期望送达时间_s=due,
                            硬时限_s=None if math.isinf(hard) else hard, 质量_kg=sc.BOXES[bs[0]].w,
                            体积=sc.BOXES[bs[0]].v, 箱数=len(bs), 货箱编号=list(bs)))
    out = dict(货箱数=len(sc.BOX_IDS), 货箱类数=pool.NCLS, 多箱类数=sum(1 for bs in pool.CLS_BOXES if len(bs) > 1),
               归类依据=('同一服务区、同一物资类型，且应急优先系数、期望送达时间、硬时限都相同的货箱归为一类'
                     '（compare/q2_cpsat/pool.py 的 _ckey）；无硬时限的类记为 null'),
               同类货箱质量与体积相同=same_wv, 各类=classes)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'货箱 {out["货箱数"]} 箱 → {out["货箱类数"]} 类（其中多箱类 {out["多箱类数"]} 个）；'
          f'同类质量与体积相同：{same_wv} → {OUT}')


if __name__ == '__main__':
    main()
