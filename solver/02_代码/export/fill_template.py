# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""把各问结果写入官方模板 → 03_结果/结果提交.xlsx（模板原有 6 页的页名、列头与顺序不变；Q3 另加 Q3_运输架次、Q3_逐箱交付两页，置于最后）。

数据来源（均为 UTF-8-BOM CSV，列名与模板一致或为其超集）：
    Q1_单点组批   03_结果/q1/q1_batches.csv
    Q2_运输架次   03_结果/q2/sorties.csv 前 8 列
    Q2_逐箱交付   03_结果/q2/deliveries.csv 前 4 列
    Q3_中继架次   03_结果/q3/relay_sorties.csv 前 11 列
    Q3_通信保障   03_结果/q3/comm_phases.csv
    Q4_分区配置   03_结果/q4/q4_partition.csv
    Q3_运输架次   03_结果/q3/sorties.csv 前 8 列（新增页，列同 Q2；置于模板各页之后）
    Q3_逐箱交付   03_结果/q3/deliveries.csv 前 4 列（新增页，列同 Q2）

    python -m export.fill_template [--out 路径]
"""
from __future__ import annotations

# 数值库单线程（必须在 import numpy 之前；multiprocessing 子进程继承环境变量）
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import sys
from copy import copy
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import paths  # noqa: E402

R = paths.RESULTS
SOURCES = {
    'Q1_单点组批': R / 'q1' / 'q1_batches.csv',
    'Q2_运输架次': R / 'q2' / 'sorties.csv',
    'Q2_逐箱交付': R / 'q2' / 'deliveries.csv',
    'Q3_中继架次': R / 'q3' / 'relay_sorties.csv',
    'Q3_通信保障': R / 'q3' / 'comm_phases.csv',
    'Q4_分区配置': R / 'q4' / 'q4_partition.csv',
    'Q3_运输架次': R / 'q3' / 'sorties.csv',
    'Q3_逐箱交付': R / 'q3' / 'deliveries.csv',
}
NEW_SHEETS = {'Q3_运输架次': 'Q2_运输架次', 'Q3_逐箱交付': 'Q2_逐箱交付'}   # 新页 → 复制列头的模板页
NUM_FMT = {'（s）': '0.0', '（kWh）': '0.0000', 'SOC（%）': '0.00', '（kg）': '0.###', '（m³）': '0.000', '（°）': '0.0000000',
           '（m）': '0.00'}


def read_csv(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def _header(ws):
    return [c.value for c in ws[1] if c.value not in (None, '')]


def _conv(v, col):
    if v is None or v == '':
        return None
    if col.endswith('（s）') or col.endswith('（kWh）') or col.endswith('（%）') or col.endswith('（kg）') \
            or col.endswith('（m³）') or col.endswith('（°）') or col.endswith('（m）') or col.endswith('数') \
            or col.startswith('K（'):
        try:
            f = float(v)
            return int(f) if f.is_integer() and ('数' in col or col.startswith('K（')) else f
        except ValueError:
            return v
    return v


def fill(out_path: Path):
    wb = openpyxl.load_workbook(paths.TEMPLATE)
    for new, src in NEW_SHEETS.items():     # 新增页依次接在模板各页之后，模板页序不变
        if new not in wb.sheetnames:
            ws0 = wb[src]
            ws = wb.create_sheet(new)
            for j, c in enumerate(ws0[1], start=1):
                cc = ws.cell(row=1, column=j, value=c.value)
                if c.has_style:
                    cc.font, cc.fill, cc.border, cc.alignment = copy(c.font), copy(c.fill), copy(c.border), copy(c.alignment)
                ws.column_dimensions[cc.column_letter].width = ws0.column_dimensions[c.column_letter].width
    report = []
    for sheet, src in SOURCES.items():
        ws = wb[sheet]
        hdr = _header(ws)
        if not src.exists():
            report.append(f'{sheet}: 缺少数据文件 {src}')
            continue
        rows = read_csv(src)
        missing = [h for h in hdr if h not in rows[0]] if rows else hdr
        if missing:
            report.append(f'{sheet}: 数据缺列 {missing}')
            continue
        if ws.max_row > 1:
            ws.delete_rows(2, ws.max_row)
        for i, r in enumerate(rows, start=2):
            for j, h in enumerate(hdr, start=1):
                c = ws.cell(row=i, column=j, value=_conv(r[h], h))
                for k, fmt in NUM_FMT.items():
                    if h.endswith(k) and isinstance(c.value, float):
                        c.number_format = fmt
        report.append(f'{sheet}: {len(rows)} 行')
    wb.save(out_path)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(R / '结果提交.xlsx'))
    a = ap.parse_args()
    for line in fill(Path(a.out)):
        print(line)
    print('写入', a.out)


if __name__ == '__main__':
    main()
