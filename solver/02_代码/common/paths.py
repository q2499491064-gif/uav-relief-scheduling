# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""项目路径常量：以 02_代码 的上一级目录为根，全部用相对位置（pathlib 处理中文路径）；目录可整体移动。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # 02_代码 的上一级目录
CODE = ROOT / '02_代码'
DATA = ROOT / 'D题' / '数据'
BASE = DATA / '无人机应急物资运输基础数据'
XLSX_NODES = BASE / '调度中心与服务区.xlsx'
XLSX_BOXES = BASE / '物资需求与配送时限.xlsx'
XLSX_UAV = BASE / '运输无人机数据.xlsx'
XLSX_RELAY = BASE / '中继无人机数据.xlsx'
XLSX_LINK = BASE / '通信链路参数.xlsx'
DEM_MAT = (DATA / '镇龙乡地理空间数据' / '镇龙乡及周边地理数据' / '数字高程模型数据（DEM）'
           / '镇龙乡及周边30米DEM.mat')
TEMPLATE = ROOT / 'D题' / '结果提交模板.xlsx'
RESULTS = ROOT / '03_结果'
RES_COMMON = RESULTS / 'common'
PROBE = next((p for p in (ROOT / '独立核验' / 'probe', ROOT / '00_总控' / 'probe') if p.is_dir()),
             ROOT / '00_总控' / 'probe')                # 独立核验原型：提交包布局在前，开发布局在后


def rel(p) -> str:
    """写进结果文件的路径记录：在根目录之下时写相对根目录的路径（正斜杠），不写本机绝对路径；否则原样返回。"""
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)
