# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
"""在“门限统一收紧 m dB”下运行通信精细复核工具 link_microgap.py，不修改该工具。

link_microgap.py 从 probe_comm 按值导入 L_TG/L_TR/L_RG；对主方案以外的结果目录，结果写到 <结果目录>/microgap.json。本包装：
    ① 先导入 probe_comm 并把三条门限减 m（link_microgap 随后的 `from probe_comm import ...` 取到修补值）；
    ② 执行 link_microgap.py，再把 <结果目录>/microgap.json 改名为 microgap_m{m}.json，避免不同 m 互相覆盖。
    python robust_microgap.py <结果目录> <m> [dt=0.1] [视线步长=0.1]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import contextlib
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / 'link_microgap.py'


def main(res_dir, m, dt='0.1', step='0.1'):
    m = float(m)
    root = HERE.parents[2]                       # 项目根（相对路径）
    robust_root = (root / '03_结果' / 'sensitivity' / 'q3' / 'robust').resolve()
    assert robust_root in Path(res_dir).resolve().parents, '只允许复核本研究 robust/ 下的结果目录'
    sys.path.insert(0, str(next((p for p in (root / '独立核验' / 'probe', root / '00_总控' / 'probe') if p.is_dir()),
                                root / '00_总控' / 'probe')))   # 独立核验原型：提交包布局或开发布局
    with contextlib.redirect_stdout(io.StringIO()):
        import probe_comm
    base = (probe_comm.L_TG, probe_comm.L_TR, probe_comm.L_RG)
    probe_comm.L_TG, probe_comm.L_TR, probe_comm.L_RG = base[0] - m, base[1] - m, base[2] - m
    print(f'[microgap] 门限 {base} → {(probe_comm.L_TG, probe_comm.L_TR, probe_comm.L_RG)}（m={m:g}）', flush=True)
    src = TOOL.read_text(encoding='utf-8')
    out = Path(res_dir) / f'microgap_m{m:g}.json'
    assert "os.path.join(SRC, 'microgap.json')" in src, '工具输出路径写法已变化，请检查'
    alt = Path(res_dir) / 'microgap.json'        # 工具对非正式目录写 <结果目录>/microgap.json（下面改名）
    if alt.exists():
        alt.unlink()
    sys.argv = [str(TOOL), str(res_dir), str(dt), str(step)]
    g = {'__name__': '__main__', '__file__': str(TOOL)}
    exec(compile(src, str(TOOL), 'exec'), g)
    if not out.exists() and alt.exists():
        alt.replace(out)
    assert out.exists(), f'未找到精细复核输出 {out}'
    return str(out)


if __name__ == '__main__':
    main(*sys.argv[1:])
