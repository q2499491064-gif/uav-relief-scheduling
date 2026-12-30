# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
import zipfile, re, sys, glob, os
from xml.etree import ElementTree as ET
NS = {'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
      'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def col2num(c):
    n=0
    for ch in c: n = n*26 + ord(ch)-64
    return n
def read_xlsx(path):
    z = zipfile.ZipFile(path)
    ss=[]
    if 'xl/sharedStrings.xml' in z.namelist():
        r = ET.fromstring(z.read('xl/sharedStrings.xml'))
        for si in r.findall('m:si', NS):
            ss.append(''.join(t.text or '' for t in si.iter('{%s}t'%NS['m'])))
    wb = ET.fromstring(z.read('xl/workbook.xml'))
    rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    relmap = {r.get('Id'): r.get('Target') for r in rels}
    out = {}
    for sh in wb.find('m:sheets', NS):
        name = sh.get('name'); rid = sh.get('{%s}id'%NS['r'])
        tgt = relmap[rid]
        tgt = tgt.lstrip('/')
        if not tgt.startswith('xl/'): tgt = 'xl/' + tgt
        x = ET.fromstring(z.read(tgt))
        rows = {}
        for row in x.iter('{%s}row'%NS['m']):
            for c in row.findall('m:c', NS):
                ref = c.get('r'); t = c.get('t')
                m = re.match(r'([A-Z]+)(\d+)', ref)
                col, rn = col2num(m.group(1)), int(m.group(2))
                v = c.find('m:v', NS)
                val = None
                if t == 's' and v is not None: val = ss[int(v.text)]
                elif t == 'inlineStr':
                    val = ''.join(tt.text or '' for tt in c.iter('{%s}t'%NS['m']))
                elif v is not None: val = v.text
                f = c.find('m:f', NS)
                if f is not None and f.text: val = f'{val} [={f.text}]'
                rows.setdefault(rn, {})[col] = val
        merges = [mc.get('ref') for mc in x.iter('{%s}mergeCell'%NS['m'])]
        out[name] = (rows, merges)
    return out
for p in sys.argv[1:]:
    print('='*100); print('FILE:', p)
    d = read_xlsx(p)
    for name, (rows, merges) in d.items():
        print('-'*80); print('SHEET:', name, ' merges:', merges)
        if not rows: continue
        maxc = max(max(r.keys()) for r in rows.values())
        for rn in sorted(rows):
            r = rows[rn]
            print(rn, ' | '.join('' if r.get(c) is None else str(r.get(c)) for c in range(1, maxc+1)))
