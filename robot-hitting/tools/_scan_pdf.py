# -*- coding: utf-8 -*-
"""交付 PDF 文本层禁词扫描(含图内矢量文字)。用法: python _scan_pdf.py <pdf>"""
import sys

import pymupdf

FORBIDDEN = ['样张', '写作轨', 'md 口径', '口径对照', '协作总结', '留空', '暂缓',
             'tools/', '.py', '.npz', '.urdf', 'sim_runner', 'README',
             'manifest', 'RESUME', 'commit', 'git', '基线文档', '血缘',
             '已删', ' esk', 'TODO', 'v3', 'v4', '2a_wide', 'ckpoint',
             'fir_', 'q5_', 'q4_', 'q3_', 'q2_']
doc = pymupdf.open(sys.argv[1])
bad = {}
for i, page in enumerate(doc):
    t = page.get_text()
    for w in FORBIDDEN:
        if w in t:
            bad.setdefault(w, []).append(i + 1)
print('pages =', len(doc))
if bad:
    for w, pgs in bad.items():
        print('HIT %-14r pages %s' % (w, pgs))
else:
    print('clean: no forbidden tokens in text layer')
