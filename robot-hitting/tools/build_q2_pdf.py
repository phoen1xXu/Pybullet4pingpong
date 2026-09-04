"""报告二 markdown -> PDF 编译(pandoc + xelatex/ctexart)。

用法: .venv311/Scripts/python.exe tools/build_q2_pdf.py [--validate]
- 预处理: 带路径的插图引用(**图 X-Y**(``path``))展开为独立段落嵌入图+图注;
  组合变音点导数(q\\u0307)转 $\\dot{q}$, 预组合 x-with-dot 转 $\\dot{x}$
- 编译: pandoc --pdf-engine=xelatex -V documentclass=ctexart;
  cwd=仓库根, 使 docs/q2_figs/... 相对路径可解析; 临时 md 落仓库根 _tmp_*.md
- 输出: docs/第二次季度报告.pdf
- --validate: pymupdf 渲染抽样页(首页/图页/宽表页/附录)到 docs/q2_pdf_preview/*.png
"""
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'docs', '第二次季度报告.md')
OUT = os.path.join(ROOT, 'docs', '第二次季度报告.pdf')
TMP_MD = os.path.join(ROOT, '_tmp_q2_report_pdf.md')
HEADER = os.path.join(ROOT, 'tools', 'build_q2_pdf_header.tex')
PREVIEW_DIR = os.path.join(ROOT, 'docs', 'q2_pdf_preview')

PANDOC_CANDIDATES = [
    shutil.which('pandoc'),
    r'C:\Users\Phoenix\AppData\Local\Pandoc\pandoc.exe',
]
MIKTEX_BIN = r'C:\Users\Phoenix\AppData\Local\Programs\MiKTeX\miktex\bin\x64'

# **图 X-Y**（`path`可选附注）描述文字； → 独立段落嵌入图(描述并入图注)
FIG_RE = re.compile(
    r'\*\*(图 [0-9]+-[0-9]+)\*\*（`([^`]+\.png)`([^）]*)）([^；\n]*)；?')
# 组合变音符: 字母 + U+0307(点) 与预组合 ẋ
DOT_RE = re.compile(r'([A-Za-z])\u0307')
# 行内代码 → 可断行 \texttt(长路径/方法名在窄列与两端对齐下防溢出)
CODE_RE = re.compile(r'`([^`\n]+)`')
# 表格行中未加反引号的下划线标识符(如 VELOCITY_CONTROL) → 代码格式, 防窄列溢出
TABLE_IDENT_RE = re.compile(r'(?![`])([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)(?![`\w])')
LATEX_SPECIALS = {
    '\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
    '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
    '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
}


# 通栏宽图在单栏版的嵌入宽度(默认 80%; 全宽双面板图保持 100% 防字号缩水)
FIG_WIDTHS = {'abb_singular.png': '62%', 'abb_accuracy.png': '62%',
             'fig_5-3_droop.png': '100%', 'fig_5-4_vel_track.png': '100%',
             'fig_6-1_arch.png': '70%'}


def preprocess(text: str) -> str:
    text = DOT_RE.sub(r'$\\dot{\1}$', text)
    text = text.replace('\u1e8b', '$\\dot{x}$')

    def repl(m):
        num, path, note, desc = m.group(1), m.group(2), m.group(3), m.group(4)
        note = note.strip().lstrip('，,、 ')
        desc = desc.strip()
        cap = num + (f'（{note}）' if note else '')
        cap = (cap + ' ' + desc) if desc else cap
        w = FIG_WIDTHS.get(path.rsplit('/', 1)[-1], '80%')
        # 矢量优先: 同名 .pdf 存在则嵌矢量版(md 源仍引用 .png, 照片图无 pdf 自动回退)
        pdf = path[:-4] + '.pdf'
        if os.path.exists(os.path.join(ROOT, pdf)):
            path = pdf
        return f'\n\n![{cap}]({path}){{width={w}}}\n\n'

    text = FIG_RE.sub(repl, text)

    lines = []
    for line in text.split('\n'):
        if line.lstrip().startswith('|'):
            # 仅在反引号代码段之外包标识符, 避免嵌套反引号错位配对
            parts = line.split('`')
            for i in range(0, len(parts), 2):
                parts[i] = TABLE_IDENT_RE.sub(lambda m: f'`{m.group(1)}`', parts[i])
            line = '`'.join(parts)
        lines.append(line)
    text = '\n'.join(lines)

    def code_repl(m):
        s = ''.join(LATEX_SPECIALS.get(ch, ch) for ch in m.group(1))
        s = s.replace(r'\_', r'\_\allowbreak{}')
        s = s.replace('/', r'/\allowbreak{}')
        s = s.replace('.', r'.\allowbreak{}')
        return '\\texttt{' + s + '}'

    text = CODE_RE.sub(code_repl, text)
    # 附录的 longtable 会卡住未落位的浮动图(如图 7-1 被推到文末),
    # 在附录标题前强制清空浮动队列并另起一页。
    marker = '## 附：实验数据与插图清单'
    if marker in text:
        text = text.replace(marker, '\\clearpage\n\n' + marker, 1)
    return text


def build():
    text = preprocess(open(SRC, encoding='utf-8').read())
    with open(TMP_MD, 'w', encoding='utf-8') as f:
        f.write(text)

    pandoc = next(p for p in PANDOC_CANDIDATES if p and os.path.isfile(p))
    env = os.environ.copy()
    env['PATH'] = MIKTEX_BIN + os.pathsep + env['PATH']
    cmd = [
        pandoc, TMP_MD, '-o', OUT,
        '--pdf-engine=xelatex',
        '-V', 'documentclass=ctexart',
        '-V', 'fontsize=11pt',
        '-V', 'geometry:margin=2.4cm',
        '-V', 'secnumdepth=-2',          # 章节号已在 md 手写, 关闭 LaTeX 自动编号
        '--toc', '--toc-depth=2',
        '--include-in-header', HEADER,
        '--resource-path', ROOT,
    ]
    print('pandoc:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    print('OK ->', OUT)


def validate():
    import fitz  # pymupdf

    doc = fitz.open(OUT)
    print(f'pages={len(doc)}')
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    hits = {}
    for i, page in enumerate(doc):
        t = page.get_text().replace(' ', '').replace('\u3000', '')
        for kw in ('图2-1', '表5-1', '雅可比伪逆', '表6-1', '表6-2', '图7-1', '保真接口与测试'):
            if kw in t and kw not in hits:
                hits[kw] = i
    print('landmark pages:', hits)
    for label, idx in [('first', 0)] + [(k, v) for k, v in hits.items()]:
        pix = doc[idx].get_pixmap(dpi=110)
        p = os.path.join(PREVIEW_DIR, f'page-{idx + 1:02d}_{label}.png')
        pix.save(p)
        print('preview:', p)
    doc.close()


if __name__ == '__main__':
    build()
    if '--validate' in sys.argv:
        validate()
