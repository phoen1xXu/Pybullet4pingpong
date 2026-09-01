"""报告五 markdown -> PDF 编译(pandoc + xelatex/ctexart)。

用法: .venv311/Scripts/python.exe tools/build_q5_pdf.py [--validate]
- 预处理: 带路径的插图引用(**图 X-Y**(``path``))展开为独立段落嵌入图+图注;
  组合变音符(ŷ/n̂)与数学符号(½ ‖ ∥)转 LaTeX; 表格内裸下划线标识符转代码格式
- 编译: pandoc --pdf-engine=xelatex -V documentclass=ctexart;
  cwd=仓库根, 使 docs/q5_figs/... 相对路径可解析; 临时 md 落仓库根 _tmp_*.md
- 输出: docs/第五次季度报告.pdf
- --validate: pymupdf 渲染抽样页到 docs/q5_pdf_preview/*.png
"""
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'docs', '第五次季度报告.md')
OUT = os.path.join(ROOT, 'docs', '第五次季度报告.pdf')
TMP_MD = os.path.join(ROOT, '_tmp_q5_report_pdf.md')
HEADER = os.path.join(ROOT, 'tools', 'build_q5_pdf_header.tex')
PREVIEW_DIR = os.path.join(ROOT, 'docs', 'q5_pdf_preview')

PANDOC_CANDIDATES = [
    shutil.which('pandoc'),
    r'C:\Users\Phoenix\AppData\Local\Pandoc\pandoc.exe',
]
MIKTEX_BIN = r'C:\Users\Phoenix\AppData\Local\Programs\MiKTeX\miktex\bin\x64'

# **图 X-Y**(`path`)描述 → 独立段落嵌入图(描述并入图注); 兼容全角/半角括号
FIG_RE = re.compile(
    r'\*\*(图 [0-9]+-[0-9]+)\*\*[（(]`([^`]+\.png)`([^）)]*)[）)]([^；;\n]*)[；;]?')
# 组合变音符: 字母 + U+0307(点)/U+0308(双点)
DOT_RE = re.compile(r'([A-Za-z])\u0307')
DDOT_RE = re.compile(r'([A-Za-z])\u0308')
# 行内代码 → 可断行 \texttt(长路径/方法名防溢出)
CODE_RE = re.compile(r'`([^`\n]+)`')
# 表格行中未加反引号的下划线标识符(hit_and_land 等) → 代码格式, 防窄列溢出
TABLE_IDENT_RE = re.compile(
    r'(?![`])([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)(?![`\w])')
LATEX_SPECIALS = {
    '\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
    '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
    '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
}

# 嵌入宽度: FULL_W 双/多面板图 100% 防字号缩水; COL_W 窄图 62% 防拉伸失真
FIG_FULL = ('fig_3-1_arch.png', 'fig_4-1_action.png', 'fig_4-2_pred.png',
            'fig_4-4_timing.png', 'fig_5-1_reward.png', 'fig_5-2_lineage.png',
            'fig_6-6_action_usage.png', 'fig_7-2_sensitivity.png')
FIG_NARROW = ('fig_4-3_pose.png',)
FIG_WIDTHS = {n: '100%' for n in FIG_FULL}
FIG_WIDTHS.update({n: '62%' for n in FIG_NARROW})


def preprocess(text: str) -> str:
    # 数字区间号 ~ 会被 pandoc 解析为下标语法, 统一转 en dash; 全角 ～ 同处理
    text = re.sub(r'(?<=[0-9])~(?=[0-9])', '\u2013', text)
    text = text.replace('~', '\\~')
    text = text.replace('\uff5e', '\u2013')
    text = DOT_RE.sub(r'$\\dot{\1}$', text)
    text = DDOT_RE.sub(r'$\\ddot{\1}$', text)
    # 帽符号与数学符号直转(newunicodechar 的组合变音符/分数在 pandoc 模板下展开异常)
    text = text.replace('n\u0302', '$\\hat{n}$')
    text = text.replace('\u0177', '$\\hat{y}$')
    text = text.replace('½', '$\\tfrac{1}{2}$')
    text = text.replace('‖', '$\\|$')
    text = text.replace('∥', '$\\|$')

    def repl(m):
        num, path, note, desc = m.group(1), m.group(2), m.group(3), m.group(4)
        note = note.strip().lstrip('，,、 ')
        desc = desc.strip()
        cap = num + (f'（{note}）' if note else '')
        cap = (cap + ' ' + desc) if desc else cap
        w = FIG_WIDTHS.get(path.rsplit('/', 1)[-1], '80%')
        # 矢量优先: 同名 .pdf 存在则嵌矢量版(md 源仍引用 .png, 渲染图无 pdf 自动回退)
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
    # 附录前强制清空浮动队列, 防末章浮动图被 longtable 卡到文末
    marker = '## 附：数据与实验可用性'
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
        for kw in ('环境行为正确性', '五档泛化', '扩散模仿', '目标通道响应',
                   '数据与实验可用性', '课程式训练链'):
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
