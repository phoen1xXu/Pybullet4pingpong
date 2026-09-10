"""生成报告二插图预览册 figures_preview.tex(从 fig_captions.md 取图注)。"""
import io
import os
import re

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'q2_figs')
md = io.open(BASE + '/fig_captions.md', encoding='utf-8').read()
caps = dict((m.group(1), m.group(2))
            for m in re.finditer(r'- `([\w-]+\.(?:tikz|png))`: (.+)', md))
ORDER = ['fig_2-1_roadmap.tikz', 'fig_3-1_model_render.png', 'fig_4-1_phase.tikz',
         'fig_4-2_tau_g.tikz', 'fig_4-3_gcomp_pose.png',
         'fig_5-1_step.tikz', 'fig_5-2_sine.tikz',
         'fig_5-3_droop.tikz', 'fig_5-4_vel_track.tikz', 'fig_5-5_ik3d.png',
         'fig_5-6_ik_err.tikz', 'fig_6-1_arch.tikz', 'abb_modes.tikz',
         'abb_trapezoid.tikz', 'abb_wrist_fix.tikz', 'abb_accuracy.tikz',
         'abb_singular.tikz']
missing = [f for f in ORDER if f not in caps]
assert not missing, missing

UNICODE = {'β': r'\ensuremath{\beta}', 'κ': r'\ensuremath{\kappa}',
           'σ': r'\ensuremath{\sigma}', 'ω': r'\ensuremath{\omega}',
           'τ': r'\ensuremath{\tau}', 'μ': r'\ensuremath{\mu}',
           'Δ': r'\ensuremath{\Delta}', '≈': r'\ensuremath{\approx}',
           '√': r'\ensuremath{\surd}', '×': r'\ensuremath{\times}',
           '±': r'\ensuremath{\pm}', '·': r'\ensuremath{\cdot}',
           '−': r'\ensuremath{-}', '→': r'\ensuremath{\rightarrow}',
           '∈': r'\ensuremath{\in}', '≤': r'\ensuremath{\leq}',
           '≥': r'\ensuremath{\geq}', 'π': r'\ensuremath{\pi}',
           'α': r'\ensuremath{\alpha}'}
UNI = '\n'.join('\\newunicodechar{%s}{%s}' % (c, v) for c, v in UNICODE.items())

FIGNO = {'fig_2-1_roadmap.tikz': '2-1', 'fig_3-1_model_render.png': '3-1',
         'fig_4-1_phase.tikz': '4-1', 'fig_4-2_tau_g.tikz': '4-2',
         'fig_4-3_gcomp_pose.png': '4-3',
         'fig_5-1_step.tikz': '5-1', 'fig_5-2_sine.tikz': '5-2',
         'fig_5-3_droop.tikz': '5-3', 'fig_5-4_vel_track.tikz': '5-4',
         'fig_5-5_ik3d.png': '5-5', 'fig_5-6_ik_err.tikz': '5-6',
         'fig_6-1_arch.tikz': '6-1'}

parts = []
for f in ORDER:
    no = FIGNO.get(f, f[:-5] if f.endswith('.tikz') else f[:-4]).replace('_', r'\_')
    cap = caps[f].replace('_', r'\_')
    if f.endswith('.tikz'):
        parts.append('\\begin{center}\n\\input{%s}\n'
                     '\\end{center}\n'
                     '\\begin{center}\\footnotesize 图 %s: %s\\end{center}'
                     % (f, no, cap))
    else:
        parts.append('\\begin{center}\n\\includegraphics[width=.95\\textwidth]{%s}\n'
                     '\\end{center}\n\\begin{center}\\footnotesize 图 %s: %s\\end{center}'
                     % (f, no, cap))

HEAD = (r'\documentclass[11pt]{ctexart}' + '\n'
        + r'\usepackage[margin=1cm]{geometry}' + '\n'
        + r'\usepackage{graphicx}' + '\n'
        + r'\usepackage{pgfplots}' + '\n'
        + r'\usepackage{newunicodechar}' + '\n'
        + UNI + '\n'
        + r'\usepgfplotslibrary{groupplots}' + '\n'
        + r'\pgfplotsset{compat=1.18}' + '\n'
        + r'% tikzplotlib 把字号比例写成节点级 scale=0.325-0.45(11pt 基字 -> 3.6-5.0pt),'
        + '\n'
        + r'% 全局提字阶到 \LARGE: 0.325 档回 5.6pt, 0.45 档回 7.8pt, 过 5pt 地板'
        + '\n'
        + r'\tikzset{every node/.append style={font=\LARGE}}' + '\n'
        + r'\title{报告二(机械臂控制方案) 插图预览册}' + '\n'
        + r'\author{}' + '\n'
        + r'\date{}' + '\n'
        + r'\begin{document}' + '\n'
        + r'\maketitle' + '\n'
        + r'\newpage' + '\n')

tex = HEAD + '\n'.join(parts) + '\n' + r'\end{document}' + '\n'
with io.open(BASE + '/figures_preview.tex', 'w', encoding='utf-8', newline='\n') as fh:
    fh.write(tex)
print('ok,', len(ORDER), 'figures')