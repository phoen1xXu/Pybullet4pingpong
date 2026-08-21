# -*- coding: utf-8 -*-
"""课程链阶梯图(V1 命中率) + 论文落点包络图, 供 PPT 页2/页1 使用。
数据源: archives/arch_v1_single_arm/TRAINING_PIPELINE.md + docs/baselines/2026-08-18_baseline.md
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

for _f in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'):
    if any(_f.lower() in f.name.lower() for f in fm.fontManager.ttflist):
        matplotlib.rcParams['font.sans-serif'] = [_f, 'DejaVu Sans']
        break
matplotlib.rcParams['axes.unicode_minus'] = False

NAVY = '#16324F'
ORANGE = '#dd8452'      # 淡橙(seaborn, 对齐 viz_ball_distribution 落点图)
STEEL = '#4c72b0'       # 淡蓝(seaborn, 对齐 viz_ball_distribution 起点图)
MUTED = '#5A6B7C'

OUT = os.path.join(ROOT, 'ppt_assets')

# ================= 1. 课程链阶梯图 =================
# 样式对齐落点图(serve_landing_envelope.png): 白底、左对齐粗体导航蓝标题、
# 全框、11pt 刻度、alpha 0.3 网格; 柱顶标签 13pt 深灰(去 20pt 彩色大字)
fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=150)

nodes = [
    ('Stage 0\n基础单臂', 83, '302k 步'),
    ('Stage 1\n来球加宽', 69, '泛化挑战'),
    ('Stage 2a\n评估区间', 83, '35k 步'),
    ('单臂正式评估', 99, '200 集'),
    ('Stage 4b\n双臂对打', 97.7, '80k 步'),
]
xs = np.arange(len(nodes))
vals = [n[1] for n in nodes]
labels = [n[0] for n in nodes]
notes = [n[2] for n in nodes]

# 单臂段(前 4 节点)用钢青, 双臂段(最后)用橙
colors = [STEEL, STEEL, STEEL, STEEL, ORANGE]

# 阶梯主体
for i, (x, v, c) in enumerate(zip(xs, vals, colors)):
    ax.bar(x, v, width=0.55, color=c, zorder=3)
    ax.text(x, v + 2.2, f'{v}%', ha='center', fontsize=13, color='#1E2A38',
            zorder=4)
    ax.text(x, -9, labels[i], ha='center', fontsize=11, color='#1E2A38')
    ax.text(x, -16, notes[i], ha='center', fontsize=9, color=MUTED)

# v3→v4 分隔: 橙色竖线贯穿柱间隙, 线顶小标签(9pt, 不撞 97.7% 标签)
ax.plot([3.5, 3.5], [0, 103], color=ORANGE, lw=2.5, zorder=2)
ax.text(3.5, 104.5, 'v3 → v4', ha='center', va='bottom',
        fontsize=8.5, fontweight='bold', color=ORANGE)

# 对打能力注记(放左上空白)
ax.annotate('平均连续对打 13 拍(上限 20 拍)',
            xy=(4, 97.7), xytext=(0.9, 112),
            fontsize=11.5, color=NAVY,
            arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.2))

ax.set_ylim(0, 120)
ax.set_ylabel('单拍命中率 (%)', fontsize=13)
ax.set_xticks([])
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.tick_params(labelsize=11)
ax.grid(alpha=0.3, zorder=0)
# 对齐落点图: 保留全框(不去 top/right/bottom spines)
ax.set_title('课程式训练链: 从单臂到双臂', fontsize=16, fontweight='bold',
             color=NAVY, loc='left')

fig.savefig(os.path.join(OUT, 'curriculum_ladder.png'), dpi=150, facecolor='white')
print('saved curriculum_ladder.png')

# ================= 2. 论文落点包络图(干净版) =================
# 复用 viz_ball_distribution 的采样+积分逻辑
import importlib.util
spec = importlib.util.spec_from_file_location(
    'vbd', os.path.join(ROOT, 'tools', 'viz_ball_distribution.py'))
vbd = importlib.util.module_from_spec(spec)
sys.modules['vbd'] = vbd
spec.loader.exec_module(vbd)

np.random.seed(42)
d = vbd.DISTRIBUTIONS['baseline']
n = 500
lands = []
while len(lands) < n:
    s, v = vbd.sample_conditions(d, shape='gauss')
    land, _ = vbd.flight_landing(s, v, with_drag=True)
    if land is not None:
        lands.append(land)
lands = np.asarray(lands)
in_env = int(((lands[:, 0] >= d['land_x'][0]) & (lands[:, 0] <= d['land_x'][1]) &
              (lands[:, 1] >= d['land_y'][0]) & (lands[:, 1] <= d['land_y'][1])).sum())

fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=150)
ax.scatter(lands[:, 0], lands[:, 1], s=16, alpha=0.55, color=STEEL,
           label='仿真落点 (n=500)')
ax.add_patch(plt.Rectangle(
    (d['land_x'][0], d['land_y'][0]),
    d['land_x'][1] - d['land_x'][0], d['land_y'][1] - d['land_y'][0],
    fill=False, edgecolor='crimson', ls='--', lw=2.0, label='论文 Table VII 包络'))
ax.set_xlabel('x (m)', fontsize=13)
ax.set_ylabel('y (m)', fontsize=13)
ax.set_title('发球落点分布: 复刻论文 Table VII', fontsize=16, fontweight='bold',
             color=NAVY, loc='left')
ax.tick_params(labelsize=11)
ax.grid(alpha=0.3)
ax.legend(fontsize=11, loc='upper right')
ax.set_aspect('equal')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'serve_landing_envelope.png'), dpi=150,
            facecolor='white')
print('saved serve_landing_envelope.png')
