# -*- coding: utf-8 -*-
"""训练实证证据图(PPT 页2): round4 四联曲线, 大字号保证投影可读。"""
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

from tensorboard.backend.event_processing import event_accumulator

evdir = os.path.join(ROOT, 'runs', 'googlev1_ppo_40hz_20260820_223157_round4',
                     'tensorboard', 'ppo_baseline_seed0_1')
ea = event_accumulator.EventAccumulator(evdir)
ea.Reload()


def curve(tag):
    es = ea.Scalars(tag)
    x = np.array([e.step for e in es], dtype=float)
    y = np.array([e.value for e in es], dtype=float)
    # 按 500 步分桶重采样: 事件步数不均匀时 x[::n] 会中途断线
    bins = np.arange(x[0], x[-1] + 500, 500)
    idx = np.digitize(x, bins)
    xs, ys = [], []
    for b in range(1, len(bins)):
        m = idx == b
        if m.any():
            xs.append(x[m].mean())
            ys.append(y[m].mean())
    return x, y, np.array(xs), np.array(ys)


fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), dpi=150)
specs = [
    ('rollout/ep_len_mean', '回合长度(存活)', '#2E7D8C',
     '“活着”但无进展: 46→31 步缓慢收缩'),
    ('rollout/ep_rew_mean', '回合奖励', '#B0413E',
     '爬到 ~0: 只会躲惩罚, 事件分恒为 0'),
    ('task/hit_rate', '触球率 hit', '#2C7A4B',
     '恒为 0 —— 训练 10 万步, 一次都没碰到球'),
    ('task/land_rate', '回球落台率 land', '#6D2E46',
     '恒为 0'),
]
for ax, (tag, title, color, note) in zip(axes.flat, specs):
    x, y, xs, ys = curve(tag)
    ax.plot(x, y, color=color, alpha=0.18, lw=0.8)
    ax.plot(xs, ys, color=color, lw=2.4)
    ax.set_title(title, fontsize=17, loc='left', fontweight='bold')
    ax.set_xlabel('训练步数', fontsize=12)
    ax.tick_params(labelsize=12)
    ax.grid(alpha=0.3)
    ax.annotate(note, xy=(0.02, 0.92), xycoords='axes fraction', va='top',
                fontsize=12.5, color='#33475B')
    ax.margins(x=0.01)
fig.tight_layout(rect=[0, 0, 1, 0.985])
fig.savefig(os.path.join(ROOT, 'ppt_assets', 'train_round4.png'), dpi=150,
            facecolor='white')
print('saved train_round4.png')
