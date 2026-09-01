# -*- coding: utf-8 -*-
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

BW, BH = 27.0, 21.0          # 统一节点尺寸
fig, ax = plt.subplots(figsize=(22, 23))
ax.set_xlim(0, 106); ax.set_ylim(0, 232)
ax.axis('off')
fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.005)

BI = '#3E6FA0'; BO = '#D98A2B'; BG = '#3E8E5A'; GR = '#A33'

# ---- 泳道背景 ----
for (x, y, w, h, c) in [(4, 52, 42, 148, '#EDF3FA'), (70, 52, 33, 148, '#FDF3E3'),
                         (4, 2, 98, 60, '#ECF7EE')]:
    ax.add_patch(Rectangle((x, y), w, h, facecolor=c, edgecolor='none', zorder=0))
ax.text(9, 197, '单臂击球环境 (v3) · RL 课程式主链', fontsize=15, weight='bold', color='#2B4A6E', zorder=2)
ax.text(71, 197, '双臂自对弈环境 (v4) · RL 继承链', fontsize=15, weight='bold', color='#8A551E', zorder=2)
ax.text(8, 57, '扩散策略模仿线（平行支线 · 不继承 RL 权重）', fontsize=14, weight='bold', color='#23583A', zorder=2)

def box(x, y, lines, edge, face='white', border=2.4, title_fs=11.5, meta_fs=9.0):
    b = FancyBboxPatch((x, y), BW, BH, boxstyle='round,pad=0.5',
                       facecolor=face, edgecolor=edge, linewidth=border, zorder=3)
    ax.add_patch(b)
    cx, top = x + BW/2, y + BH
    ax.text(cx, top - 3.2, lines[0], ha='center', va='top', fontsize=title_fs,
            weight='bold', color='#111', zorder=4)
    ax.text(cx, y + BH - 8.2, '\n'.join(lines[1:]), ha='center', va='top',
            fontsize=meta_fs, color='#333', zorder=4, linespacing=1.32)

def arrow(x1, y1, x2, y2, label=None, color='#666', lw=2.2, rad=0.0, lx=None, ly=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, shrinkA=2, shrinkB=2,
                                connectionstyle='arc3,rad=%s' % rad))
    if label:
        ax.text(lx if lx is not None else (x1+x2)/2,
                ly if ly is not None else (y1+y2)/2 + 1.5,
                label, fontsize=8.8, color=color, ha='center', va='bottom', zorder=6,
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='none', alpha=0.93))

def elbow(path, color='#23583A', lw=2.4):
    xs = [p[0] for p in path]; ys = [p[1] for p in path]
    ax.plot(xs, ys, color=color, lw=lw, zorder=5, solid_capstyle='round')
    ax.annotate('', xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]),
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, shrinkA=0, shrinkB=0))

# ---------- 节点 ----------
ax.text(27, 180.5, '训练起点（早期脚本已删除 · 零基础起训）', fontsize=10, color='#555',
        ha='center', va='center', bbox=dict(boxstyle='round,pad=0.45', facecolor='#F4F4F4',
                                            edgecolor='#8C8C8C', linewidth=1.6))
# 单臂主线 x=15..42
box(15, 133, ['sac_20260709_212941', '基础训练模型', '命中 83% · 7月9日'], BI)
box(15, 100, ['sac_stage1_ywide', '加宽来球 Y 分布', '命中 69% · 7月29日'], BI)
box(15, 67,  ['sac_stage2a_wide', '扩到 D/E 评估区间', '命中 83% · 7月29日'], BI)
box(15, 34,  ['sac_stage3_target_random', 'target 随机化', '命中 24% [效果差] · 7月30日'], GR, face='#FBEAEA', border=3.0)
# 分支 stage3.5
box(46, 34, ['sac_stage3.5_short_focus', '短球专项', '命中 35% [中等偏差] · 7月30日'], BI, face='#FDF6E7', border=2.4)
# 自对弈 x=74..101
box(74, 133, ['stage4_selfplay_20260730', '早期自对弈 (500k步)', 'rally ≈ 2.2 拍 · 7月30日'], BO)
box(74, 100, ['sac_stage4_selfplay', '修正 VecNormalize 加载', 'rally 2.7 拍 · 8月2日'], BO)
box(74, 67,  ['sac_stage4b_target', '4B target 化', '命中 84.7% · 8月3日'], BO)
box(74, 34,  ['sac_stage4b_spread ★', '「当前最强模型」', '命中 97.7% · rally ≈ 12 拍', '8月3日 · 主线输出'], '#B8860B', face='#FFF7DC', border=3.6)
# 扩散线(盒略扁)
box(15, 46, ['collect_expert_data.py', '采集 12000 球 expert 演示', '来源: sac_20260709_212941'], BG,
    title_fs=10.8, meta_fs=8.6)
box(15, 23, ['relabel_demos.py', '轨迹预测器重标定', 'expert_demos_relabeled.npz'], BG,
    title_fs=10.8, meta_fs=8.6)
box(9, 0,  ['diffusion_v1', '未重标定数据训练', '(无评估)'], BG, title_fs=10.8, meta_fs=8.6)
box(48, 0, ['diffusion_v2_relabeled', '评估: 命中 79%', '落点中位误差 0.156m'], BG,
    face='#F0FFF0', border=3.0, title_fs=10.8, meta_fs=8.6)

# ---------- 箭头 ----------
# 主链
arrow(28.5, 147, 28.5, 141, '')
arrow(28.5, 133, 28.5, 126, 'train_sac.py 热启动 (权重+VecNormalize)')
arrow(28.5, 100, 28.5, 93,  'train_sac_stage2a.py (RESUME)')
arrow(28.5, 67, 28.5, 60,   'train_sac_stage3.py (RESUME + replay)')
arrow(42, 45,  46, 45,      '分支 · 训练脚本已删除 (推断)', color='#B26A00', lx=44, ly=47.5)
arrow(42, 53,  76, 138,     '环境切换 v3→v4 · 奖励重写 · launcher 对齐 stage3', color='#8A551E',
      rad=-0.1, lx=66, ly=100)
arrow(87.5, 133, 87.5, 126, '旧名 train_stage4_selfplay_fixed.py')
arrow(87.5, 100, 87.5, 93,  '训练脚本已删除 (推断)')
arrow(87.5, 67, 87.5, 60,   'train_stage4_selfplay.py (RESUME)')
# 扩散线: 采集走左侧走廊
elbow([(15, 161), (6, 161), (6, 53), (16, 53)])
ax.text(7, 118, '采集 expert 演示', fontsize=9.0, color='#23583A', ha='center', va='center', zorder=6,
        rotation=90, bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='none', alpha=0.93))
arrow(28.5, 46, 28.5, 39, 'relabel_demos.py 重标定', lx=52, ly=42.5)
arrow(16, 30, 20, 21,    'train_diffusion.py (旧数据)', color='#23583A', lx=17.5, ly=33)
arrow(41, 32, 57, 22,    'train_diffusion.py (新数据)·评估验证', color='#23583A', lx=51.5, ly=35)

# 图注
ax.text(8, 224, '实线箭头 = 代码中 RESUME 字段硬编码确定的血缘        ·        ｜分支/推断 = 训练脚本已删除、靠时间线推断        ·        红框 = 效果差        ·        金框 = 当前最强模型',
        fontsize=9.2, color='#444', va='top')

fig.savefig('E:/2608/Pybullet4pingpong/robot-hitting/archives/model_lineage.png', dpi=170, bbox_inches='tight', facecolor='white')
print('saved')