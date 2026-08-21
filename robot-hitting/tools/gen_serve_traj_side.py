# -*- coding: utf-8 -*-
"""侧视弧线束: 论文 Table VII 发球采样区间 → 24 条真实积分的发球弧线(y-z 侧视投影)。

- 数据源: tools/viz_ball_distribution.py 的 DISTRIBUTIONS['baseline'](Table VII 单一来源)
- 动力学: 重力 9.81 + Cd=0.47 平方阻力, 半隐式 Euler DT=1/240, 积到首触台面
- 标注: 台面(蓝) / 网(绿, 0.1525m) / 发球机采样区间(Table VII) / 落点包络(红虚线)
- 输出: ppt_assets/serve_trajectories_side.png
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
import importlib.util

for _f in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'):
    if any(_f.lower() in f.name.lower() for f in fm.fontManager.ttflist):
        matplotlib.rcParams['font.sans-serif'] = [_f, 'DejaVu Sans']
        break
matplotlib.rcParams['axes.unicode_minus'] = False

# 复用 viz_ball_distribution 的 Table VII 定义与动力学常量
spec = importlib.util.spec_from_file_location(
    'vbd', os.path.join(ROOT, 'tools', 'viz_ball_distribution.py'))
vbd = importlib.util.module_from_spec(spec)
sys.modules['vbd'] = vbd
spec.loader.exec_module(vbd)

G, RHO, CD, RADIUS, M = vbd.G, vbd.RHO, vbd.CD, vbd.RADIUS, vbd.M
DT = vbd.DT
TABLE_Z = 0.76           # 世界系台面上表面(viz 脚本 z 相对台面, 此处转世界系)
NET_H = 0.1525           # 标准网高
D = vbd.DISTRIBUTIONS['baseline']

NAVY = '#16324F'
ORANGE = '#E8582A'
STEEL = '#2E7D8C'
GREEN = '#2C7A4B'
MUTED = '#5A6B7C'


def sample(d, rng, shape='uniform'):
    """按 Table VII 区间采样一组初始条件(z 相对台面)。"""
    out = {}
    for key in ('start_xyz', 'vel_xyz'):
        pass
    start = np.empty(3)
    vel = np.empty(3)
    for j, c in enumerate('xyz'):
        lo, hi = d[f'start_{c}']
        start[j] = rng.uniform(lo, hi)
    for j, c in enumerate('xyz'):
        lo, hi = d[f'vel_{c}']
        vel[j] = rng.uniform(lo, hi)
    return start, vel


def integrate(start, vel, max_t=3.0):
    """半隐式 Euler 积分整条弧线(风阻), 到 z 首触台面为止。
    start z 为相对台面 → 转世界系。返回 (traj, land_y)。"""
    pos = np.array([start[0], start[1], TABLE_Z + start[2]], dtype=float)
    v = np.array(vel, dtype=float)
    traj = [pos.copy()]
    n = int(max_t / DT)
    for _ in range(n):
        a = np.array([0.0, 0.0, -G])
        speed = np.linalg.norm(v)
        a = a - (0.5 * RHO * CD * np.pi * RADIUS ** 2 / M) * speed * v
        v = v + a * DT
        pos = pos + v * DT
        traj.append(pos.copy())
        if pos[2] <= TABLE_Z:
            break
    traj = np.array(traj)
    return traj, traj[-1, 1]


rng = np.random.default_rng(7)
fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=150)

# ---- 场景元素: 台面(侧视) + 网 ----
TABLE_HALF_L = 1.37   # 台长 2.74m
ax.add_patch(plt.Rectangle((-TABLE_HALF_L, 0.0), 2 * TABLE_HALF_L, TABLE_Z,
                           facecolor='#16324F', edgecolor='none', alpha=0.92, zorder=1))
ax.plot([0, 0], [TABLE_Z, TABLE_Z + NET_H], color=GREEN, lw=3.5, zorder=4)
ax.text(0.06, TABLE_Z + NET_H + 0.03, '网', color=GREEN, fontsize=11, zorder=4)

# ---- 发球弧线束(24 条) ----
rng_cur = rng
for i in range(24):
    start, vel = sample(D, rng_cur)
    traj, land_y = integrate(start, vel)
    ax.plot(traj[:, 1], traj[:, 2], color=ORANGE, alpha=0.30, lw=1.6, zorder=3)
    ax.plot([land_y], [TABLE_Z + 0.03], marker='o', ms=3.2, color=ORANGE,
            alpha=0.6, zorder=3)

# ---- 发球机采样区间(Table VII) ----
sx0, sx1 = D['start_y']
sz0, sz1 = TABLE_Z + D['start_z'][0], TABLE_Z + D['start_z'][1]
ax.add_patch(plt.Rectangle((sx0, sz0), sx1 - sx0, sz1 - sz0,
                           facecolor='#E8EFF4', edgecolor=NAVY, lw=1.8,
                           linestyle='--', zorder=5))
ax.annotate('发球机采样区间\n(论文 Table VII)', xy=(0.5 * (sx0 + sx1), 0.5 * (sz0 + sz1)),
            xytext=(1.98, 1.52), fontsize=11, fontweight='bold', color=NAVY,
            arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.4))

# ---- 落点包络(Table VII): 画在台面上方 0.04-0.10, 红框清晰可见 ----
lx0, lx1 = D['land_y']
ax.add_patch(plt.Rectangle((lx0, TABLE_Z + 0.04), lx1 - lx0, 0.06,
                           facecolor='none', edgecolor='#C0392B', lw=2.4,
                           linestyle='--', zorder=6))
ax.annotate('落点包络\n(Table VII)', xy=(0.5 * (lx0 + lx1), TABLE_Z + 0.07),
            xytext=(-1.42, 1.10), fontsize=11, fontweight='bold', color='#C0392B',
            arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.4))

# ---- 球飞行方向(贴一条典型弧线的切线) ----
ax.annotate('', xy=(0.55, 1.72), xytext=(1.30, 1.62),
            arrowprops=dict(arrowstyle='->', color=MUTED, lw=1.6))
ax.text(1.34, 1.70, '球飞行方向', fontsize=10.5, color=MUTED, va='center')

ax.set_xlim(-2.1, 2.55)
ax.set_ylim(-0.05, 2.15)
ax.set_xlabel('y (m)  ·  y>0 为发球机侧, y<0 为机械臂侧', fontsize=12)
ax.set_ylabel('z (m)', fontsize=12)
ax.tick_params(labelsize=11)
ax.grid(alpha=0.25)
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)

ax.set_title('发球轨迹: 按论文 Table VII 采样区间数值积分(重力 + Cd=0.47 风阻)',
             fontsize=15.5, fontweight='bold', color=NAVY, loc='left', pad=10)
fig.tight_layout()
out = os.path.join(ROOT, 'ppt_assets', 'serve_trajectories_side.png')
fig.savefig(out, dpi=150, facecolor='white')
print('saved', out)
