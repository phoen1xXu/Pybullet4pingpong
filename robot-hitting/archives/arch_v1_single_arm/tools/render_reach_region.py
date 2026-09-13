# tools/render_reach_region.py
"""可视化两个准备姿态在"滑轨给 xy + 臂给 z"模态下的可达盒。

**这不是结论, 是给人看的东西。** 形状由读数决定, 机位由本脚本选 —— 挑机位等于
挑叙事, 故给三个角度: 斜视 / 俯视 / 侧视, 让判读有独立余地。读数不在这里重算,
只读 `probe_rail_modes.py --z-sweep` 写出的 npz。

三条必须知道的局限:
  · **纯运动学**。臂杆件与台面/网的碰撞不在射程内, 盒子里被台面吃掉的部分
    只在图上画出来, 不裁剪。
  · z 段取的是**最长的连续可行段**。user2 的可行段不连续(中间有一道缝), 图里
    会把所有段都画出来, 不掩盖。
  · 滑轨全行程算满, 故 x 向 4 m、y 向 2 m 是几何上界; 实际可用区还要被台面、
    网、以及对手侧的分工限制。

用法(在 archives/arch_v1_single_arm 下):
  ../../.venv311/Scripts/python.exe tools/render_reach_region.py
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                          'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# src/config.py 的台面尺寸
TABLE_Z = 0.760
TABLE_X = 0.7625
TABLE_Y = 1.370
NET_TOP = 0.9125
NET_THICK = 0.010

POSES = [('user1', '#1f77b4'), ('user2', '#d62728')]
FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
         (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)]


def load(name):
    path = os.path.join(ROOT, 'data', f'probe_z_sweep_{name}.npz')
    if not os.path.exists(path):
        raise SystemExit(f'缺 {path}\n先跑: '
                         f'probe_rail_modes.py --z-sweep --ready {name}')
    return dict(np.load(path))


def segments(d, dzs):
    """由逐点可达位图还原连续段(仅朝向锁死那一行, 即本提案的读法)。"""
    ok = d['fixed']
    out, i = [], 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j + 1 < len(ok) and ok[j + 1]:
                j += 1
            out.append((d['c0'][2] + dzs[i], d['c0'][2] + dzs[j]))
            i = j + 1
        else:
            i += 1
    return out


def box_corners(xlo, xhi, ylo, yhi, zlo, zhi):
    return np.array([[xlo, ylo, zlo], [xhi, ylo, zlo],
                     [xhi, yhi, zlo], [xlo, yhi, zlo],
                     [xlo, ylo, zhi], [xhi, ylo, zhi],
                     [xhi, yhi, zhi], [xlo, yhi, zhi]])


def add_box(ax, xs, ys, z, color, label=None, hatch_alpha=0.10):
    """xs=(lo,hi) ys=(lo,hi) z=(lo,hi)。画六个面 + 棱。"""
    c = box_corners(xs[0], xs[1], ys[0], ys[1], z[0], z[1])
    polys = [c[list(f)] for f in FACES]
    coll = Poly3DCollection(polys, facecolor=color, edgecolor=color,
                            alpha=hatch_alpha, linewidths=0.0)
    ax.add_collection3d(coll)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    for a, b in edges:
        ax.plot(*c[[a, b]].T, color=color, lw=1.4, alpha=0.9,
                label=label if (a, b) == (0, 1) else None)
    return coll


def add_table(ax, with_net=True):
    tx = np.array([-TABLE_X, TABLE_X])
    ty = np.array([-TABLE_Y, TABLE_Y])
    top = np.array([[tx[0], ty[0], TABLE_Z], [tx[1], ty[0], TABLE_Z],
                    [tx[1], ty[1], TABLE_Z], [tx[0], ty[1], TABLE_Z]])
    ax.add_collection3d(Poly3DCollection([top], facecolor='#888888',
                                         edgecolor='#444444', alpha=0.30,
                                         linewidths=1.0))
    if with_net:
        nz = np.array([TABLE_Z, NET_TOP])
        net = np.array([[tx[0], -NET_THICK, nz[0]], [tx[1], -NET_THICK, nz[0]],
                        [tx[1], -NET_THICK, nz[1]], [tx[0], -NET_THICK, nz[1]]])
        ax.add_collection3d(Poly3DCollection([net], facecolor='#333333',
                                             edgecolor='#333333', alpha=0.55))
        ax.plot([tx[0], tx[1]], [0, 0], [NET_TOP, NET_TOP], color='#111111',
                lw=1.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(ROOT, 'data', 'reach_region.png')

    data = {}
    for name, color in POSES:
        d = load(name)
        data[name] = (d, color, segments(d, d['dzs']))

    fig = plt.figure(figsize=(18.0, 7.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.15], wspace=0.24)

    # ---- (1) 斜视 3D ----
    ax = fig.add_subplot(gs[0, 0], projection='3d')
    add_table(ax)
    for name, color in POSES:
        d, _c, segs = data[name]
        for k, (zlo, zhi) in enumerate(segs):
            add_box(ax, (d['xlo'], d['xhi']), (d['ylo'], d['yhi']),
                    (zlo, zhi), color,
                    label=f'{name}  Δz段{k + 1}' if len(segs) > 1 else name)
        ax.scatter(*d['c0'], color=color, s=55, marker='o',
                   edgecolor='k', linewidths=0.6, zorder=10)
    ax.set_xlim(-2.2, 2.9)
    ax.set_ylim(-3.3, 1.6)
    ax.set_zlim(0.50, 1.75)
    # 真实比例: 盒子是 4×2×0.74 的板, 压扁是真相, 不做视觉夸大
    ax.set_box_aspect((5.1, 4.9, 1.25))
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
    ax.set_title('斜视: 两个可达盒 + 台 + 网\n(比例真实, 故显扁)', fontsize=11)
    ax.view_init(elev=20, azim=-62)
    ax.legend(loc='upper left', fontsize=8.5, framealpha=0.9)

    # ---- (2) 俯视 x-y ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.add_patch(plt.Rectangle((-TABLE_X, -TABLE_Y), 2 * TABLE_X, 2 * TABLE_Y,
                                facecolor='#888888', alpha=0.30,
                                edgecolor='#444444', lw=1.2))
    ax2.plot([-TABLE_X, TABLE_X], [0, 0], color='#111111', lw=2.0)
    for name, color in POSES:
        d, _c, _s = data[name]
        ax2.add_patch(plt.Rectangle((d['xlo'], d['ylo']),
                                    d['xhi'] - d['xlo'], d['yhi'] - d['ylo'],
                                    facecolor=color, alpha=0.12,
                                    edgecolor=color, lw=1.6, label=name))
        ax2.plot(*d['c0'][:2], 'o', color=color, ms=8, mec='k', mew=0.6)
    ax2.set_aspect('equal')
    ax2.set_xlabel('x (m)'); ax2.set_ylabel('y (m)')
    ax2.set_title('俯视: 足迹 vs 台面 (灰=台, 黑线=网)', fontsize=11)
    ax2.grid(alpha=0.3)
    ax2.legend(loc='lower right', fontsize=9)

    # ---- (3) 侧视 y-z ----
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.add_patch(plt.Rectangle((-TABLE_Y, TABLE_Z - 0.06),
                                2 * TABLE_Y, 0.06, facecolor='#888888',
                                alpha=0.45, edgecolor='#444444', lw=1.0))
    ax3.plot([0, 0], [TABLE_Z, NET_TOP], color='#111111', lw=2.4)
    for name, color in POSES:
        d, _c, segs = data[name]
        for k, (zlo, zhi) in enumerate(segs):
            ax3.add_patch(plt.Rectangle((d['ylo'], zlo),
                                        d['yhi'] - d['ylo'], zhi - zlo,
                                        facecolor=color, alpha=0.16,
                                        edgecolor=color, lw=1.6,
                                        label=name if k == 0 else None))
        floor = TABLE_Z + abs(float(d['rim_dz']))
        ax3.plot([d['ylo'], d['yhi']], [floor, floor], color=color,
                 lw=1.0, ls=':', alpha=0.9)
        ax3.plot(d['c0'][1], d['c0'][2], 'o', color=color, ms=8,
                 mec='k', mew=0.6)
    ax3.set_xlim(-3.2, 0.4)
    ax3.set_ylim(0.62, 1.70)
    ax3.set_aspect('equal')
    ax3.set_xlabel('y (m)'); ax3.set_ylabel('z (m)')
    ax3.set_title('侧视: 高度带 (点线=拍盘触台面前的底线)', fontsize=11)
    ax3.grid(alpha=0.3)
    ax3.legend(loc='upper left', fontsize=9)

    lines = []
    for name, _c in POSES:
        d, _c2, segs = data[name]
        seg = '  '.join(f'Δz[{a - d["c0"][2]:+.3f},{b - d["c0"][2]:+.3f}]'
                        for a, b in segs)
        floor = TABLE_Z + abs(float(d['rim_dz']))
        usable = [(max(a, floor), b) for a, b in segs if b > floor]
        us = '  '.join(f'[{a:.3f},{b:.3f}]' for a, b in usable) or '(无)'
        lines.append(f'{name}: 拍心 z={d["c0"][2]:.3f}  可行段 {seg}   '
                     f'扣掉台面后可用 z 区间 {us}')
    fig.suptitle('滑轨给 xy + 臂给 z 的可达盒(纯运动学, 未含碰撞)\n'
                 + '\n'.join(lines), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=135)
    print(out)


if __name__ == '__main__':
    main()
