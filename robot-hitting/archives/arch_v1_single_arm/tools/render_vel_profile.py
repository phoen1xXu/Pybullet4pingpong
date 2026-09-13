# tools/render_vel_profile.py
"""拍速上限随高度的剖面 —— 每个准备姿态一张, 外加两姿态主撞击方向对比。

数据来自 `probe_rail_modes.py --vel-sweep` 写出的 npz, 本脚本不重算。
**上限不是策略会用到的值**; 图的意义是"这条带子上, 哪个方向在哪个高度打得动"。

用法(在 archives/arch_v1_single_arm 下):
  ../../.venv311/Scripts/python.exe tools/render_vel_profile.py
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

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                          'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

TABLE_Z = 0.760
NET_TOP = 0.9125
POSES = [('user1', '#1f77b4'), ('user2', '#d62728')]
DIR_COLORS = {'+y': '#d62728', '+z': '#1f77b4', '+x': '#2ca02c',
              '前上45': '#ff7f0e', '前下45': '#9467bd'}


def load(name):
    vp = os.path.join(ROOT, 'data', f'probe_vel_sweep_{name}.npz')
    zp = os.path.join(ROOT, 'data', f'probe_z_sweep_{name}.npz')
    if not (os.path.exists(vp) and os.path.exists(zp)):
        raise SystemExit(f'缺 {vp} 或 {zp}\n先跑 probe_rail_modes.py '
                         f'--z-sweep 与 --vel-sweep --ready {name}')
    return dict(np.load(vp)), dict(np.load(zp))


def draw_profile(ax, v, labels, title):
    zs = v['c0'][2] + v['dzs']
    for j, lab in enumerate(labels):
        ax.plot(zs, v['vmax_mat'][:, j], '-o', ms=3.4,
                color=DIR_COLORS.get(str(lab), None), label=str(lab), lw=1.7)
    ready_z = v['c0'][2]
    ax.axvline(ready_z, color='#555555', ls='--', lw=1.1)
    ax.annotate('准备姿态', xy=(ready_z, 0.5), xytext=(ready_z + 0.012, 0.5),
                fontsize=8.5, color='#555555')
    ax.axvline(TABLE_Z, color='#8c564b', ls=':', lw=1.3)
    ax.annotate('台面', xy=(TABLE_Z, 0.5), xytext=(TABLE_Z - 0.062, 0.5),
                fontsize=8.5, color='#8c564b')
    ax.set_xlabel('拍心 z (m)')
    ax.set_ylabel('拍速上限 (m/s)')
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0)
    return ready_z


def mark_gaps(ax, v):
    """把不可达的高度档画成灰带。"""
    ok = ~np.isnan(v['vmax_mat'][:, 0])
    zs = v['c0'][2] + v['dzs']
    i = 0
    while i < len(ok):
        if not ok[i]:
            j = i
            while j + 1 < len(ok) and not ok[j + 1]:
                j += 1
            ax.axvspan(zs[i] - 0.01, zs[j] + 0.01, color='#999999', alpha=0.22)
            i = j + 1
        else:
            i += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(ROOT, 'data', 'vel_profile.png')

    data = {}
    for name, _c in POSES:
        v, z = load(name)
        data[name] = (v, z, [str(s) for s in v['dir_labels']])

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 6.2))

    for ax, (name, color) in zip(axes[:2], POSES):
        v, z, labels = data[name]
        draw_profile(ax, v, labels,
                     f'{name}: 拍速上限随高度\n(滑轨钉在 ready, 只算臂)')
        mark_gaps(ax, v)
        floor = TABLE_Z + abs(float(z['rim_dz']))
        ax.axvline(floor, color='#8c564b', ls='-.', lw=1.0, alpha=0.7)
        ax.annotate('拍盘触台底线', xy=(floor, ax.get_ylim()[1] * 0.86),
                    xytext=(floor + 0.012, ax.get_ylim()[1] * 0.86),
                    fontsize=8.5, color='#8c564b')
        ax.legend(fontsize=9, loc='upper right')

    # 第三格: 两姿态的主撞击方向对比 + 各自的硬顶方向
    ax = axes[2]
    for name, color in POSES:
        v, _z, labels = data[name]
        zs = v['c0'][2] + v['dzs']
        jy = labels.index('+y')
        ax.plot(zs, v['vmax_mat'][:, jy], '-o', ms=3.4, color=color,
                lw=2.0, label=f'{name}  +y 主撞击方向')
        jx = labels.index('+x')
        ax.plot(zs, v['vmax_mat'][:, jx], '--', color=color, lw=1.4,
                alpha=0.75, label=f'{name}  +x 侧向')
    ax.axhline(0.95, color='#666666', ls=':', lw=1.2)
    ax.annotate('两条硬顶都在 ≈0.95 m/s', xy=(0.62, 0.95),
                xytext=(0.62, 1.35), fontsize=9, color='#444444')
    ax.axvline(TABLE_Z, color='#8c564b', ls=':', lw=1.3)
    ax.set_xlabel('拍心 z (m)')
    ax.set_ylabel('拍速上限 (m/s)')
    ax.set_title('两姿态对比: 硬顶方向正好互换\n'
                 '(user1 顶 +y, user2 顶 +x)', fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9, loc='center right')

    fig.suptitle('拍速上限随高度的剖面 —— 上限, 不是策略会用到的值; '
                 '滑轨贡献不在内(挥拍段静止)', fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=135)
    print(out)


if __name__ == '__main__':
    main()
