# tools/viz_ball_distribution.py
"""可视化球分布(论文 Table VII): 采样初始条件 + 数值积分落点, 复刻论文 Fig.15 布局。

- 数值来源: docs/reference_deepmind_pingpong_rss2023.md §16.1(Table VII 全文, 单一来源)
- 坐标系: z 相对台面上表面(z=0 为台面); 落点 = 飞行中 z 首次降到 0 时的 (x, y)
- 动力学: 重力 9.81 + 可选的平方阻力(Cd=0.47, 球径 40mm, 质量 2.7g, REF §3.5);
  纯重力在 0.3s 量级飞行下与带阻力落点几乎一致(脚本会打印起包络匹配率自检)
- 注: P1 落地时数值迁移为 src/v2/configs/ball_baseline.yaml(单一真相源), 本脚本改为读 config

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/viz_ball_distribution.py [--dist baseline] [--n 500] [--no-drag]
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------- Table VII 全文(REF §16.1) ----------------
# 每档: (初速 xyz, 起点 xyz, 落点包络 xy) 的 [min, max]
DISTRIBUTIONS = {
    'baseline': dict(
        vel_x=(-0.44, 0.44), vel_y=(-7.25, -6.47), vel_z=(-0.24, 0.46),
        start_x=(0.30, 0.41), start_y=(1.47, 1.94), start_z=(0.55, 0.61),
        land_x=(0.18, 0.42), land_y=(-0.73, -0.37),
    ),
    'medium': dict(
        vel_x=(-0.55, 0.55), vel_y=(-7.45, -6.27), vel_z=(-0.42, 0.63),
        start_x=(0.28, 0.43), start_y=(1.35, 2.05), start_z=(0.54, 0.63),
        land_x=(0.12, 0.48), land_y=(-0.82, -0.28),
    ),
    'wide': dict(
        vel_x=(-0.87, 0.87), vel_y=(-8.04, -5.68), vel_z=(-0.95, 1.16),
        start_x=(0.20, 0.51), start_y=(1.00, 2.40), start_z=(0.50, 0.67),
        land_x=(-0.26, 0.66), land_y=(-1.09, 0.0),
    ),
    'tiny': dict(
        vel_x=(-0.05, 0.05), vel_y=(-6.90, -6.80), vel_z=(0.41, 0.42),
        start_x=(0.30, 0.31), start_y=(1.78, 1.79), start_z=(0.57, 0.58),
        land_x=(0.18, 0.42), land_y=(-0.73, -0.37),
    ),
    'thrower2': dict(
        vel_x=(-0.90, 0.90), vel_y=(-9.40, -5.00), vel_z=(-1.20, 1.50),
        start_x=(0.15, 0.55), start_y=(1.01, 1.57), start_z=(0.25, 0.64),
        land_x=(0.18, 0.62), land_y=(-1.26, -0.33),
    ),
}

# BallisticBallLauncher 同款常量: 球 40mm/2.7g, Cd=0.47, 空气密度 1.225
G = 9.81
RHO, CD, RADIUS, M = 1.225, 0.47, 0.020, 0.0027
A_CROSS = np.pi * RADIUS ** 2
DT, TABLE_Z, MAX_T = 1e-3, 0.0, 5.0


SIGMA_DIV = 5.0          # gauss 时 σ=区间宽/SIGMA_DIV(2026-08-18 校准: env 侧已收敛到 7)


def sample_conditions(d, shape='uniform'):
    """按 Table VII 各分量区间采样初始条件。

    shape='uniform': 区间内均匀采样(论文"在 [min,max] 采样"的字面口径);
    shape='gauss':  区间内截断高斯(σ=区间宽/SIGMA_DIV)——
                    论文落点包络比均匀采样得到的更窄, 提示真实分布形状居中偏聚;
                    落点时若包络内比例偏低, 用 gauss 应能显著提高(P1 校准项)。
    """
    start = np.empty(3); vel = np.empty(3)
    for j, c in enumerate('xyz'):
        lo, hi = d[f'start_{c}']
        start[j] = _sample(lo, hi, shape)
    for j, c in enumerate('xyz'):
        lo, hi = d[f'vel_{c}']
        vel[j] = _sample(lo, hi, shape)
    return start, vel


def _sample(lo, hi, shape):
    if shape == 'uniform':
        return np.random.uniform(lo, hi)
    # 截断高斯: 以区间中点为中心, σ = 区间宽/SIGMA_DIV
    sigma = (hi - lo) / SIGMA_DIV
    while True:
        v = np.random.normal((lo + hi) / 2.0, sigma)
        if lo <= v <= hi:
            return v


def flight_landing(start, vel, with_drag):
    """半隐式 Euler 积分到 z 首次低于台面, 返回落点 (x, y) 与飞行时长 t, 超时返回 None。"""
    pos, v = np.array(start, float), np.array(vel, float)
    for i in range(int(MAX_T / DT)):
        a = np.array([0.0, 0.0, -G])
        if with_drag:
            speed = np.linalg.norm(v)
            a = a - (0.5 * RHO * CD * A_CROSS / M) * speed * v
        v = v + a * DT
        pos = pos + v * DT
        if pos[2] <= TABLE_Z:
            return (pos[0], pos[1]), (i + 1) * DT
    return None, None


def main():
    ap = argparse.ArgumentParser(description='可视化论文 Table VII 球分布(复刻 Fig.15)')
    ap.add_argument('--dist', default='baseline', choices=list(DISTRIBUTIONS))
    ap.add_argument('--n', type=int, default=500, help='采样数(论文 Fig.15 用 500)')
    ap.add_argument('--shape', default='uniform', choices=('uniform', 'gauss'), help='采样形状')
    ap.add_argument('--no-drag', action='store_true', help='关闭平方阻力(默认开启 Cd=0.47)')
    ap.add_argument('--sigma-div', type=float, default=0, help='gauss 时覆盖 σ=区间宽/该值')
    ap.add_argument('--out', default=None, help='输出 PNG 路径(默认 docs/viz_ball_distribution_<dist>.png)')
    args = ap.parse_args()

    if args.sigma_div > 0:
        global SIGMA_DIV
        SIGMA_DIV = args.sigma_div

    d = DISTRIBUTIONS[args.dist]
    starts, vels, lands, flights = [], [], [], []
    for _ in range(args.n):
        s, v = sample_conditions(d, shape=args.shape)
        land, t = flight_landing(s, v, with_drag=not args.no_drag)
        starts.append(s); vels.append(v)
        if land is not None:
            lands.append(land); flights.append(t)
    starts, vels, lands = (np.asarray(x) for x in (starts, vels, lands))
    flights = np.asarray(flights)

    in_env = sum(1 for x, y in lands
                 if d['land_x'][0] <= x <= d['land_x'][1] and d['land_y'][0] <= y <= d['land_y'][1])
    print(f"[{args.dist}] n={args.n} shape={args.shape} drag={'on' if not args.no_drag else 'off'}")
    print(f"  落点包络内比例: {in_env}/{len(lands)} = {in_env/max(len(lands),1):.1%}"
          f"(论文 Table VII 包络 x{d['land_x']} y{d['land_y']})")
    if lands.size:
        print(f"  落点均值 (x,y)=({lands[:,0].mean():.2f},{lands[:,1].mean():.2f}), "
              f"飞行时长≈{flights.mean():.2f}s ± {flights.std():.2f}")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    vlabels = [('vel_x', 'vx (m/s)'), ('vel_y', 'vy (m/s)'), ('vel_z', 'vz (m/s)')]
    for ax, (key, label) in zip(axes[0], vlabels):
        ax.hist(vels[:, 'xyz'.index(key[-1])], bins=40, color='#4c72b0', alpha=0.9)
        ax.set_title(label)
        ax.set_ylabel('count')

    a0 = axes[1][0]
    a0.scatter(starts[:, 0], starts[:, 1], s=7, alpha=0.55, color='#4c72b0', label='start xy')
    a0.set_title('start pos xy (m)'); a0.set_xlabel('x'); a0.set_ylabel('y'); a0.grid(alpha=0.3)

    a1 = axes[1][1]
    a1.scatter(lands[:, 0], lands[:, 1], s=9, alpha=0.6, color='#dd8452', label='landing xy')
    a1.add_patch(plt.Rectangle(
        (d['land_x'][0], d['land_y'][0]), d['land_x'][1]-d['land_x'][0], d['land_y'][1]-d['land_y'][0],
        fill=False, edgecolor='crimson', ls='--', lw=1.4, label='Table VII envelope'))
    a1.set_title('landing xy (m)'); a1.set_xlabel('x'); a1.set_ylabel('y'); a1.grid(alpha=0.3)
    a1.legend(fontsize=7)

    a2 = axes[1][2]
    a2.axis('off')
    meta = f"dist = {args.dist}\nn = {args.n}\nshape = {args.shape}\ndrag = {'on (Cd=0.47)' if not args.no_drag else 'off'}\n"
    meta += f"in-envelope = {in_env}/{len(lands)} ({in_env/max(len(lands),1):.0%})"
    a2.text(0.02, 0.95, meta, ha='left', va='top', fontsize=9, family='monospace')

    fig.suptitle(f'Ball distribution: {args.dist} (Table VII, RSS2023)', fontsize=13)
    fig.tight_layout()

    out = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'docs', f'viz_ball_distribution_{args.dist}.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"保存: {out}")


if __name__ == '__main__':
    main()