"""Q2 报告插图生成: 图 4-1/4-2/5-1..5-6(实验数据图)。

数据: data/q2/*.npz(各 q2_exp_*.py 输出); 输出: docs/q2_figs/*.png(200dpi)。
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'q2')
OUT = os.path.join(ROOT, 'docs', 'q2_figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200

JT = ['y_slide', 'x_slide', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'joint7']
ARM = [2, 3, 4, 5, 6, 7]


def load(name):
    return np.load(os.path.join(DATA, name), allow_pickle=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight')
    plt.close(fig)
    print('saved', name)


def fig41():
    """图 4-1 相位图序列: joint5 外环三档(Kp<Ku 收敛 / Kp≈Ku 近临界 / 整定后)。"""
    m = load('pos_phase.npz')
    ph = m['phase']
    tags = ['Kp=0.5Ku(收敛)', 'Kp≈Ku(近临界)', '整定后(快速收敛)']
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, data, t in zip(axes, ph, tags):
        ax.plot(data[:, 0], data[:, 1], lw=0.8, color='#1f77b4')
        ax.plot(0, 0, 'k+', ms=8)
        ax.set_xlabel('关节位置 q (rad)'); ax.set_title(t, fontsize=10)
    axes[0].set_ylabel('关节速度 q̇ (rad/s)')
    fig.suptitle('图 4-1  位置环外环整定相位图(joint5, 1ms 子步)', fontsize=11)
    save(fig, 'fig_4-1_phase')


def fig42():
    """图 4-2 静态平衡力矩 vs 关节位形。"""
    m = load('pos_torque.npz')
    sweep, tq = m['sweep'], m['torque']
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = plt.cm.tab10(np.linspace(0, 1, 6))
    for i, j in enumerate(ARM):
        ax.plot(sweep[i] + m['init'][j], tq[i], lw=1.6, color=colors[i],
                label=f'{JT[j]} (τg(INIT)={m["tau_init"][j]:+.1f} N·m)')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('关节位置 q (rad)'); ax.set_ylabel('静态平衡力矩 τg (N·m)')
    ax.set_title('图 4-2  各关节静态平衡力矩随位形变化(其余关节锁定于初始位形)')
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    save(fig, 'fig_4-2_tau_g')


def fig51():
    """图 5-1 阶跃响应对比(纯 PD vs PD+前馈), 代表关节 joint2/4/6。"""
    m = load('pos_step.npz')
    mm = load('pos_matrix.npz')
    tab = list(mm['names'])
    ser = m['series']
    met = m['metrics']
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, j in zip(axes, [2, 4, 6]):
        idx = {f'{JT[j]}|{c}': i for i, (n, _, c, _, _, _) in enumerate(met)}
        for cond, c, ls in (('ff-off', '#d62728', '--'), ('ff-on', '#1f77b4', '-')):
            s = ser[idx[f'{JT[j]}|{cond}']]
            ax.plot(s[:, 0], s[:, 1], color=c, ls=ls, lw=1.3,
                    label='纯 PD(无前馈)' if cond == 'ff-off' else 'PD+前馈')
        mrow = [r for r in met if r[0] == JT[j]]
        ax.axhline(m['init'][j] + 0.3, color='k', lw=0.7, ls=':')
        ax.set_title(f'{JT[j]}(外环 Kp={tab[j][3]:g})', fontsize=10)
        ax.set_xlabel('t (s)'); ax.grid(alpha=0.3)
    axes[0].set_ylabel('q (rad)'); axes[0].legend(fontsize=8)
    fig.suptitle('图 5-1  臂关节阶跃响应(纯 PD vs PD+重力前馈, 两条曲线基本重合: '
                 '位置外环的吸收特性, 见正文)', fontsize=11)
    save(fig, 'fig_5-1_step')


def fig52():
    """图 5-2 多关节正弦跟踪(目标 vs 实际, 分轴)。"""
    m = load('pos_sine.npz')
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6))
    for ax, j in zip(axes.ravel(), ARM):
        ax.plot(m['t'], m['qd'][:, j], 'k:', lw=1.0, label='目标')
        ax.plot(m['t'], m['q'][:, j], lw=1.2, color='#1f77b4', label='实际')
        err = m['qd'][:, j] - m['q'][:, j]
        ax.set_title(f'{JT[j]}: rms={np.sqrt(np.mean(err[240:] ** 2)):.3f} rad',
                     fontsize=9)
        ax.set_xlabel('t (s)'); ax.grid(alpha=0.3)
        if j == 2:
            ax.legend(fontsize=7)
    axes[0, 0].set_ylabel('q (rad)'); axes[1, 0].set_ylabel('q (rad)')
    fig.suptitle('图 5-2  多关节正弦轨迹跟踪(A=0.2 rad, T=2 s): 目标 vs 实际', fontsize=11)
    save(fig, 'fig_5-2_sine')


def fig53():
    """图 5-3 零速下坠: 纯 vc 基线 vs 重力补偿伺服保持(j4–j7 相对位移)。"""
    md = load('vel_droop.npz')
    mh = load('vel_hold.npz')
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for j, c in zip([4, 5, 6, 7], plt.cm.tab10(np.linspace(0, 0.8, 4))):
        axes[0].plot(md['t'], md['q'][:, j] - md['init'][j], lw=1.4, color=c,
                     label=JT[j])
        axes[1].plot(mh['t'], mh['q'][:, j] - mh['init'][j], lw=1.4, color=c,
                     label=JT[j])
    for ax, t in zip(axes, ['纯 VELOCITY_CONTROL(目标 0)', '重力补偿伺服(目标 0)']):
        ax.set_title(t, fontsize=10); ax.set_xlabel('t (s)'); ax.grid(alpha=0.3)
    axes[0].set_ylabel('Δq (rad)'); axes[0].legend(fontsize=8)
    axes[0].set_xlim(0, 1); axes[1].set_xlim(0, 2)
    fig.suptitle('图 5-3  零目标保持对照: 纯 vc(马达比例"钉住", 0.8s 蠕变 ~2e-4 rad) '
                 'vs 重力补偿伺服(0); 仓库 0.024–0.035 rad 记录属未驱动自由下坠态',
                 fontsize=10)
    save(fig, 'fig_5-3_droop')


def fig54():
    """图 5-4 变速跟踪(目标 vs 实际; 分段 0.7×/0.3× 限速)。"""
    m = load('vel_track.npz')
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, j in zip(axes, [3, 6]):
        ax.plot(m['t'], m['vt'][:, j], 'k:', lw=1.0, label='目标速度')
        ax.plot(m['t'], m['v'][:, j], lw=1.3, color='#1f77b4', label='实际速度')
        ax.set_title(f'{JT[j]}(限速 {m["spec"][j]:.1f} rad/s)', fontsize=10)
        ax.set_xlabel('t (s)'); ax.set_ylabel('ω (rad/s)'); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle('图 5-4  速度指令跟踪(20Hz 决策, ±70%/±30% 限速档)', fontsize=11)
    save(fig, 'fig_5-4_vel_track')


def fig55():
    """图 5-5 笛卡尔轨迹 3D 对比(直线 + 圆弧)。"""
    fig = plt.figure(figsize=(11, 4.4))
    for k, (name, title) in enumerate([('ik_line.npz', '直线轨迹'),
                                       ('ik_arc.npz', '圆弧轨迹')]):
        m = load(name)
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        ax.plot(*m['pt'].T, 'k:', lw=1.4, label='期望路径')
        ax.plot(*m['p'].T, lw=1.6, color='#1f77b4', label='实际路径')
        ax.scatter(*m['p'][0], color='k', s=18, marker='s')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
    fig.suptitle('图 5-5  逆解控制笛卡尔轨迹跟踪(期望 vs 实际)', fontsize=11)
    save(fig, 'fig_5-5_ik3d')


def fig56():
    """图 5-6 逆解跟踪误差时程(XYZ + 边界退化阴影)。"""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, name, title in zip(axes, ['ik_line.npz', 'ik_arc.npz', 'ik_edge.npz'],
                               ['直线', '圆弧', '可达域边界(+x 加长)']):
        m = load(name)
        e = m['p'] - m['pt']
        for i, c, lab in zip(range(3), ['#d62728', '#2ca02c', '#1f77b4'], ['x', 'y', 'z']):
            ax.plot(m['t'], e[:, i], lw=1.1, color=c, label=lab)
        if name == 'ik_edge.npz':
            em = np.linalg.norm(e, axis=1)
            over = np.where(em > 0.01)[0]
            if len(over):
                ax.axvspan(m['t'][over[0]], m['t'][over[-1]], color='#ffcccc',
                           alpha=0.6, label='误差>1cm 退化区')
        ax.set_title(title, fontsize=10); ax.set_xlabel('t (s)')
        ax.set_ylabel('误差 (m)'); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle('图 5-6  逆解跟踪误差时程(XYZ 分量)', fontsize=11)
    save(fig, 'fig_5-6_ik_err')


if __name__ == '__main__':
    for fn in (fig41, fig42, fig51, fig52, fig53, fig54, fig55, fig56):
        try:
            fn()
        except Exception as ex:
            print(f'  [skip {fn.__name__}] {ex}')
