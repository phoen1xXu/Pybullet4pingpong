"""图: 多弹跳衰减链实验场景(fig_bounce_scene.png)。

上排: 竖直落球三格场景(下落中 / 首弹顶点 / 次弹顶点), DIRECT 模式 +
内建软件渲染器(getCameraImage), 斜俯视; 峰值高度取 data/q4/fidelity.npz
实测链, 摆位高度与实测一致(绝对球心高度, 与衰减链实验同口径)。
下排: 高度-时间实测轨迹(复跑 4.3 节同参数实验, 与 q4_exp_fidelity.py
同世界同物理), 三个关键节点 (a)(b)(c) 与上排三格对应; 对照线为由
e = sqrt(h_{n+1}/h_n) 推出的理论峰值衰减 h_n = h_0 e^{2n}(e=0.953/0.90)。
matplotlib 拼条+标注。栅格图, 不出矢量版。
用法: .venv311/Scripts/python.exe tools/q4_exp_bounce_scene.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'archives', 'arch_v1_single_arm'))

import pybullet as p
import pybullet_data

import figstyle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

BLUE, GREEN, RED, ORANGE = figstyle.BLUE, figstyle.GREEN, figstyle.RED, figstyle.ORANGE

ASSETS = os.path.join(ROOT, 'src', 'v2', 'assets')
OUT = os.path.join(ROOT, 'docs', 'q4_figs')

W, H = 800, 600
TABLE_Z = 0.76
BALL_XY = (0.0, -0.5)          # y=-0.5 避开球网线, 与 4.3 节实验一致


def _client():
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.loadURDF('plane.urdf', physicsClientId=cid)
    return cid


def _table(cid):
    return p.loadURDF(os.path.join(ASSETS, 'table', 'pingpong_table5.urdf'),
                      basePosition=[0, 0, 0], useFixedBase=True,
                      physicsClientId=cid)


def _ball(cid, pos):
    ball = p.loadURDF(os.path.join(ASSETS, 'ball', 'urdf', 'ball.urdf'),
                      basePosition=pos, physicsClientId=cid)
    p.changeDynamics(ball, -1, restitution=0.953, lateralFriction=0.35,
                     spinningFriction=0.035, rollingFriction=0.0,
                     physicsClientId=cid)
    return ball


def _shot(cid, target, distance, yaw=135, pitch=-50):
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=target, distance=distance, yaw=yaw, pitch=pitch,
        roll=0, upAxisIndex=2, physicsClientId=cid)
    proj = p.computeProjectionMatrixFOV(fov=50, aspect=W / H, nearVal=0.05,
                                        farVal=25)
    _, _, rgb, _, _ = p.getCameraImage(W, H, viewMatrix=view,
                                       projectionMatrix=proj,
                                       renderer=p.ER_TINY_RENDERER,
                                       physicsClientId=cid)
    return np.reshape(rgb, (H, W, 4))[:, :, :3]


def record_drop():
    """复跑 4.3 节竖直落球连弹, 记录高度-时间轨迹。

    与 tools/q4_exp_fidelity.py 的 multi_bounce_roll 同世界同参数
    (q4_common.new_world, 起点 [0,-0.5,1.2] 无初速), 确定性物理,
    高度为绝对球心高度(与 fidelity.npz peaks 同口径)。
    """
    import q4_common as c5
    cid, server, table_id = c5.new_world()
    start = np.array([BALL_XY[0], BALL_XY[1], 1.2])
    ball = server.serve(start, np.zeros(3))
    hit_z = c5.TABLE_Z + c5.BALL_R
    prev = float(start[2])
    z = [prev]
    contacts = []
    prev_contact = False
    for k in range(1500):
        server.update_aerodynamics()
        p.stepSimulation(physicsClientId=cid)
        cur = float(p.getBasePositionAndOrientation(
            ball, physicsClientId=cid)[0][2])
        z.append(cur)
        contacted = len(p.getContactPoints(
            ball, table_id, physicsClientId=cid)) > 0
        crossed = prev > hit_z >= cur
        if crossed or (contacted and not prev_contact and (cur - prev) < 0):
            contacts.append(k * c5.DT)
        prev_contact = contacted
        prev = cur
        if len(contacts) >= 4:
            break
    server.remove_ball(ball)
    p.disconnect(cid)
    return np.arange(len(z)) * (1.0 / 240.0), np.array(z), np.array(contacts)


def apex_series(t, z, contacts):
    """各次飞行的顶点时刻/高度: 释放点为第 0 个顶点, 之后每段接触间取最大。"""
    bounds = [0.0] + list(contacts)
    times, vals = [], []
    for i in range(len(bounds)):
        sel = (t >= bounds[i]) & (t < bounds[i + 1]) if i + 1 < len(bounds) \
            else (t >= bounds[i])
        if not sel.any():
            break
        idx = np.argmax(z[sel])
        times.append(t[sel][idx])
        vals.append(z[sel][idx])
    return np.array(times), np.array(vals)


def render_panels(pose_z):
    """三格静态摆位: 下落中 / 首弹顶点 / 次弹顶点, 高度取实测值。"""
    m = np.load(os.path.join(ROOT, 'data', 'q4', 'fidelity.npz'),
                allow_pickle=True)
    h = [float(m['peaks'][0]), float(m['peaks'][1]), float(m['peaks'][2])]
    e1 = float(np.sqrt(m['peaks'][1] / m['peaks'][0]))
    e2 = float(np.sqrt(m['peaks'][2] / m['peaks'][1]))

    panels = []
    specs = [
        (pose_z[0], '(a) 下落中',
         '起点 $h_0$ = %.3f m, 无初速\n$y=-0.5$ m 避开球网线' % h[0]),
        (pose_z[1], '(b) 首弹顶点',
         '$h_1$ = %.3f m\n$e_1=\\sqrt{h_1/h_0}$ = %.3f' % (h[1], e1)),
        (pose_z[2], '(c) 次弹顶点',
         '$h_2$ = %.3f m\n$e_2=\\sqrt{h_2/h_1}$ = %.3f' % (h[2], e2)),
    ]
    for z_pos, title, note in specs:
        cid = _client()
        _table(cid)
        pos = [BALL_XY[0], BALL_XY[1], z_pos]
        _ball(cid, pos)
        img = _shot(cid, [pos[0], pos[1], pos[2] - 0.16], 0.62)
        p.disconnect(cid)
        panels.append((img, title, note))
    return panels, (h, e1, e2)


def compose(panels, curve):
    t, z, t_apex, z_apex, t_mark, z_mark = curve
    m = np.load(os.path.join(ROOT, 'data', 'q4', 'fidelity.npz'),
                allow_pickle=True)
    fig = plt.figure(figsize=(figstyle.COL_W, 2.30))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0],
                          left=0.105, right=0.985, top=0.915, bottom=0.155,
                          hspace=0.20, wspace=0.03)
    for j, (img, title, note) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(title, fontsize=6.5, pad=2)
        ax.text(0.5, 0.035, note, transform=ax.transAxes, fontsize=4.9,
                color='white', ha='center', va='bottom', linespacing=1.35,
                bbox=dict(fc='#333333', ec='none', alpha=0.6, pad=1.8))
    ax = fig.add_subplot(gs[1, :])
    ax.plot(t, z, color=BLUE, lw=1.0, label='实测高度轨迹')
    for e_ref, sty, mk, col, lab in (
            (float(m['e_ref_meas']), '--', 's', GREEN,
             '理论峰值 $h_0e^{2n}$(e=0.953 落高法)'),
            (float(m['e_ref_pred']), ':', 'D', RED,
             '理论峰值(e=0.90 预测器现行)')):
        hn = z[0] * e_ref ** (2 * np.arange(len(t_apex)))
        ax.plot(t_apex, hn, sty, marker=mk, ms=2.6, lw=0.9, color=col,
                label=lab)
    ax.plot(t_mark, z_mark, 'o', color='k', ms=3.2, zorder=5)
    for tag, tx, ty, dx, dy in (('a', t_mark[0], z_mark[0], 0.03, 0.018),
                                ('b', t_mark[1], z_mark[1], 0.03, 0.018),
                                ('c', t_mark[2], z_mark[2], 0.035, -0.058)):
        ax.text(tx + dx, ty + dy, '(%s)' % tag, fontsize=5.8, color='k')
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0.70, 1.27)
    ax.set_xlabel('时间 (s)', fontsize=6.5)
    ax.set_ylabel('球心高度 (m)', fontsize=6.5)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.2, loc='upper right', framealpha=0.85)
    path = os.path.join(OUT, 'fig_bounce_scene.png')
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print('saved', path)


def main():
    t, z, contacts = record_drop()
    t_apex, z_apex = apex_series(t, z, contacts)
    t_apex, z_apex = t_apex[:len(contacts)], z_apex[:len(contacts)]
    print('contacts:', np.round(contacts, 3))
    print('apex t:', np.round(t_apex, 3))
    print('apex z:', np.round(z_apex, 3))
    # (a) 下落中: 初始下降段穿过 z=1.00 的时刻, 与上排摆位一致
    ia = int(np.argmax(z < 1.00))
    t_mark = np.array([t[ia], t_apex[1], t_apex[2]])
    z_mark = np.array([1.00, z_apex[1], z_apex[2]])
    panels, _ = render_panels(pose_z=[1.00, z_apex[1], z_apex[2]])
    compose(panels, (t, z, t_apex, z_apex, t_mark, z_mark))


if __name__ == '__main__':
    main()
