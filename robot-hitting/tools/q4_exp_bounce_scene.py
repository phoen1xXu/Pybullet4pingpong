"""图: 多弹跳衰减链实验场景(fig_bounce_scene.png)。

竖直落球自 1.2 m 无初速下落, 三格: 下落中 / 首弹顶点 / 次弹顶点。
DIRECT 模式 + 内建软件渲染器(getCameraImage), 45° 斜俯视;
峰值高度与反测 e 取自 data/q4/fidelity.npz 实测链(非重演物理);
matplotlib 只做面板拼条与文字标注。栅格图, 不出矢量版。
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

import pybullet as p
import pybullet_data

import figstyle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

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


def render_panels():
    """三格静态摆位: 下落中 / 首弹顶点 / 次弹顶点, 高度取实测峰值链。"""
    m = np.load(os.path.join(ROOT, 'data', 'q4', 'fidelity.npz'),
                allow_pickle=True)
    h = [float(m['peaks'][0]), float(m['peaks'][1]), float(m['peaks'][2])]
    e1 = float(np.sqrt(m['peaks'][1] / m['peaks'][0]))
    e2 = float(np.sqrt(m['peaks'][2] / m['peaks'][1]))

    # (a) 下落中: 取起点与台面之间的中段高度
    panels = []
    specs = [
        (0.6, '(a) 下落中',
         '起点 $h_0$ = %.3f m, 无初速\n$y=-0.5$ m 避开球网线' % h[0]),
        (h[1], '(b) 首弹顶点',
         '$h_1$ = %.3f m\n$e_1=\\sqrt{h_1/h_0}$ = %.3f' % (h[1], e1)),
        (h[2], '(c) 次弹顶点',
         '$h_2$ = %.3f m\n$e_2=\\sqrt{h_2/h_1}$ = %.3f' % (h[2], e2)),
    ]
    for hgt, title, note in specs:
        cid = _client()
        _table(cid)
        pos = [BALL_XY[0], BALL_XY[1], TABLE_Z + hgt]
        _ball(cid, pos)
        img = _shot(cid, [pos[0], pos[1], pos[2] - 0.16], 0.62)
        p.disconnect(cid)
        panels.append((img, title, note))
    return panels


def compose(panels):
    n = len(panels)
    fig, axs = plt.subplots(1, n, figsize=(figstyle.COL_W,
                                           figstyle.COL_W / n * 0.78))
    for ax, (img, title, note) in zip(np.atleast_1d(axs), panels):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(title, fontsize=6.5, pad=2)
        ax.text(0.5, 0.035, note, transform=ax.transAxes, fontsize=5.2,
                color='white', ha='center', va='bottom', linespacing=1.4,
                bbox=dict(fc='#333333', ec='none', alpha=0.6, pad=2.0))
    path = os.path.join(OUT, 'fig_bounce_scene.png')
    fig.subplots_adjust(left=0.005, right=0.995, top=0.90, bottom=0.01,
                        wspace=0.02)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print('saved', path)


def main():
    compose(render_panels())


if __name__ == '__main__':
    main()
