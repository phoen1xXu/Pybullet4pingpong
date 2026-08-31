"""图 3-1 场景全景渲染: 台 + 网 + 球 + 机器人, 标注 y 分侧与坐标轴。

DIRECT 模式 + 内建软件渲染器(getCameraImage), 输出 docs/q3_figs/fig_3-1_scene.png
(栅格图, 按 §2.6 不做矢量版); matplotlib 只做标注叠加。
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pybullet as p
import pybullet_data

import figstyle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ASSETS = os.path.join(ROOT, 'src', 'v2', 'assets')
OUT = os.path.join(ROOT, 'docs', 'q3_figs')


def render_scene():
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.loadURDF('plane.urdf', physicsClientId=cid)
    p.loadURDF(os.path.join(ASSETS, 'table', 'pingpong_table5.urdf'),
               basePosition=[0, 0, 0], useFixedBase=True, physicsClientId=cid)
    robot = p.loadURDF(
        os.path.join(ASSETS, 'combined_robot_paddle', 'urdf',
                     'combined_robot_paddle.urdf'),
        basePosition=[0, -2.5, 0], useFixedBase=True, physicsClientId=cid)
    with open(os.path.join(ROOT, 'src/v2/configs/robot_return.yaml'),
              encoding='utf-8') as f:
        init = yaml.safe_load(f)['initial_joint_pos']
    for j, q in enumerate(init):
        p.resetJointState(robot, j, q, physicsClientId=cid)
    ball = p.loadURDF(os.path.join(ASSETS, 'ball', 'urdf', 'ball.urdf'),
                      basePosition=[0.42, 0.75, 1.28], physicsClientId=cid)
    p.changeDynamics(ball, -1, restitution=0.93, lateralFriction=0.35,
                     spinningFriction=0.035, rollingFriction=0.0,
                     physicsClientId=cid)

    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0, -0.35, 0.72], distance=5.6, yaw=180,
        pitch=-17, roll=0, upAxisIndex=2, physicsClientId=cid)
    proj = p.computeProjectionMatrixFOV(fov=52, aspect=4 / 3, nearVal=0.1,
                                        farVal=12)
    _, _, rgb, _, _ = p.getCameraImage(1200, 900, viewMatrix=view,
                                       projectionMatrix=proj,
                                       renderer=p.ER_TINY_RENDERER,
                                       physicsClientId=cid)
    p.disconnect(cid)
    img = np.reshape(rgb, (900, 1200, 4))[:, :, :3]
    return img


def annotate_and_save(img):
    fig, ax = plt.subplots(figsize=(figstyle.FULL_W, figstyle.FULL_W * 0.75))
    ax.imshow(img)
    ax.set_axis_off()
    # y 分侧标注(渲染视角: 画面上方为对方侧)
    ax.text(0.5, 0.965, '对方侧(抛球机), y > 0', transform=ax.transAxes,
            fontsize=8, color='white', ha='center',
            bbox=dict(fc='#333333', ec='none', alpha=0.55, pad=2.2))
    ax.text(0.5, 0.035, '机器人侧, y < 0', transform=ax.transAxes,
            fontsize=8, color='white', ha='center',
            bbox=dict(fc='#333333', ec='none', alpha=0.55, pad=2.2))
    ax.set_title('台面高 0.76 m · 网 1.525 × 0.1525 m · 球 2.7 g / r 0.02 m · '
                 '机器人 8 自由度(IRB 1100 双滑轨)', fontsize=7, color='#444444',
                 pad=4)
    path = os.path.join(OUT, 'fig_3-1_scene.png')
    fig.savefig(path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print('saved', path)


if __name__ == '__main__':
    annotate_and_save(render_scene())
