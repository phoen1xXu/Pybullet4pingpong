"""图: 球体四组标定实验仿真场景(fig_calib_scenes.png)。

(a) 确定性 (b) 惯量生效性 (c) 多球残留 (d) 弹跳达标性。
DIRECT 模式 + 内建软件渲染器(getCameraImage), 45° 斜俯视;
matplotlib 只做面板拼条与文字标注叠加。栅格图, 不出矢量版。
纠偏(2026-09-11): 原 FULL_W 1x4 条带被嵌单栏 \\columnwidth, 0.489 倍缩放后
图内字 ~2.5pt 破 5pt 地板(raster 文字不入 PDF 文本层, 审计盲区);
重排 COL_W 2x2, 字体按最终印刷尺寸设计, 嵌入 1:1 无缩水。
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

W, H = 800, 600


def _client(gravity=True):
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
    p.setGravity(0, 0, -9.81 if gravity else 0, physicsClientId=cid)
    p.loadURDF('plane.urdf', physicsClientId=cid)
    return cid


def _table(cid):
    return p.loadURDF(os.path.join(ASSETS, 'table', 'pingpong_table5.urdf'),
                      basePosition=[0, 0, 0], useFixedBase=True,
                      physicsClientId=cid)


def _ball(cid, pos):
    ball = p.loadURDF(os.path.join(ASSETS, 'ball', 'urdf', 'ball.urdf'),
                      basePosition=pos, physicsClientId=cid)
    p.changeDynamics(ball, -1, restitution=0.93, lateralFriction=0.35,
                     spinningFriction=0.035, rollingFriction=0.0,
                     physicsClientId=cid)
    return ball


def _robot(cid):
    robot = p.loadURDF(
        os.path.join(ASSETS, 'combined_robot_paddle', 'urdf',
                     'combined_robot_paddle.urdf'),
        basePosition=[0, -2.5, 0], useFixedBase=True, physicsClientId=cid)
    with open(os.path.join(ROOT, 'src/v2/configs/robot_return.yaml'),
              encoding='utf-8') as f:
        init = yaml.safe_load(f)['initial_joint_pos']
    for j, q in enumerate(init):
        p.resetJointState(robot, j, q, physicsClientId=cid)
    return robot


def _shot(cid, target, distance, yaw=45, pitch=-45):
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
    """四个实验的静态摆位渲染, 返回 [(img, 标题, 说明), ...]。"""
    # (a) 确定性: 隔离场景, 0.5 m 静止释放
    cid = _client()
    _table(cid)
    _ball(cid, [0.10, -0.10, 0.76 + 0.5])
    img = _shot(cid, [0.02, -0.03, 1.02], 1.35)
    p.disconnect(cid)
    a = (img, '(a) 确定性',
         '隔离场景 0.5 m 静止释放\n重复 40 次, 回弹峰值标准差 0')

    # (b) 惯量生效性: 无重力, 恒力矩作用
    cid = _client(gravity=False)
    _ball(cid, [0, 0, 0.30])
    img = _shot(cid, [0, 0, 0.30], 0.42)
    p.disconnect(cid)
    b = (img, '(b) 惯量生效性',
         '无重力恒力矩 $2{\\times}10^{-4}$ N·m × 0.1 s\n按 I = τt/ω 反推, 与理论值一致')

    # (c) 多球残留: 连续发球不复位
    cid = _client()
    _table(cid)
    _robot(cid)
    for pos in ((-0.35, -0.75, 0.782), (0.30, -0.45, 0.782),
                (-0.15, 0.35, 0.782), (0.38, 0.80, 0.782),
                (-0.40, 1.05, 0.782), (0.10, 0.55, 0.95), (-0.30, 0.15, 1.05)):
        _ball(cid, list(pos))
    img = _shot(cid, [0, -0.15, 0.78], 2.7)
    p.disconnect(cid)
    c = (img, '(c) 多球残留',
         '连续发球不复位\n散布成因为残留球间碰撞')

    # (d) 弹跳达标性: 305 mm 落体
    cid = _client()
    _table(cid)
    _ball(cid, [0, 0, 0.76 + 0.305])
    img = _shot(cid, [0, 0, 0.95], 1.15)
    p.disconnect(cid)
    d = (img, '(d) 弹跳达标性',
         '305 mm 落体回弹 251.8 mm\n落于 ITTF 官方 240~260 mm')

    return [a, b, c, d]


def compose(panels):
    """COL_W 2x2 栅格(单栏 \\columnwidth 1:1 嵌入, 图内字即印刷字号)。"""
    fig, axs = plt.subplots(2, 2, figsize=(figstyle.COL_W, 3.05))
    for ax, (img, title, note) in zip(axs.flat, panels):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(title, fontsize=6.5, pad=2.5)
        ax.text(0.5, 0.03, note, transform=ax.transAxes, fontsize=5.5,
                color='white', ha='center', va='bottom', linespacing=1.35,
                bbox=dict(fc='#333333', ec='none', alpha=0.6, pad=1.6))
    path = os.path.join(OUT, 'fig_calib_scenes.png')
    fig.subplots_adjust(left=0.005, right=0.995, top=0.945, bottom=0.005,
                        hspace=0.20, wspace=0.02)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print('saved', path)


def main():
    compose(render_panels())


if __name__ == '__main__':
    main()
