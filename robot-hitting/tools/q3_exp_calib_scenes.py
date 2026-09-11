"""图: 球体四组标定实验仿真场景(fig_calib_scenes.png)。

(a) 确定性 (b) 惯量生效性 (c) 多球残留 (d) 弹跳达标性。
DIRECT 模式 + 内建软件渲染器(getCameraImage), 45° 斜俯视;
matplotlib 只做面板拼条与文字标注叠加。栅格图, 不出矢量版。
2026-09-11 过程可视化(用户建议多透明帧叠加): (a)(d) 为静止释放仿真,
等时采样球位, 渲染各采样帧并与无球底帧差分提取球影(含投影), 半透明
叠加于末帧——下落/弹跳过程可见; (b) 原地自转、(c) 静态多球, 维持单帧。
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
import matplotlib.patheffects as pe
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
    p.setTimeStep(1.0 / 1000.0, physicsClientId=cid)  # 默认 1/240, 采样按 1 ms 记
    p.loadURDF('plane.urdf', physicsClientId=cid)
    return cid


def _table(cid):
    """台面链接显式 restitution=1.0(与各标定 bench 同口径)——URDF 默认为 0
    时恢复对乘积归零, 球触台即黏死, 弹跳过程无法呈现。"""
    table = p.loadURDF(os.path.join(ASSETS, 'table', 'pingpong_table5.urdf'),
                       basePosition=[0, 0, 0], useFixedBase=True,
                       physicsClientId=cid)
    for i in range(p.getNumJoints(table, physicsClientId=cid)):
        name = p.getJointInfo(table, i, physicsClientId=cid)[12].decode()
        if name.startswith('table_link'):
            p.changeDynamics(table, i, restitution=1.0, lateralFriction=0.1,
                             rollingFriction=0.1, spinningFriction=0.1,
                             physicsClientId=cid)
    return table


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


def _drop_poses(cid, ball, t_end, n_pose):
    """静止释放仿真(1 ms 子步), 等时采样 n_pose 个球位(含首末), 供叠加。"""
    rec = []
    for k in range(int(t_end / 0.001) + 1):
        rec.append(p.getBasePositionAndOrientation(ball, physicsClientId=cid)[0])
        p.stepSimulation(physicsClientId=cid)
    return [rec[min(int(round(t / 0.001)), len(rec) - 1)]
            for t in np.linspace(0.0, t_end, n_pose)]


def _strobe(cid, ball, cam, poses, alpha=0.60):
    """多透明帧叠加: 各采样位形渲染帧与无球底帧差分提取球影(遮挡随帧自带),
    半透明叠加于末帧实像; 另返回各帧球像质心(含末帧), 供轨迹折线标注。
    渲染器确定性同帧零噪声, 低阈值安全。"""
    p.resetBasePositionAndOrientation(ball, [0, 0, -50], [0, 0, 0, 1],
                                      physicsClientId=cid)
    base = _shot(cid, *cam).astype(np.int16)
    frames, centers = [], []
    for pos in poses:
        p.resetBasePositionAndOrientation(ball, list(pos), [0, 0, 0, 1],
                                          physicsClientId=cid)
        fr = _shot(cid, *cam)
        frames.append(fr)
        mask = np.abs(fr.astype(np.int16) - base).sum(axis=2) > 12
        ys, xs = np.nonzero(mask)
        centers.append((float(xs.mean()), float(ys.mean())))
    out = frames[-1].astype(np.float64)
    for fr in frames[:-1]:
        mask = np.abs(fr.astype(np.int16) - base).sum(axis=2) > 12
        out[mask] = out[mask] * (1 - alpha) + fr[mask].astype(np.float64) * alpha
    return out.astype(np.uint8), centers


def render_panels():
    """四个实验的静态摆位渲染, 返回 [(img, 标题, 说明), ...]。"""
    # (a) 确定性: 隔离场景, 0.5 m 静止释放, 0.75 s 等时 11 帧(下落+回弹全程)
    # 落点避开网视线遮挡; 俯角 -30 拉长竖直轨迹投影(45° 时叠帧压缩成一团)
    cid = _client()
    _table(cid)
    ball = _ball(cid, [0.30, -0.45, 0.76 + 0.5])
    poses = _drop_poses(cid, ball, 0.75, 11)
    img, trail = _strobe(cid, ball, ([0.22, -0.38, 1.00], 1.35, 45, -30), poses)
    p.disconnect(cid)
    a = (img, '(a) 确定性',
         '隔离场景 0.5 m 静止释放\n重复 40 次, 回弹峰值标准差 0', trail, None)

    # (b) 惯量生效性: 无重力, 恒力矩作用
    cid = _client(gravity=False)
    _ball(cid, [0, 0, 0.30])
    img = _shot(cid, [0, 0, 0.30], 0.42)
    p.disconnect(cid)
    b = (img, '(b) 惯量生效',
         '无重力恒力矩 $2{\\times}10^{-4}$ N·m × 0.1 s\n按 I = τt/ω 反推, 与理论值一致',
         None, None)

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
         '连续发球不复位\n散布成因为残留球间碰撞', None, None)

    # (d) 弹跳达标性: 305 mm 落体, 0.60 s 等时 10 帧(下落+回弹至顶点)
    cid = _client()
    _table(cid)
    ball = _ball(cid, [0.10, -0.30, 0.76 + 0.305])
    poses = _drop_poses(cid, ball, 0.60, 10)
    img, trail = _strobe(cid, ball, ([0.05, -0.25, 0.92], 1.15, 45, -30), poses)
    p.disconnect(cid)
    # 起点与回弹顶点参考横线: 高度取自采样质心(首帧=释放, 最高帧=顶点),
    # 像素横线过球列, 标签白描边保证明暗底可读
    y_rel = trail[0][1]
    i_apex = int(np.argmax([pp[2] for pp in poses]))
    y_apex = trail[i_apex][1]
    cx = float(np.mean([c[0] for c in trail]))
    # 白线深描边/橙线白描边: 起点线跨亮地板与深色网皆可见; 标签上下分离
    marks = (cx, 110, [(y_rel, '#FFFFFF', '#333333', '起点 305 mm', 'bottom'),
                       (y_apex, '#D55E00', '#FFFFFF', '回弹 251.8 mm', 'top')])
    d = (img, '(d) 弹跳达标',
         '305 mm 落体回弹 251.8 mm\n落于 ITTF 官方 240~260 mm', trail, marks)

    return [a, b, c, d]


def compose(panels):
    """COL_W 2x2 栅格(单栏 \\columnwidth 1:1 嵌入, 图内字即印刷字号)。

    trail 非 None 的面板叠加轨迹折线与采样点(白线深描边, 明暗底皆可读);
    marks=(中心x, 半宽, [(行高y, 颜色, 标签)])画参考横线, 标签白描边。
    """
    fig, axs = plt.subplots(2, 2, figsize=(figstyle.COL_W, 3.05))
    for ax, (img, title, note, trail, marks) in zip(axs.flat, panels):
        ax.imshow(img)
        ax.set_axis_off()
        if trail:
            xs, ys = zip(*trail)
            ax.plot(xs, ys, '-', color='#333333', lw=0.7, alpha=0.8,
                    zorder=3)
            ax.plot(xs, ys, 'o', ms=1.8, mfc='white', mec='#333333', mew=0.3,
                    alpha=0.9, zorder=4)
        if marks:
            cx, hw, items = marks
            for y_px, color, casing, lab, va in items:
                seg = ax.plot([cx - hw, cx + hw], [y_px, y_px], color=color,
                              lw=0.9, ls=(0, (4, 2.5)), zorder=3)
                seg[0].set_path_effects([pe.withStroke(linewidth=1.8,
                                                       foreground=casing)])
                ax.text(cx + hw + 6, y_px + (3 if va == 'top' else -3), lab,
                        color=color, fontsize=5.5, va=va, ha='left', zorder=4,
                        path_effects=[pe.withStroke(linewidth=1.4,
                                                    foreground=casing)])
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
