#!/usr/bin/env python
# tools/render_ready_pose.py
"""渲染起手姿态: 现役 READY_POSE(全零) 对 标定出的准备姿态候选。只读, 不改任何产物。

存在的理由: 准备姿态"手工设计 + 实测标定"的最后一关是**物理合理性人工复核** ——
探针能筛出关节裕度/奇异裕度/台面净空达标的候选, 但"这个姿势在人看来合不合理"
只能看图。本脚本把两种姿态放进同一个场景、同一组机位, 出对照图。

机位(每种姿态各三张):
  全景  3/4 视角, 双臂 + 球台, 看整体姿势
  俯视  正上方, 看拍面法向指向(零位朝 ±x 即侧向; 候选朝对手)
  特写  固定机位对准 A 臂拍心, 两姿态同机位可逐像素对比

用法:
  ../../.venv311/Scripts/python.exe tools/render_ready_pose.py
  ../../.venv311/Scripts/python.exe tools/render_ready_pose.py --out data/ready_pose
"""
import argparse
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pybullet as p
import pybullet_data

URDF_ROBOT = os.path.join(ROOT, 'urdf', 'combined_robot_paddle', 'urdf',
                          'combined_robot_paddle.urdf')
URDF_TABLE = os.path.join(ROOT, 'urdf', 'table', 'pingpong_table5.urdf')
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']

# 两种姿态都是 8 关节目标 [y_slide, x_slide, joint2..joint7]。
# 零位 = 现役 READY_POSE(hitting_env_base.py:64), 全零。
ZERO_POSE = np.zeros(8)
# 候选 = tools/probe_hit_kinematics.py --ready 筛出的头名(实测标定点, 见计划 §6),
# 滑轨分量取探针存的 d['rail']: 规则值(-0.0026) + 0.3 档 = 0.2974。不是零位 ——
# 探针的滑轨搜索选中了 +0.3 m 那一档, 拍心才落到 y=-1.721。
# 复核指标: 拍心 (0, -1.721, 1.779), 朝前偏 0.1°, 腕部奇异裕度 28.5°, 关节裕度 0.162。
CAND_POSE = np.array([0.2974, 0.0, 2.7169, -0.0601, -2.5025, -0.4973, 1.2626,
                      -0.9296])

W, H = 1000, 750
# 机位 (eye, target, up, fov)。三张图各回答一个问题:
# 全景 = 与球台/对手的相对位置; 侧视 = 手臂姿态轮廓(A 臂全貌);
# 俯视 = 拍面法向指向, 每姿态对准自己的拍心(两行同距离, 尺度可比)。
VIEWS = {
    'persp':   ((3.4, -5.8, 3.3), (0.0, -0.3, 0.85), (0, 0, 1), 48.0),
    'side':    ((5.0, -1.95, 1.35), (0.0, -1.95, 1.15), (0, 0, 1), 30.0),
}
TOP_DIST, TOP_FOV = 0.85, 40.0
POSE_SPECS = [('zero', '现役起手 READY_POSE = 全零', ZERO_POSE),
              ('cand', '标定候选(提交前待复核)', CAND_POSE)]


def setup():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(1.0 / 240.0, physicsClientId=cid)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0, physicsClientId=cid)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(),
                              physicsClientId=cid)
    p.loadURDF('plane.urdf', physicsClientId=cid)
    p.loadURDF(URDF_TABLE, basePosition=[0, 0, 0], useFixedBase=True,
               physicsClientId=cid)
    ids = {}
    for side, y, yaw in (('A', -2.5, 0.0), ('B', 2.5, math.pi)):
        orn = p.getQuaternionFromEuler([0, 0, yaw])
        body = p.loadURDF(URDF_ROBOT, basePosition=[0, y, 0], baseOrientation=orn,
                          useFixedBase=True, physicsClientId=cid)
        n = p.getNumJoints(body, physicsClientId=cid)
        name2j = {p.getJointInfo(body, i, physicsClientId=cid)[1].decode(): i
                  for i in range(n)}
        name2link = {p.getJointInfo(body, i, physicsClientId=cid)[12].decode(): i
                     for i in range(n)}
        ids[side] = {'body': body,
                     'idx': np.array([name2j[nm] for nm in JT_NAMES], dtype=int),
                     'face': name2link['face_link']}
    return cid, ids


def apply_pose(cid, ids, q8):
    for k in ids:
        for j, jid in enumerate(ids[k]['idx']):
            p.resetJointState(ids[k]['body'], int(jid), float(q8[j]), 0.0,
                              physicsClientId=cid)


def paddle(cid, ids, side):
    """→ (拍心, 拍面法向, 拍面内握柄轴)。法向 = face_link 局部 +z(步 0 实测)。"""
    body, link = ids[side]['body'], ids[side]['face']
    st = p.getLinkState(body, link, computeForwardKinematics=1,
                        physicsClientId=cid)
    center, quat = np.array(st[4]), st[5]
    rot = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
    return center, rot @ np.array([0.0, 0.0, 1.0]), rot @ np.array([0.0, 1.0, 0.0])


def add_arrow(cid, origin, direction, length=0.46, radius=0.024,
              color=(0.95, 0.12, 0.12)):
    """视觉专用箭头(法向指示)。用实体而非 debug line —— 离屏渲染下必然可见。"""
    d = np.asarray(direction, dtype=float)
    d = d / (np.linalg.norm(d) + 1e-12)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, d)
    s = float(np.linalg.norm(axis))
    if s < 1e-9:
        quat = [0, 0, 0, 1] if d[2] > 0 else p.getQuaternionFromEuler(
            [math.pi, 0, 0])
    else:
        quat = p.getQuaternionFromAxisAngle(
            list(axis / s), math.acos(float(np.clip(d[2], -1, 1))))
    shaft = p.createVisualShape(p.GEOM_CYLINDER, radius=radius,
                                length=length * 0.75,
                                rgbaColor=[*color, 1.0], physicsClientId=cid)
    tip = p.createVisualShape(p.GEOM_SPHERE, radius=radius * 1.7,
                              rgbaColor=[*color, 1.0], physicsClientId=cid)
    # 注意第二个位置参数是【碰撞】形状: 必须用 baseVisualShapeIndex 关键字,
    # 否则形状只进碰撞体、渲染里什么都看不到。
    base = np.asarray(origin, dtype=float) + d * 0.05      # 从拍面外侧起画
    b1 = p.createMultiBody(baseMass=0, baseVisualShapeIndex=shaft,
                           basePosition=list(base + d * length * 0.375),
                           baseOrientation=quat, physicsClientId=cid)
    b2 = p.createMultiBody(baseMass=0, baseVisualShapeIndex=tip,
                           basePosition=list(base + d * length * 0.75),
                           physicsClientId=cid)
    return b1, b2


def render(cid, view, center=None):
    if view == 'top':
        eye = np.asarray(center) + np.array([0.0, 0.0, TOP_DIST])
        vm = p.computeViewMatrix(list(eye), list(center), [0, 1, 0])
        pm = p.computeProjectionMatrixFOV(TOP_FOV, W / H, 0.05, 40.0)
    else:
        eye, target, up, fov = VIEWS[view]
        vm = p.computeViewMatrix(eye, target, up)
        pm = p.computeProjectionMatrixFOV(fov, W / H, 0.05, 40.0)
    _, _, rgb, _, _ = p.getCameraImage(W, H, vm, pm, physicsClientId=cid)
    return np.reshape(rgb, (H, W, 4))[:, :, :3].astype(np.uint8)


def compose(shots, out_png, titles):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 26)
        small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 21)
    except OSError:
        font = small = ImageFont.load_default()
    bar, pad = 40, 8
    cols, rows = len(shots[0][2]), len(shots)
    canvas = Image.new('RGB', (cols * W + (cols + 1) * pad,
                               bar + rows * (bar + H) + (rows + 1) * pad),
                       (18, 18, 20))
    dr = ImageDraw.Draw(canvas)
    for c, title in enumerate(titles):
        x = pad + c * (W + pad)
        dr.text((x + 4, pad + 6), title, font=font, fill=(235, 235, 235))
    for r, (key, label, _) in enumerate(shots):
        y = pad + bar + r * (bar + H) + pad
        dr.text((pad + 4, y + 6), label, font=font, fill=(255, 214, 102))
        for c, shot in enumerate(shots[r][2]):
            canvas.paste(Image.fromarray(shot),
                         (pad + c * (W + pad), y + bar))
    canvas.save(out_png)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'ready_pose'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cid, ids = setup()
    views = (*VIEWS, 'top')
    titles = ['全景 3/4', 'A 臂侧视(从 +x 看)', '俯视(红箭头 = 拍面法向)']
    if len(titles) != len(views):
        raise SystemExit('机位与标题个数不符')
    shots = []
    for key, label, q8 in POSE_SPECS:
        apply_pose(cid, ids, q8)
        arrows = []
        center_a = None
        for side in ('A', 'B'):
            c, n, u = paddle(cid, ids, side)
            arrows.append(add_arrow(cid, c, n))
            if side == 'A':
                center_a = c
            fwd = math.degrees(math.acos(float(np.clip(n[1], -1, 1))))
            print(f'[{key}] {side} 拍心={np.round(c, 4)} 法向={np.round(n, 3)} '
                  f'与 +y 夹角={fwd:5.1f}° 握柄轴={np.round(u, 3)}')
        shots.append((key, label,
                      [render(cid, v, center_a) for v in views]))
        for pair in arrows:
            for b in pair:
                p.removeBody(b, physicsClientId=cid)
    out = os.path.join(args.out, 'ready_pose_compare.png')
    compose(shots, out, titles)
    print('PNG', out)
    p.disconnect(physicsClientId=cid)


if __name__ == '__main__':
    main()
