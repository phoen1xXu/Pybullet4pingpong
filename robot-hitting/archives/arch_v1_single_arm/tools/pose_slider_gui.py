#!/usr/bin/env python
# tools/pose_slider_gui.py
"""准备姿态人工挑选台: GUI 右栏八条滑条直控八个关节, 控制台实时打印八维数组。

背景: 姿态的标量筛选(关节裕度 / 腕部奇异裕度 / 台面净空)只能排除病态位形,
判断不了"这是不是一个像打球的姿势" —— 那一关必须人眼看。本脚本把候选集交还给人:
位置与朝向由手感定, 脚本只负责呈现与记录。

滑条(自上而下, 皆在 pybullet GUI 右栏):
  1..8          八个关节 [y_slide, x_slide, joint2..joint7]。滑轨按米, 六条转动关节按度
  法向箭头长度  0 = 隐藏; 其余为箭头长度(米), 标出拍面法向
  B 臂镜像      1 = 同时摆出对手侧镜像姿态, 便于看对打场景
  记录          推满即存当前姿态: 打印可复制数组 + 追加到 data/ready_pose_picks.jsonl;
                推回 0 才能再次触发

**拍面法向的约定(2026-09-12 用户更正)**: 正向 = **黑胶皮朝外**。URDF 里红胶皮挂在
face_link 局部 +z、黑胶皮挂在 −z, 故法向矢量取局部 **−z**。此前的代码与探针一律按
局部 +z(红面)读, 是正确的 180° 反。注意翻转法向**不改变拍面所在的平面**(圆盘对称),
改变的是握柄指向 180° 与贴球的是哪一片胶皮 ⇒ 联解的关节构型会变, 不是纯显示问题。

控制台: 单行 \r 实时刷新八维数组(弧度, 与代码里的 READY_POSE 同币种); 记录时另起一行。

鼠标: 左键拖动旋转, 滚轮缩放, Ctrl+左键/中键平移。

用法:
  ../../.venv311/Scripts/python.exe tools/pose_slider_gui.py
  ../../.venv311/Scripts/python.exe tools/pose_slider_gui.py --pose cand
"""
import argparse
import json
import math
import os
import sys
import time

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
BASE_Y = -2.5
# 滑条标签(米/度)。范围在 setup 里按 URDF 限位实测填充。
SLIDER_LABEL = ['1 y_slide [m]', '2 x_slide [m]', '3 joint2 [deg]', '4 joint3 [deg]',
                '5 joint4 [deg]', '6 joint5 [deg]', '7 joint6 [deg]', '8 joint7 [deg]']
ARROW_LABEL = 'arrow len [m]'
MIRROR_LABEL = 'mirror arm B'
RECORD_LABEL = 'RECORD (push to 1)'

POSE_CHOICES = {
    'zero': np.zeros(8),                       # 现役 READY_POSE
    'cand': np.array([0.2974, 0.0, 2.7169, -0.0601, -2.5025, -0.4973,
                      1.2626, -0.9296]),       # 步 0 标定候选(滑轨非零, 已判不合格)
    # 以下两个是用户 2026-09-12 在滑条上试出的姿态(黑面正向口径):
    #   user1 拍心 (0.021, -1.406, 0.894)  黑面朝前偏 13.6°  joint6 裕度 29.7°
    #   user2 拍心 (0.627, -1.494, 0.891)  黑面朝前偏 19.8°  joint6 裕度 39.9°
    'user1': np.array([0.3789, 0.0211, 0.0000, 0.8830, -0.0670, 0.0000,
                       0.5186, 1.5432]),
    'user2': np.array([0.5474, 0.0000, -1.2253, 1.3856, -0.4014, 0.0000,
                       -0.6967, 0.0000]),
}


def setup(gui=True):
    """gui=False 只用于无窗口自检: 滑条仍在, 但没有窗口可拖。"""
    cid = p.connect(p.GUI if gui else p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
    p.setGravity(0, 0, 0, physicsClientId=cid)      # 纯摆位, 不让臂掉下来
    p.setTimeStep(1.0 / 240.0, physicsClientId=cid)
    p.loadURDF('plane.urdf', physicsClientId=cid)
    p.loadURDF(URDF_TABLE, basePosition=[0, 0, 0], useFixedBase=True,
               physicsClientId=cid)
    ids, lim = {}, {}
    for side, y, yaw in (('A', BASE_Y, 0.0), ('B', -BASE_Y, math.pi)):
        orn = p.getQuaternionFromEuler([0, 0, yaw])
        body = p.loadURDF(URDF_ROBOT, basePosition=[0, y, 0], baseOrientation=orn,
                          useFixedBase=True, physicsClientId=cid)
        n = p.getNumJoints(body, physicsClientId=cid)
        name2j = {p.getJointInfo(body, i, physicsClientId=cid)[1].decode(): i
                  for i in range(n)}
        name2link = {p.getJointInfo(body, i, physicsClientId=cid)[12].decode(): i
                     for i in range(n)}
        idx = np.array([name2j[nm] for nm in JT_NAMES], dtype=int)
        if side == 'A':
            lim = {'lo': np.array([p.getJointInfo(body, int(i),
                                                  physicsClientId=cid)[8]
                                   for i in idx]),
                   'hi': np.array([p.getJointInfo(body, int(i),
                                                  physicsClientId=cid)[9]
                                   for i in idx])}
        ids[side] = {'body': body, 'idx': idx,
                     'face': name2link['face_link']}
    p.resetDebugVisualizerCamera(3.4, 45, -22, [0, -1.2, 1.0],
                                 physicsClientId=cid)
    return cid, ids, lim


def sliders(cid, lim, q8):
    """八条关节滑条 + 三条功能滑条。转动关节换成度, 人读得动。"""
    ids = []
    for k in range(8):
        if k < 2:
            lo, hi, val, name = lim['lo'][k], lim['hi'][k], q8[k], SLIDER_LABEL[k]
        else:
            lo, hi = math.degrees(lim['lo'][k]), math.degrees(lim['hi'][k])
            val, name = math.degrees(q8[k]), SLIDER_LABEL[k]
        ids.append(p.addUserDebugParameter(name, lo, hi, val,
                                           physicsClientId=cid))
    ids.append(p.addUserDebugParameter(ARROW_LABEL, 0.0, 0.6, 0.35,
                                       physicsClientId=cid))
    ids.append(p.addUserDebugParameter(MIRROR_LABEL, 0.0, 1.0, 1.0,
                                       physicsClientId=cid))
    ids.append(p.addUserDebugParameter(RECORD_LABEL, 0.0, 1.0, 0.0,
                                       physicsClientId=cid))
    return ids


def raw_to_pose(v, lim):
    """滑条原始值 → 八维关节数组。前两条是米, 后六条滑条按度显示故此处换回弧度。"""
    q8 = np.array([v[0], v[1]] + [math.radians(x) for x in v[2:]])
    return np.clip(q8, lim['lo'], lim['hi'])


def read_pose(cid, sids, lim):
    return raw_to_pose([p.readUserDebugParameter(s, physicsClientId=cid)
                        for s in sids[:8]], lim)


def drive(cid, ids, q8, show_b):
    for side, spec in ids.items():
        if side == 'B' and not show_b:
            continue
        for k, j in enumerate(spec['idx']):
            p.resetJointState(spec['body'], int(j), float(q8[k]), 0.0,
                              physicsClientId=cid)


def paddle(cid, ids, side):
    """→ (拍心, 拍面法向, 握柄轴)。

    法向 = face_link 局部 **−z**, 即黑胶皮朝外那侧(2026-09-12 用户更正)。
    URDF 实测: face_to_red_rubber_joint origin z=+0.004, face_to_black_rubber_joint
    z=−0.004, 故红面是 +z、黑面是 −z。
    """
    spec = ids[side]
    st = p.getLinkState(spec['body'], spec['face'],
                        computeForwardKinematics=1, physicsClientId=cid)
    rot = np.array(p.getMatrixFromQuaternion(st[5])).reshape(3, 3)
    return (np.array(st[4]), rot @ np.array([0.0, 0.0, -1.0]),
            rot @ np.array([0.0, 1.0, 0.0]))


def wrist_margin_deg(q8):
    """腕部奇异裕度(度): joint6(8 维里的索引 6)偏离 0/±π 的最小角距。

    索引必须是 **6** 不是 5 —— 实测定死(2026-09-12): 只扫 joint6 时 6×6 雅可比
    最小奇异值在 0 处归零(sigma_min=0.00000), 只扫 joint5 时全程 0.08–0.11 无异常。
    注意 `fidelity_controller.singularity_margin` 读的是 q[5](差一位), 见其 docstring
    自述 "URDF joint6" 与实现的矛盾; 本函数不复用它。
    """
    a = abs(q8[6]) % math.pi
    return math.degrees(min(a, math.pi - a))


def metrics(cid, ids, q8, lim):
    """量 A 臂在 q8 下的拍状态与裕度。

    自己做一次 FK 摆位而不是读上一次 drive 的实时状态 —— 否则传进来的 q8 只影响
    裕度、拍心却是上一帧的, 两者会静默地对不上(自检时踩到过)。
    """
    spec = ids['A']
    for k, j in enumerate(spec['idx']):
        p.resetJointState(spec['body'], int(j), float(q8[k]), 0.0,
                          physicsClientId=cid)
    c, n, u = paddle(cid, ids, 'A')
    fwd = math.degrees(math.acos(float(np.clip(n[1], -1, 1))))
    span = lim['hi'] - lim['lo']
    q_arm = q8[2:]
    jm = float(np.min(np.minimum(q_arm - lim['lo'][2:],
                                 lim['hi'][2:] - q_arm) / span[2:]))
    return {'center': c, 'normal': n, 'handle': u, 'fwd_deg': fwd,
            'wrist_deg': wrist_margin_deg(q8), 'joint_margin': jm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pose', choices=sorted(POSE_CHOICES), default='zero',
                    help='起步姿态(默认零位 = 现役 READY_POSE)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data',
                                                  'ready_pose_picks.jsonl'))
    args = ap.parse_args()

    cid, ids, lim = setup()
    print(f'关节限位: 滑轨 y={lim["lo"][0]:.2f}..{lim["hi"][0]:.2f} m, '
          f'x={lim["lo"][1]:.2f}..{lim["hi"][1]:.2f} m; '
          f'joint2..7 范围见 GUI 滑条标签')
    sids = sliders(cid, lim, POSE_CHOICES[args.pose])
    arrow_id = [-1]
    text_id = [-1]
    n_picks, prev_rec, t0 = 0, 0.0, time.time()

    try:
        while p.isConnected(cid):
            q8 = read_pose(cid, sids, lim)
            show_b = p.readUserDebugParameter(sids[9],
                                              physicsClientId=cid) >= 0.5
            arrow_len = p.readUserDebugParameter(sids[8], physicsClientId=cid)
            drive(cid, ids, q8, show_b)
            p.stepSimulation(physicsClientId=cid)
            m = metrics(cid, ids, q8, lim)

            if arrow_len > 1e-3:
                tip = m['center'] + m['normal'] * arrow_len
                arrow_id[0] = p.addUserDebugLine(
                    list(m['center']), list(tip), [1, 0.1, 0.1], 6.0, 0,
                    replaceItemUniqueId=arrow_id[0], physicsClientId=cid)
            elif arrow_id[0] >= 0:
                p.removeUserDebugItem(arrow_id[0], physicsClientId=cid)
                arrow_id[0] = -1
            label = (f'wrist(j6) {m["wrist_deg"]:.1f}deg  black-normal vs +y '
                     f'{m["fwd_deg"]:.1f}deg  base_dist '
                     f'{math.hypot(m["center"][0], m["center"][1] + 2.5):.3f}m')
            text_id[0] = p.addUserDebugText(
                label, list(m['center'] + np.array([0, 0, 0.16])),
                [1, 0.85, 0.2], 1.2, 0, replaceItemUniqueId=text_id[0],
                physicsClientId=cid)

            nums = ' '.join(f'{x:8.4f}' for x in q8)
            sys.stdout.write(f'\r{nums}')
            sys.stdout.flush()

            rec = p.readUserDebugParameter(sids[10], physicsClientId=cid)
            if rec >= 0.5 > prev_rec:
                n_picks += 1
                c, n, u = m['center'], m['normal'], m['handle']
                rad = ', '.join(f'{x:.4f}' for x in q8)
                deg = ', '.join(f'{math.degrees(x):7.2f}' for x in q8[2:])
                sys.stdout.write(f'\n[pick {n_picks}] q8(rad) = [{rad}]\n')
                sys.stdout.write(f'            joint2..7(deg) = [{deg}]\n')
                sys.stdout.write(
                    f'            拍心={np.round(c, 4)} 法向={np.round(n, 3)} '
                    f'朝前偏={m["fwd_deg"]:.1f}° 腕奇异裕度={m["wrist_deg"]:.1f}° '
                    f'关节裕度={m["joint_margin"]:.3f} 握柄轴={np.round(u, 3)}\n')
                sys.stdout.flush()
                os.makedirs(os.path.dirname(args.out), exist_ok=True)
                with open(args.out, 'a', encoding='utf-8') as fh:
                    fh.write(json.dumps({
                        'pick': n_picks, 't': time.strftime('%Y-%m-%d %H:%M:%S'),
                        'q8': [round(float(x), 5) for x in q8],
                        'center': [round(float(x), 4) for x in c],
                        'normal': [round(float(x), 4) for x in n],
                        'fwd_deg': round(m['fwd_deg'], 2),
                        'wrist_deg': round(m['wrist_deg'], 2),
                        'joint_margin': round(m['joint_margin'], 4)}) + '\n')
            prev_rec = rec
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        pass
    finally:
        q8 = read_pose(cid, sids, lim) if p.isConnected(cid) else None
        if q8 is not None:
            rad = ', '.join(f'{x:.4f}' for x in q8)
            sys.stdout.write(f'\n退出时姿态 q8(rad) = [{rad}]\n')
        sys.stdout.write(f'本次记录 {n_picks} 个 → {args.out}\n'
                         f'时长 {time.time() - t0:.0f} s\n')
        sys.stdout.flush()
        if p.isConnected(cid):
            p.disconnect(physicsClientId=cid)


if __name__ == '__main__':
    main()
