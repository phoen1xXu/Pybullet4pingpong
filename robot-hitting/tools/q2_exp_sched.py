"""Q2 报告 §6.2/§6.3 运动调度论证与腕部扭矩核算(数据留档)。

E8/E9 TCP 加速度: approach(80 步) + swing(17/17 步) 计划的 FK 二阶差分三档对照:
   a) 保真档(α=144/(2r), 含拐角平滑) → a_max 与裕量占用 a_max/144(1.15 容差依据);
   b) 保真档原生(无平滑);
   c) 对照档(α=144/r, 无保守系数) → 多轴叠加超限复现(188 m/s² 说法出处)。
E10 大跨度平滑: joint2 +6 rad、joint3 -4 rad 指令: 原生 vs 平滑的步数与
   逐轴 jerk 峰值(三阶差分), 核对 197→209 与 79/95→21/20。
E11 腕部扭矩: 保真 URDF(从文件读惯量)物理执行同一挥拍, 逐 step 记录
   joint5/6/7 电机扭矩(getJointState[3])峰值, 对照手册 5.0/5.0/2.9 N·m
   → "轴加速度限制承载扭矩约束"的量化论证。
E12 探针: 小力上限速度环平台(joint7, force=2.9 N·m); 奇异 vs 挥拍位形的
   6×6 雅可比条件数(29→36 说法出处)。
输出: data/q2/sched_accel.npz, sched_jerk.npz, wrist_torque.npz,
      misc_probes.npz + 裸数组打印。
"""
import dataclasses
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCH = os.path.join(ROOT, 'archives', 'arch_v1_single_arm')
sys.path.insert(0, ARCH)
import pybullet as p
from src.fidelity_controller import FidelitySwingController, _TCP_LEVER_M
from src.physics_profiles import ABB_FIDELITY_V1

URDF_DIR = os.path.join(ARCH, 'urdf', 'combined_robot_paddle', 'urdf')
URDF_BASE = os.path.join(URDF_DIR, 'combined_robot_paddle.urdf')
URDF_FID = os.path.join(URDF_DIR, 'combined_robot_paddle_fidelity.urdf')
OUT = os.path.join(ROOT, 'data', 'q2')
os.makedirs(OUT, exist_ok=True)
DT = 1.0 / 240.0
Q_ZERO = np.zeros(8)
Q_PRE = np.array([0.2, 0.1, -1.0, -0.8, 0.6, 1.2, -1.5, 0.9])
Q_HIT = np.array([0.2, 0.1, 0.5, 0.6, -0.4, -0.9, 1.0, -1.2])
Q_POST = np.array([0.2, 0.1, 0.8, 0.9, -0.6, -1.1, 1.3, -1.5])
WRIST_LIMIT_NM = {5: 5.0, 6: 5.0, 7: 2.9}   # 8 数组下标 → 手册允许扭矩


def load_world(profile, urdf=URDF_BASE, from_file=False, noise_seed=None):
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    flags = p.URDF_USE_INERTIA_FROM_FILE if from_file else 0
    uid = p.loadURDF(urdf, useFixedBase=True, flags=flags, physicsClientId=cid)
    ctrl = FidelitySwingController(uid, cid, sim_time_step=DT, profile=profile,
                                   noise_seed=noise_seed)
    return cid, uid, ctrl


def tcp_series(cid, uid, ctrl, targets):
    links = {}
    for j in range(p.getNumJoints(uid, physicsClientId=cid)):
        links[p.getJointInfo(uid, j, physicsClientId=cid)[12].decode()] = j
    pts = []
    for tq in targets:
        for i, j in enumerate(ctrl.controllable_joint_indices):
            p.resetJointState(uid, j, float(tq[i]), 0.0, physicsClientId=cid)
        p_red = np.array(p.getLinkState(uid, links['red_rubber_link'],
                                        physicsClientId=cid,
                                        computeForwardKinematics=1)[0])
        p_black = np.array(p.getLinkState(uid, links['black_rubber_link'],
                                          physicsClientId=cid,
                                          computeForwardKinematics=1)[0])
        pts.append((p_red + p_black) / 2.0)
    return np.array(pts)


def a_max_of(pts):
    if len(pts) < 3:
        return 0.0
    a = np.abs(np.diff(pts, axis=0, n=2)) / (DT * DT)
    return float(a.max())


def jerk_peaks(targets):
    v = np.diff(targets, axis=0) / DT
    a = np.diff(v, axis=0) / DT
    return np.abs(np.diff(a, axis=0)).max(axis=0)


def swing_plan(ctrl, smooth):
    if smooth:
        ap = ctrl.plan_linear(Q_ZERO, Q_PRE, 80)
        sw = ctrl.plan_swing(Q_PRE, Q_HIT, Q_POST, half_swing_steps=17)
    else:
        ap = ctrl._plan_linear_raw(Q_ZERO, Q_PRE, 80)
        sw = ctrl._plan_swing_raw(Q_PRE, Q_HIT, Q_POST, half_swing_steps=17)
    return np.vstack([ap.targets, sw.targets])


def main():
    # ---- E8/E9: 三档 TCP 加速度对照 ----
    prof_no2 = dataclasses.replace(
        ABB_FIDELITY_V1, name='no_div2',
        max_accel=(144.0, 144.0) + tuple(144.0 / r for r in _TCP_LEVER_M))
    results = {}
    for tag, prof, smooth in (('fid_smooth', ABB_FIDELITY_V1, True),
                              ('fid_raw', ABB_FIDELITY_V1, False),
                              ('nodiv2_raw', prof_no2, False),
                              ('nodiv2_smooth', prof_no2, True)):
        cid, uid, ctrl = load_world(prof)
        try:
            pts = tcp_series(cid, uid, ctrl, swing_plan(ctrl, smooth))
            results[tag] = a_max_of(pts)
        finally:
            p.disconnect(cid)
    print('E8/E9 a_max(m/s2):', {k: round(v, 2) for k, v in results.items()})
    print('E9 margin usage a_max/144 (fid_smooth):',
          round(results['fid_smooth'] / 144.0, 4))
    print('E8 nodiv2_raw / 144:', round(results['nodiv2_raw'] / 144.0, 3))
    np.savez(os.path.join(OUT, 'sched_accel.npz'),
             **{k: np.array(v) for k, v in results.items()})

    # ---- E10: 大跨度指令的原生 vs 平滑(步数 + jerk) ----
    cid, uid, ctrl = load_world(ABB_FIDELITY_V1)
    try:
        q1 = np.zeros(8)
        q1[2], q1[3] = 6.0, -4.0
        raw = ctrl._plan_linear_raw(np.zeros(8), q1, 5)
        sm = ctrl.smooth_trajectory(raw.targets)
        n_raw, n_sm = raw.targets.shape[0], sm.shape[0]
        jr = jerk_peaks(raw.targets)
        js = jerk_peaks(sm)
        active = jr > 1.0
        print('E10 steps raw/smooth:', n_raw, n_sm, 'ratio:', round(n_sm / n_raw, 4))
        print('E10 jerk raw(active axes):', np.round(jr[active], 1),
              'smoothed:', np.round(js[active], 1))
        np.savez(os.path.join(OUT, 'sched_jerk.npz'),
                 raw_targets=raw.targets, smooth_targets=sm,
                 jerk_raw=jr, jerk_smooth=js,
                 steps_raw=n_raw, steps_smooth=n_sm)
    finally:
        p.disconnect(cid)

    # ---- E11: 保真 URDF 物理执行挥拍, 腕部电机扭矩峰值 ----
    cid, uid, ctrl = load_world(ABB_FIDELITY_V1, urdf=URDF_FID, from_file=True,
                                noise_seed=7)
    try:
        ap = ctrl.plan_linear(Q_ZERO, Q_PRE, 80)
        sw = ctrl.plan_swing(Q_PRE, Q_HIT, Q_POST, half_swing_steps=17)
        tau_rec = np.zeros((ap.steps + sw.steps, 8))
        k = 0
        for tq in np.vstack([ap.targets, sw.targets]):
            ctrl.set_joint_positions(tq)
            p.stepSimulation(physicsClientId=cid)
            for i, j in enumerate(ctrl.controllable_joint_indices):
                tau_rec[k, i] = p.getJointState(uid, j, physicsClientId=cid)[3]
            k += 1
        peak = np.max(np.abs(tau_rec), axis=0)
        print('E11 motor torque peak(N*m) joint5/6/7:', np.round(peak[5:8], 3),
              'limits:', [WRIST_LIMIT_NM[i] for i in (5, 6, 7)])
        print('E11 all-axis peaks:', np.round(peak, 2))
        np.savez(os.path.join(OUT, 'wrist_torque.npz'), tau=tau_rec, peak=peak)
    finally:
        p.disconnect(cid)

    # ---- E12a: 小力上限速度环平台(joint7, force=2.9) ----
    cid, uid, ctrl = load_world(ABB_FIDELITY_V1)
    try:
        j7 = ctrl.controllable_joint_indices[7]
        j6 = ctrl.controllable_joint_indices[6]
        plateau = {}
        for tag, jj, tgt, force in (('j7_f2.9', j7, 100.0, 2.9),
                                    ('j6_f5.0', j6, 100.0, 5.0)):
            vv = np.zeros(480)
            for k in range(480):
                p.setJointMotorControl2(uid, jj, p.VELOCITY_CONTROL,
                                        targetVelocity=tgt, force=force,
                                        physicsClientId=cid)
                p.stepSimulation(physicsClientId=cid)
                vv[k] = p.getJointState(uid, jj, physicsClientId=cid)[1]
            plateau[tag] = vv
            print('E12a', tag, 'v_end:', round(float(vv[-1]), 2),
                  'v@0.5s:', round(float(vv[119]), 2),
                  'v_max:', round(float(np.abs(vv).max()), 2))
    finally:
        p.disconnect(cid)

    # ---- E12b: 奇异 vs 挥拍位形的 6×6 雅可比条件数 ----
    cid, uid, ctrl = load_world(ABB_FIDELITY_V1)
    try:
        n_j = p.getNumJoints(uid, physicsClientId=cid)
        conds = {}
        for tag, q8 in (('singular(q_arm=0)', np.zeros(8)),
                        ('q_pre', Q_PRE), ('q_hit', Q_HIT), ('q_post', Q_POST)):
            for i, j in enumerate(ctrl.controllable_joint_indices):
                p.resetJointState(uid, j, float(q8[i]), 0.0, physicsClientId=cid)
            qs = [p.getJointState(uid, j, physicsClientId=cid)[0]
                  for j in ctrl.controllable_joint_indices]
            lin, ang = p.calculateJacobian(uid, ctrl.tcp_link_index,
                                           [0.0, 0.0, 0.0], qs,
                                           [0.0] * 8, [0.0] * 8,
                                           physicsClientId=cid)
            J = np.vstack([np.array(lin), np.array(ang)])
            J6 = J[:, 2:8]
            conds[tag] = float(np.linalg.cond(J6))
        print('E12b cond(6x6):', {k: round(v, 1) for k, v in conds.items()})
        np.savez(os.path.join(OUT, 'misc_probes.npz'),
                 conds=np.array(list(conds.items()), dtype=object),
                 vc_plateau=np.array(list(plateau.items()), dtype=object))
    finally:
        p.disconnect(cid)
    print('DONE sched/wrist experiments')


if __name__ == '__main__':
    main()
