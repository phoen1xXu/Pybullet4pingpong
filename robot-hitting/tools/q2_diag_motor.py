"""Q2 报告实验前的决定性诊断: 马达语义 + 初始位形接触检查。

1. 初始位形下拍(black_rubber)是否与台面接触(接触会污染整定/跟踪实验);
2. POSITION_CONTROL 马达与 TORQUE_CONTROL 能否在同一子步叠加(决定前馈实现方案);
3. 手动 PD(TORQUE_CONTROL 直发) + 逆动力学前馈 的可行性验证。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF = os.path.join(ROOT, 'src/v2/assets/combined_robot_paddle/urdf/combined_robot_paddle.urdf')
TBL = os.path.join(ROOT, 'src/v2/assets/table/pingpong_table5.urdf')
DT = 1.0 / 240.0
INIT = np.array([0.389, -0.295, -1.225, 1.092, -0.139, 0.211, -0.877, -0.220])
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']


def setup(with_table=True):
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    tid = None
    if with_table:
        tid = p.loadURDF(TBL, basePosition=[0, 0, 0], useFixedBase=True,
                         physicsClientId=cid)
    body = p.loadURDF(URDF, basePosition=[0, -2.5, 0], useFixedBase=True,
                      physicsClientId=cid)
    names = {p.getJointInfo(body, i, physicsClientId=cid)[1].decode(): i
             for i in range(p.getNumJoints(body, physicsClientId=cid))}
    idx = np.array([names[n] for n in JT_NAMES])
    eff = np.array([p.getJointInfo(body, i, physicsClientId=cid)[10] for i in idx],
                   dtype=float)
    for i, j in enumerate(idx):
        p.resetJointState(body, int(j), float(INIT[i]), 0.0, physicsClientId=cid)
    lmap = {p.getJointInfo(body, i, physicsClientId=cid)[12].decode().lower(): i
            for i in range(p.getNumJoints(body, physicsClientId=cid))}
    paddle = lmap['black_rubber_link']
    return cid, body, tid, idx, eff, paddle


def get_qv(cid, body, idx):
    st = p.getJointStates(body, idx.tolist(), physicsClientId=cid)
    return np.array([s[0] for s in st]), np.array([s[1] for s in st])


def run(cid, body, idx, eff, policy, dur=1.0):
    n = int(dur / DT)
    qv = np.zeros((n, 8))
    for k in range(n):
        q, v = get_qv(cid, body, idx)
        policy(q, v)
        p.stepSimulation(physicsClientId=cid)
        qv[k] = q
    return qv[:, 6]


def main():
    cid, body, tid, idx, eff, paddle = setup(True)
    # ---- 1. 初始位形接触检查 ----
    p.stepSimulation(physicsClientId=cid)
    cp = p.getContactPoints(body, tid, physicsClientId=cid)
    pos = p.getLinkState(body, paddle, physicsClientId=cid)[0]
    print(f'1) paddle center at INIT: z={pos[2]:.3f} m; contacts-with-table={len(cp)}')
    if cp:
        zs = sorted({round(c[6], 3) for c in cp})
        print(f'   contact z pts: {zs[:6]}{"..." if len(zs) > 6 else ""}')

    # ---- 2. POSITION_CONTROL 能否叠加力矩 ----
    qd0 = INIT.copy(); qd0[6] = INIT[6] + 0.3   # 仅 j6 阶跃, 其余保持 INIT

    def pos_only(q, v):
        p.setJointMotorControlArray(body, idx.tolist(), p.POSITION_CONTROL,
                                    targetPositions=qd0.tolist(),
                                    positionGains=[10.0] * 8, velocityGains=[1.0] * 8,
                                    forces=eff.tolist(), physicsClientId=cid)

    def pos_plus_tq(q, v):
        pos_only(q, v)
        p.setJointMotorControlArray(body, idx.tolist(), p.TORQUE_CONTROL,
                                    forces=[0.0] * 6 + [2000.0] + [0.0],
                                    physicsClientId=cid)

    qa = run(cid, body, idx, eff, pos_only)
    qb = run(cid, body, idx, eff, pos_plus_tq)
    print(f'2) POSITION alone          j6 @1s: {qa[-1]:+.4f} (target {qd0[6]:+.4f})')
    print(f'   POSITION + TQ(2kN·m)    j6 @1s: {qb[-1]:+.4f} '
          f'({"叠加无效, 力矩被忽略" if abs(qb[-1] - qa[-1]) < 1e-3 else "力矩生效"})')

    # ---- 3. 手动 PD(TORQUE) + 前馈 ----
    qd = INIT.copy(); qd[6] += 0.3          # 其他关节目标 = INIT(修正此前 bug)

    def make_pd(kp, kd, ff_on):
        def pol(q, v):
            if ff_on:
                tau = np.asarray(p.calculateInverseDynamics(
                    body, q.tolist(), v.tolist(), [0.0] * 8, physicsClientId=cid))
            else:
                tau = np.zeros(8)
            tau = tau + kp * (qd - q) + kd * (0.0 - v)
            tau = np.clip(tau, -eff, eff)
            p.setJointMotorControlArray(body, idx.tolist(), p.TORQUE_CONTROL,
                                        forces=tau.tolist(), physicsClientId=cid)
        return pol

    # 先禁用默认 vc 马达(force=0)
    def kill_vc():
        p.setJointMotorControlArray(body, idx.tolist(), p.VELOCITY_CONTROL,
                                    targetVelocities=[0.0] * 8, forces=[0.0] * 8,
                                    physicsClientId=cid)

    def to_init():
        for i, j in enumerate(idx):
            p.resetJointState(body, int(j), float(INIT[i]), 0.0, physicsClientId=cid)

    # 3a. 纯 ID 保持: τ=ID(q,0,0) 下发 1s, 漂移≈0 ⇒ ID=保持力矩约定
    kill_vc(); to_init()
    qid = run(cid, body, idx, eff,
              lambda q, v: p.setJointMotorControlArray(
                  body, idx.tolist(), p.TORQUE_CONTROL,
                  forces=np.clip(p.calculateInverseDynamics(
                      body, q.tolist(), v.tolist(), [0.0] * 8,
                      physicsClientId=cid), -eff, eff).tolist(),
                  physicsClientId=cid), dur=1.0)
    drift_id = np.max(np.abs(qid[-24:] - INIT[6]))
    print(f'3a) pure ID hold 1s: j6 drift={drift_id:.5f} rad (≈0→ID为保持力矩约定)')

    # 3b. 纯 PD vs PD+ID 前馈
    kill_vc(); to_init()
    qc = run(cid, body, idx, eff, make_pd(10.0, 1.0, False), dur=2.0)
    kill_vc(); to_init()
    qd2 = run(cid, body, idx, eff, make_pd(10.0, 1.0, True), dur=2.0)
    print(f'3b) manual PD (kp=10,kd=1)  j6 e_ss(2s): {np.mean(qc[-48:]) - qd[6]:+.4f}')
    print(f'    manual PD + ID前馈     j6 e_ss(2s): {np.mean(qd2[-48:]) - qd[6]:+.4f}'
          f'  (前馈生效 ⇒ 后者≈0 且与前者不同)')
    p.disconnect(cid)


if __name__ == '__main__':
    main()
