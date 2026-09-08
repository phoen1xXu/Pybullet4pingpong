"""Q2 报告 §3.2 马达语义决定性实验(数据留档)。

实验 A: 默认马达态下 joint6 力矩指令阶梯 [100..2000] N·m, 各 1 s, 记录位移/速度
        → 刻画"力矩指令不切断默认速度马达"(结论 1)的真实响应形态;
实验 B: 位置指令 vs 位置+2 kN·m 同子步力矩 → 响应逐位差(结论 2, 预期为 0);
实验 C: 速度马达禁用(force=0) + 纯力矩 86 N·m → 速度发散曲线(结论 3)。
输出: data/q2/motor_ladder.npz, motor_pos_tq.npz, motor_vc_off.npz + 裸数组打印。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pybullet as p

URDF = os.path.join(ROOT, 'src/v2/assets/combined_robot_paddle/urdf/combined_robot_paddle.urdf')
OUT = os.path.join(ROOT, 'data', 'q2')
os.makedirs(OUT, exist_ok=True)
DT = 1.0 / 240.0
INIT = np.array([0.389, -0.295, -1.225, 1.092, -0.139, 0.211, -0.877, -0.220])
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']
J6 = 6          # joint6 在 8 数组中的下标
DUR = 1.0


def setup():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    body = p.loadURDF(URDF, basePosition=[0, -2.5, 0], useFixedBase=True,
                      physicsClientId=cid)
    names = {p.getJointInfo(body, i, physicsClientId=cid)[1].decode(): i
             for i in range(p.getNumJoints(body, physicsClientId=cid))}
    idx = np.array([names[n] for n in JT_NAMES])
    eff = np.array([p.getJointInfo(body, i, physicsClientId=cid)[10] for i in idx],
                   dtype=float)
    return cid, body, idx, eff


def to_init(cid, body, idx):
    for i, j in enumerate(idx):
        p.resetJointState(body, int(j), float(INIT[i]), 0.0, physicsClientId=cid)


def qv(cid, body, idx):
    st = p.getJointStates(body, idx.tolist(), physicsClientId=cid)
    return np.array([s[0] for s in st]), np.array([s[1] for s in st])


def main():
    cid, body, idx, eff = setup()
    n = int(DUR / DT)
    t = np.arange(n) * DT

    # ---- 实验 A: 默认马达态下的力矩阶梯(joint6) ----
    ladder = [100.0, 200.0, 300.0, 600.0, 800.0, 2000.0]
    qs = np.zeros((len(ladder), n))
    vs = np.zeros((len(ladder), n))
    for a, tau in enumerate(ladder):
        to_init(cid, body, idx)
        forces = np.zeros(8)
        forces[J6] = tau
        for k in range(n):
            p.setJointMotorControlArray(body, idx.tolist(), p.TORQUE_CONTROL,
                                        forces=forces.tolist(), physicsClientId=cid)
            p.stepSimulation(physicsClientId=cid)
            q, v = qv(cid, body, idx)
            qs[a, k], vs[a, k] = q[J6], v[J6]
    dq_max = np.max(np.abs(qs - INIT[J6]), axis=1)
    v_max = np.max(np.abs(vs), axis=1)
    dq_end = qs[:, -1] - INIT[J6]
    print('A ladder(N*m):', np.array(ladder))
    print('A max|dq|(rad):', np.round(dq_max, 5))
    print('A max|v|(rad/s):', np.round(v_max, 5))
    print('A dq_end(rad):', np.round(dq_end, 5))
    np.savez(os.path.join(OUT, 'motor_ladder.npz'), t=t, ladder=np.array(ladder),
             q=qs, v=vs, init6=INIT[J6])

    # ---- 实验 B: 位置指令 vs 同子步叠加 2 kN·m 力矩 ----
    qd0 = INIT.copy()
    qd0[J6] += 0.3

    def run_pair(with_tq):
        to_init(cid, body, idx)
        rec = np.zeros(n)
        for k in range(n):
            p.setJointMotorControlArray(body, idx.tolist(), p.POSITION_CONTROL,
                                        targetPositions=qd0.tolist(),
                                        positionGains=[10.0] * 8,
                                        velocityGains=[1.0] * 8,
                                        forces=eff.tolist(), physicsClientId=cid)
            if with_tq:
                forces = np.zeros(8)
                forces[J6] = 2000.0
                p.setJointMotorControlArray(body, idx.tolist(), p.TORQUE_CONTROL,
                                            forces=forces.tolist(), physicsClientId=cid)
            p.stepSimulation(physicsClientId=cid)
            rec[k] = qv(cid, body, idx)[0][J6]
        return rec

    qa = run_pair(False)
    qb = run_pair(True)
    print('B pos-only end:', qa[-1], 'pos+tq end:', qb[-1],
          'bitwise maxdiff:', np.max(np.abs(qb - qa)))
    np.savez(os.path.join(OUT, 'motor_pos_tq.npz'), t=t, q_pos=qa, q_pos_tq=qb,
             target=qd0[J6])

    # ---- 实验 C: 速度马达禁用 + 纯力矩 → 发散 ----
    to_init(cid, body, idx)
    p.setJointMotorControlArray(body, idx.tolist(), p.VELOCITY_CONTROL,
                                targetVelocities=[0.0] * 8, forces=[0.0] * 8,
                                physicsClientId=cid)
    vc = np.zeros(n)
    forces = np.zeros(8)
    forces[J6] = 86.0
    for k in range(n):
        p.setJointMotorControlArray(body, idx.tolist(), p.TORQUE_CONTROL,
                                    forces=forces.tolist(), physicsClientId=cid)
        p.stepSimulation(physicsClientId=cid)
        vc[k] = qv(cid, body, idx)[1][J6]
    print('C vc-off +86N*m v(t)@0.1s:', np.round(vc[::24], 2))
    np.savez(os.path.join(OUT, 'motor_vc_off.npz'), t=t, v=vc)
    p.disconnect(cid)
    print('DONE motor semantics experiments')


if __name__ == '__main__':
    main()
