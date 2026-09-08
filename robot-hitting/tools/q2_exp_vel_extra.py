"""Q2 报告 §5.2 补充留档: 未驱动态自由下坠对照 + 多轴同时驱动漂移。

E4 自由下坠: 速度马达禁用(force=0)、无任何力矩, 自 INIT 0.8 s, 记录 8 关节位移
   (对照纯速度马达零目标的蠕变量级);
E5 多轴漂移: 重力补偿伺服 + 限位速度整形层开启, 轴组合 {单/双/三/四轴} ×
   速度档 {0.6×, 0.2×}, 各组 0.5 s 匀速指令, 记录终点相对漂移
   |Δq - v·t| / |v·t| 与速度稳态相对误差(末 0.2 s 均值)。
输出: data/q2/vel_freefall.npz, vel_multiaxis.npz + 裸数组打印。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pybullet as p
from src.v2.control import SoftLimitVelocity, GravityCompensatedServo

URDF = os.path.join(ROOT, 'src/v2/assets/combined_robot_paddle/urdf/combined_robot_paddle.urdf')
OUT = os.path.join(ROOT, 'data', 'q2')
os.makedirs(OUT, exist_ok=True)
DT = 1.0 / 1000.0
INIT = np.array([0.389, -0.295, -1.225, 1.092, -0.139, 0.211, -0.877, -0.220])
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']
SPEC_VLIM = np.array([1.0, 2.0, 4.5, 4.5, 7.6, 10.7, 14.5, 14.5])
# 各驱动轴选取朝行程余量一侧的方向(0.6× 档 0.5 s 不触限位/缓冲带)
SIGN = {2: +1.0, 3: -1.0, 5: +1.0, 7: -1.0}
COMBOS = [(3,), (3, 5), (3, 5, 7), (2, 3, 5, 7)]
LEVELS = [0.6, 0.2]
DUR_E5 = 0.5


def setup():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    body = p.loadURDF(URDF, basePosition=[0, -2.5, 0], useFixedBase=True,
                      physicsClientId=cid)
    names = {p.getJointInfo(body, i, physicsClientId=cid)[1].decode(): i
             for i in range(p.getNumJoints(body, physicsClientId=cid))}
    idx = np.array([names[n] for n in JT_NAMES])
    lo = np.array([p.getJointInfo(body, i, physicsClientId=cid)[8] for i in idx])
    hi = np.array([p.getJointInfo(body, i, physicsClientId=cid)[9] for i in idx])
    eff = np.array([p.getJointInfo(body, i, physicsClientId=cid)[10] for i in idx],
                   dtype=float)
    return cid, body, idx, lo, hi, eff


def to_init(cid, body, idx):
    for i, j in enumerate(idx):
        p.resetJointState(body, int(j), float(INIT[i]), 0.0, physicsClientId=cid)


def qv(cid, body, idx):
    st = p.getJointStates(body, idx.tolist(), physicsClientId=cid)
    return np.array([s[0] for s in st]), np.array([s[1] for s in st])


def main():
    cid, body, idx, lo, hi, eff = setup()

    # ---- E4 未驱动态自由下坠 ----
    to_init(cid, body, idx)
    p.setJointMotorControlArray(body, idx.tolist(), p.VELOCITY_CONTROL,
                                targetVelocities=[0.0] * 8, forces=[0.0] * 8,
                                physicsClientId=cid)
    n = int(0.8 / DT)
    rec = np.zeros((n, 8))
    for k in range(n):
        p.stepSimulation(physicsClientId=cid)
        rec[k], _ = qv(cid, body, idx)
    fall = rec[-1] - INIT
    print('E4 free-fall 0.8s dq:', np.round(fall, 5))
    print('E4 j4-j7:', np.round(fall[4:8], 5))
    np.savez(os.path.join(OUT, 'vel_freefall.npz'),
             t=np.arange(n) * DT, q=rec, init=INIT)

    # ---- E5 多轴同时驱动漂移 ----
    soft = SoftLimitVelocity(list(zip(lo, hi)), buffer_frac=0.05, enabled=True)
    servo = GravityCompensatedServo(p, body, idx.tolist(), eff.tolist(), enabled=True)
    rows = []
    series = []
    for combo in COMBOS:
        for lv in LEVELS:
            vt = np.zeros(8)
            for ax in combo:
                vt[ax] = SIGN[ax] * lv * SPEC_VLIM[ax]
            to_init(cid, body, idx)
            n5 = int(DUR_E5 / DT)
            rq = np.zeros((n5, 8))
            rv = np.zeros((n5, 8))
            for k in range(n5):
                q, v = qv(cid, body, idx)
                vt_f = soft.filter(vt, q)
                servo.step_control(q, v, vt_f, cid=cid)
                p.stepSimulation(physicsClientId=cid)
                rq[k], rv[k] = qv(cid, body, idx)
            drift = []
            verr = []
            for ax in combo:
                want = vt[ax] * DUR_E5
                got = rq[-1, ax] - INIT[ax]
                drift.append(abs(got - want) / abs(want) * 100.0)
                m0 = int((DUR_E5 - 0.2) / DT)
                verr.append(float(np.mean(np.abs(rv[m0:, ax] - vt[ax]))
                                  / abs(vt[ax]) * 100.0))
            rows.append((str(combo), lv, drift, verr))
            series.append(rq)
            print('E5', combo, lv, 'rel_drift%:', np.round(drift, 5),
                  'vel_err%:', np.round(verr, 5))
    p.disconnect(cid)
    np.savez(os.path.join(OUT, 'vel_multiaxis.npz'),
             rows=np.array(rows, dtype=object),
             series=np.array(series, dtype=object), init=INIT)
    print('DONE vel-extra experiments')


if __name__ == '__main__':
    main()
