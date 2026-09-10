"""Q2 报告 §5.2 速度控制实验(数据): 零速下坠基线 + 重力补偿伺服 + 变速跟踪。

与 V2 环境同链路: dt=1ms 物理子步, 20Hz(50ms)决策节拍;
控制对象 = src/v2/control.py 的 SoftLimitVelocity + GravityCompensatedServo(真实实现)。
场景=仅机器人(无台面/球)。
输出: data/q2/vel_droop.npz, vel_hold.npz, vel_track.npz + 指标打印。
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
HZ_STEP = 50                    # 20Hz 决策节拍(子步数)
INIT = np.array([0.389, -0.295, -1.225, 1.092, -0.139, 0.211, -0.877, -0.220])
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']
SPEC_VLIM = np.array([1.0, 2.0, 4.5, 4.5, 7.6, 10.7, 14.5, 14.5])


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
    soft = SoftLimitVelocity(list(zip(lo, hi)), buffer_frac=0.05, enabled=True)
    servo = GravityCompensatedServo(p, body, idx.tolist(), eff.tolist(), enabled=True)
    return cid, body, idx, lo, hi, eff, soft, servo


def to_init(cid, body, idx):
    for i, j in enumerate(idx):
        p.resetJointState(body, int(j), float(INIT[i]), 0.0, physicsClientId=cid)


def qv(cid, body, idx):
    st = p.getJointStates(body, idx.tolist(), physicsClientId=cid)
    return np.array([s[0] for s in st]), np.array([s[1] for s in st])


def loop(cid, body, idx, soft, servo, targets, dur, pure_vc=False):
    """每子步: (纯 vc 基线仅目标 0 指令) / 软限位过滤 + 伺服下发; 20Hz 更新目标。"""
    n = int(dur / DT)
    rec = {'t': np.arange(n) * DT, 'v': np.zeros((n, 8)), 'q': np.zeros((n, 8)),
           'vt': np.zeros((n, 8))}
    for k in range(n):
        vt = targets[k]
        rec['vt'][k] = vt
        q, v = qv(cid, body, idx)
        vt_f = soft.filter(vt, q) if not pure_vc else np.zeros(8)
        if pure_vc:
            p.setJointMotorControlArray(body, idx.tolist(), p.VELOCITY_CONTROL,
                                        targetVelocities=[0.0] * 8,
                                        forces=eff.tolist(), physicsClientId=cid)
        else:
            servo.step_control(q, v, vt_f, cid=cid)
        p.stepSimulation(physicsClientId=cid)
        rec['q'][k], rec['v'][k] = qv(cid, body, idx)
    return rec


def main():
    global eff
    cid, body, idx, lo, hi, eff, soft, servo = setup()

    # ---- (0) 基线位姿核查: URDF home(全零) vs INIT 下纯 vc 零目标下坠 ----
    for tag, q0 in (('home(all-zero)', np.zeros(8)), ('INIT', INIT)):
        for i, j in enumerate(idx):
            p.resetJointState(body, int(j), float(q0[i]), 0.0, physicsClientId=cid)
        rec0 = loop(cid, body, idx, soft, servo,
                    {t: np.zeros(8) for t in range(int(1.0 / DT))}, dur=1.0,
                    pure_vc=True)
        d08 = rec0['q'][int(0.8 / DT)] - q0
        print(f'pure-vc droop @0.8s ({tag}):', np.round(d08, 5))
        print(f'  j4-j7:', np.round(d08[4:8], 5))

    # ---- (1) 零速下坠基线: 纯 VELOCITY_CONTROL 目标 0, 5.0 s (INIT) ----
    # 时长 5 s(2026-09-10 拍板, 原 1.0 s): 蠕变严格线性(t 秒 ≈ t×2.1e-4 rad),
    # 拉长窗口使图 4-3 姿态剪影对比可读; 0.8 s 读数保留供与旧记录对账
    to_init(cid, body, idx)
    rec_d = loop(cid, body, idx, soft, servo, {t: np.zeros(8) for t in range(int(5.0 / DT))},
                 dur=5.0, pure_vc=True)
    droop08 = rec_d['q'][int(0.8 / DT)] - INIT
    print('pure-vc droop @0.8s:', np.round(droop08, 5))
    print('  j4-j7:', np.round(droop08[4:8], 5))
    droop50 = rec_d['q'][-1] - INIT
    print('pure-vc droop @5.0s:', np.round(droop50, 6))
    print('  j4-j7:', np.round(droop50[4:8], 6))
    np.savez(os.path.join(OUT, 'vel_droop.npz'), t=rec_d['t'], q=rec_d['q'], init=INIT,
             jt=np.array(JT_NAMES, dtype=object))

    # ---- (2) 重力补偿伺服 零目标保持 2 s ----
    to_init(cid, body, idx)
    rec_h = loop(cid, body, idx, soft, servo, {t: np.zeros(8) for t in range(int(2.0 / DT))},
                 dur=2.0)
    drift = np.max(np.abs(rec_h['q'] - INIT[None, :]), axis=0)
    print('servo zero-hold 2s max drift:', np.round(drift, 6))
    np.savez(os.path.join(OUT, 'vel_hold.npz'), t=rec_h['t'], q=rec_h['q'],
             v=rec_h['v'], init=INIT)

    # ---- (3) 变速跟踪 (30% 与 70% 档, 起于零速) ----
    def prof(t):
        if t < 0.2:
            return 0.0
        if t < 0.3:
            return 0.7
        if t < 0.4:
            return -0.7
        if t < 0.7:
            return 0.3
        if t < 1.0:
            return -0.3
        return 0.0

    to_init(cid, body, idx)
    dur = 1.4
    targets = {k: prof(k * DT) * SPEC_VLIM for k in range(int(dur / DT))}
    rec_t = loop(cid, body, idx, soft, servo, targets, dur)
    np.savez(os.path.join(OUT, 'vel_track.npz'), t=rec_t['t'], vt=rec_t['vt'],
             v=rec_t['v'], q=rec_t['q'], spec=SPEC_VLIM, init=INIT)
    print('velocity tracking (segment → 稳态误差% of target):')
    segs = [(0.25, 0.30, '0.7x 起跳'), (0.35, 0.39, '−0.7x 反转'),
            (0.55, 0.65, '0.3x 上升'), (0.85, 0.95, '−0.3x 反转')]
    for t0, t1, name in segs:
        m0, m1 = int(t0 / DT), int(t1 / DT)
        v, vt = rec_t['v'][m0:m1], rec_t['vt'][m0:m1]
        err = np.abs(v - vt) / np.maximum(np.abs(vt), 1e-9) * 100.0
        print(f'  {name}: mean|err|={np.mean(err):.3f}% max={np.max(err):.3f}%')
    # 一拍到位(0.3x 档): 段起点后 50ms 的速度 vs 目标
    m = int(0.4 / DT + HZ_STEP)      # 0.4s 段起点+一拍
    v, vt = rec_t['v'][m], rec_t['vt'][m]
    rel = np.abs(v[vt != 0] - vt[vt != 0]) / np.abs(vt[vt != 0]) * 100.0
    print(f'  one-beat arrival @0.3x (50ms): max rel err={np.max(rel):.3f}%')
    print('DONE velocity experiments')


if __name__ == '__main__':
    main()
