"""Q2 报告 §5.2 触限位级联与限位速度整形(软限位)验证(数据留档)。

P1 整形层关: joint5 持续 +1.5 rad/s 撞上限; 记录到达时刻、到达前 1 s 与到达后 2 s
   窗口内 joint7 位置标准差、joint5 峰值位置;
P2 整形层开: 同指令; joint5 峰值应停在缓冲带内缘(hi - 5%行程), joint7 后窗标准差;
P3 高速档: 整形层开, joint5 以 0.8×限速档撞限, 记录缓冲带穿透量与超限量。
输出: data/q2/softlimit_cascade.npz + 裸数组打印。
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
J5, J7 = 5, 7
SPEC_VLIM = np.array([1.0, 2.0, 4.5, 4.5, 7.6, 10.7, 14.5, 14.5])
BUF_FRAC = 0.05


def setup(soft_on):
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
    soft = SoftLimitVelocity(list(zip(lo, hi)), buffer_frac=BUF_FRAC, enabled=soft_on)
    servo = GravityCompensatedServo(p, body, idx.tolist(), eff.tolist(), enabled=True)
    return cid, body, idx, lo, hi, eff, soft, servo


def run_case(soft_on, v_cmd_j5, dur):
    cid, body, idx, lo, hi, eff, soft, servo = setup(soft_on)
    for i, j in enumerate(idx):
        p.resetJointState(body, int(j), float(INIT[i]), 0.0, physicsClientId=cid)
    n = int(dur / DT)
    rec_q = np.zeros((n, 8))
    vt = np.zeros(8)
    vt[J5] = v_cmd_j5
    for k in range(n):
        st = p.getJointStates(body, idx.tolist(), physicsClientId=cid)
        q = np.array([s[0] for s in st])
        v = np.array([s[1] for s in st])
        vt_f = soft.filter(vt, q)
        servo.step_control(q, v, vt_f, cid=cid)
        p.stepSimulation(physicsClientId=cid)
        st = p.getJointStates(body, idx.tolist(), physicsClientId=cid)
        rec_q[k] = [s[0] for s in st]
    p.disconnect(cid)
    return rec_q, float(lo[J5]), float(hi[J5])


def windows(tag, rec_q, edge, t_pre=1.0, t_post=2.0):
    q5 = rec_q[:, J5]
    q7 = rec_q[:, J7]
    reach = np.where(q5 >= edge - 1e-9)[0]
    k_arr = int(reach[0]) if len(reach) else len(q5) // 2
    m0 = max(0, k_arr - int(t_pre / DT))
    m2 = min(len(q5), k_arr + int(t_post / DT))
    std_pre = float(np.std(q7[m0:k_arr])) if k_arr > m0 else 0.0
    std_post = float(np.std(q7[k_arr:m2]))
    print(tag, 't_arrival:', round(k_arr * DT, 3),
          'j5_peak:', round(float(q5.max()), 5),
          'j7_std_pre:', f'{std_pre:.3e}', 'j7_std_post:', round(std_post, 5))
    return k_arr * DT, float(q5.max()), std_pre, std_post


def main():
    hi5_ref = None
    out = {}

    # P1 整形层关: 撞硬限位
    rec1, lo5, hi5 = run_case(soft_on=False, v_cmd_j5=1.5, dur=6.0)
    hi5_ref = hi5
    out['p1'] = windows('P1 soft-off', rec1, edge=hi5)

    # P2 整形层开: 停在缓冲带内缘
    buf = BUF_FRAC * (hi5 - lo5)
    rec2, _, _ = run_case(soft_on=True, v_cmd_j5=1.5, dur=6.0)
    out['p2'] = windows('P2 soft-on ', rec2, edge=hi5 - buf)
    print('P2 j7_std_post:', f"{out['p2'][3]:.3e}", ' j5_peak vs edge:',
          round(out['p2'][1], 5), round(hi5 - buf, 5))

    # P3 高速档穿透: 0.8× 限速档
    v_hi = 0.8 * SPEC_VLIM[J5]
    rec3, _, _ = run_case(soft_on=True, v_cmd_j5=v_hi, dur=2.0)
    q5_pk = float(rec3[:, J5].max())
    print('P3 v_cmd:', round(v_hi, 3), 'j5_peak:', round(q5_pk, 5),
          'penetration_past_edge:', round(q5_pk - (hi5 - buf), 5),
          'past_hard_limit:', round(q5_pk - hi5, 5))
    out['p3'] = (q5_pk, q5_pk - (hi5 - buf), q5_pk - hi5)

    np.savez(os.path.join(OUT, 'softlimit_cascade.npz'),
             q_p1=rec1, q_p2=rec2, q_p3=rec3, lo5=lo5, hi5=hi5, buf=buf,
             metrics_p1=np.array(out['p1']), metrics_p2=np.array(out['p2']),
             metrics_p3=np.array(out['p3']))
    print('DONE softlimit experiments')


if __name__ == '__main__':
    main()
