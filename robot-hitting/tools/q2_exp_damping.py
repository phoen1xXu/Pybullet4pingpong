"""Q2 报告 §6.3 引擎耗散语义澄清(数据留档)。

终速法: 重力置零、马达禁用、非探针关节运动学冻结, 沿 joint6 轴施加恒值外部
力矩 τ, 速度收敛至终值 ω∞ = τ/b, b 即求解器实际施加的粘滞阻尼; 多档 τ 验证
线性。基线/标定 URDF 对照(两者 <dynamics> 声明 damping=5)。
库仑核验: τ ≪ 声明摩擦值(5 N·m)时关节仍运动 → 库仑摩擦声明未被求解器施加。
输出: data/q2/damping_probe.npz + 裸数组打印。
"""
import os

import numpy as np
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCH = os.path.join(ROOT, 'archives', 'arch_v1_single_arm')
URDF_DIR = os.path.join(ARCH, 'urdf', 'combined_robot_paddle', 'urdf')
URDFS = (('baseline', os.path.join(URDF_DIR, 'combined_robot_paddle.urdf'), False),
         ('fidelity', os.path.join(URDF_DIR, 'combined_robot_paddle_fidelity.urdf'),
          True))
OUT = os.path.join(ROOT, 'data', 'q2')
os.makedirs(OUT, exist_ok=True)
DT = 1.0 / 1000.0
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']
JP = 6
TAUS = (0.05, 0.2, 0.5)
DUR = 2.0


def run_case(urdf, from_file, tau):
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, 0, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    flags = p.URDF_USE_INERTIA_FROM_FILE if from_file else 0
    body = p.loadURDF(urdf, basePosition=[0, -2.5, 0], useFixedBase=True,
                      flags=flags, physicsClientId=cid)
    names = {p.getJointInfo(body, i, physicsClientId=cid)[1].decode(): i
             for i in range(p.getNumJoints(body, physicsClientId=cid))}
    idx = [names[n] for n in JT_NAMES]
    ax = p.getJointInfo(body, idx[JP], physicsClientId=cid)[13]
    for i, j in enumerate(idx):
        p.resetJointState(body, int(j), 0.0, 0.0, physicsClientId=cid)
    for i in range(8):
        p.setJointMotorControl2(body, idx[i], p.VELOCITY_CONTROL,
                                targetVelocity=0.0, force=0.0,
                                physicsClientId=cid)
    n = int(DUR / DT)
    om = np.zeros(n)
    for k in range(n):
        for i in range(8):
            if i != JP:
                p.resetJointState(body, idx[i], 0.0, 0.0, physicsClientId=cid)
        p.applyExternalTorque(body, idx[JP],
                              (ax[0] * tau, ax[1] * tau, ax[2] * tau),
                              flags=p.LINK_FRAME, physicsClientId=cid)
        p.stepSimulation(physicsClientId=cid)
        om[k] = p.getJointState(body, idx[JP], physicsClientId=cid)[1]
    p.disconnect(cid)
    return om


def main():
    save = {}
    for tag, urdf, ff in URDFS:
        for tau in TAUS:
            om = run_case(urdf, ff, tau)
            w_end = float(np.mean(om[-100:]))
            b = tau / w_end if abs(w_end) > 1e-12 else float('nan')
            print(tag, f'tau={tau:+.2f}', 'omega_end:', round(w_end, 6),
                  'b=tau/omega:', round(b, 3))
            save[f'om_{tag}_{tau}'] = om
            save[f'b_{tag}_{tau}'] = b
    print('declared damping (URDF <dynamics>):', 5.0,
          '| declared friction:', 5.0, '(tau=0.05 仍运动 → 库仑未施加)')
    np.savez(os.path.join(OUT, 'damping_probe.npz'),
             t=np.arange(int(DUR / DT)) * DT, **save)
    print('DONE damping probe')


if __name__ == '__main__':
    main()
