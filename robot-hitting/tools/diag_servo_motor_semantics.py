# 决定性实验: TORQUE_CONTROL 是否停掉 VELOCITY 马达?
import sys, os
import numpy as np
sys.path.insert(0, os.getcwd())
from src.v2.env import GoogleV1Env
import pybullet as P

env = GoogleV1Env(render=False, with_robot=True, latency=False, randomize=False)
cid = env.cid
idx = env._joint_idx
force = np.asarray(env._joint_force, dtype=float)
jid = idx[6]

def fresh():
    env.reset(seed=0)
    q0 = P.getJointState(env.robot_id, jid, physicsClientId=cid)[0]
    return q0

def read():
    return (P.getJointState(env.robot_id, jid, physicsClientId=cid)[0],
            P.getJointState(env.robot_id, jid, physicsClientId=cid)[1])

def step(t_sim=200):
    for _ in range(t_sim):
        P.stepSimulation(physicsClientId=cid)

def vc_target_all(v_all, f=1e4):
    P.setJointMotorControlArray(env.robot_id, idx, P.VELOCITY_CONTROL,
                                targetVelocities=v_all.tolist(), forces=[f]*8,
                                physicsClientId=cid)

def torque(taulist):
    P.setJointMotorControlArray(env.robot_id, idx, P.TORQUE_CONTROL,
                                forces=taulist, physicsClientId=cid)

vt = 3.0
print('=== T1: arm[vc t=0 F=1e4] → 纯 torque+hold 200子步 ===')
q0 = fresh()
vc_target_all(np.zeros(8))
step(5)                      # 马达稳定
for _ in range(200):
    q = np.array([P.getJointState(env.robot_id, i, physicsClientId=cid)[0] for i in idx])
    v = np.array([P.getJointState(env.robot_id, i, physicsClientId=cid)[1] for i in idx])
    hold = P.calculateInverseDynamics(env.robot_id, q.tolist(), v.tolist(), [0.0]*8,
                                      physicsClientId=cid)
    torque(np.clip(np.array(hold)+40*(np.array([0.]*7+[vt])-v), -force, force).tolist())
    P.stepSimulation(physicsClientId=cid)
q1, v1 = read()
print(f'  dq={q1-q0:+.4f} v={v1:+.3f}   (若≈0/0 → 马达未停, 扭矩被叠加在钉住的目标0上)')

print('=== T2: arm[vc t=0 F=1e4] → 每子步更新 vc 目标 j6=3 (无 torque) ===')
q0 = fresh()
vc_target_all(np.zeros(8))
step(5)
for _ in range(200):
    t = np.zeros(8); t[6] = vt
    P.setJointMotorControlArray(env.robot_id, idx, P.VELOCITY_CONTROL,
                                targetVelocities=t.tolist(), forces=[1e4]*8,
                                physicsClientId=cid)
    P.stepSimulation(physicsClientId=cid)
q1, v1 = read()
print(f'  dq={q1-q0:+.4f} v={v1:+.3f}   (马达单独驱动对照)')

print('=== T3: arm[vc t=0 F=1e4] → 每子步 vc j6=3 + hold torque 叠加 ===')
q0 = fresh()
vc_target_all(np.zeros(8))
step(5)
for _ in range(200):
    t = np.zeros(8); t[6] = vt
    P.setJointMotorControlArray(env.robot_id, idx, P.VELOCITY_CONTROL,
                                targetVelocities=t.tolist(), forces=[1e4]*8,
                                physicsClientId=cid)
    q = np.array([P.getJointState(env.robot_id, i, physicsClientId=cid)[0] for i in idx])
    v = np.array([P.getJointState(env.robot_id, i, physicsClientId=cid)[1] for i in idx])
    hold = P.calculateInverseDynamics(env.robot_id, q.tolist(), v.tolist(), [0.0]*8,
                                      physicsClientId=cid)
    torque(np.clip(np.array(hold), -force, force).tolist())
    P.stepSimulation(physicsClientId=cid)
q1, v1 = read()
print(f'  dq={q1-q0:+.4f} v={v1:+.3f}   (vc跟踪 + 重力补偿叠加)')
env.close()