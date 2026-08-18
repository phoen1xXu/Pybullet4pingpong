import numpy as np
import pybullet as p
from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay

env = HittingEnvV4SelfPlay()
env.reset()

ctrl = env._get_controller('A')
idx  = ctrl.controllable_joint_indices
n    = len(idx)
ready = np.array(env.READY_POSE[:n])

# 模拟一个"挥拍甩出去之后"的极端姿态
q_post = np.array([0.6, -0.9, 1.2, -0.8, 0.7, 1.1, -0.5, 0.3])[:n]
for k, j in enumerate(idx):
    p.resetJointState(ctrl.robot_id, j, q_post[k], 0.0,
                      physicsClientId=env.physics_client_id)

print(f"起始残差 = {np.max(np.abs(q_post - ready)):.3f} rad\n")

hit = None
for s in range(1, 721):                     # 最多 3 秒
    env._hold_ready('A')
    p.stepSimulation(env.physics_client_id)
    q, _ = ctrl.get_joint_states()
    err = np.max(np.abs(np.array(q[:n]) - ready))
    if s % 24 == 0:
        print(f"  t={s/240:5.2f}s   max|err| = {err:.4f} rad")
    if err < 0.05 and hit is None:
        hit = s
        print(f"\n>>> 回位耗时 {s/240:.3f}s ({s} steps)")
        break

if hit is None:
    print(f"\n>>> 3 秒内未收敛！最终残差 {err:.4f} rad —— 补丁 2 不成立，见下文")
env.close()
