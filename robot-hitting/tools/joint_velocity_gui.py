# tools/joint_velocity_gui.py — 八轴速度条 GUI + 实时碰撞检测
"""与 tools/manual_joint_pose.py 相对的**速度**控制版: 8 根滑条下发 8 关节
VELOCITY_CONTROL(与训练动作链路一致), 实时做碰撞检测并在碰撞时打印文本。

- 8 根滑条 = 8 关节速度指令, 范围 [−1, +1] × 关节限速(configs/robot_return.yaml),
  与训练 action 缩放同口径(spec §6.2: vel_j = slider_j × vel_limit_j)。
- 默认滑条居中(0) = 关节静止; 拖动即下发速度。
- 碰撞检测(与 env._robot_collision 同口径):
    * robot-robot 自碰撞: 非相邻 link 对接触(相邻=URDF 父子铰接, 过滤)。
    * robot-table 碰撞: 机器人与台面接触。
  检测到碰撞(上升沿)即打印一行文本到终端, 并点亮/标注哪个 link 对。
- 终端运行时单行 \r 刷新当前关节速度; 碰撞发生时插入一行明确文本(非 \r 覆盖)。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/joint_velocity_gui.py
关闭窗口/ESC/q 退出。
"""
import os
import sys
import time

import numpy as np
import pybullet as p
import pybullet_data

sys.stdout.reconfigure(encoding='utf-8')     # Windows 控制台 UTF-8

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.v2.env import GoogleV1Env           # noqa: E402  (复用场景加载/关节索引/限速)

N_JOINTS = 8
SLIDER_HALF = 1.0                            # 滑条物理单位 = 动作归一化 ±1
FORCE = 1e4


def main():
    env = GoogleV1Env(render=True, with_robot=True, latency=False, randomize=False)
    p = env.pb
    cid = env.cid
    try:
        idx = env._joint_idx
        lim = env._vel_limits
        # link 索引 → link 名(getContactPoints 的 c[3]/c[4] 是 link 索引)
        link_names = {i: env.pb.getJointInfo(env.robot_id, i, physicsClientId=cid)[12].decode()
                      for i in range(env.pb.getNumJoints(env.robot_id, cid))}

        # 8 根滑条: 速度指令(与训练同序: y/x 滑轨 + joint2..7)
        slider_names = ('y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
                        'joint5', 'joint6', 'joint7')
        sliders = []
        for j in range(N_JOINTS):
            sliders.append(p.addUserDebugParameter(
                f'{slider_names[j]} vel', -SLIDER_HALF, SLIDER_HALF, 0.0, physicsClientId=cid))

        # 初始位姿(与训练一致) + 清电机
        env.reset(seed=0)
        p.setJointMotorControlArray(env.robot_id, idx, p.VELOCITY_CONTROL,
                                    targetVelocities=[0.0] * N_JOINTS,
                                    forces=[FORCE] * N_JOINTS, physicsClientId=cid)

        print('[gui] 8 根滑条=关节速度([-1,+1]×lim, 居中0=停); 拖动即驱动; 关窗口/ESC/q 退出', flush=True)
        print('[gui] 检测: 自碰撞(非相邻link对) / 机械臂-台面碰撞, 触发时打印一行', flush=True)
        prev_collide = False
        collide_uid = -1
        collide_text_uid = -1
        p.setRealTimeSimulation(1, physicsClientId=cid)
        try:
            while p.isConnected(cid):
                target = np.array([p.readUserDebugParameter(s, physicsClientId=cid)
                                   for s in sliders], dtype=float)
                cmd = np.clip(target, -SLIDER_HALF, SLIDER_HALF) * lim
                # 走 env 受控下发(与训练同链路): _send_action_now 应用软限位速度过滤
                # (推向物理限位时该轴置零, 避免撞硬限位经串联臂耦合放大成末端扭动)
                # + 用训练一致的马达力 _joint_force。直接 setJointMotorControlArray 会
                # 绕过软限位 → 拉满后持续推硬限位, 其他关节被反作用力扭动。
                env._send_action_now(cmd)

                # ---- 碰撞检测(与 env._robot_collision 同口径) ----
                rr_pairs, rt = [], []
                for c in p.getContactPoints(env.robot_id, env.robot_id, physicsClientId=cid):
                    if frozenset((c[3], c[4])) not in env._adjacent:
                        rr_pairs.append((c[3], c[4]))
                rt_pts = p.getContactPoints(env.robot_id, env.table_id, physicsClientId=cid)
                collided = bool(rr_pairs) or bool(rt_pts)

                # 上升沿打印
                if collided and not prev_collide:
                    tags = []
                    for a, b in rr_pairs:
                        an = link_names.get(a, str(a)); bn = link_names.get(b, str(b))
                        tags.append(f'自碰撞[{an}<->{bn}]')
                    if rt_pts:
                        tags.append(f'撞台面({len(rt_pts)}点)')
                    print(f'\n[碰撞] {"; ".join(tags)}  关节速度={np.round(cmd,3)}', flush=True)
                    # 可视化: 高亮两个自碰撞 link 的当前位置
                    if rr_pairs:
                        a, b = rr_pairs[0]
                        pa = p.getLinkState(env.robot_id, a, physicsClientId=cid)[0]
                        pb = p.getLinkState(env.robot_id, b, physicsClientId=cid)[0]
                        collide_uid = p.addUserDebugLine(pa, pb, [1.0, 0, 0], lineWidth=5.0,
                                                         physicsClientId=cid,
                                                         replaceItemUniqueId=collide_uid)
                        collide_text_uid = p.addUserDebugText('COLLIDE', pa, [1, 0, 0],
                                                              textSize=1.5, physicsClientId=cid,
                                                              replaceItemUniqueId=collide_text_uid)
                elif not collided and prev_collide:
                    print('[碰撞] 解除', flush=True)
                    p.removeUserDebugItem(collide_uid, physicsClientId=cid)
                    p.removeUserDebugItem(collide_text_uid, physicsClientId=cid)
                    collide_uid = -1
                    collide_text_uid = -1
                prev_collide = collided

                # 终端单行刷新: 当前关节速度数组(用户偏好: 裸数值数组)
                cur = np.array([p.getJointState(env.robot_id, j, physicsClientId=cid)[1]
                                for j in idx], dtype=float)
                print('\rvel=[' + ', '.join(f'{v:+.3f}' for v in cur) + ']', end='', flush=True)

                keys = p.getKeyboardEvents(physicsClientId=cid)
                if 27 in keys or 113 in keys or 81 in keys:      # ESC / q / Q 退出
                    break
                time.sleep(1 / 60.0)
        finally:
            p.setRealTimeSimulation(0, physicsClientId=cid)
        print()
    finally:
        env.close()


if __name__ == '__main__':
    main()
