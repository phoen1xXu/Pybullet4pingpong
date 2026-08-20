# tools/joint_velocity_gui.py — 八轴速度条 GUI + 实时碰撞检测
"""与 tools/manual_joint_pose.py 相对的**速度**控制版: 8 根滑条下发 8 关节
VELOCITY_CONTROL(与训练动作链路一致), 实时做碰撞检测并在碰撞时打印文本。

- 8 根滑条 = 8 关节速度指令, 范围 [−1, +1] × 关节限速(configs/robot_return.yaml),
  与训练 action 缩放同口径(spec §6.2: vel_j = slider_j × vel_limit_j)。
- 默认滑条居中(0) = 关节静止; 拖动即下发速度。
- 碰撞检测(与 env._robot_collision 同口径):
    * robot-robot 自碰撞: 手动几何最近点(getClosestPoints, URDF flag 回退后
      getContactPoints(robot,robot) 恒空), 非相邻、非 j3/j4(child link 6/7)
      的 link 对最近距离 < 0; 复位快照"既有重叠对"容忍, 只判新出现的。
    * robot-table 碰撞: 机器人与台面接触。
  自碰撞(上升沿)打印一行文本到终端, 并在**两体最近点连线中点**贴红字标注
  (含 link 名与穿透深度, 每帧跟随刷新); 接近但未接触(1cm 内)贴黄字。
- 拍面标注: 黑色橡胶拍面盘心黄十字 + **黑面朝外方向**绿箭线(0.18m, 每帧跟随刷新;
  黑面朝外 = 局部 -z, 标定姿态下指向 +y 台侧/来球方向)。
- 终端运行时单行 \r 刷新当前关节速度 + 拍面高度/朝向比对(奖励探针=黑胶盘心:
  拍z 低于限 0.885 或法向 n_y 低于锥面 cone_cos 均标注 '-1/步'/'朝向罚');
  碰撞发生时插入一行明确文本(非 \r 覆盖)。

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
PROX_M = 0.01                                # "接近"标注阈值: 最近距离 < 1cm 且未接触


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

        # 拍面标注: 黑胶(背面)盘心 + 朝外法向(红面=击球面为反方向)
        black_rubber = next(i for i, n in link_names.items() if 'black_rubber' in n)
        paddle_slots = [-1] * 6             # [中心十字×3, 法向线, 箭头两翼×2]

        print('[gui] 8 根滑条=关节速度([-1,+1]×lim, 居中0=停); 拖动即驱动; 关窗口/ESC/q 退出', flush=True)
        print('[gui] 检测: 自碰撞(手动几何最近点, 新出现对) / 机械臂-台面接触; 碰撞点旁贴红字, 1cm 内接近贴黄字', flush=True)
        prev_collide = False
        pool_lines, pool_texts = [], []          # 可视化槽位池(配合 replaceItemUniqueId)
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

                # ---- 自碰撞/台面检测(与 env._robot_collision 同口径) ----
                # URDF_USE_SELF_COLLISION 回退后 getContactPoints(robot,robot) 恒空,
                # 故用手动几何: env._self_overlap_detail() 返回 (links, 距离, 两体最近点)
                # (已过滤相邻/排除 link), 再减去复位快照 = "新出现" 的自碰撞对。
                detail = env._self_overlap_detail()
                new_detail = [(a, b, d, pa, pb) for a, b, d, pa, pb in detail
                              if frozenset((a, b)) not in env._resting_pairs]
                rt_pts = p.getContactPoints(env.robot_id, env.table_id, physicsClientId=cid)
                collided = bool(new_detail) or bool(rt_pts)

                # ---- 可视化: 碰撞点旁贴字/连线(槽位池 + replace, 每帧跟帧更新) ----
                # 文字位置 = 两体最近点中点向**相机方向**外推 7cm: 中点常埋在互相
                # 穿透的臂体内部, 直接贴字会被自身 mesh 深度遮挡看不见。
                # 相机元数据索引(本 pybullet 构建实测): cam[4]=机位, [8]=yaw,
                # [9]=pitch, [10]=distance(DIRECT 模式下无效, 本 GUI 才用)。
                focus = None                       # 首个碰撞中点(上升沿时让相机对准)
                cam = p.getDebugVisualizerCamera(physicsClientId=cid)
                cam_pos = cam[4]
                entries = []                       # (text, pos, color, size, pa, pb, width)
                for a, b, d, pa, pb in new_detail:
                    an = link_names.get(a, str(a)); bn = link_names.get(b, str(b))
                    mid = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2)
                    eye = np.asarray(mid) - np.asarray(cam_pos)
                    eye = eye / np.linalg.norm(eye) if np.linalg.norm(eye) > 1e-9 \
                        else np.array([0.0, 0.0, 1.0])
                    label_pos = tuple(float(m + e * 0.07) for m, e in zip(mid, eye))
                    entries.append((f'自碰 {an}↔{bn} d={d:+.3f}', label_pos, [1, 0, 0],
                                    1.5, pa, pb, 4.0))
                    if focus is None:
                        focus = mid
                if not new_detail:                     # 有碰撞时略过接近标注, 避免遮挡
                    prox = p.getClosestPoints(env.robot_id, env.robot_id, PROX_M,
                                              physicsClientId=cid)
                    seen = set()
                    for c in prox:
                        a, b, d = c[3], c[4], c[8]
                        if a == b or d < env._SELF_PEN_TOL:
                            continue
                        pair = frozenset((a, b))
                        if (a in env._MANUAL_EXCLUDE_LINKS or b in env._MANUAL_EXCLUDE_LINKS
                                or pair in env._adjacent or pair in seen):
                            continue
                        seen.add(pair)
                        an = link_names.get(a, str(a)); bn = link_names.get(b, str(b))
                        pa, pb = c[5], c[6]
                        mid = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2)
                        eye = np.asarray(mid) - np.asarray(cam_pos)
                        eye = eye / np.linalg.norm(eye) if np.linalg.norm(eye) > 1e-9 \
                            else np.array([0.0, 0.0, 1.0])
                        label_pos = tuple(float(m + e * 0.05) for m, e in zip(mid, eye))
                        entries.append((f'接近 {an}↔{bn} d={d:+.3f}', label_pos,
                                        [1, 0.9, 0], 1.2, pa, pb, 2.0))
                while len(pool_lines) < len(entries):
                    pool_lines.append(-1); pool_texts.append(-1)
                for k, (text, pos, color, size, pa, pb, width) in enumerate(entries):
                    pool_lines[k] = p.addUserDebugLine(
                        pa, pb, color, lineWidth=width, physicsClientId=cid,
                        replaceItemUniqueId=pool_lines[k])
                    pool_texts[k] = p.addUserDebugText(
                        text, pos, color, textSize=size, physicsClientId=cid,
                        replaceItemUniqueId=pool_texts[k])
                for uid in pool_lines[len(entries):]:
                    p.removeUserDebugItem(uid, physicsClientId=cid)
                for uid in pool_texts[len(entries):]:
                    p.removeUserDebugItem(uid, physicsClientId=cid)
                del pool_lines[len(entries):]
                del pool_texts[len(entries):]

                # ---- 拍面标注: 黑胶盘心黄十字 + 朝外法向绿箭线(每帧跟随刷新) ----
                center, orn = p.getLinkState(env.robot_id, black_rubber,
                                             physicsClientId=cid)[0], \
                              p.getLinkState(env.robot_id, black_rubber,
                                             physicsClientId=cid)[1]
                R = np.array(p.getMatrixFromQuaternion(orn, physicsClientId=cid)).reshape(3, 3)
                nrm = R @ np.array([0.0, 0.0, -1.0])  # 黑胶盘面朝外=-局部z(实测 +y 朝台侧; +z 是红面)
                L = 0.18
                for k, ax in enumerate(np.eye(3)):
                    paddle_slots[k] = p.addUserDebugLine(
                        tuple(float(c - 0.02 * a) for c, a in zip(center, ax)),
                        tuple(float(c + 0.02 * a) for c, a in zip(center, ax)),
                        [1, 0.9, 0], lineWidth=2, physicsClientId=cid,
                        replaceItemUniqueId=paddle_slots[k])
                tip = tuple(float(c + L * n) for c, n in zip(center, nrm))
                paddle_slots[3] = p.addUserDebugLine(
                    tuple(center), tip, [0, 1, 0], lineWidth=3, physicsClientId=cid,
                    replaceItemUniqueId=paddle_slots[3])
                up = np.array([0.0, 0.0, 1.0]) if abs(nrm[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
                perp = np.cross(nrm, up)
                perp = perp / np.linalg.norm(perp)
                for k, sgn in ((4, -1.0), (5, 1.0)):
                    wing = tuple(float(c + L * n + sgn * 0.02 * q)
                                 for c, n, q in zip(center, nrm, perp))
                    center_line = tuple(float(c + L * n) for c, n in zip(center, nrm))
                    paddle_slots[k] = p.addUserDebugLine(
                        center_line, wing, [0, 1, 0], lineWidth=2, physicsClientId=cid,
                        replaceItemUniqueId=paddle_slots[k])

                # 上升沿打印 + 相机对准首个碰撞点(一次, 不打扰后续视角)
                if collided and not prev_collide:
                    tags = []
                    for a, b, d, _pa, _pb in new_detail:
                        an = link_names.get(a, str(a)); bn = link_names.get(b, str(b))
                        tags.append(f'自碰撞[{an}<->{bn} d={d:+.3f}]')
                    if rt_pts:
                        tags.append(f'撞台面({len(rt_pts)}点)')
                    print(f'\n[碰撞] {"; ".join(tags)}', flush=True)
                    if focus is not None:
                        cam = p.getDebugVisualizerCamera(physicsClientId=cid)
                        p.resetDebugVisualizerCamera(1.0, cam[8], cam[9], focus,
                                                     physicsClientId=cid)
                elif not collided and prev_collide:
                    print('[碰撞] 解除', flush=True)
                prev_collide = collided

                # 终端单行刷新: 当前关节速度数组 + 拍面高度比对(用户偏好: 裸数值数组)
                cur = np.array([p.getJointState(env.robot_id, j, physicsClientId=cid)[1]
                                for j in idx], dtype=float)
                ls = p.getLinkState(env.robot_id, env._paddle_link_idx,
                                    physicsClientId=cid)
                pz = ls[0][2]
                R = np.array(p.getMatrixFromQuaternion(ls[1], physicsClientId=cid)).reshape(3, 3)
                ny = float(-R[1, 2])                     # 黑胶朝外法向 y 分量(局部 -z)
                lim = env.reward_mgr.paddle_height_z
                cons = env.reward_mgr.cone_cos
                flag = (' <- -1/步' if pz < lim
                        else (' <- 朝向罚' if ny < cons else ''))
                print(f'\rvel=[' + ', '.join(f'{v:+.3f}' for v in cur)
                      + f'] | 拍z={pz:.3f} 限={lim:.3f} n_y={ny:.3f} 锥>={cons:.3f}{flag}',
                      end='', flush=True)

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
