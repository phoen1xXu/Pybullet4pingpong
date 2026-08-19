# tools/manual_joint_vel.py
"""交互式关节速度调试器: 加载场景(地面+球台+八轴机械臂), 左侧 8 根滑条驱动 8 个关节速度。

与 tools/manual_joint_pose.py(位置控制)相对: 本脚本直接走训练动作链路
spec §6.2 的速度指令语义 —— 滑条是归一化动作 a∈[-1,1], 实际下发
vel_j = a_j × velocity_limit_j(速度上限来自 configs/robot_return.yaml, 单一真相源,
与 env._apply_action 一致)。用于验证速度控制下的跟踪/动态行为/碰撞风险。

- 8 根滑条 = 8 个可动关节, 范围 [-1,+1](归一化动作):
    前两根滑轨平动 y_slide/x_slide, 后六根转臂 joint2..joint7。
- 拖到 +1/−1 → 该关节以满速上限正/反向运动; 拖回 0 → 目标速度 0(刹停)。
- 终端每帧刷新各关节当前(位置, 实时速度) + 掌拍中心世界坐标。
- 关窗或按 ESC/`q` 退出。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/manual_joint_vel.py
"""
import os
import sys
import time

import yaml
import pybullet as p
import pybullet_data

sys.stdout.reconfigure(encoding='utf-8')     # Windows 控制台 UTF-8

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_V2 = os.path.normpath(os.path.join(TOOLS_DIR, '..', 'src', 'v2'))
ASSET_DIR = os.path.join(SRC_V2, 'assets')
TABLE_URDF = os.path.join(ASSET_DIR, 'table', 'pingpong_table5.urdf')
ROBOT_URDF = os.path.join(ASSET_DIR, 'combined_robot_paddle', 'urdf',
                          'combined_robot_paddle.urdf')
ROBOT_CFG = os.path.join(SRC_V2, 'configs', 'robot_return.yaml')

JOINT_FIXED = 4
EXPECTED_JOINTS = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3',
                   'joint4', 'joint5', 'joint6', 'joint7']


def velocity_limits():
    with open(ROBOT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    limits = cfg['velocity_limits']
    assert len(limits) == 8, f'velocity_limits 须为 8 维: {limits}'
    return limits


def movable_joints(cid, rid):
    """可动关节(跳过 fixed)按 URDF 顺次, 校验与 robot_return.yaml 一致。"""
    out = []
    for i in range(p.getNumJoints(rid, physicsClientId=cid)):
        info = p.getJointInfo(rid, i, physicsClientId=cid)
        if info[2] == JOINT_FIXED:
            continue
        out.append(dict(idx=i, pos=len(out), name=info[1].decode(),
                        revolute=info[2] != 1, force=info[10]))
    names = [j['name'] for j in out]
    assert names == EXPECTED_JOINTS, f'可动关节顺次与配置不符: {names}'
    return out


def paddle_link(cid, rid):
    """拍心(红色胶皮)链接, 缺失时回退到夹持面 ee_link。"""
    for i in range(p.getNumJoints(rid, physicsClientId=cid)):
        name = p.getJointInfo(rid, i, physicsClientId=cid)[12].decode().lower()
        if 'rubber' in name or name == 'ee_link':
            return i
    raise RuntimeError('未找到拍心链接')


def loop(cid, rid, joints, limits, paddle):
    sliders = []
    for j in joints:
        lim = limits[j['pos']]
        unit = 'm/s' if not j['revolute'] else 'rad/s'
        sliders.append(p.addUserDebugParameter(
            f'{j["name"]} a∈[-1,1] (×{lim:g} {unit})', -1.0, 1.0, 0.0,
            physicsClientId=cid))
    idx = [j['idx'] for j in joints]
    force = [j['force'] for j in joints]

    p.setRealTimeSimulation(1, physicsClientId=cid)
    try:
        while p.isConnected(cid):
            a = [p.readUserDebugParameter(s, physicsClientId=cid) for s in sliders]
            vel = [x * l for x, l in zip(a, limits)]
            p.setJointMotorControlArray(rid, idx, p.VELOCITY_CONTROL,
                                        targetVelocities=vel, forces=force,
                                        physicsClientId=cid)
            state = p.getJointStates(rid, idx, physicsClientId=cid)
            cur = [s[0] for s in state]          # 位置
            spd = [s[1] for s in state]          # 实时速度
            pos, _ = p.getLinkState(rid, paddle, physicsClientId=cid)[:2]
            line = '  '.join(f'{j["name"]}={p0:+.3f}′{v:+.2f}'
                             for j, p0, v in zip(joints, cur, spd))
            print(f'\r{line}   |   paddle=(x={pos[0]:+.3f}, y={pos[1]:+.3f}, '
                  f'z={pos[2]:+.3f})   ', end='', flush=True)
            keys = p.getKeyboardEvents(physicsClientId=cid)
            if 27 in keys or ord('q') in keys:       # ESC 或 q 退出
                break
            time.sleep(1 / 60.0)                     # GUI 轮询节流, 避免空转
    finally:
        p.setRealTimeSimulation(0, physicsClientId=cid)
    print()


def main():
    cid = p.connect(p.GUI)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, -9.81, physicsClientId=cid)
        p.setTimeStep(1 / 240.0, physicsClientId=cid)
        p.loadURDF('plane.urdf', physicsClientId=cid)
        p.loadURDF(TABLE_URDF, basePosition=[0, 0, 0], useFixedBase=True, physicsClientId=cid)
        rid = p.loadURDF(ROBOT_URDF, basePosition=[0, -2.5, 0], useFixedBase=True,
                         physicsClientId=cid)
        joints = movable_joints(cid, rid)
        limits = velocity_limits()
        paddle = paddle_link(cid, rid)
        for j in joints:
            p.resetJointState(rid, j['idx'], 0.0, physicsClientId=cid)
        p.resetDebugVisualizerCamera(cameraDistance=7.0, cameraYaw=60, cameraPitch=-35,
                                     cameraTargetPosition=[0, -1.5, 1.0],
                                     physicsClientId=cid)
        print(f'加载 {len(joints)} 个可动关节, 速度上限: '
              + ', '.join(f'{j["name"]}={limits[i]:g}' for i, j in enumerate(joints)))
        loop(cid, rid, joints, limits, paddle)
    finally:
        p.disconnect(cid)


if __name__ == '__main__':
    main()