# tools/manual_joint_pose.py
"""交互式关节位姿调试器: 加载场景(地面+球台+八轴机械臂), 左侧 8 根滑条拖动 8 个关节。

背景: 冷启动探路要人工检查拍头几何可达域 / 拍面朝向 / 自碰撞; 本脚本给出一个
免训练手工摆姿入口。载荷与 src.v2 环境一致(plane + pingpong_table5 + 机器人 @ [0,-2.5,0])。

- 8 根滑条 = 8 个可动关节(URDF 顺次, 与 configs/robot_return.yaml 一致):
    前两根为滑轨平动 y_slide/x_slide(单位 m), 后六根为转臂 joint2..joint7(单位 rad)。
- 拖动滑条 → POSITION_CONTROL 实时跟随, 拖回即保持。
- 终端每帧刷新当前关节值 + 掌拍中心(red_rubber_link)世界坐标, 辅助几何盘算。
- 关窗或按 ESC/`q` 退出。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/manual_joint_pose.py
"""
import os
import sys
import time

import pybullet as p
import pybullet_data

sys.stdout.reconfigure(encoding='utf-8')     # Windows 控制台 UTF-8

ASSET_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          '..', 'src', 'v2', 'assets'))
TABLE_URDF = os.path.join(ASSET_DIR, 'table', 'pingpong_table5.urdf')
ROBOT_URDF = os.path.join(ASSET_DIR, 'combined_robot_paddle', 'urdf',
                          'combined_robot_paddle.urdf')

JOINT_FIXED = 4
EXPECTED_JOINTS = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3',
                   'joint4', 'joint5', 'joint6', 'joint7']
HOME = 0.0


def movable_joints(cid, rid):
    """可动关节(跳过 fixed)按 URDF 顺次, 校验与 robot_return.yaml 一致。"""
    out = []
    for i in range(p.getNumJoints(rid, physicsClientId=cid)):
        info = p.getJointInfo(rid, i, physicsClientId=cid)
        if info[2] == JOINT_FIXED:
            continue
        out.append(dict(idx=i, name=info[1].decode(), revolute=info[2] != 1,
                        lower=info[8], upper=info[9], force=info[10]))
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


def loop(cid, rid, joints, paddle):
    sliders = []
    for j in joints:
        unit = 'm' if not j['revolute'] else 'rad'
        sliders.append(p.addUserDebugParameter(
            f'{j["name"]} ({unit})', j['lower'], j['upper'], HOME, physicsClientId=cid))
    idx = [j['idx'] for j in joints]
    force = [j['force'] for j in joints]

    p.setRealTimeSimulation(1, physicsClientId=cid)
    try:
        while p.isConnected(cid):
            target = [p.readUserDebugParameter(s, physicsClientId=cid) for s in sliders]
            p.setJointMotorControlArray(rid, idx, p.POSITION_CONTROL,
                                        targetPositions=target, forces=force,
                                        physicsClientId=cid)
            state = p.getJointStates(rid, idx, physicsClientId=cid)
            cur = [s[0] for s in state]
            pos, _ = p.getLinkState(rid, paddle, physicsClientId=cid)[:2]
            line = '  '.join(f'{j["name"]}={v:+.3f}' for j, v in zip(joints, cur))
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
        paddle = paddle_link(cid, rid)
        p.resetDebugVisualizerCamera(cameraDistance=7.0, cameraYaw=60, cameraPitch=-35,
                                     cameraTargetPosition=[0, -1.5, 1.0],
                                     physicsClientId=cid)
        print(f'加载 {len(joints)} 个可动关节: {", ".join(j["name"] for j in joints)}')
        loop(cid, rid, joints, paddle)
    finally:
        p.disconnect(cid)


if __name__ == '__main__':
    main()