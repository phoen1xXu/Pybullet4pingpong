# tools/manual_joint_pose.py
"""交互式关节位姿调试器: 加载场景(地面+球台+八轴机械臂) + 发球采样轨迹可视化。

两张用途合一:
  (1) 8 根滑条拖动 8 个关节(POSITION_CONTROL 实时跟随), 终端单行只打印关节值数组。
  (2) 场景里画出 N 条发球采样轨迹(与 env 同源采样 + 同源风阻/重力数值积分),
      每条含**弹跳后的弧线**(台面反弹按有效恢复系数 + 切向保留继续积分),
      黄点 = 每条在本侧台(P1)的首触落点; 红点+`PADDLE` 标签 = 实时拍面中心
      (红/黑胶皮中点, V1 get_end_effector_pose 口径, 非拍柄/ee 原点)。
      配合轨迹判断"一开始就能触球"的较优初始姿态。
- 轨迹数量可运行时调节: 默认 40 条, `+`/`=` 每次 +10, `-`/`_` 每次 −10(下限 1),
  `R` 重新采样(换一批, 用当前数量), 均原地重画, 滑条不受影响。

- 8 根滑条 = 8 个可动关节(URDF 顺次, 与 configs/robot_return.yaml 一致):
    前两根为滑轨平动 y_slide/x_slide(单位 m), 后六根为转臂 joint2..joint7(单位 rad)。
- 终端单行实时刷新(60Hz `\r` 覆盖): 只打印 8 关节当前值数组
    [y, x, j2, j3, j4, j5, j6, j7], 滑轨=偏移 m / 转臂=角度 rad(单位见滑条标签)。
- 关闭窗口或按 ESC/`q` 退出。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/manual_joint_pose.py [--dist baseline] [--n 40]
"""
import argparse
import colorsys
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

from src.v2.ball import (DISTRIBUTIONS, TABLE_TOP_Z, sample_serve,
                         RHO, CD, RADIUS, MASS)

ASSET_DIR = os.path.join(ROOT, 'src', 'v2', 'assets')
TABLE_URDF = os.path.join(ASSET_DIR, 'table', 'pingpong_table5.urdf')
ROBOT_URDF = os.path.join(ASSET_DIR, 'combined_robot_paddle', 'urdf',
                          'combined_robot_paddle.urdf')

JOINT_FIXED = 4
EXPECTED_JOINTS = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3',
                   'joint4', 'joint5', 'joint6', 'joint7']
HOME = 0.0

# 台面几何(单一真相源是 referee.py / URDF): 网在 y=0, 本侧台(P1) = y∈[-1.37,0]
TABLE_HALF_X = 0.7625      # x∈[-0.7625, 0.7625]
TABLE_HALF_Y = 1.37        # y∈[-1.37, 1.37]
NET_Z_BOTTOM, NET_Z_TOP = 0.76, 0.9125   # 网高 0.1525, box 居中于原点 z=0.83625
INTEGRATE_DT = 1.0 / 240.0
HORIZON = 2.5              # 最长外推秒数
AERO_K = 0.5 * RHO * CD * (np.pi * RADIUS ** 2) / MASS   # a = -K·|v|·v, 同 ball.py 口径
E_TABLE = 0.842        # 台面有效反弹系数(论文 0.9 语义, pybullet 组合补偿, 见 physics_default.yaml)
KEEP_T = 0.76          # 台面切向速度保留系数(V1 TABLE_TANGENTIAL_RETENTION)
MAX_BOUNCES = 3        # 最多画 3 次弹跳(含首触后)后截断, 防无限循环


def traj_color(i, n):
    """按条号蓝→红渐变, 支持任意 n 条互不混淆(不再受固定调色板条数限制)。"""
    r, g, b = colorsys.hsv_to_rgb(0.66 - 0.66 * i / max(n - 1, 1), 0.75, 1.0)
    return (float(r), float(g), float(b))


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


def rubber_links(cid, rid):
    """红/黑胶皮链接索引(V1 robot_controller.get_end_effector_pose 口径):
    拍面中心 = 双胶皮位置中点; 两块都必须在 URDF 里, 缺一报错。"""
    by_name = {}
    for i in range(p.getNumJoints(rid, physicsClientId=cid)):
        name = p.getJointInfo(rid, i, physicsClientId=cid)[12].decode()
        if name in ('red_rubber_link', 'black_rubber_link'):
            by_name[name] = i
    missing = [n for n in ('red_rubber_link', 'black_rubber_link') if n not in by_name]
    if missing:
        raise RuntimeError(f'URDF 缺少胶皮链接: {missing}')
    return by_name['red_rubber_link'], by_name['black_rubber_link']


def paddle_center(cid, rid, red, black):
    """拍面中心 = 红黑胶皮位置的中点(同 V1 get_end_effector_pose)。"""
    r = p.getLinkState(rid, red, physicsClientId=cid)[0]
    b = p.getLinkState(rid, black, physicsClientId=cid)[0]
    return ((r[0] + b[0]) / 2, (r[1] + b[1]) / 2, (r[2] + b[2]) / 2)


def integrate_serve(start, vel):
    """与 env 同源的风阻+重力数值积分(半隐式欧拉), 含台面反弹。

    比分段三段连续积分, 轨迹含反弹后的弧:
      1. 空中飞行(过网 + 风阻/重力) → 2. 首触台面(按 E_TABLE 反弹、切向 KEEP_T 保留)
      → 3. 反弹后继续, 直至下一次弹跳/地面/出界/达 HORIZON。

    返回 (pts, land): pts 为整条轨迹点列(N,3)(含反弹段);
    land 为首触**本侧台**(P1, y≤0)的点, 无效发球(撞网/首触对侧/出界)为 None。
    与 env 拒绝采样语义一致: 只有首触本侧台才算有效发球。
    """
    pos = np.array([start[0], start[1], TABLE_TOP_Z + start[2]], dtype=float)
    v = np.asarray(vel, dtype=float).copy()
    g = np.array([0.0, 0.0, -9.81])
    pts = [pos.copy()]
    land = None
    prev = pos.copy()
    bounces = 0
    net_hit = False
    for _ in range(int(HORIZON / INTEGRATE_DT)):
        v += (g - AERO_K * float(np.linalg.norm(v)) * v) * INTEGRATE_DT
        pos = prev + v * INTEGRATE_DT
        y, z = pos[1], pos[2]
        in_table = abs(pos[0]) <= TABLE_HALF_X and abs(y) <= TABLE_HALF_Y
        # 撞网(y 穿越 0, x 在网宽, z 在网高范围)
        if prev[1] > 0.0 and y <= 0.0 and abs(pos[0]) <= TABLE_HALF_X \
                and NET_Z_BOTTOM <= z <= NET_Z_TOP:
            net_hit = True
            break
        # 台面触顶(从上方穿透): 反弹
        if in_table and prev[2] > TABLE_TOP_Z and z <= TABLE_TOP_Z:
            t = (TABLE_TOP_Z - prev[2]) / (pos[2] - prev[2])
            hit = np.array([prev[0] + (pos[0] - prev[0]) * t,
                            prev[1] + (pos[1] - prev[1]) * t, TABLE_TOP_Z])
            if land is None and hit[1] > 0.0:
                break                       # 首触对侧台 → 无效发球(env 拒绝语义)
            if land is None:
                land = hit.copy()           # 首触本侧台 → 有效发球起点
            pts.append(hit.copy())
            v = np.array([v[0] * KEEP_T, v[1] * KEEP_T, E_TABLE * abs(v[2])])
            pos = np.array(hit)
            prev = pos.copy()
            bounces += 1
            if bounces >= MAX_BOUNCES:
                break
            continue
        # 空中(含台内上方)正常推进
        pts.append(pos.copy())
        if z < 0.0 or y < -2.5:             # 地面 / 越过机器人后方
            break
        prev = pos.copy()
    return np.array(pts), land if not net_hit else None


def draw_trajectories(cid, dist, n):
    """采样 n 条发球, 画轨迹多段线 + 本侧落点小球。返回要清理的 item id 列表。"""
    items = []
    drawn = 0
    for k in range(n):
        start, vel = sample_serve(DISTRIBUTIONS[dist], shape='gauss')
        pts, land = integrate_serve(start, vel)
        if land is None:
            continue                            # 有效发球才画(撞网/出界不具参考价值)
        color = traj_color(drawn, n)
        for a, b in zip(pts[::2], pts[1::2]):
            items.append(p.addUserDebugLine(a.tolist(), b.tolist(), color,
                                            lineWidth=1.0, physicsClientId=cid))
        items.append(p.addUserDebugPoints([land.tolist()], [[1.0, 0.85, 0.0]],
                                          pointSize=8, physicsClientId=cid))
        drawn += 1
    return items, drawn


def remove_items(cid, items):
    for uid in items:
        p.removeUserDebugItem(uid, physicsClientId=cid)


def redraw(cid, dist, n, prev_items):
    """清掉旧轨迹线, 按当前 n 重画一批(数量调整或 R 重采样共用)。"""
    remove_items(cid, prev_items)
    items, drawn = draw_trajectories(cid, dist, n)
    print(f'\n已画 {drawn}/{n} 条有效发球轨迹 (当前数量 N={n})', flush=True)
    return items, drawn


def loop(cid, rid, joints, dist, n_traj):
    sliders = []
    for j in joints:
        unit = 'm' if not j['revolute'] else 'rad'
        sliders.append(p.addUserDebugParameter(
            f'{j["name"]} ({unit})', j['lower'], j['upper'], HOME, physicsClientId=cid))
    idx = [j['idx'] for j in joints]
    force = [j['force'] for j in joints]
    red_rubber, black_rubber = rubber_links(cid, rid)

    n = n_traj
    item_ids, drawn = draw_trajectories(cid, dist, n)
    print(f'已画 {drawn}/{n} 条有效发球轨迹  [+]增 [−]减 [R]重采样')
    paddle_uid = -1
    paddle_text_uid = -1

    p.setRealTimeSimulation(1, physicsClientId=cid)
    try:
        while p.isConnected(cid):
            target = [p.readUserDebugParameter(s, physicsClientId=cid) for s in sliders]
            p.setJointMotorControlArray(rid, idx, p.POSITION_CONTROL,
                                        targetPositions=target, forces=force,
                                        physicsClientId=cid)
            pos = paddle_center(cid, rid, red_rubber, black_rubber)
            paddle_uid = p.addUserDebugPoints(
                [pos], [[1.0, 0.0, 0.0]], pointSize=10, physicsClientId=cid,
                replaceItemUniqueId=paddle_uid)
            paddle_text_uid = p.addUserDebugText(
                'PADDLE', [pos[0], pos[1], pos[2] + 0.07], [1.0, 0.0, 0.0],
                textSize=1.0, physicsClientId=cid, replaceItemUniqueId=paddle_text_uid)
            state = p.getJointStates(rid, idx, physicsClientId=cid)
            cur = [s[0] for s in state]
            print('\r[' + ', '.join(f'{v:+.3f}' for v in cur) + ']   ',
                  end='', flush=True)
            keys = p.getKeyboardEvents(physicsClientId=cid)
            if 27 in keys or 113 in keys or 81 in keys:      # ESC / q / Q 退出
                break
            for ev in keys:
                if ev in (61, 43):          # = / +: 增加 10 条
                    n = min(n + 10, 200)
                    item_ids, _ = redraw(cid, dist, n, item_ids)
                elif ev in (45, 95):        # - / _: 减少 10 条(下限 1)
                    new_n = max(n - 10, 1)
                    if new_n != n:
                        n = new_n
                        item_ids, _ = redraw(cid, dist, n, item_ids)
                elif ev in (114, 82):       # r / R: 用当前数量重新采样
                    item_ids, _ = redraw(cid, dist, n, item_ids)
            time.sleep(1 / 60.0)            # GUI 轮询节流, 避免空转
    finally:
        p.setRealTimeSimulation(0, physicsClientId=cid)
    print()


def main():
    ap = argparse.ArgumentParser(description='关节摆姿 + 发球轨迹可视化')
    ap.add_argument('--dist', default='baseline', choices=list(DISTRIBUTIONS),
                    help='发球分布档(默认 baseline)')
    ap.add_argument('--n', type=int, default=40,
                    help='采样发球条数, 画出其中首触本侧台的有效条(默认 40, 运行中 +/− 可调)')
    args = ap.parse_args()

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
        p.resetDebugVisualizerCamera(cameraDistance=7.0, cameraYaw=60, cameraPitch=-35,
                                     cameraTargetPosition=[0, -1.5, 1.0],
                                     physicsClientId=cid)
        print(f'加载 {len(joints)} 个可动关节: {", ".join(j["name"] for j in joints)}')
        loop(cid, rid, joints, args.dist, args.n)
    finally:
        p.disconnect(cid)


if __name__ == '__main__':
    main()