# tools/calibrate_serve_frame.py
"""坐标对齐校准: 把论文 Table VII 发球分布直接打进本地 pybullet 场景, 可视化全部轨迹。

目的: 验证论文坐标系与本地场景(球台/机器人)的 x/y/z 对齐关系——
论文起点 y∈[1.47,1.94](对方侧台后, 即抛球机侧), 落点 y∈[-0.73,-0.37](机器人侧台内近网),
z 相对台面(台高 0.76m)。本脚本按论文语义直接放球赋速, 真实物理积分(重力 9.81 + Cd=0.47 平方阻力,
Table VIII: 球 2.7g/恢复系数0.9/无阻尼), 并在 GUI 里画出:
  1. 台面+网+机器人(V1 位姿: 机器人 y=-2.5)
  2. 坐标轴 X/Y/Z + 台面语义标注(机器人侧/对方侧/网线)
  3. 全部发球轨迹(橙线) + 起点(灰叉) + 落点(红叉, 包络内/外分色)
  4. Table VII 落点包络(红虚线框, 台面上方)
  5. 控制台打印每球落点与包络内比例(分布形状自检, 同 tools/viz_ball_distribution.py)

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/calibrate_serve_frame.py [--n 25] [--shape gauss]
  # 不需要机器人只看几何: 加 --no-robot; 无窗口快速验证: --headless
"""
import argparse
import os
import time
import numpy as np
import pybullet as p
import pybullet_data

# Table VII 数值单一来源: 复用分布可视化脚本里的定义
from viz_ball_distribution import DISTRIBUTIONS, sample_conditions

G = 9.81
RHO, CD, RADIUS, MASS = 1.225, 0.47, 0.020, 0.0027
A_CROSS = np.pi * RADIUS ** 2
SIM_DT = 1.0 / 240.0
TABLE_TOP_Z = 0.76          # src/config.py: 台面高度
N_ROBOT = 0, -2.5, 0         # 机器人基准位姿(见表五注释: load_robot_degrees 默认)
MAX_T = 3.0


def find_urdf_dir(root):
    for cand in (os.path.join(root, 'urdf'),
                 os.path.join(root, 'archives', 'arch_v1_single_arm', 'urdf')):
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError(f"未找到 urdf 目录(在 {root} 下)")


def load_scene(pb, urdf_dir, with_robot):
    pb.setAdditionalSearchPath(pybullet_data.getDataPath())
    pb.setGravity(0, 0, -G)
    pb.setTimeStep(SIM_DT)
    pb.loadURDF('plane.urdf')
    table_id = pb.loadURDF(os.path.join(urdf_dir, 'table', 'pingpong_table5.urdf'),
                           basePosition=[0, 0, 0], useFixedBase=True)
    robot_id = None
    if with_robot:
        robot_id = pb.loadURDF(
            os.path.join(urdf_dir, 'combined_robot_paddle', 'urdf', 'combined_robot_paddle.urdf'),
            basePosition=[0, -2.5, 0], useFixedBase=True)
    return table_id, robot_id


def draw_frame(pb):
    for label, vec, rgb in (('X', (1, 0, 0), (1, 0, 0)), ('Y', (0, 1, 0), (0, 1, 0)),
                            ('Z', (0, 0, 1), (0, 0, 1))):
        pb.addUserDebugLine([0, 0, 0], vec, rgb, lineWidth=3)
        pb.addUserDebugText(label, [vec[0], vec[1], vec[2] + 0.12], textColorRGB=rgb, textSize=1.2)
    # 台面语义标注(表: x∈[-0.76,0.76], y∈[-1.37,1.37], 网在 y=0)
    pb.addUserDebugLine([-0.8, 0, TABLE_TOP_Z], [0.8, 0, TABLE_TOP_Z], [0.5, 0.5, 0.5], lineWidth=2)
    pb.addUserDebugText('NET (y=0)', [0, 0.1, TABLE_TOP_Z + 0.15], textColorRGB=[0.7, 0.7, 0.7])
    pb.addUserDebugText('P1 机器人侧 (-y)', [-1.5, -1.0, 1.0], textColorRGB=[0.3, 0.8, 0.3], textSize=1.1)
    pb.addUserDebugText('对方侧 / 抛球机侧 (+y)', [0.6, 1.4, 1.0], textColorRGB=[0.8, 0.5, 0.2], textSize=1.1)
    pb.addUserDebugText('ROBOT at y=-2.5', [-1.6, -2.4, 1.4], textColorRGB=[0.5, 0.5, 0.5], textSize=0.9)


def draw_envelope(pb, d, z=TABLE_TOP_Z + 0.02):
    x0, x1, y0, y1 = d['land_x'][0], d['land_x'][1], d['land_y'][0], d['land_y'][1]
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    for a, b in zip(corners[:-1], corners[1:]):
        pb.addUserDebugLine([a[0], a[1], z], [b[0], b[1], z], [0.9, 0.1, 0.1], lineWidth=3)
    pb.addUserDebugText('Table VII envelope', [x0 - 0.1, y1 + 0.12, z], textColorRGB=[0.9, 0.1, 0.1],
                        textSize=0.8)


def step_aero(pb, ball_ids):
    for bid in ball_ids:
        pos, orn = pb.getBasePositionAndOrientation(bid)
        vel, ang = pb.getBaseVelocity(bid)
        speed = float(np.linalg.norm(vel))
        if speed > 1e-6:
            # F = 0.5·ρ·Cd·A·|v|·v  (牛顿); 除以质量即加速度 Cd 系数下的 6.5 m/s²@7m/s
            f = -(0.5 * RHO * CD * A_CROSS) * speed * np.array(vel)
            pb.applyExternalForce(bid, -1, f, pos, p.WORLD_FRAME)


def main():
    ap = argparse.ArgumentParser(description='论文 Table VII 发球分布 → 本地场景可视化校准')
    ap.add_argument('--n', type=int, default=25, help='同时发球数(默认 25)')
    ap.add_argument('--dist', default='baseline', choices=list(DISTRIBUTIONS))
    ap.add_argument('--shape', default='gauss', choices=('uniform', 'gauss'),
                    help='采样形状(默认 gauss: 落点包络匹配率高)')
    ap.add_argument('--headless', action='store_true', help='DIRECT 模式, 无窗口, 只打印统计')
    ap.add_argument('--no-robot', action='store_true', help='不加载机器人(避免发球撞到机械臂污染轨迹)')
    args = ap.parse_args()

    pb = p
    client = pb.connect(p.DIRECT if args.headless else p.GUI)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    urdf_dir = find_urdf_dir(root)
    table_id, robot_id = load_scene(pb, urdf_dir, with_robot=not args.no_robot)
    if not args.headless:
        draw_frame(pb)
        draw_envelope(pb, DISTRIBUTIONS[args.dist])
        pb.resetDebugVisualizerCamera(cameraDistance=4.0, cameraYaw=20, cameraPitch=-32,
                                      cameraTargetPosition=[0, -0.6, 1.0])

    # 发球: 采样初始条件 → 放球赋速
    d = DISTRIBUTIONS[args.dist]
    ball_ids = []
    for i in range(args.n):
        start, vel = sample_conditions(d, shape=args.shape)
        world_pos = [start[0], start[1], TABLE_TOP_Z + start[2]]
        bid = pb.loadURDF(os.path.join(urdf_dir, 'ball', 'urdf', 'ball.urdf'),
                          basePosition=world_pos)
        pb.resetBaseVelocity(bid, vel.tolist(), [0, 0, 0])
        pb.changeDynamics(bid, -1, restitution=0.9, lateralFriction=0.1,
                          rollingFriction=0.1, spinningFriction=0.1,
                          linearDamping=0.0, angularDamping=0.0)  # Table VIII Tuned
        ball_ids.append(bid)
        if not args.headless:
            pb.addUserDebugLine([world_pos[0], world_pos[1] - 0.05, world_pos[2]],
                                [world_pos[0], world_pos[1] + 0.05, world_pos[2]],
                                [0.6, 0.6, 0.6], lineWidth=2)

    # 记录轨迹 + 首触事件(台面/网/地面; z 阈值会在反弹滚动阶段失效)
    net_links = {i for i in range(pb.getNumJoints(table_id))
                 if 'net' in pb.getJointInfo(table_id, i)[12].decode().lower()}
    trajs = {bid: [] for bid in ball_ids}
    landed = {}          # bid -> (pos, kind)  kind: 'table' | 'net' | 'ground'
    active = set(ball_ids)
    n_steps = int(MAX_T / SIM_DT)
    for step in range(n_steps):
        step_aero(pb, list(active))
        pb.stepSimulation()
        for bid in list(active):
            pos, _ = pb.getBasePositionAndOrientation(bid)
            trajs[bid].append(np.array(pos))
            if pos[2] <= TABLE_TOP_Z + 0.20:          # 廉价过滤, 才查接触流形
                contacts = pb.getContactPoints(bid, table_id)
                if contacts:
                    if any(c[3] in net_links for c in contacts):
                        kind = 'net'
                    else:
                        kind = 'table'
                    landed[bid] = (np.array(pos), kind)
                    active.discard(bid)
                    continue
                if pos[2] <= 0.02:                     # 没碰到台, 直接落地面
                    landed[bid] = (np.array(pos), 'ground')
                    active.discard(bid)
                    continue
        if not active:
            break
    if args.headless:
        pass
    print(f"[{args.dist}] n={args.n} shape={args.shape} 首触事件数={len(landed)}/{args.n} "
          f"(table/net/ground)")
    in_env = 0
    for bid in ball_ids:
        if bid not in landed:
            continue
        pos, kind = landed[bid]
        x, y = pos[0], pos[1]
        ok = (kind == 'table'
              and d['land_x'][0] <= x <= d['land_x'][1]
              and d['land_y'][0] <= y <= d['land_y'][1])
        in_env += ok
        print(f"  ball#{bid}: 触点 ({x:+.3f}, {y:+.3f}) [{kind}]"
              f" {'[IN] 包络内' if ok else '[OUT] 包络外'}  第{len(trajs[bid])}步")
    print(f"包络内: {in_env}/{len(landed)} = {in_env/max(len(landed),1):.1%}")

    if args.headless:
        pb.disconnect()
        return

    # 画轨迹与落点标记
    colors_ok = (0.2, 0.75, 0.2); colors_bad = (0.9, 0.3, 0.3)
    for bid in ball_ids:
        pts = trajs[bid]
        if len(pts) < 2:
            continue
        seg = pts[::4]  # 降采样画线
        for a, b in zip(seg[:-1], seg[1:]):
            pb.addUserDebugLine(a.tolist(), b.tolist(), [0.95, 0.6, 0.1], lineWidth=2)
        if bid in landed:
            pos, kind = landed[bid]
            x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
            if kind == 'net':
                c = (0.2, 0.4, 0.95)
            elif kind == 'ground':
                c = (0.55, 0.55, 0.55)
            else:
                ok = d['land_x'][0] <= x <= d['land_x'][1] and d['land_y'][0] <= y <= d['land_y'][1]
                c = colors_ok if ok else colors_bad
            pb.addUserDebugLine([x - 0.06, y, z + 0.02], [x + 0.06, y, z + 0.02], c, lineWidth=3)
            pb.addUserDebugLine([x, y - 0.06, z + 0.02], [x, y + 0.06, z + 0.02], c, lineWidth=3)

    print("GUI 窗口保持打开; 关闭窗口或 Esc 退出。")
    while pb.isConnected():
        time.sleep(0.1)


if __name__ == '__main__':
    main()