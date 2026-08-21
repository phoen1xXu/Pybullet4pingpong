# -*- coding: utf-8 -*-
"""发球采样轨迹可视化窗口: 加载场景 + 24 条发球轨迹球链, 拉起 pybullet GUI,
可自由拖拽视角截图(带阴影/真实光照的实时渲染)。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/view_serve_traj.py
  # 可选: --n 12(轨迹条数) --seed 7 --grab(截图按钮: 按 [空格] 存 ppt_assets/)

操作: 鼠标左键拖=旋转视角, 滚轮=缩放, 右键拖=平移, 关闭窗口=退出。
按 [空格] 把当前视角截图存到 ppt_assets/view_manual_<时间戳>.png。
"""
import os
import sys
import time
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pybullet as p
import pybullet_data  # noqa: F401 (场景加载依赖)

from src.v2.env import GoogleV1Env
from src.v2.ball import sample_serve, step_aero, TABLE_TOP_Z

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=24, help='轨迹条数')
ap.add_argument('--seed', type=int, default=7, help='采样随机种子')
ap.add_argument('--no-bounce', action='store_true',
                help='只画到首触台面(不显示弹跳弧)')
args = ap.parse_args()

OUT = os.path.join(ROOT, 'ppt_assets')
os.makedirs(OUT, exist_ok=True)

# ---- GUI 窗口(GUI 面板关掉, 视野干净; 阴影/光照默认开) ----
env = GoogleV1Env(render=True, with_robot=True, dist='baseline', shape='uniform',
                  latency=False, randomize=False)
cid = env.cid
p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=cid)
p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, physicsClientId=cid)
dt = env.physics_dt

# ⚠ 必须先 reset: domain.apply() 只在 reset 里调用, 把台面/网/拍面 restitution
# 写成 1.0(URDF 台面默认 rest=0 会消零反弹)。不 reset 轨迹没有桌面弹跳。
env.reset(seed=args.seed)

# ---- 拍面世界位置(轨迹截断基准) ----
ls = p.getLinkState(env.robot_id, env._paddle_link_idx, physicsClientId=cid)
paddle_pos = np.asarray(ls[0], dtype=float)
print(f'拍面位置: {np.round(paddle_pos, 3)}  (轨迹飞到拍面 y 即截断)')

# ---- 采样并积分 N 条发球轨迹 ----
# 拒绝采样(env.reset 同口径): 只保留"过网 + 首触本侧台"的有效发球, 避免
# 采到没过网的坏球(贴台滑行不弹跳, 3s 满帧 3000 点, 图里多条贴地乱线)。
rng = np.random.default_rng(args.seed)
trajs = []
for i in range(args.n):
    for _ in range(10):
        start, vel = sample_serve(env._dist, shape='uniform')
        if env._serve_is_valid(start, vel):
            break
    bid = env._spawn_ball(start, vel)
    pts = []
    prev_z = None
    bounced = False
    for _ in range(int(3.0 / dt)):
        step_aero(p, [bid], cid=cid)
        p.stepSimulation(physicsClientId=cid)
        pos, _ = p.getBasePositionAndOrientation(bid, physicsClientId=cid)
        z = float(pos[2])
        pts.append(np.asarray(pos, dtype=float))
        if not bounced:
            if prev_z is not None and prev_z > TABLE_TOP_Z and z <= TABLE_TOP_Z:
                bounced = True              # 首触 → 弹跳开始
        else:
            if args.no_bounce:
                break
            if prev_z is not None and z < prev_z and z > TABLE_TOP_Z:
                break                       # 弹跳峰顶
            if z < TABLE_TOP_Z - 0.1:
                break                       # 掉出台面(异常兜底)
        if pos[1] <= paddle_pos[1]:
            break                           # 到达拍面 y → 截断
        prev_z = z
    p.removeBody(bid, physicsClientId=cid)
    trajs.append(np.array(pts))
print(f'轨迹 {len(trajs)} 条, 点数: {[len(t) for t in trajs[:4]]} ...')

# ---- 轨迹渲染(线链): addUserDebugLine 一次调用画一段, 不创建 body —
# 比逐球 createMultiBody 快一个数量级, 视觉连续光滑, GUI 下带阴影 ----
n_lines = 0
for traj in trajs:
    for i in range(0, len(traj) - 2, 2):
        p.addUserDebugLine(traj[i], traj[i + 2],
                           lineColorRGB=[0.95, 0.45, 0.10],
                           lineWidth=3, physicsClientId=cid)
        n_lines += 1
print(f'已渲染 {n_lines} 条线段')

# ---- 初始视角 + 主循环(窗口保持响应, 可自由拖视角) ----
p.resetDebugVisualizerCamera(cameraDistance=4.2, cameraYaw=-35, cameraPitch=-20,
                             cameraTargetPosition=[0.0, 0.0, 0.7],
                             physicsClientId=cid)
print('=' * 50)
print(' 鼠标左键拖 = 旋转视角   滚轮 = 缩放   右键拖 = 平移')
print(' 调整好视角后, 用系统截图工具(Win+Shift+S)截取 pybullet 窗口即可')
print(' 关闭窗口 = 退出')
print('=' * 50)

# pybullet GUI 窗口支持鼠标拖拽视角, 无需键盘回调; 截图用系统工具,
# 窗口自带右键菜单可调整相机参数。

while p.isConnected():
    p.stepSimulation(physicsClientId=cid)
    time.sleep(0.03)

print('窗口已关闭, 退出')
