# -*- coding: utf-8 -*-
"""发球采样轨迹集合(无头模式): 在 pybullet DIRECT 场景里按论文 Table VII 采样 24 组发球,
真实物理积分(风阻+恢复系数+碰撞), 轨迹渲染成视觉球链, getCameraImage 离屏截图。

记录规则: 发球机出发 → 首触台面(恢复系数补偿 e≈0.842 的弹跳必须画出来,
probe_cold_start_report 修过的缺陷: 只记到首触会像"球砸台不弹跳")
→ 弹起后继续向机械臂侧飞 → **到达拍面 y 坐标即截断**(轨迹束聚焦"发球→来球")。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/gen_serve_traj_render.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pybullet as p
from PIL import Image

from src.v2.env import GoogleV1Env
from src.v2.ball import sample_serve, step_aero, TABLE_TOP_Z

OUT = os.path.join(ROOT, 'ppt_assets')
os.makedirs(OUT, exist_ok=True)

env = GoogleV1Env(render=False, with_robot=True, dist='baseline', shape='uniform',
                  latency=False, randomize=False)
cid = env.cid
dt = env.physics_dt

# ⚠ 关键: 必须先 reset 一次! domain.apply() 只在 reset 里调用(env.py:298-299),
# 把台面/网/拍面 restitution 写成 1.0(URDF 台面默认 rest=0, 两体组合规则下
# 球贴台滑行不弹跳——probe_cold_start_report §2 修过的缺陷)。不 reset 直接
# _spawn_ball 采样 → 台面 rest=0 → 轨迹"没有桌面反弹"。
env.reset(seed=7)

# ---- 拍面世界位置(轨迹截断基准): 球飞到拍面 y 即停 ----
ls = p.getLinkState(env.robot_id, env._paddle_link_idx, physicsClientId=cid)
paddle_pos = np.asarray(ls[0], dtype=float)
print('paddle world pos', np.round(paddle_pos, 3))

# ---- 采样并积分 24 条发球轨迹(球每次现生现删, 轨迹点全部记录) ----
rng = np.random.default_rng(7)
# 记录规则: 飞行弧线 → 首触台面(弹跳开始) → 记录到**弹跳峰顶**(z 由升转降)即停。
# 弹跳高 ~0.5m 是论文口径 e=0.842 的正确值(0.842²×落高≈0.43m, 真实乒乓球就是
# 这么弹), 不改物理; 只画到峰顶让每条弧线带一个清晰向上的小弹跳弧, 不记录
# 回落段(否则多条弧线的回落+二次弹跳堆叠成波浪, 视觉发乱)。
trajs = []
for i in range(24):
    start, vel = sample_serve(env._dist, shape='uniform')
    bid = env._spawn_ball(start, vel)
    pts = []
    prev_z = None
    bounced = False
    for _ in range(int(3.0 / dt)):          # 最长 3s
        step_aero(p, [bid], cid=cid)
        p.stepSimulation(physicsClientId=cid)
        pos, _ = p.getBasePositionAndOrientation(bid, physicsClientId=cid)
        z = float(pos[2])
        pts.append(np.asarray(pos, dtype=float))
        if not bounced:
            if prev_z is not None and prev_z > TABLE_TOP_Z and z <= TABLE_TOP_Z:
                bounced = True              # 首触 → 弹跳开始
        else:
            if prev_z is not None and z < prev_z and z > TABLE_TOP_Z:
                break                       # 弹起后 z 转降 = 峰顶, 记录到此为止
        if pos[1] <= paddle_pos[1]:
            break                           # 到达拍面 y → 截断
        prev_z = z
    p.removeBody(bid, physicsClientId=cid)
    trajs.append(np.array(pts))
print('trajs', len(trajs), 'pts', [len(t) for t in trajs[:4]], '...')

# ---- 轨迹渲染成视觉球链(纯视觉, 无物理): 小球+隔帧, 24 条弧线清晰可辨 ----
for traj in trajs:
    for pos in traj[::4]:
        vs = p.createVisualShape(p.GEOM_SPHERE, radius=0.009,
                                 rgbaColor=[0.95, 0.45, 0.10, 1.0])
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=vs,
                          basePosition=pos.tolist(), physicsClientId=cid)
print('drawn', sum(len(t) // 4 for t in trajs), 'trail spheres')


def shot(name, eye, target, fov=40):
    view = p.computeViewMatrix(eye, target, [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(fov, 16 / 9, 0.05, 40)
    _, _, img, _, _ = p.getCameraImage(1280, 720, viewMatrix=view,
                                       projectionMatrix=proj,
                                       physicsClientId=cid)
    arr = np.asarray(img, dtype=np.uint8).reshape(720, 1280, 4)[:, :, :3]
    Image.fromarray(arr).save(os.path.join(OUT, name))
    print('shot', name)


# 侧视(x 方向看 y-z 平面, 弧线束形状最清楚; +y 在画面右侧=发球机侧)
shot('serve_trajs_side.png', [5.2, 0.0, 2.6], [0.0, 0.0, 0.65], fov=38)
# 3/4 俯视(台+机器人在画面里, 立体感强)
shot('serve_trajs_threequarter.png', [3.4, -3.6, 2.8], [0.0, 0.0, 0.8], fov=42)
print('done')
