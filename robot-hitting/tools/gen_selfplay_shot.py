# -*- coding: utf-8 -*-
"""双臂对打瞬间截图: 加载 sac_stage4b_spread 权重跑对打, 每物理步记录球轨迹,
把轨迹线叠加进场景后离屏截图(DIRECT 模式)。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/gen_selfplay_shot.py [--episodes 2]
"""
import os
import sys
import argparse

ARCH = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', 'archives', 'arch_v1_single_arm'))
ROOT = os.path.dirname(os.path.dirname(ARCH))
# ⚠ 顺序: ARCH 必须排在 ROOT 前——ROOT/src 是 V2 空包, 排前面会让
# import src.hitting_env_v4_selfplay 命中空包而失败(ModuleNotFoundError)
sys.path.insert(0, ROOT)
sys.path.insert(0, ARCH)
os.chdir(ARCH)

import numpy as np
import pybullet as p
import pybullet_data  # noqa: F401  (V1 场景加载依赖)
import matplotlib.image as mpimg
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
from src.training.launch_config import LaunchConfig
from src.config import TABLE_GEOMETRY

ap = argparse.ArgumentParser()
ap.add_argument('--episodes', type=int, default=3)
ap.add_argument('--out', default=os.path.join(ROOT, 'ppt_assets'))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

TABLE_W, TABLE_L = TABLE_GEOMETRY.width, TABLE_GEOMETRY.length
LAUNCH_X_RANGE = (-0.48 * TABLE_W, 0.48 * TABLE_W)
LAUNCH_Y_RANGE = (-0.45 * TABLE_L, -0.20 * TABLE_L)
TARGET_X_RANGE = (-0.50, 0.50)
TARGET_Y_RANGE = (0.45, 1.05)
CFG = LaunchConfig(
    serve_x_range=LAUNCH_X_RANGE, serve_y_range=LAUNCH_Y_RANGE,
    return_target_x_range=TARGET_X_RANGE, return_target_y_range=TARGET_Y_RANGE,
    r_landing_precision_decay=3.5, r_landing_precision_scale=35.0,
)

RUN_DIR = os.path.join(ARCH, 'runs', 'sac_stage4b_spread')
MODEL_PATH = os.path.join(RUN_DIR, 'final_model.zip')
VECNORM_PATH = os.path.join(RUN_DIR, 'vec_normalize.pkl')

base = HittingEnvV4SelfPlay(render_mode=None, verbose=False, launch_config=CFG)
venv = DummyVecEnv([lambda: base])
venv = VecNormalize.load(VECNORM_PATH, venv)
venv.training = False
venv.norm_reward = False
model = SAC.load(MODEL_PATH, env=venv)
cid = base.physics_client_id

# ---- 轨迹记录: patch pybullet.stepSimulation(模块级, 所有物理步都经过) ----
traj = []            # list of (step_idx, pos)
# 2026-08-22 修正"断连续": SAMPLING=3 + every=2 时实际渲染间距 ~18cm
# 而球链直径仅 2.4cm → 断链。改为每物理步记录(球速~7m/s → 步间~2.9cm),
# 渲染每点一个球、半径 0.015(直径 3cm ≈ 间隔) → 连续成线。
SAMPLING = 1         # 每物理步记一点(240Hz, 完整弧线)
_real_step = p.stepSimulation
_arm_cache = {}


def _get_arm(agent):
    if agent not in _arm_cache:
        c = base._get_controller(agent)
        _arm_cache[agent] = (c.robot_id, np.asarray(c.controllable_joint_indices))
    return _arm_cache[agent]


def _step_patched(*a, **kw):
    _real_step(*a, **kw)
    if base.ball_id is not None:
        try:
            pos, _ = p.getBasePositionAndOrientation(base.ball_id, cid)
            if len(traj) % SAMPLING == 0 or (traj and np.linalg.norm(
                    np.asarray(pos) - traj[-1][1]) > 0.8):
                traj.append(np.asarray(pos, dtype=float))
        except Exception:
            pass


p.stepSimulation = _step_patched

# ---- 相机(俯视 3/4, 两臂 Y=±2.5 都入画) ----
EYE, TGT = [3.8, 0.0, 3.1], [0.0, 0.0, 0.7]


def render_frame(path, w=1280, h=720, fov=48):
    view = p.computeViewMatrix(EYE, TGT, [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(fov, w / h, 0.05, 30)
    _, _, img, _, _ = p.getCameraImage(w, h, viewMatrix=view,
                                       projectionMatrix=proj,
                                       physicsClientId=cid)
    arr = np.asarray(img, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
    mpimg.imsave(path, arr)
    print('  shot', path)


def draw_traj(pts, color=(0.95, 0.45, 0.10), radius=0.015, every=1):
    """把轨迹画进场景: 视觉小球链(DIRECT 离屏渲染中 addUserDebugLine 不显示,
    createVisualShape 是实体级渲染, 必定可见)。SAMPLING=1 时每点画一个球,
    半径 0.015(直径≈步间距 2.9cm) → 连续成线。"""
    pts = np.asarray(pts)
    step = max(1, every)
    for pos in pts[::step]:
        vs = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=[*color, 1.0])
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=vs,
                          basePosition=pos.tolist(), physicsClientId=cid)


# ---- 每拍 swing 段的 q_pre(接球前姿态) 按臂收集, 用于渲染平均接球姿态 ----
swing_poses = {'A': [], 'B': []}
_call_ctr = [0]
_orig_interp = base._execute_joint_interp


def _interp_hook(controller, q_start, q_end, num_steps,
                 watch_collision=False, active_agent=None):
    call_idx = _call_ctr[0]
    name = ['approach', 'approach', 'swing', 'follow'][call_idx % 4]
    if name == 'swing':
        for ag in ('A', 'B'):
            if _get_arm(ag)[0] == controller.robot_id:
                swing_poses[ag].append(np.asarray(q_start, dtype=float))
                break
    _call_ctr[0] += 1
    return _orig_interp(controller, q_start, q_end, num_steps,
                        watch_collision=watch_collision,
                        active_agent=active_agent)


base._execute_joint_interp = _interp_hook


def run_episode():
    """跑一集, 记录每 env 步后的 (动作后球位, 该步物理步数)。"""
    global mid_frame
    obs = venv.reset()
    done = False
    step_i = 0
    snapshots = []              # (env_step, 此时球位)
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        # 记录动作前的球位(球在两臂之间飞行, 此时拍面还没接触)
        try:
            bpos, _ = p.getBasePositionAndOrientation(base.ball_id, cid)
            snapshots.append((step_i, np.asarray(bpos, dtype=float)))
        except Exception:
            snapshots.append((step_i, None))
        obs, _, done, info = venv.step(action)
        step_i += 1
        if step_i > 400:
            break
    return step_i, snapshots


# ---- 主流程 ----
best = None
for ep in range(args.episodes):
    traj.clear()
    for ag in swing_poses:
        swing_poses[ag].clear()
    n, snaps = run_episode()
    # 球本体改橙色(用户要求; 原 URDF 球可能是绿色/白色)
    try:
        p.changeVisualShape(base.ball_id, -1, rgbaColor=[0.98, 0.55, 0.10, 1.0],
                            physicsClientId=cid)
        print('  ball recolored orange')
    except Exception as e:
        print('  recolor skipped:', e)
    # 切段: 球重新 spawn 时位置跳变(>0.8m)
    segs = []
    cur = []
    for pos in traj:
        if cur and np.linalg.norm(pos - cur[-1]) > 0.8:
            segs.append(np.array(cur))
            cur = []
        cur.append(pos)
    if cur:
        segs.append(np.array(cur))
    segs = [s for s in segs if len(s) > 8]
    print(f'ep{ep}: steps={n} traj_pts={len(traj)} segs={len(segs)} '
          f'len={[len(s) for s in segs]}')
    if not segs:
        continue
    s = max(segs, key=len)
    ys = s[:, 1]
    if ys.min() < 0.3 and ys.max() > -0.3:      # 横跨中线 → 主对打段
        # 只画最近 ~10 拍: 弧线清晰可辨(SAMPLING=1 后每拍~220 点, 2400 点≈10 拍)
        tail = s[-2400:]
        draw_traj(tail)
        # 从轨迹本身采样"球在中线附近、半空"的点 → 球传送过去
        mid = None
        for pos in s:
            if abs(pos[1]) < 0.4 and 0.2 < pos[2] < 1.2:
                mid = pos
                break
        if mid is not None:
            try:
                p.resetBasePositionAndOrientation(
                    base.ball_id, mid.tolist(), [0, 0, 0, 1], physicsClientId=cid)
                p.resetBaseVelocity(base.ball_id, [0, 0, 0], [0, 0, 0],
                                    physicsClientId=cid)
                print('  ball teleported to mid-rally point', np.round(mid, 2))
            except Exception as e:
                print('  teleport skipped:', e)
        # 两臂姿态设为"平均接球前姿态"(q_pre 按臂平均, 而非某瞬时帧):
        # swing_poses[ag] 收集了本集所有拍的 swing 段 q_pre, 平均后重置
        for ag in ('A', 'B'):
            poses = swing_poses.get(ag, [])
            if poses:
                q_avg = np.mean(np.array(poses), axis=0)
                rid, jidx = _get_arm(ag)
                for j, ang in zip(jidx, q_avg):
                    p.resetJointState(rid, j, ang, physicsClientId=cid)
                print(f'  arm {ag}: avg of {len(poses)} swing pre-poses')
            else:
                print(f'  arm {ag}: no swing poses recorded, keeping current')
        shot = os.path.join(args.out, f'selfplay_traj_ep{ep}.png')
        render_frame(shot)
        best = (ep, len(s), s[0, 1], s[-1, 1])
        break

if best is None:
    print('WARN: no crossing rally segment; saving last segment anyway')
    if segs:
        draw_traj(segs[-1])
        render_frame(os.path.join(args.out, 'selfplay_traj_fallback.png'))
else:
    print('best:', best)
print('done')
