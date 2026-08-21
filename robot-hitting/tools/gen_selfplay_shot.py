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
sys.path.insert(0, ARCH)
sys.path.insert(0, ROOT)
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
SAMPLING = 3         # 每 3 物理步记一点(240Hz/3=80Hz, 弧线足够光滑)
_real_step = p.stepSimulation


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


def draw_traj(pts, color=(0.95, 0.45, 0.10), radius=0.012, every=2):
    """把轨迹画进场景: 视觉小球链(DIRECT 离屏渲染中 addUserDebugLine 不显示,
    createVisualShape 是实体级渲染, 必定可见)。every=2 时小球近连续成线。"""
    pts = np.asarray(pts)
    step = max(1, every)
    for pos in pts[::step]:
        vs = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=[*color, 1.0])
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=vs,
                          basePosition=pos.tolist(), physicsClientId=cid)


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
    n, snaps = run_episode()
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
        # 只画最近 ~4 拍: 弧线清晰可辨, 避免 20 拍全部重叠成"橙雾"
        tail = s[-700:]
        draw_traj(tail)
        # 从轨迹本身采样"球在中线附近、半空"的点 → 把球传送过去再截图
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
