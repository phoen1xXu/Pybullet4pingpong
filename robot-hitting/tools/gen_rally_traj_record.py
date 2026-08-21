# -*- coding: utf-8 -*-
"""完整发球-击球轨迹记录: 记录一个回合的 发球→弹跳→击球→飞行→落台 全程球轨迹,
并标注每拍 outcome(成功与否)。用于展示"这一拍真的打中了"。

同时输出回合摘要(每拍 outcome/rally数), 供六帧图选帧时保证选中成功拍的挥拍。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/gen_rally_traj_record.py --episodes 3
  输出:
    ppt_assets/rally_traj.png        (轨迹可视化: 球链+分段着色)
    ppt_assets/rally_outcomes.json   (每拍 outcome 记录)
"""
import os
import sys
import argparse
import json

ARCH = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', 'archives', 'arch_v1_single_arm'))
ROOT = os.path.dirname(os.path.dirname(ARCH))
sys.path.insert(0, ROOT)
sys.path.insert(0, ARCH)
os.chdir(ARCH)

import numpy as np
import pybullet as p
import pybullet_data  # noqa: F401
from PIL import Image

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
CFG = LaunchConfig(
    serve_x_range=(-0.48 * TABLE_W, 0.48 * TABLE_W),
    serve_y_range=(-0.45 * TABLE_L, -0.20 * TABLE_L),
    return_target_x_range=(-0.50, 0.50),
    return_target_y_range=(0.45, 1.05),
    r_landing_precision_decay=3.5, r_landing_precision_scale=35.0,
)

RUN_DIR = os.path.join(ARCH, 'runs', 'sac_stage4b_spread')
base = HittingEnvV4SelfPlay(render_mode=None, verbose=False, launch_config=CFG)
venv = DummyVecEnv([lambda: base])
venv = VecNormalize.load(os.path.join(RUN_DIR, 'vec_normalize.pkl'), venv)
venv.training = False
venv.norm_reward = False
model = SAC.load(os.path.join(RUN_DIR, 'final_model.zip'), env=venv)
cid = base.physics_client_id

# ---- 记录每物理步的球位(全程) + 每拍 outcome ----
step_ctr = [0]
traj = []              # (step, pos)
ep_outcomes = []       # 每拍 (step, outcome)

_real_step = p.stepSimulation


def _step_patched(*a, **kw):
    _real_step(*a, **kw)
    if base.ball_id is not None:
        try:
            pos, _ = p.getBasePositionAndOrientation(base.ball_id, cid)
            traj.append((step_ctr[0], np.asarray(pos, dtype=float)))
        except Exception:
            pass
    step_ctr[0] += 1


p.stepSimulation = _step_patched

_orig_finalize = base._finalize_step


def _finalize_patched(outcome, hit_point_local, swing_velocity_local,
                      landing_pos):
    ep_outcomes.append((step_ctr[0], outcome))
    return _orig_finalize(outcome, hit_point_local, swing_velocity_local,
                          landing_pos)


base._finalize_step = _finalize_patched


def run_episode():
    obs = venv.reset()
    done = False
    steps = 0
    traj.clear()
    ep_outcomes.clear()
    step_ctr[0] = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, info = venv.step(action)
        steps += 1
        if steps > 400:
            break
    return steps, ep_outcomes[:], traj[:]


# ---- 跑 episodes, 挑"有成功击球(hit_and_land_opponent)"的回合 ----
best = None
for ep in range(args.episodes):
    n, outcomes, tr = run_episode()
    hits = [o for _, o in outcomes if o.startswith('hit')]
    success = [o for _, o in outcomes if o == 'hit_and_land_opponent']
    print(f'ep{ep}: steps={n} outcomes={[o for _, o in outcomes]}')
    if success:
        print('  → 有成功击球', success)
        best = (ep, outcomes, tr)
        break

if best is None:
    print('WARN: no successful hit episode found')
    # 仍输出最后一集用于检查
    best = (0, ep_outcomes[:], traj[:])

ep, outcomes, tr = best
print(f'selected ep{ep}: {len(outcomes)} 拍, 轨迹 {len(tr)} 点')

# ---- 轨迹可视化: 分段着色(发球段橙 / 击球后段绿), 落台点标红 ----
pts = [pos for _, pos in tr]
if pts:
    arr = np.array(pts)
    # 发球段 = 第一拍前; 简化: 全程橙, 成功拍后段用绿
    colors = [(0.95, 0.45, 0.10)] * len(arr)
    # 找击球 step(第一个 hit 开头的 outcome)
    hit_step = None
    for st, o in outcomes:
        if o.startswith('hit'):
            hit_step = st
            break
    if hit_step is not None:
        idxs = [i for i, (st, _) in enumerate(tr) if st >= hit_step]
        for i in idxs:
            colors[i] = (0.2, 0.7, 0.4)
    # 渲染视觉球链(细球, 稀疏) — ⚠ tr 元素是 (step, pos), 解包反了会把 pos_i 取成 int
    for i, (_, pos_i) in enumerate(tr):
        if i % 6 == 0:
            c = colors[i]
            vs = p.createVisualShape(p.GEOM_SPHERE, radius=0.012,
                                     rgbaColor=[*c, 1.0])
            p.createMultiBody(baseMass=0, baseVisualShapeIndex=vs,
                              basePosition=pos_i.tolist(), physicsClientId=cid)
    print('轨迹球链渲染完成')

# ---- 落台点(击球后落对方台)标记 ----
for st, o in outcomes:
    if o == 'hit_and_land_opponent':
        print(f'成功落台 outcome={o} at step={st}')

# ---- 保存 outcome 记录(供六帧图选帧) ----
out_file = os.path.join(args.out, 'rally_outcomes.json')
with open(out_file, 'w', encoding='utf-8') as f:
    json.dump({'episode': ep, 'outcomes': outcomes[:]}, f, ensure_ascii=False)
print('saved', out_file)

# ---- 相机(3/4 全场景) + 截图 ----
view = p.computeViewMatrix([2.6, -4.2, 2.2], [0.0, -0.9, 0.8], [0, 0, 1])
proj = p.computeProjectionMatrixFOV(45, 16 / 9, 0.05, 30)
_, _, img, _, _ = p.getCameraImage(1280, 720, viewMatrix=view,
                                   projectionMatrix=proj, physicsClientId=cid)
arr = np.asarray(img, dtype=np.uint8).reshape(720, 1280, 4)[:, :, :3]
out_img = os.path.join(args.out, 'rally_traj.png')
Image.fromarray(arr).save(out_img)
print('saved', out_img)
