# -*- coding: utf-8 -*-
"""三段式挥拍三帧图: 接近 → 加速击球 → 跟随。

真实执行帧(hook _execute_joint_interp 的 phase 边界), 非 IK 摆拍:
- 跑一次 4b 真实对打, patch 实例方法记录 approach/swing/follow 三段在
  全局物理步计数上的边界
- 三段边界处各取一帧: 帧1 = approach 结束(q_pre 到位, 球还在飞来);
  帧2 = swing 结束(q_hit, 球贴拍); 帧3 = follow 结束(q_post, 球飞出)
- 每帧: 把两臂关节 reset 到该步记录的角度, 球传送到该步记录位置, 离屏渲染

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/gen_swing_phases.py [--episodes 3]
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
dt = base.SIM_TIME_STEP

# ---- 全局物理步计数 + 每步记录两臂关节角/球位/拍面位置 ----
step_ctr = [0]
_recorded = []          # (step_idx, qA, qB, ball_pos, paddleA_pos, paddleB_pos)
_arm_cache = {}


def _get_arm(agent):
    if agent not in _arm_cache:
        c = base._get_controller(agent)
        _arm_cache[agent] = (c.robot_id, np.asarray(c.controllable_joint_indices),
                             c.red_rubber_link_index)
    return _arm_cache[agent]


_real_step = p.stepSimulation


def _step_patched(*a, **kw):
    _real_step(*a, **kw)
    snap = {}
    pad = {}
    for agent in ('A', 'B'):
        try:
            rid, jidx, pidx = _get_arm(agent)
            snap[agent] = np.array([p.getJointState(rid, j, physicsClientId=cid)[0]
                                    for j in jidx], dtype=float)
            pad[agent], _ = p.getLinkState(rid, pidx, physicsClientId=cid)
            pad[agent] = np.asarray(pad[agent], dtype=float)
        except Exception:
            snap[agent] = None
            pad[agent] = None
    bpos = None
    if base.ball_id is not None:
        try:
            bpos, _ = p.getBasePositionAndOrientation(base.ball_id, cid)
            bpos = np.asarray(bpos, dtype=float)
        except Exception:
            bpos = None
    _recorded.append((step_ctr[0], snap.get('A'), snap.get('B'), bpos,
                      pad.get('A'), pad.get('B')))
    step_ctr[0] += 1


p.stepSimulation = _step_patched

# ---- hook _execute_joint_interp: 记录每相位的目标关节角序列(相位边界 + 采样帧) ----
# set_joint_positions 是 POSITION_CONTROL 异步下发, getJointState 读的是
# 上一物理帧状态 → 相位结束读取会滞后; 直接用 target_q 序列(探针报告:
# PID 跟踪零稳态误差, target ≈ 实际)。
phases = []             # (name, step_start, step_end, agent, target_q_list)
_orig_interp = base._execute_joint_interp
_orig_set = None
_call_ctr = [0]
_target_rec = []        # 当前相位内每步的 (target_q, 是否 idle)


def _set_patched(target_positions):
    _target_rec.append(np.asarray(target_positions, dtype=float))
    return _orig_set(target_positions)


# 找到 controller 实例的 set_joint_positions 并 patch
def _patch_controller_set():
    global _orig_set
    # base 里 controller 是 _get_controller 创建的, 用第一次调用时 patch
    pass


def _interp_patched(controller, q_start, q_end, num_steps,
                    watch_collision=False, active_agent=None):
    global _orig_set
    call_idx = _call_ctr[0]
    name = ['approach', 'approach', 'swing', 'follow'][call_idx % 4]
    start = step_ctr[0]
    # 反查 controller 属于哪臂(robot_id → agent)
    agent = None
    for ag in ('A', 'B'):
        if _get_arm(ag)[0] == controller.robot_id:
            agent = ag
            break
    # 首次调用时 patch 该 controller 的 set_joint_positions
    if _orig_set is None:
        _orig_set = controller.set_joint_positions
        controller.set_joint_positions = _set_patched
    _target_rec.clear()
    _orig_interp(controller, q_start, q_end, num_steps,
                 watch_collision=watch_collision, active_agent=active_agent)
    end = step_ctr[0]
    # 相位采样帧: 起/中/末 各一帧 target
    n = len(_target_rec)
    idxs = sorted(set([0, n // 2, n - 1])) if n else []
    frames = [_target_rec[i] for i in idxs if i < n]
    phases.append((name, start, end, agent, frames))
    _call_ctr[0] += 1


base._execute_joint_interp = _interp_patched


def run_episode():
    obs = venv.reset()
    done = False
    steps = 0
    _call_ctr[0] = 0
    phases.clear()
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, info = venv.step(action)
        steps += 1
        if steps > 400:
            break
    return steps


# ---- 跑 episodes, 收集所有完整 (approach, swing, follow) 三段, 选 swing 期间
# 拍面位移最大的一拍(挥速最大 → 三段姿态差异最明显) ----
best = None
best_swing_move = -1.0
for ep in range(args.episodes):
    _recorded.clear()
    step_ctr[0] = 0
    n = run_episode()
    print(f'ep{ep}: steps={n} phases={[ph[0] for ph in phases]}')
    for i in range(len(phases) - 2):
        a, s, f = phases[i], phases[i + 1], phases[i + 2]
        if a[0] == 'approach' and s[0] == 'swing' and f[0] == 'follow':
            # swing 期间挥拍臂 target_q 位移(起末帧)
            if s[4] and f[4]:
                p0 = s[4][0]
                p1 = s[4][-1]
                move = float(np.linalg.norm(p0 - p1))
            else:
                move = 0.0
            print(f'  swing move={move:.3f}m agent={s[3]}')
            if move > best_swing_move:
                best_swing_move = move
                best = (ep, a, s, f)
    if best:
        break

if best is None:
    print('WARN: no complete swing found')
    sys.exit(1)

ep, a_ph, s_ph, f_ph = best
swing_agent = s_ph[3]
print(f'best swing: approach[{a_ph[1]},{a_ph[2]}] swing[{s_ph[1]},{s_ph[2]}] '
      f'follow[{f_ph[1]},{f_ph[2]}] active={swing_agent} '
      f'(recorded {len(_recorded)} steps)')

# ---- 三帧渲染: 用相位末帧 target_q 设关节角(target ≈ 实际, PID 零稳态误差) ----
# 帧1 = approach 末帧(拍已到位, 球飞来); 帧2 = swing 末帧(拍触球);
# 帧3 = follow 末帧(拍跟随球飞出)
frames = [
    ('swing_phase_1_approach.png', a_ph),
    ('swing_phase_2_hit.png', s_ph),
    ('swing_phase_3_follow.png', f_ph),
]

view = p.computeViewMatrix([2.6, -1.2, 1.9], [0.0, -1.8, 0.85], [0, 0, 1])
proj = p.computeProjectionMatrixFOV(44, 16 / 9, 0.05, 30)


def render_frame(path, w=1280, h=720):
    _, _, img, _, _ = p.getCameraImage(w, h, viewMatrix=view,
                                       projectionMatrix=proj,
                                       physicsClientId=cid)
    arr = np.asarray(img, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
    Image.fromarray(arr).save(os.path.join(args.out, path))
    print('shot', path)


for fname, ph in frames:
    # 重置挥拍臂到相位末帧 target_q(闲置臂不动)
    q = ph[4][-1] if ph[4] else None
    if q is not None:
        rid, jidx, pidx = _get_arm(swing_agent)
        for j, ang in zip(jidx, q):
            p.resetJointState(rid, j, ang, physicsClientId=cid)
    # 球位置: 帧1/帧3 用相位末帧; 帧2(击球瞬间) 选 swing 期间球离拍面最近的帧
    ball_pos = None
    if fname == 'swing_phase_2_hit.png':
        best_d = 1e9
        for idx in range(s_ph[1], min(s_ph[2], len(_recorded))):
            bp = _recorded[idx][3]
            if bp is None:
                continue
            rid, jidx, pidx = _get_arm(swing_agent)
            pad = p.getLinkState(rid, pidx, physicsClientId=cid)[0]
            d = float(np.linalg.norm(bp - np.asarray(pad)))
            if d < best_d:
                best_d = d
                ball_pos = bp
        print(f'  hit frame: min ball-paddle dist={best_d:.3f}m')
    elif ph[2] - 1 < len(_recorded):
        ball_pos = _recorded[ph[2] - 1][3]
    if ball_pos is not None:
        p.resetBasePositionAndOrientation(base.ball_id, ball_pos.tolist(),
                                          [0, 0, 0, 1], physicsClientId=cid)
        p.resetBaseVelocity(base.ball_id, [0, 0, 0], [0, 0, 0],
                            physicsClientId=cid)
    render_frame(fname)

print('done')
