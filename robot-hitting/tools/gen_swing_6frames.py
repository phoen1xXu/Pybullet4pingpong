# -*- coding: utf-8 -*-
"""三段式挥拍六帧图(3 对, 成功回合版): 接近(默认位→接球前) / 挥拍(接球前→击球) / 收势(随挥后→复位)。

- 选帧前提: 必须选一个 outcome == 'hit_and_land_opponent' 的成功拍
  (前一版选了任意挥拍, 可能是 miss; 现在记录每拍 outcome 并只选成功拍)
- 真实执行帧: 从跑一次 4b 对打的相位记录取 target_q(PID 零稳态误差, target≈实际)
- 六帧: f1 READY_POSE, f2/f3 q_pre(锚点: 接近终点=挥拍起点), f4 q_hit,
        f5 q_post(随挥终点), f6 READY_POSE(复位)
- 布局: 3 行 × 2 列(每行一个阶段), 带中文标签

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/gen_swing_6frames.py --episodes 4
  输出: ppt_assets/swing_6frames.png
"""
import os
import sys
import argparse

ARCH = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', 'archives', 'arch_v1_single_arm'))
ROOT = os.path.dirname(os.path.dirname(ARCH))
sys.path.insert(0, ROOT)
sys.path.insert(0, ARCH)
os.chdir(ARCH)

import numpy as np
import pybullet as p
import pybullet_data  # noqa: F401
from PIL import Image, ImageDraw, ImageFont

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
from src.training.launch_config import LaunchConfig
from src.config import TABLE_GEOMETRY

ap = argparse.ArgumentParser()
ap.add_argument('--episodes', type=int, default=4)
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

# ---- 每物理步记录球位 + 每拍 outcome(_finalize_step 返回前 hook) ----
step_ctr = [0]
_recorded = []          # (step, ball_pos)
_outcomes = []          # (step, outcome)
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
    bpos = None
    if base.ball_id is not None:
        try:
            bpos, _ = p.getBasePositionAndOrientation(base.ball_id, cid)
            bpos = np.asarray(bpos, dtype=float)
        except Exception:
            bpos = None
    _recorded.append((step_ctr[0], bpos))
    step_ctr[0] += 1


p.stepSimulation = _step_patched

_orig_finalize = base._finalize_step


def _finalize_patched(outcome, hit_point_local, swing_velocity_local,
                      landing_pos):
    # 拍号: _call_ctr 在 4 次 interp 后 = 4k+4, 属于第 k 拍(0-based)
    _outcomes.append((_call_ctr[0] // 4 - 1, outcome))
    return _orig_finalize(outcome, hit_point_local, swing_velocity_local,
                          landing_pos)


base._finalize_step = _finalize_patched

# ---- 记录每相位 target_q(起/中/末) ----
phases = []
_orig_interp = base._execute_joint_interp
_orig_set = None
_call_ctr = [0]
_target_rec = []


def _set_patched(target_positions):
    _target_rec.append(np.asarray(target_positions, dtype=float))
    return _orig_set(target_positions)


def _interp_patched(controller, q_start, q_end, num_steps,
                    watch_collision=False, active_agent=None):
    global _orig_set
    call_idx = _call_ctr[0]
    name = ['approach', 'approach', 'swing', 'follow'][call_idx % 4]
    start = step_ctr[0]
    agent = None
    for ag in ('A', 'B'):
        if _get_arm(ag)[0] == controller.robot_id:
            agent = ag
            break
    if _orig_set is None:
        _orig_set = controller.set_joint_positions
        controller.set_joint_positions = _set_patched
    _target_rec.clear()
    _orig_interp(controller, q_start, q_end, num_steps,
                 watch_collision=watch_collision, active_agent=active_agent)
    end = step_ctr[0]
    n = len(_target_rec)
    idxs = sorted(set([0, n // 2, n - 1])) if n else []
    frames = [_target_rec[i] for i in idxs if i < n]
    phases.append((name, start, end, agent, frames, _call_ctr[0] // 4))  # 拍号
    _call_ctr[0] += 1


base._execute_joint_interp = _interp_patched


def hit_outcome_step():
    """返回第一个 hit_and_land_opponent outcome 的物理步。"""
    for st, o in _outcomes:
        if o == 'hit_and_land_opponent':
            return st
    return None


def run_episode():
    obs = venv.reset()
    done = False
    steps = 0
    _call_ctr[0] = 0
    phases.clear()
    _recorded.clear()
    _outcomes.clear()
    step_ctr[0] = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, info = venv.step(action)
        steps += 1
        if steps > 400:
            break
    return steps


# ---- 跑 episodes, 找有成功拍(hit_and_land_opponent)的回合 ----
best = None
for ep in range(args.episodes):
    n = run_episode()
    hit_st = hit_outcome_step()
    oc = [o for _, o in _outcomes]
    print(f'ep{ep}: steps={n} outcomes={oc}')
    if hit_st is None:
        print('  → 无成功拍, 跳过')
        continue
    print(f'  → 发现成功拍 at step={hit_st}')
    # 找该成功拍对应的 swing 相位(拍号匹配)
    for i in range(len(phases) - 2):
        a, s, f = phases[i], phases[i + 1], phases[i + 2]
        if a[0] == 'approach' and s[0] == 'swing' and f[0] == 'follow':
            if s[5] == hit_st:      # 拍号 = swing 相位所属拍
                best = (ep, a, s, f)
                break
    if best:
        break

if best is None:
    print('WARN: 未找到成功拍的三段; 尝试任意完整三段')
    for i in range(len(phases) - 2):
        a, s, f = phases[i], phases[i + 1], phases[i + 2]
        if a[0] == 'approach' and s[0] == 'swing' and f[0] == 'follow':
            best = (ep, a, s, f)
            break
    if best is None:
        sys.exit(1)

ep, a_ph, s_ph, f_ph = best
swing_agent = s_ph[3]
print(f'best: ep{ep} approach[{a_ph[1]},{a_ph[2]}] swing[{s_ph[1]},{s_ph[2]}] '
      f'follow[{f_ph[1]},{f_ph[2]}] active={swing_agent} '
      f'(成功拍, outcome=hit_and_land_opponent)')

# ---- 六帧姿态 ----
q_pre = a_ph[4][-1] if a_ph[4] else None      # 接球前(接近终点)
q_hit = s_ph[4][-1] if s_ph[4] else None      # 击球(挥拍终点)
q_post = f_ph[4][-1] if f_ph[4] else None     # 随挥(收势起点)
ctrl = base._get_controller(swing_agent)
n_j = len(ctrl.controllable_joint_indices)
q_ready = np.asarray(base.READY_POSE[:n_j], dtype=float)   # 默认位/复位

# ---- 球位(按相位步号取, 返回 (pos, idx) 供历史轨迹取帧) ----
def ball_at(step_end, off=0):
    idx = step_end - 1 + off
    if 0 <= idx < len(_recorded):
        return _recorded[idx][1], idx
    return None, None


def ball_closest(start, end, max_d=0.30):
    """球离拍面的最近**可见**帧: 球贴拍时被拍面挡住看不见, 延迟到球击出后
    离拍 0.05~0.30m 的帧(球刚弹出拍面, 可见且仍贴拍)。"""
    rid, jidx, pidx = _get_arm(swing_agent)
    best_d, best_pos, best_idx = 1e9, None, None
    for idx in range(start, min(end + 40, len(_recorded))):   # 放宽到 swing 后 40 步
        bp = _recorded[idx][1]
        if bp is None:
            continue
        pad = p.getLinkState(rid, pidx, physicsClientId=cid)[0]
        d = float(np.linalg.norm(bp - np.asarray(pad)))
        if 0.05 < d < max_d and d < best_d:
            best_d, best_pos, best_idx = d, bp, idx
    return best_pos, best_idx


def ball_history(idx, n=5, span=20):
    """当前球位前 span 步内均匀取 n 个历史球位(球从哪来)。"""
    if idx is None:
        return []
    out = []
    for k in range(n, 0, -1):
        j = idx - k * span // n
        if 0 <= j < len(_recorded) and _recorded[j][1] is not None:
            out.append(_recorded[j][1])
    return out


# 六帧: (标签, 关节角, 球位, idx)
# 帧序: 0 默认位 | 1 接球前 | 2 接球前 | 3'随挥后 | 4'击球 | 5 复位
#            (接近)               (挥拍: 接球前→随挥后)  (收势: 击球→复位)
frames = [
    ('默认位', q_ready, *ball_at(a_ph[1], off=5)),       # 等待, 球还在弹
    ('接球前', q_pre, *ball_at(a_ph[2])),                 # 到位, 球接近
    ('接球前', q_pre, *ball_at(s_ph[1])),                 # 锚点: 同姿态, 球继续接近
    ('随挥后', q_post, *ball_at(f_ph[2])),                # 原帧5: 惯性随挥, 球已飞
    ('击球', q_hit, *ball_closest(s_ph[1], s_ph[2])),     # 原帧3: 球贴拍(刚弹出)
    ('复位', q_ready, *ball_at(f_ph[2], off=30)),         # 收回默认位, 球飞出画面
]

# ---- 相机(侧位+拉近: 球在画面中心占比大 + 手臂完整; 之前全景球太小) ----
# 2026-08-22 用户要求: 相机往 +y(靠近台中线)/+z(抬高) 移动
# 2026-08-22 用户再要求: 相机往 +x 移动(机械臂在画面下边缘, 往画面中间靠)
view = p.computeViewMatrix([1.9, -1.1, 2.4], [0.35, -1.75, 1.0], [0, 0, 1])
proj = p.computeProjectionMatrixFOV(40, 16 / 9, 0.05, 40)
FW, FH = 960, 540


def render_frame(path, w=FW, h=FH):
    _, _, img, _, _ = p.getCameraImage(w, h, viewMatrix=view,
                                       projectionMatrix=proj,
                                       physicsClientId=cid)
    arr = np.asarray(img, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
    return Image.fromarray(arr)


def set_arm_q(agent, q):
    if q is None:
        return
    rid, jidx, pidx = _get_arm(agent)
    for j, ang in zip(jidx, q):
        p.resetJointState(rid, j, ang, physicsClientId=cid)


def set_ball(pos):
    if pos is None:
        return
    p.resetBasePositionAndOrientation(base.ball_id, pos.tolist(),
                                      [0, 0, 0, 1], physicsClientId=cid)
    p.resetBaseVelocity(base.ball_id, [0, 0, 0], [0, 0, 0],
                        physicsClientId=cid)


# ---- 渲染六帧并拼 3×2 网格 ----
try:
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 30)
    font_sm = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 22)
except Exception:
    font = font_sm = ImageFont.load_default()

rows = [
    ('接近 (approach)', frames[0], frames[1]),
    ('挥拍 (swing)', frames[2], frames[3]),
    ('收势 (follow-through)', frames[4], frames[5]),
]

GAP = 10
LABEL_H = 66
cell_w, cell_h = FW + GAP, FH + LABEL_H + GAP
canvas = Image.new('RGB', (cell_w * 2, cell_h * 3), (255, 255, 255))
draw = ImageDraw.Draw(canvas)


def _draw_history(hist_positions):
    """画过去 N 步球位历史(小球链, 越远越小越暗), 返回待移除的 body 列表。
    (2026-08-22 回退: 恢复小半径浅橙版——用户确认该版本视觉风格。)"""
    bodies = []
    n = len(hist_positions)
    for k, pos in enumerate(hist_positions):
        # 距离当前球越远(越靠前)越小、越暗
        t = (k + 1) / (n + 1)          # 1/n..n/(n+1): 越早越小
        radius = 0.012 + 0.010 * (1 - t)
        alpha = 0.35 + 0.5 * (1 - t)
        vs = p.createVisualShape(p.GEOM_SPHERE, radius=radius,
                                 rgbaColor=[0.95, 0.45, 0.10, alpha])
        body = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vs,
                                 basePosition=pos.tolist(),
                                 physicsClientId=cid)
        bodies.append(body)
    return bodies


def render_frame_with_history(path, hist_positions, w=FW, h=FH):
    """渲染一帧: 先画历史球链, 截图, 再清掉。"""
    bodies = _draw_history(hist_positions)
    img = render_frame(path, w=w, h=h)
    for b in bodies:
        p.removeBody(b, physicsClientId=cid)
    return img


for r, (row_label, (sub_a, q_a, ball_a, idx_a), (sub_b, q_b, ball_b, idx_b)) in enumerate(rows):
    y0 = r * cell_h
    draw.text((10, y0 + 6), row_label, fill=(22, 50, 79), font=font)
    draw.text((10, y0 + 38),
              f'{sub_a}  →  {sub_b}', fill=(90, 107, 124), font=font_sm)
    # 左列(起点): 当前球 + 前 5 步历史
    set_arm_q(swing_agent, q_a)
    set_ball(ball_a)
    img_a = render_frame_with_history(f'_tmp_a.png', ball_history(idx_a))
    canvas.paste(img_a, (0, y0 + LABEL_H))
    # 右列(终点)
    set_arm_q(swing_agent, q_b)
    set_ball(ball_b)
    img_b = render_frame_with_history(f'_tmp_b.png', ball_history(idx_b))
    canvas.paste(img_b, (FW + GAP, y0 + LABEL_H))

out_path = os.path.join(args.out, 'swing_6frames.png')
canvas.save(out_path)
print('saved', out_path, canvas.size)
