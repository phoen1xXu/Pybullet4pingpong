# -*- coding: utf-8 -*-
"""三段式挥拍三联图(方案 C): 每阶段起始帧(半透明)+结束帧(实景)叠加, 一张三联 PNG。

- 关键: 阶段间共享边界帧 —— approach 末 = swing 首, swing 末 = follow 首。
  每联只叠加"本阶段"的起/末两帧(相邻联共享该边界帧, 视觉连续)。
- 渲染: 每帧用 PIL 以 alpha=0.5(起)和 alpha=1.0(末)叠加到白底,
  图中"淡影→实拍"= 该阶段拍子运动方向。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/gen_swing_phases.py --episodes 3
  输出: ppt_assets/swing_phases_3panel.png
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

# ---- 全局物理步计数 + 每步记录球位 ----
step_ctr = [0]
_recorded = []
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
    phases.append((name, start, end, agent, frames))
    _call_ctr[0] += 1


base._execute_joint_interp = _interp_patched   # ⚠ 挂补丁(3panel 曾漏掉这行)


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


# ---- 跑 episodes, 选 swing 位移最大的完整三段 ----
best = None
best_swing_move = -1.0
for ep in range(args.episodes):
    _recorded.clear()
    step_ctr[0] = 0
    n = run_episode()
    print(f'ep{ep}: steps={n}')
    for i in range(len(phases) - 2):
        a, s, f = phases[i], phases[i + 1], phases[i + 2]
        if a[0] == 'approach' and s[0] == 'swing' and f[0] == 'follow':
            if s[4] and f[4]:
                move = float(np.linalg.norm(s[4][0] - s[4][-1]))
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
print(f'best: approach[{a_ph[1]},{a_ph[2]}] swing[{s_ph[1]},{s_ph[2]}] '
      f'follow[{f_ph[1]},{f_ph[2]}] active={swing_agent} '
      f'(recorded {len(_recorded)} steps)')

# ---- 相机(拍子特写: 拉近+聚焦拍-球区域, 运动位移在画面中占比更大) ----
view = p.computeViewMatrix([1.1, -1.9, 1.7], [0.15, -1.85, 1.05], [0, 0, 1])
proj = p.computeProjectionMatrixFOV(36, 16 / 9, 0.05, 30)
W, H = 1280, 720


def render_png(path, w=W, h=H):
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


def ball_at(step_end):
    """相位末帧球位。"""
    idx = step_end - 1
    if 0 <= idx < len(_recorded):
        return _recorded[idx][1]
    return None


def ball_closest(start, end):
    """相期间球离拍面最近的记录帧球位(击球瞬间)。"""
    rid, jidx, pidx = _get_arm(swing_agent)
    best_d, best_pos = 1e9, None
    for idx in range(start, min(end, len(_recorded))):
        bp = _recorded[idx][1]
        if bp is None:
            continue
        pad = p.getLinkState(rid, pidx, physicsClientId=cid)[0]
        d = float(np.linalg.norm(bp - np.asarray(pad)))
        if d < best_d:
            best_d, best_pos = d, bp
    return best_pos


# ---- 渲染: 每联 = 起始帧 50% + 结束帧 100% 叠加；帧内球位用阶段末帧(击球联用最近帧) ----
# 关键: 相邻联共享边界帧(approach末=swing首, swing末=follow首), 视觉连续
panel_imgs = []


def make_panel(ph, ball_pos, alpha=0.80):
    """结束帧权重 0.80: 实拍清晰, 残影 20% 只留运动方向暗示(0.72 时
    残影过浓像两张图错位叠加, 偏乱)。"""
    q_start, q_end = ph[4][0], ph[4][-1]
    # 起始帧 + 结束帧, 直接按比例 blend(结束帧占 alpha):
    # ⚠ 不能用 alpha_composite —— 两帧 alpha 通道都是 255(不透明),
    # 合成结果就是 img_end 本身, 淡影会被完全覆盖(此前 bug: 图里只见一帧)
    set_arm_q(swing_agent, q_start)
    set_ball(ball_pos)
    img_start = render_png('_tmp.png').convert('RGB')
    set_arm_q(swing_agent, q_end)
    img_end = render_png('_tmp.png').convert('RGB')
    out = Image.blend(img_start, img_end, alpha)
    return out


# 帧内球位: 每联末帧(击球联用最近帧)
b_approach = ball_at(a_ph[2])
b_swing = ball_closest(s_ph[1], s_ph[2])
b_follow = ball_at(f_ph[2])
# 相邻联共享边界帧 → 渲染时不能重复 reset; 直接逐联渲染
panels = [
    make_panel(a_ph, b_approach),
    make_panel(s_ph, b_swing),
    make_panel(f_ph, b_follow),
]

# ---- 拼三联(纵三联, 每联加阶段标签) ----
from PIL import ImageDraw, ImageFont
try:
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 36)  # 微软雅黑
except Exception:
    font = ImageFont.load_default()

labels = ['接近 (approach)', '加速击球 (swing)', '跟随 (follow)']
gap = 8
total_h = H * 3 + gap * 2 + 56
canvas = Image.new('RGB', (W, total_h), (255, 255, 255))
draw = ImageDraw.Draw(canvas)
y = 0
for lbl, img in zip(labels, panels):
    draw.text((20, y + 10), lbl, fill=(22, 50, 79), font=font)
    canvas.paste(img, (0, y + 56))
    y += H + gap

out_path = os.path.join(args.out, 'swing_phases_3panel.png')
canvas.save(out_path)
print('saved', out_path, canvas.size)
