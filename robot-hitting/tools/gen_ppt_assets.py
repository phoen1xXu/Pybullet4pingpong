# -*- coding: utf-8 -*-
"""为保研 PPT 生成图文素材:
1) 场景截图(pybullet DIRECT 离屏渲染: 台桌 + 机械臂 + 飞行中的球)
2) round4 PPO 训练实证曲线(从 TensorBoard events 提取)
输出到 repo 根/ppt_assets/。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
# Windows 中文字体(缺省 DejaVu 无 CJK 字形, 标题会成方块)
for _f in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'):
    if any(_f.lower() in f.name.lower() for f in fm.fontManager.ttflist):
        matplotlib.rcParams['font.sans-serif'] = [_f, 'DejaVu Sans']
        break
matplotlib.rcParams['axes.unicode_minus'] = False

OUT = os.path.join(ROOT, 'ppt_assets')
os.makedirs(OUT, exist_ok=True)

# ---------------- 1. 场景截图 ----------------
from src.v2.env import GoogleV1Env  # noqa: E402

env = GoogleV1Env(render=False, with_robot=True, dist='baseline', shape='gauss',
                  latency=False, randomize=False)
cid = env.cid

# 复位并推进几帧, 让球处于飞行中
env.reset(seed=40)


def advance(n):
    for _ in range(n):
        env.step(np.zeros(8))


def shot(name, eye, target, fov=50):
    view = p.computeViewMatrix(eye, target, [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(fov, 16 / 9, 0.05, 30)
    w, h, img, depth, seg = p.getCameraImage(
        1280, 720, viewMatrix=view, projectionMatrix=proj,
        physicsClientId=cid)
    arr = np.asarray(img, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
    import matplotlib.image as mpimg
    mpimg.imsave(os.path.join(OUT, name), arr)
    print('saved', name)


import pybullet as p  # noqa: E402

# 全景 3/4 视角(台桌在原点, 机械臂在 y=-2.5 一侧)
advance(6)
shot('scene_hero.png', [2.6, -4.2, 2.2], [0.0, -0.9, 0.8], fov=45)
# 近景: 球接近拍面时, 从臂侧上方俯拍
advance(10)
shot('scene_closeup.png', [1.5, -0.6, 1.5], [0.25, -1.75, 0.85], fov=42)

# ---------------- 2. round4 训练实证曲线 ----------------
from tensorboard.backend.event_processing import event_accumulator  # noqa: E402

evdir = os.path.join(ROOT, 'runs', 'googlev1_ppo_40hz_20260820_223157_round4',
                     'tensorboard', 'ppo_baseline_seed0_1')
ea = event_accumulator.EventAccumulator(evdir)
ea.Reload()


def curve(tag):
    es = ea.Scalars(tag)
    x = [e.step for e in es]
    y = [e.value for e in es]
    # 平滑(每 200 点取均值)
    n = 200
    xs, ys = [], []
    for i in range(0, len(y), n):
        xs.append(x[i])
        ys.append(np.mean(y[i:i + n]))
    return xs, ys


fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
specs = [
    ('rollout/ep_len_mean', 'episode 长度(步)', '#028090'),
    ('rollout/ep_rew_mean', '回合奖励', '#B85042'),
    ('task/hit_rate', '触球率 hit', '#2C5F2D'),
    ('task/land_rate', '回球落台率 land', '#6D2E46'),
]
for ax, (tag, title, color) in zip(axes.flat, specs):
    xs, ys = curve(tag)
    ax.plot(xs, ys, color=color, lw=2)
    ax.set_title(title, fontsize=12, loc='left')
    ax.grid(alpha=0.3)
    ax.set_xlabel('训练步数', fontsize=9)
    ax.tick_params(labelsize=9)
fig.suptitle('round4 PPO 训练实证(40Hz, 软碰撞): 存活窗口打开但零触球', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(OUT, 'train_round4.png'), dpi=130)
print('saved train_round4.png')
