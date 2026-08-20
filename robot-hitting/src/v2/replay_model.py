#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""加载已保存的 RL 模型权重并可视化(即插即用: 粘贴权重路径即可跑)。

用法:
  1. 把下面 CKPT 改成你的权重 zip 路径(或运行 --ckpt 传入):
       CKPT = r"runs\\googlev1_ppo_xxx\\ppo.zip"
  2. 运行:
       python src/v2/replay_model.py                 # 用脚本顶部 CKPT
       python src/v2/replay_model.py --ckpt <路径>    # 或命令行传

模式(--mode):
  gui    [默认] 弹 pybullet GUI 窗口, 实时看机器人动作/球路径/事件
  plot   离屏 matplotlib 出图(球轨迹+拍位+每步 reward/事件), 不弹窗口, 存 png
  both   gui 后自动出图
其他: --dist 发球档(默认 fixed_reachable 固定单发球) --episodes 集数 --slow 放慢倍数

环境默认: 关延迟/关随机化(与训练简化口径一致), 软限位默认开启(控制层)。
"""
import argparse
import os
import sys
import time

import numpy as np

# ──────────────── 改这里(相对 repo 根 robot-hitting/ 的路径即可) ────────────────
CKPT = r"runs\googlev1_ppo_20260820_153127_relabel_ppo\ppo.zip"
# 说明: 相对路径会自动接到 repo 根(含子目录 robot-hitting/)下, 与当前工作目录(cwd)无关,
# 因此在 PyCharm/终端里跑都有效。也支持绝对路径。
# ─────────────────────────────────────────

_SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from stable_baselines3 import PPO          # noqa: E402
from src.v2.env import GoogleV1Env         # noqa: E402

ENV_HZ = 20
DT = 1.0 / ENV_HZ


def run_episode(env, model, collect_plot=False, slow=0.0):
    """跑一集, 返回 (总奖励, 步数, 命中, 落台, outcome, 轨迹dict)。

    slow>0 时按 20Hz 真实时长(除以 slow)节流, 用于 GUI 实时回放;
    slow<=0(默认)不节流, 供 plot 模式快速离屏出图。
    """
    obs, _ = env.reset()
    ep_r, steps, hit, land = 0.0, 0, False, False
    trace = {'ball': [], 'paddle': [], 'rew': [], 'ev': [], 'evt': []}
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, done, trunc, info = env.step(a)
        if slow > 0:
            time.sleep(DT / slow)
        ep_r += r
        steps += 1
        evs = info.get('events') or []
        if 'PADDLE_ARM' in evs:
            hit = True
        if 'TABLE_OPP' in evs:
            land = True
        if collect_plot:
            bid = env.ball_id
            if bid is not None:
                trace['ball'].append(np.array(env.pb.getBasePositionAndOrientation(bid,
                                                         physicsClientId=env.cid)[0]).copy())
            if env.robot_id is not None:
                ls = env.pb.getLinkState(env.robot_id, env._paddle_link_idx,
                                         physicsClientId=env.cid)[0]
                trace['paddle'].append(np.array(ls).copy())
            trace['rew'].append(float(r))
            trace['ev'].append(info.get('event_reward', 0.0))
            trace['evt'].append(evs)
    outcome = info.get('outcome', '?')
    return dict(r=ep_r, steps=steps, hit=hit, land=land, outcome=outcome, trace=trace)


def mode_gui(env, model, episodes, slow):
    print(f'[gui] 窗口即视口; 关窗口/结束即退出(自动 close)。episodes={episodes} slow={slow}x', flush=True)
    for ep in range(1, episodes + 1):
        res = run_episode(env, model, collect_plot=False, slow=slow)
        tag = f"HIT={res['hit']} LAND={res['land']} "
        print(f'=== EP{ep} {tag}r={res["r"]:+.3f} steps={res["steps"]} outcome={res["outcome"]} ===', flush=True)
        time.sleep(0.3)   # 集间暂停, 看清边界


def mode_plot(env, model, episodes, out_dir, show):
    import matplotlib
    matplotlib.use('TkAgg' if show else 'Agg')
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    for ep in range(1, episodes + 1):
        res = run_episode(env, model, collect_plot=True)
        tr = res['trace']
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, (i, j), lab in ((axes[0], (0, 2), '侧视 yz'), (axes[1], (0, 1), '俯视 xy')):
            if tr['ball']:
                b = np.array(tr['ball'])
                ax.plot(b[:, i], b[:, j], 'b.-', lw=0.8, label='球', alpha=0.7)
            if tr['paddle']:
                p_ = np.array(tr['paddle'])
                ax.plot(p_[:, i], p_[:, j], 'r.-', lw=0.8, label='拍心', alpha=0.7)
            ax.set_title(lab)
            ax.legend(); ax.grid(alpha=0.3); ax.axis('equal')
        fig.suptitle(f'EP{ep}  r={res["r"]:+.3f}  steps={res["steps"]}  '
                     f'HIT={res["hit"]}  LAND={res["land"]}  {res["outcome"]}')
        path = os.path.join(out_dir, f'ep_{ep:02d}.png')
        fig.savefig(path, dpi=110)
        print(f'[plot] 已保存 {path}', flush=True)
        if show:
            plt.show()
        else:
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=CKPT, help='权重 zip 路径(默认用脚本顶部 CKPT)')
    ap.add_argument('--mode', default='gui', choices=['gui', 'plot', 'both'])
    ap.add_argument('--dist', default='fixed_reachable')
    ap.add_argument('--episodes', type=int, default=5)
    ap.add_argument('--slow', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='runs/replay_out')
    ap.add_argument('--show', action='store_true', help='plot 模式弹窗显示')
    args = ap.parse_args()

    if not args.ckpt or not os.path.exists(args.ckpt):
        # 相对路径 → 接 repo 根(derived from 脚本位置), 使 cwd 无关(PyCharm/终端皆可)
        if args.ckpt and not os.path.isabs(args.ckpt):
            rel = os.path.join(_SRC, args.ckpt)
            if os.path.exists(rel):
                args.ckpt = rel
    if not args.ckpt or not os.path.exists(args.ckpt):
        sys.exit(f'找不到权重: {args.ckpt!r}。请把脚本顶部 CKPT 改成你的 ppo.zip 路径, 或用 --ckpt。')
    print(f'[replay] ckpt={args.ckpt}\n         dist={args.dist} mode={args.mode} episodes={args.episodes} '
          f'slow={args.slow}x\n         软限位=默认开启', flush=True)

    env = GoogleV1Env(render=(args.mode in ('gui', 'both')), with_robot=True,
                      latency=False, randomize=False, dist=args.dist)
    if args.mode in ('gui', 'both'):
        # 禁用 pybullet 实时仿真: 否则 GUI 自行推进会与 env.step+sleep 叠加, 播放过快。
        # 禁掉后时间完全由 mode_gui 里的 time.sleep 控制, --slow 才是真实倍速。
        env.pb.setRealTimeSimulation(0, physicsClientId=env.cid)
    try:
        model = PPO.load(args.ckpt)
        if args.mode in ('gui', 'both'):
            mode_gui(env, model, args.episodes, args.slow)
        if args.mode in ('plot', 'both'):
            mode_plot(env, model, args.episodes, args.out, args.show)
    finally:
        env.close()
        print('[replay] env closed.', flush=True)


if __name__ == '__main__':
    main()
