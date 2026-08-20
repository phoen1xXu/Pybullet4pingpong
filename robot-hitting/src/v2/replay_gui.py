#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""加载保存的 PPO 权重在 pybullet GUI 窗口实时回放, 供玩家观察失败模式。

用法:
  python src/v2/replay_gui.py                    # 缺省自动选最新 runs/*/ppo.zip(PyCharm 直接运行)
  python src/v2/replay_gui.py --ckpt X --episodes 8 --slow 2 --dist baseline

GUI 窗口阻塞运行, 用 ESC/关闭窗口退出(需要手动关 pybullet GUI 窗口)。
实时打印每步: 关节速度指令均值 / reward / 事件(hit=触拍, land=落台)。
"""
import argparse
import os
import sys
import time

import numpy as np

_SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from stable_baselines3 import PPO          # noqa: E402
from src.v2.env import GoogleV1Env         # noqa: E402


def _latest_ckpt():
    """最新 runs 目录的 ppo.zip(按 mtime): PyCharm/直接运行无需传 --ckpt。"""
    runs_dir = os.path.join(_SRC, 'runs')
    cands = []
    if os.path.isdir(runs_dir):
        for d in os.listdir(runs_dir):
            pth = os.path.join(runs_dir, d, 'ppo.zip')
            if os.path.exists(pth):
                cands.append(pth)
    return max(cands, key=os.path.getmtime) if cands else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None,
                    help='PPO zip 权重路径(缺省=自动选最新 runs 目录的 ppo.zip)')
    ap.add_argument('--dist', default='baseline')
    ap.add_argument('--episodes', type=int, default=5)
    ap.add_argument('--slow', type=float, default=1.0, help='放慢倍数(>1 更慢看得清)')
    ap.add_argument('--hz', type=int, default=None,
                    help='决策频率(缺省=clock.ENV_HZ 40; 必须与权重训练时一致!)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    ckpt = args.ckpt or _latest_ckpt()
    if ckpt is None:
        sys.exit('[replay] 未找到任何 runs/*/ppo.zip, 请用 --ckpt 显式指定权重路径')

    env = GoogleV1Env(render=True, with_robot=True, latency=False,
                      randomize=False, dist=args.dist, hz=args.hz)
    try:
        model = PPO.load(ckpt)
        print(f'[replay] loaded {ckpt}  dist={args.dist}  hz={env.hz}  episodes={args.episodes}  slow={args.slow}x', flush=True)
        print('[replay] 注意: pybullet GUI 窗口即视口; 关窗口/结束即退出(会自动 close 释放)', flush=True)

        for ep in range(1, args.episodes + 1):
            obs, _ = env.reset(seed=args.seed + ep)
            ep_r, steps, hit, land = 0.0, 0, False, False
            print(f'\n===== EPISODE {ep} =====', flush=True)
            done = False
            while not done:
                a, _ = model.predict(obs, deterministic=True)
                obs, r, done, trunc, info = env.step(a)
                ep_r += r
                steps += 1
                evs = info.get('events') or []
                if 'PADDLE_ARM' in evs:
                    hit = True
                if 'TABLE_OPP' in evs:
                    land = True
                a_mean = float(np.mean(a))
                ev_r = info.get('event_reward', 0.0)
                tag = '  <== HIT' if 'PADDLE_ARM' in evs else ('  <== LAND' if 'TABLE_OPP' in evs else '')
                print(f'  step={steps:3d} act={a_mean:+.3f} r={r:+6.3f} ev={ev_r:.2f}{tag}', flush=True)
                time.sleep(env.dt_step / max(args.slow, 0.1))
            outcome = info.get('outcome', '?')
            print(f'--- EP {ep} done: steps={steps} r={ep_r:+.3f} hit={hit} land={land} outcome={outcome}', flush=True)
    finally:
        env.close()
        print('[replay] env closed.', flush=True)


if __name__ == '__main__':
    main()
