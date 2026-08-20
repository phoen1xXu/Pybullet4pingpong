# src/v2/gym_env.py — sb3/Gymnasium 训练入口(对照算法, 复用已有 GoogleV1Env)
"""sb3 PPO 回球任务训练(对照算法; BGS 主训练见 train_bgs_v5.py)。

GoogleV1Env 已是 Gymnasium native(reset/step/observation_space/action_space),
此处只做实例化 + PPO 训练/续跑入口。`dist` 选发球档(DISTRIBUTIONS), 天然支持
"发球课程"切档: PPO 学 π(a|s), 一个策略可区分多档发球, 亦可逐档课程进阶。
"""

import argparse
import datetime
import os
import sys

import numpy as np
from stable_baselines3 import PPO

_SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from src.v2.env import DISTRIBUTIONS, GoogleV1Env  # noqa: E402

ENV_HZ = 20
DT_STEP = 1.0 / ENV_HZ


def make_env(dist='baseline', latency=True, randomize=True, with_robot=True, **kw):
    """返回一个可用的 GoogleV1Env(已 native, 无需包装)。

    latency/randomize 透传(论文口径默认开; 训练简化可传 False)。
    """
    return GoogleV1Env(render=False, with_robot=with_robot, dist=dist,
                       latency=latency, randomize=randomize, **kw)


def main():
    ap = argparse.ArgumentParser(description='V2 sb3 PPO 回球任务训练(对照算法)')
    ap.add_argument('--dist', default='baseline', choices=sorted(DISTRIBUTIONS.keys()),
                    help='发球分布档(DISTRIBUTIONS 键)')
    ap.add_argument('--timesteps', type=int, default=100_000)
    ap.add_argument('--resume', default=None, help='续跑: 已保存的 PPO zip 路径')
    ap.add_argument('--name', default=None, help='runs 目录名后缀')
    ap.add_argument('--no-latency', action='store_true', help='关延迟注入(训练简化)')
    ap.add_argument('--no-randomize', action='store_true', help='关域随机化(训练简化)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    env = make_env(dist=args.dist, latency=not args.no_latency,
                   randomize=not args.no_randomize)
    env.reset(seed=args.seed)

    tag = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    suffix = f'_{args.name}' if args.name else ''
    run_dir = os.path.join('runs', f'googlev1_ppo_{tag}{suffix}')
    os.makedirs(run_dir, exist_ok=True)
    save_path = os.path.join(run_dir, 'ppo')

    if args.resume:
        # 换发球档课程进阶: 从旧权重续跑, 新 env(dist) 承载新 MDP
        model = PPO.load(args.resume, env=env, seed=args.seed)
        print(f'resumed from {args.resume} → 新 dist={args.dist}', flush=True)
    else:
        model = PPO('MlpPolicy', env, n_steps=256, batch_size=128, n_epochs=8,
                    learning_rate=3e-4, gamma=0.995, gae_lambda=0.97,
                    ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                    seed=args.seed, verbose=1)

    try:
        model.learn(total_timesteps=args.timesteps,
                    reset_num_timesteps=(args.resume is None))
        model.save(save_path)
        print(f'saved → {save_path}.zip', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
