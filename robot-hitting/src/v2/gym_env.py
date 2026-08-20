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
from stable_baselines3.common.callbacks import BaseCallback

_SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from src.v2.env import DISTRIBUTIONS, GoogleV1Env  # noqa: E402

ENV_HZ = 20
DT_STEP = 1.0 / ENV_HZ


class TaskMetricsCallback(BaseCallback):
    """把回球任务指标写进 TensorBoard(在 SB3 默认标量之外)。

    SB3 只记录标准 PPO 量(ep_rew_mean/ep_len/value_loss 等), 本回调补录任务语义指标,
    全部按 episode 维度聚合, 在每个回合结束时写入 writer:
      hit_rate        : 触拍(PADDLE_ARM)回合比例
      land_rate       : 落对侧台(TABLE_OPP)回合比例
      event_reward    : 纯事件奖励(2.0 = hit+land, 评估口径)
      outcome_win_rate: 胜率(终局 DONE_P1_WINPOINT 比例)
    前 1000 步自检不写(collect_rollout 的 reset 无意义首帧), 之后每 episode 结尾写。
    """

    def __init__(self, filename_suffix='_task', verbose=0):
        super().__init__(verbose)
        self._n_win = 0
        self._es = 0            # 已结算回合数
        self._ep_hit = False
        self._ep_land = False
        self._ep_ev = 0.0

    def _on_training_start(self):
        for name in ('hit_rate', 'land_rate', 'event_reward', 'outcome_win_rate'):
            self.logger.record(f'task/{name}', 0.0)

    def _on_step(self):
        infos = self.locals.get('infos') or []
        dones = self.locals.get('dones') or []
        for info, done in zip(infos, dones):
            evs = info.get('events') or []
            if 'PADDLE_ARM' in evs:
                self._ep_hit = True
            if 'TABLE_OPP' in evs:
                self._ep_land = True
            self._ep_ev = info.get('event_reward', self._ep_ev)
            if done:
                # sb3 每轮 rollout 末尾有一个不做决策的 reset, info 为空; 只结算有终局的回合
                if info:
                    self._es += 1
                    if info.get('outcome') == 'DONE_P1_WINPOINT':
                        self._n_win += 1
                    self.logger.record('task/hit_rate', float(self._ep_hit))
                    self.logger.record('task/land_rate', float(self._ep_land))
                    self.logger.record('task/event_reward', self._ep_ev)
                    self.logger.record('task/outcome_win_rate',
                                       self._n_win / max(self._es, 1))
                self._ep_hit = False
                self._ep_land = False
                self._ep_ev = 0.0
        return True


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
    # TensorBoard 日志根: 统一落在 run_dir/tensorboard, 无论 tb_log_name 如何
    # (SB3 会写成 tensorboard/<tb_log_name>/events...), 用 --logdir run_dir/tensorboard 即看。
    tb_log_root = os.path.join(run_dir, 'tensorboard')
    os.makedirs(tb_log_root, exist_ok=True)

    if args.resume:
        # 换发球档课程进阶: 从旧权重续跑, 新 env(dist) 承载新 MDP
        model = PPO.load(args.resume, env=env, seed=args.seed,
                         tensorboard_log=tb_log_root)
        print(f'resumed from {args.resume} → 新 dist={args.dist}', flush=True)
    else:
        model = PPO('MlpPolicy', env, n_steps=256, batch_size=128, n_epochs=8,
                    learning_rate=3e-4, gamma=0.995, gae_lambda=0.97,
                    ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                    tensorboard_log=tb_log_root,
                    seed=args.seed, verbose=1)

    tb_name = f'ppo_{args.dist}_seed{args.seed}'
    try:
        model.learn(total_timesteps=args.timesteps,
                    reset_num_timesteps=(args.resume is None),
                    tb_log_name=tb_name,
                    callback=TaskMetricsCallback())
        model.save(save_path)
        print(f'saved → {save_path}.zip', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
