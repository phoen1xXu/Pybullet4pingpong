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

# Windows 双 OpenMP 冲突防御(实测 round2/2b 在 40-70k 步概率原生崩溃 exit 139):
# torch libiomp5md 与 numpy OpenBLAS 各拉一个 OpenMP 运行时互踩内存; 单线程化后
# round2c 80k 步完整跑通。必须在 import numpy/torch 之前设置; setdefault 保留命令
# 行显式覆盖。
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

from src.v2.clock import ENV_HZ
from src.v2.env import DISTRIBUTIONS, GoogleV1Env  # noqa: E402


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


class PeriodicSaveCallback(BaseCallback):
    """每 every_n_steps 存盘到 checkpoints/: ppo_{steps}.zip + latest.zip(覆盖)。

    崩溃恢复/续跑用: 原生崩溃(SIGSEGV)进程直接死掉, 本回调保证最多损失
    every_n_steps 步的进度; 监管启动器(train_ppo_supervised.py)用 latest.zip 续跑。
    """

    def __init__(self, ckpt_dir, every_n_steps=10000):
        super().__init__()
        self.ckpt_dir = ckpt_dir
        self.every = max(int(every_n_steps), 500)
        self._last = 0

    def _on_step(self):
        if self.num_timesteps - self._last >= self.every:
            self._last = self.num_timesteps
            path = os.path.join(self.ckpt_dir, f'ppo_{self.num_timesteps}.zip')
            self.model.save(path)
            self.model.save(os.path.join(self.ckpt_dir, 'latest.zip'))
        return True


def make_env(dist='baseline', latency=False, randomize=False, with_robot=True, **kw):
    """返回一个可用的 GoogleV1Env(已 native, 无需包装)。

    latency/randomize 默认关(简化先行, 2026-08-20 决议): 先聚焦"碰撞判定 + 稀疏奖励"
    下能否学出接球; 论文口径(开/开)用 --latency --randomize 显式开启, 留作消融台对比。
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
    ap.add_argument('--latency', action='store_true', help='开延迟注入(论文口径; 默认关)')
    ap.add_argument('--randomize', action='store_true', help='开域随机化(论文口径; 默认关)')
    ap.add_argument('--hz', type=int, default=None,
                    help='决策频率(缺省=clock.ENV_HZ 40; 非缺省权重为 {hz}hz, 目录名会标注)')
    ap.add_argument('--save-every', type=int, default=10000,
                    help='周期存盘步数间隔(崩溃恢复粒度; 0=只存最终权重)')
    ap.add_argument('--run-dir', default=None,
                    help='固定 run 目录(监管续跑时覆盖时间戳命名, 保持目录/TB 一致)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    hz = args.hz or ENV_HZ
    env = make_env(dist=args.dist, latency=args.latency,
                   randomize=args.randomize, hz=hz)
    env.reset(seed=args.seed)
    print(f'[train] hz={hz} substeps={env.substeps} max_episode_steps={env.max_episode_steps} '
          f'latency={args.latency} randomize={args.randomize}', flush=True)

    tag = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    suffix = f'_{args.name}' if args.name else ''
    run_dir = (args.run_dir if args.run_dir
               else os.path.join('runs', f'googlev1_ppo_{hz}hz_{tag}{suffix}'))
    os.makedirs(run_dir, exist_ok=True)
    save_path = os.path.join(run_dir, 'ppo')
    ckpt_dir = os.path.join(run_dir, 'checkpoints')
    done_marker = os.path.join(run_dir, 'DONE.txt')
    if args.resume and os.path.exists(done_marker):
        os.remove(done_marker)                   # 续跑重新开始, 旧完成标记作废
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
    callbacks = [TaskMetricsCallback()]
    if args.save_every > 0:
        os.makedirs(ckpt_dir, exist_ok=True)
        callbacks.append(PeriodicSaveCallback(ckpt_dir, args.save_every))
    try:
        model.learn(total_timesteps=args.timesteps,
                    reset_num_timesteps=(args.resume is None),
                    tb_log_name=tb_name,
                    callback=callbacks)
        model.save(save_path)
        open(done_marker, 'w', encoding='utf-8').write('ok')
        print(f'saved → {save_path}.zip  (DONE)', flush=True)
    except KeyboardInterrupt:
        # 手动中断也落盘, 保证可 --resume 续跑(监管循环会把中断当普通重启)
        model.save(save_path)
        print(f'手动中断, 已存 → {save_path}.zip (可续跑)', flush=True)
        raise
    finally:
        env.close()


if __name__ == '__main__':
    main()
