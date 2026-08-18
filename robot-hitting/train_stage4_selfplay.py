# scripts/train_stage4_selfplay_fixed.py
"""Stage 4A: 双臂自对弈，单策略共享（A/B 同一套权重）。

vs 旧版的关键修复：
  1. 【致命】加载 Stage 3 的 VecNormalize。旧版直接 DummyVecEnv，
     策略收到未归一化 obs，行为完全崩坏 —— 这是 90% missed 的主因。
  2. launcher 分布对齐 Stage 3，reset 时的来球不再是陌生分布。
  3. 不加载 Stage 3 replay buffer：v4 奖励函数与 v3 完全不同
     (R_MISS=-2, rally bonus 最高 +23)，旧样本的 reward 标签会毒化 critic。
  4. 修正 callback 的多环境索引 bug。
"""
import os
import sys
from collections import Counter, deque
from datetime import datetime
import torch as th
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv,
                                              VecNormalize)

from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
from src.scene_setup import BallisticBallLauncher

# ==================== CONFIG ====================
from src.config import TABLE_GEOMETRY
TABLE_W, TABLE_L = TABLE_GEOMETRY.width, TABLE_GEOMETRY.length
LAUNCH_X_RANGE = (-0.48 * TABLE_W,  0.48 * TABLE_W)
LAUNCH_Y_RANGE = (-0.45 * TABLE_L, -0.20 * TABLE_L)
TARGET_X_RANGE = (-0.50, 0.50)
TARGET_Y_RANGE = (0.45, 1.05)

RESUME_FROM    = 'runs/sac_stage4b_target/final_model.zip'
RESUME_VECNORM = 'runs/sac_stage4b_target/vec_normalize.pkl'

RUN_NAME        = 'sac_stage4b_spread'
TOTAL_TIMESTEPS = 80_000
N_ENVS          = 4
SINGLE_PROCESS  = False      # 调试时改 True

LEARNING_RATE    = 1e-4    # 热启动，别冲太猛
BUFFER_SIZE      = 300_000
BATCH_SIZE       = 256
LEARNING_STARTS  = 5_000
CHECKPOINT_EVERY = 10_000
LOG_EVERY_STEPS  = 500
# ================================================


class RallyLogger(BaseCallback):
    """滚动统计 outcome 分布、rally 长度、落点跟踪误差与 target 跟踪斜率。"""

    def __init__(self, window=300, verbose=0):
        super().__init__(verbose)
        self.outcomes = deque(maxlen=window)
        self.rallies = deque(maxlen=100)
        self.track_err = deque(maxlen=200)
        self.lands = deque(maxlen=200)
        self.targets = deque(maxlen=200)
        self._n = 0

    def _on_step(self):
        infos = self.locals.get('infos', [])
        dones = self.locals.get('dones', [])
        for i, info in enumerate(infos):
            if 'outcome' in info:
                self.outcomes.append(info['outcome'])
            if 'land_xy' in info and 'target_2d' in info:
                self.lands.append(info['land_xy'])
                self.targets.append(info['return_target_2d'])
                self.track_err.append(
                    float(np.linalg.norm(np.array(info['land_xy'])
                                         - np.array(info['return_target_2d']))))
            if i < len(dones) and dones[i]:
                self.rallies.append(int(info.get('rally_length', 0)))

        self._n += 1
        if self._n % LOG_EVERY_STEPS:
            return True

        if self.outcomes:
            total = len(self.outcomes)
            c = Counter(self.outcomes)
            for k in ['hit_and_land_opponent', 'hit_but_out', 'hit_but_net',
                      'hit_but_land_self', 'hit_but_no_land', 'missed',
                      'missed_far_from_traj', 'missed_insufficient_time']:
                self.logger.record(f'outcome/{k}', c.get(k, 0) / total)
            self.logger.record('outcome/success_rate',
                               c.get('hit_and_land_opponent', 0) / total)
        if self.rallies:
            self.logger.record('rally/mean', float(np.mean(self.rallies)))
            self.logger.record('rally/max', int(np.max(self.rallies)))
            self.logger.record('rally/p90',
                               float(np.percentile(self.rallies, 90)))
        if len(self.lands) > 20:
            arr = np.array(self.lands)
            self.logger.record('land/std_x', float(arr[:, 0].std()))
            self.logger.record('land/std_y', float(arr[:, 1].std()))
            self.logger.record('land/track_err', float(np.mean(self.track_err)))

            tgt = np.array(self.targets)
            if len(tgt) > 30:
                for j, ax in enumerate('xy'):
                    t, l = tgt[:, j], arr[:, j]
                    if t.std() > 1e-6:
                        self.logger.record(f'land/slope_{ax}',
                                           float(np.polyfit(t, l, 1)[0]))
                        self.logger.record(f'land/corr_{ax}',
                                           float(np.corrcoef(t, l)[0, 1]))
        return True



def make_env(seed=0, render_mode=None):
    def _init():
        # spawn 子进程里必须重设类属性
        BallisticBallLauncher.TARGET_X_RANGE = LAUNCH_X_RANGE
        BallisticBallLauncher.TARGET_Y_RANGE = LAUNCH_Y_RANGE
        HittingEnvV4SelfPlay.TARGET_X_RANGE = TARGET_X_RANGE  # 新增
        HittingEnvV4SelfPlay.TARGET_Y_RANGE = TARGET_Y_RANGE  # 新增
        HittingEnvV4SelfPlay.R_LANDING_PRECISION_DECAY = 3.5  # 新增
        HittingEnvV4SelfPlay.R_LANDING_PRECISION_SCALE = 35.0  # 新增

        env = HittingEnvV4SelfPlay(render_mode=render_mode, verbose=False)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def main():
    run_name = RUN_NAME or datetime.now().strftime('sac_%Y%m%d_%H%M%S')
    log_dir = os.path.join('runs', run_name)
    os.makedirs(log_dir, exist_ok=True)

    for pth in (RESUME_FROM, RESUME_VECNORM):
        if not os.path.exists(pth):
            raise FileNotFoundError(f'找不到 {pth} —— 请改脚本顶部路径')

    print('[stage4] 双臂自对弈 / 单策略共享')
    print(f'[stage4]   launch X = {LAUNCH_X_RANGE}')
    print(f'[stage4]   launch Y = {LAUNCH_Y_RANGE}')
    print(f'[stage4]   log_dir  = {log_dir}')

    env_fns = [make_env(seed=i) for i in range(N_ENVS)]
    if SINGLE_PROCESS or N_ENVS == 1:
        vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = SubprocVecEnv(env_fns, start_method='spawn')

    # ---- 加载 Stage 4A 的 VecNormalize，并修复 target 通道 ----
    print(f'[stage4b] loading VecNormalize from {RESUME_VECNORM}')
    vec_env = VecNormalize.load(RESUME_VECNORM, vec_env)
    vec_env.training = True
    vec_env.norm_reward = False

    # Stage 4A 用固定目标跑了 150k 步，7/8 维的运行方差被压向 0
    # 按均匀分布解析值复原：U(a,b) → mean=(a+b)/2, var=(b-a)^2/12
    for dim, (lo, hi) in ((7, TARGET_X_RANGE), (8, TARGET_Y_RANGE)):
        vec_env.obs_rms.mean[dim] = (lo + hi) / 2.0
        vec_env.obs_rms.var[dim] = (hi - lo) ** 2 / 12.0

    print('[stage4b] obs_rms.mean =', np.round(vec_env.obs_rms.mean, 4))
    print('[stage4b] obs_rms.var  =', np.round(vec_env.obs_rms.var, 4))

    print(f'[stage4b] resuming model from {RESUME_FROM}')

    model = SAC.load(
        RESUME_FROM,
        env=vec_env,
        tensorboard_log=log_dir,
        custom_objects={
            'learning_rate':   LEARNING_RATE,
            'lr_schedule':     lambda _: LEARNING_RATE,
            'buffer_size':     BUFFER_SIZE,
            'batch_size':      BATCH_SIZE,
            'learning_starts': LEARNING_STARTS,
        },
    )
    # ↓ 紧接着加这段
    if model.ent_coef_optimizer is not None:
        with th.no_grad():
            model.log_ent_coef.fill_(float(np.log(0.05)))
        print('[stage4b] ent reset → coef=0.05, target_entropy=',
              model.target_entropy)

    print('[stage4b] replay buffer 从零开始')
    print('[stage4] replay buffer 从零开始（v4 奖励与 v3 不同，旧样本不能用）')

    callbacks = [
        CheckpointCallback(
            save_freq=max(CHECKPOINT_EVERY // N_ENVS, 1),
            save_path=os.path.join(log_dir, 'ckpts'),
            name_prefix='sac',
            save_vecnormalize=True,
        ),
        RallyLogger(window=300),
    ]

    print(f'[stage4] tensorboard --logdir {log_dir}')
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=True,
        log_interval=4,
    )

    model.save(os.path.join(log_dir, 'final_model'))
    vec_env.save(os.path.join(log_dir, 'vec_normalize.pkl'))
    print(f'[stage4] done → {log_dir}')


if __name__ == '__main__':
    main()
