"""SAC Stage 3: target 随机化训练.

从 Stage 2a (sac_stage2a_wide) 热启动. 目标:
  - obs 后 3 维 (target) 从"死通道"变成"活通道"
  - 指哪打哪, 覆盖对方半台大部分区域
  - 顺带修复 Stage 2a 系统性打短 27cm 的问题 (通过 precision decay 3→5)

改动:
  1. 每次 reset 随机采 target ∈ X:[-0.4, +0.4], Y:[+0.3, +1.3]
  2. R_LANDING_PRECISION_DECAY: 3.0 → 5.0 (惩罚更陡, 逼精度)
  3. 保持 Stage 2a 的宽 launch 分布 (来球接球能力不能丢)
  4. 复用 Stage 2a 的 VecNormalize, training=True 让 target 维统计自适应
"""
import os
import sys
from datetime import datetime
from collections import Counter, deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from src.hitting_env_v3 import HittingEnvV3
from src.scene_setup import BallisticBallLauncher


# ==================== CONFIG ====================
from src.config import TABLE_GEOMETRY
TABLE_W = TABLE_GEOMETRY.width
TABLE_L = TABLE_GEOMETRY.length

# --- 来球 (launch) 分布: 沿用 Stage 2a 宽范围, 保护接球能力 ---
LAUNCH_X_RANGE = (-0.48 * TABLE_W,  0.48 * TABLE_W)
LAUNCH_Y_RANGE = (-0.45 * TABLE_L, -0.20 * TABLE_L)

# --- Target (击球目标) 分布: 对方半台, y > 0 ---
TARGET_X_RANGE = (-0.40, 0.40)   # 台面宽 ±0.76m, 取 ~53% 中间区域
TARGET_Y_RANGE = ( 0.30, 1.30)   # 对方半台深度 (0 = 网, 1.37 = 底线)

# --- 奖励调整 ---
PRECISION_DECAY = 5.0   # was 3.0
PRECISION_SCALE = 30.0  # 保持不变

# --- 训练超参 ---
TOTAL_TIMESTEPS = 80_000
N_ENVS          = 4
SINGLE_PROCESS  = False
RUN_NAME        = 'sac_stage3_target_random'

RESUME_FROM        = 'runs/sac_stage2a_wide/final_model.zip'
RESUME_VECNORM     = 'runs/sac_stage2a_wide/vec_normalize.pkl'
RESUME_REPLAY_BUF  = 'runs/sac_stage2a_wide/replay_buffer.pkl'

# 微调 lr, 但 target 是全新任务, 给的比 Stage 2a (1e-4) 略高一点
LEARNING_RATE    = 2e-4
BUFFER_SIZE      = 300_000
BATCH_SIZE       = 256
LEARNING_STARTS  = 2_000
CHECKPOINT_EVERY = 10_000
# ================================================


class TargetRandomizeWrapper(gym.Wrapper):
    """每次 reset 时, 若 options 里没显式指定 return_target_2d, 就从给定范围内随机采一个塞进去。
    这样 VecEnv 的 auto-reset (options=None) 也会自动随机 target。
    """
    def __init__(self, env, x_range, y_range, seed=None):
        super().__init__(env)
        self._x_range = x_range
        self._y_range = y_range
        self._rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        opt = dict(options) if options else {}
        if 'return_target_2d' not in opt:
            opt['return_target_2d'] = [
                float(self._rng.uniform(*self._x_range)),
                float(self._rng.uniform(*self._y_range)),
            ]
        return self.env.reset(seed=seed, options=opt)


class OutcomeLogger(BaseCallback):
    """记录 outcome / precision / target-response 指标。"""
    def __init__(self, window=200, verbose=0):
        super().__init__(verbose)
        self.recent_outcomes = deque(maxlen=window)
        self.recent_landing_dist = deque(maxlen=window)
        # target-response: 落点 - target 的绝对偏差
        self.recent_offset_x = deque(maxlen=window)
        self.recent_offset_y = deque(maxlen=window)

    def _on_step(self):
        for info in self.locals.get('infos', []):
            if 'outcome' in info:
                self.recent_outcomes.append(info['outcome'])
            if 'landing_dist_to_target' in info:
                self.recent_landing_dist.append(info['landing_dist_to_target'])
            if 'landing_pos' in info:
                # 我们没有直接拿到当次 target, 从 outcome 的 dist 也能大致反映
                # 但直接算 x/y 偏差需要 target - 这里跳过, 用 landing_dist 代替
                pass
        return True

    def _on_rollout_end(self):
        if not self.recent_outcomes:
            return
        counts = Counter(self.recent_outcomes)
        total = len(self.recent_outcomes)
        for key in ['hit_and_land_opponent', 'hit_but_out',
                    'hit_but_net', 'hit_but_land_self',
                    'missed', 'missed_far_from_traj', 'missed_insufficient_time']:
            self.logger.record(f'outcome/{key}', counts.get(key, 0) / total)
        self.logger.record('outcome/success_rate',
                           counts.get('hit_and_land_opponent', 0) / total)
        if self.recent_landing_dist:
            self.logger.record('outcome/landing_dist_mean',
                               float(np.mean(self.recent_landing_dist)))
            self.logger.record('outcome/landing_dist_median',
                               float(np.median(self.recent_landing_dist)))


def make_env(seed=0, render_mode=None):
    def _init():
        # 关键: precision decay 改动必须在子进程里生效 (spawn 模式)
        HittingEnvV3.R_LANDING_PRECISION_DECAY = PRECISION_DECAY
        HittingEnvV3.R_LANDING_PRECISION_SCALE = PRECISION_SCALE
        # 来球分布也是类属性
        BallisticBallLauncher.TARGET_X_RANGE = LAUNCH_X_RANGE
        BallisticBallLauncher.TARGET_Y_RANGE = LAUNCH_Y_RANGE

        env = HittingEnvV3(render_mode=render_mode, verbose=False)
        env = TargetRandomizeWrapper(
            env, x_range=TARGET_X_RANGE, y_range=TARGET_Y_RANGE, seed=seed
        )
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def main():
    run_name = RUN_NAME or datetime.now().strftime('sac_%Y%m%d_%H%M%S')
    log_dir = os.path.join('runs', run_name)
    os.makedirs(log_dir, exist_ok=True)

    print(f"[TRAIN] Stage 3 - target random training")
    print(f"[TRAIN]   launch X = {LAUNCH_X_RANGE}")
    print(f"[TRAIN]   launch Y = {LAUNCH_Y_RANGE}")
    print(f"[TRAIN]   target X = {TARGET_X_RANGE}")
    print(f"[TRAIN]   target Y = {TARGET_Y_RANGE}")
    print(f"[TRAIN]   precision decay = {PRECISION_DECAY} (was 3.0)")

    env_fns = [make_env(seed=i) for i in range(N_ENVS)]
    if SINGLE_PROCESS or N_ENVS == 1:
        vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = SubprocVecEnv(env_fns, start_method='spawn')

    # VecNormalize: 复用 Stage 2a, training=True 让 target 维统计量自适应新分布
    if RESUME_VECNORM and os.path.exists(RESUME_VECNORM):
        print(f"[train] loading VecNormalize stats from {RESUME_VECNORM}")
        vec_env = VecNormalize.load(RESUME_VECNORM, vec_env)
        vec_env.training = True
        vec_env.norm_reward = False
    else:
        raise FileNotFoundError(f"Stage 3 需要 Stage 2a 的 vecnorm: {RESUME_VECNORM}")

    if RESUME_FROM and os.path.exists(RESUME_FROM):
        print(f"[train] resuming model from {RESUME_FROM}")
        model = SAC.load(
            RESUME_FROM,
            env=vec_env,
            tensorboard_log=log_dir,
            custom_objects={
                'learning_rate': LEARNING_RATE,
                'lr_schedule':   lambda _: LEARNING_RATE,
                'buffer_size':   BUFFER_SIZE,
                'batch_size':    BATCH_SIZE,
                'learning_starts': LEARNING_STARTS,
            },
        )
        reset_timesteps = True
    else:
        raise FileNotFoundError(f"Stage 3 必须从 Stage 2a 热启动: {RESUME_FROM}")

    # 尝试加载 replay buffer (若 Stage 2a 存了)
    if RESUME_REPLAY_BUF and os.path.exists(RESUME_REPLAY_BUF):
        print(f"[train] loading replay buffer from {RESUME_REPLAY_BUF}")
        try:
            model.load_replay_buffer(RESUME_REPLAY_BUF)
            print(f"[train] replay buffer size = {model.replay_buffer.size()}")
            print(f"[train] NOTE: 旧 buffer 的 obs target 通道全是 (0, 1.0), "
                  f"新样本会逐步覆盖. 这是预期行为.")
        except Exception as e:
            print(f"[train] failed to load replay buffer: {e}")
    else:
        print("[train] no replay buffer to load, starting fresh")

    callbacks = [
        CheckpointCallback(
            save_freq=max(CHECKPOINT_EVERY // N_ENVS, 1),
            save_path=os.path.join(log_dir, 'ckpts'),
            name_prefix='sac',
            save_vecnormalize=True,
        ),
        OutcomeLogger(window=200),
    ]

    print(f"[train] run_name       = {run_name}")
    print(f"[train] n_envs         = {N_ENVS}")
    print(f"[train] timesteps      = {TOTAL_TIMESTEPS}")
    print(f"[train] learning_rate  = {LEARNING_RATE}")
    print(f"[train] log_dir        = {log_dir}")
    print(f"[train] tensorboard --logdir {log_dir}")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=reset_timesteps,
        log_interval=4,
    )

    model.save(os.path.join(log_dir, 'final_model'))
    vec_env.save(os.path.join(log_dir, 'vec_normalize.pkl'))
    model.save_replay_buffer(os.path.join(log_dir, 'replay_buffer.pkl'))
    print(f"[train] done. saved to {log_dir}")


if __name__ == '__main__':
    main()
