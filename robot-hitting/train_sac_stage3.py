"""SAC Stage 3: target 随机化(单步回球目标, y>0 对方半台) — 薄启动器。

从 Stage 2a 热启动; 业务逻辑收敛在 src/training/sb3_training.py。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor

from src.hitting_env_v3 import HittingEnvV3
from src.training.launch_config import LaunchConfig
from src.training.sb3_training import (
    OutcomeLogger, build_callbacks, make_vec_env, resume_sac, run_dir,
    save_artifacts, save_replay_buffer, setup_vecnormalize,
    try_load_replay_buffer, write_run_manifest,
)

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

# 配置注入(替代类属性 monkey-patch)
CFG = LaunchConfig(
    serve_x_range=LAUNCH_X_RANGE, serve_y_range=LAUNCH_Y_RANGE,
    r_landing_precision_decay=PRECISION_DECAY,
    r_landing_precision_scale=PRECISION_SCALE,
)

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

# 热启动覆盖: 阶段不一致的网络配置以当前为准(含 buffer/start 尺寸)
RESUME_CUSTOM_OBJECTS = {
    'learning_rate': LEARNING_RATE,
    'lr_schedule':   lambda _: LEARNING_RATE,
    'buffer_size':   BUFFER_SIZE,
    'batch_size':    BATCH_SIZE,
    'learning_starts': LEARNING_STARTS,
}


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


def make_env(seed=0, render_mode=None):
    def _init():
        env = HittingEnvV3(render_mode=render_mode, verbose=False,
                           launch_config=CFG)
        env = TargetRandomizeWrapper(
            env, x_range=TARGET_X_RANGE, y_range=TARGET_Y_RANGE, seed=seed
        )
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def main():
    log_dir = run_dir(RUN_NAME)
    env_fns = [make_env(seed=i) for i in range(N_ENVS)]
    # VecNormalize: 必须复用 Stage 2a, training=True 让 target 维统计量自适应
    vec_env = setup_vecnormalize(
        make_vec_env(env_fns, N_ENVS, SINGLE_PROCESS), RESUME_VECNORM,
        required=True)

    model, reset_timesteps = resume_sac(
        RESUME_FROM, vec_env, log_dir,
        custom_objects=RESUME_CUSTOM_OBJECTS, reset_timesteps=True,
    )

    try_load_replay_buffer(model, RESUME_REPLAY_BUF)

    callbacks = build_callbacks(log_dir, CHECKPOINT_EVERY, N_ENVS,
                                OutcomeLogger(window=200))

    write_run_manifest(
        log_dir, run_name=RUN_NAME, resume_from=RESUME_FROM,
        resume_vecnorm=RESUME_VECNORM, config=CFG,
        total_timesteps=TOTAL_TIMESTEPS, n_envs=N_ENVS, notes='Stage 3 target random',
    )

    print(f"[TRAIN] Stage 3 - target random training")
    print(f"[TRAIN]   launch X = {LAUNCH_X_RANGE}")
    print(f"[TRAIN]   launch Y = {LAUNCH_Y_RANGE}")
    print(f"[TRAIN]   target X = {TARGET_X_RANGE}")
    print(f"[TRAIN]   target Y = {TARGET_Y_RANGE}")
    print(f"[TRAIN]   precision decay = {PRECISION_DECAY} (was 3.0)")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=reset_timesteps,
        log_interval=4,
    )

    save_artifacts(model, vec_env, log_dir)
    save_replay_buffer(model, log_dir)
    print(f"[train] done. saved to {log_dir}")


if __name__ == '__main__':
    main()