"""SAC training for HittingEnvV3 (single-step bandit) — 薄启动器。

业务逻辑收敛在 src/training/sb3_training.py; 本文件只保留课程配置。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3.common.monitor import Monitor

from src.hitting_env_v3 import HittingEnvV3
from src.training.launch_config import LaunchConfig
from src.training.sb3_training import (
    OutcomeLogger, build_callbacks, make_vec_env, resume_sac, run_dir,
    save_artifacts, save_replay_buffer, setup_vecnormalize, write_run_manifest,
)

# ==================== CURRICULUM ====================
# Stage 1: 保持 X 不变, 把 Y 从固定值 -0.913 扩展到 (-1.04, -0.77) —— 发球落点
from src.config import TABLE_GEOMETRY
TABLE_W = TABLE_GEOMETRY.width
TABLE_L = TABLE_GEOMETRY.length
CFG = LaunchConfig(serve_x_range=(-5/12 * TABLE_W,  5/12 * TABLE_W),
                   serve_y_range=(-0.38 * TABLE_L, -0.28 * TABLE_L))
print(f"[TRAIN] Stage 1 - serve Y range = {CFG.serve_y_range}")

# ==================== CONFIG ====================
TOTAL_TIMESTEPS = 80_000       # Stage 1 微调, 不用 300k
N_ENVS          = 4
SINGLE_PROCESS  = False
RUN_NAME        = 'sac_stage1_ywide'

# 续训: 从上一次的 final_model 热启动
FRESH_START    = False
RESUME_FROM    = 'runs/sac_20260709_212941/final_model.zip'
RESUME_VECNORM = 'runs/sac_20260709_212941/vec_normalize.pkl'

LEARNING_RATE    = 3e-4
BUFFER_SIZE      = 200_000
BATCH_SIZE       = 256
LEARNING_STARTS  = 1_000
NET_ARCH         = [256, 256]
CHECKPOINT_EVERY = 10_000
# ====================================================

# 从零构造时的 SAC 超参(与 _DEFAULT_SAC_KWARGS 一致, 显式列出便于按课程改)
SAC_KWARGS = dict(
    learning_rate=LEARNING_RATE, buffer_size=BUFFER_SIZE, batch_size=BATCH_SIZE,
    learning_starts=LEARNING_STARTS, policy_kwargs=dict(net_arch=NET_ARCH),
)


def make_env(seed=0, render_mode=None):
    def _init():
        env = HittingEnvV3(render_mode=render_mode, verbose=False,
                           launch_config=CFG)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def main():
    log_dir = run_dir(RUN_NAME)
    env_fns = [make_env(seed=i) for i in range(N_ENVS)]
    vec_env = setup_vecnormalize(
        make_vec_env(env_fns, N_ENVS, SINGLE_PROCESS), RESUME_VECNORM)

    model, reset_timesteps = resume_sac(
        RESUME_FROM, vec_env, log_dir, fresh_start=FRESH_START,
        sac_kwargs=SAC_KWARGS,
    )

    callbacks = build_callbacks(log_dir, CHECKPOINT_EVERY, N_ENVS,
                                OutcomeLogger(window=200))

    write_run_manifest(
        log_dir, run_name=RUN_NAME, resume_from=RESUME_FROM,
        resume_vecnorm=RESUME_VECNORM, config=CFG,
        total_timesteps=TOTAL_TIMESTEPS, n_envs=N_ENVS, notes='Stage 1',
    )

    print(f"[train] run_name    = {RUN_NAME}")
    print(f"[train] n_envs      = {N_ENVS}")
    print(f"[train] timesteps   = {TOTAL_TIMESTEPS}")
    print(f"[train] log_dir     = {log_dir}")
    print(f"[train] tensorboard --logdir {log_dir}")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=reset_timesteps,   # 续训时接着计步
        log_interval=4,
    )

    save_artifacts(model, vec_env, log_dir)
    save_replay_buffer(model, log_dir)
    print(f"[train] done. saved to {log_dir}")


if __name__ == '__main__':
    main()