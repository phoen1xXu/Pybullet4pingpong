# train_sac_stage4a.py
"""Stage 4A: 双臂自对弈 target 化(单策略共享, A/B 同一套权重) — 薄启动器。

血缘说明(THIS SCRIPT RESTORES THE MISSING CHAIN LINK):
- 历史权重 `runs/sac_stage4b_target`(4A 产物)从未入库, 其训练脚本也不在 git;
  本脚本按 TRAINING_PIPELINE §4A 记录的口径重建(命中 84.7% / rally 5.2,
  150k 步, target 化自对弈), 供 fresh-clone 复现与未来重训。
- 4A 的父节点 = `runs/sac_stage4_selfplay`(同为历史 run, 已随本步入库)。
- 4B(train_stage4_selfplay.py)从本脚本的产物热启动 → 链: sac_stage4_selfplay
  → 4b_target(4A) → 4b_spread(4B, 当前最强)。
- 注: 历史 4A 的确切时序无法逐位复现; 本脚本采用与 4B 相同的骨架与
  v4 类默认 target 区间/精度常数(4A 时代无显式覆盖, 即默认值)。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch as th
from stable_baselines3.common.monitor import Monitor

from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
from src.training.launch_config import LaunchConfig
from src.training.sb3_training import (
    RallyLogger, build_callbacks, make_vec_env, resume_sac, run_dir,
    save_artifacts, setup_vecnormalize, write_run_manifest,
)

# ==================== CONFIG ====================
from src.config import TABLE_GEOMETRY
TABLE_W, TABLE_L = TABLE_GEOMETRY.width, TABLE_GEOMETRY.length
LAUNCH_X_RANGE = (-0.48 * TABLE_W,  0.48 * TABLE_W)
LAUNCH_Y_RANGE = (-0.45 * TABLE_L, -0.20 * TABLE_L)

# 4A target 化: 回球目标用 v4 类默认(±0.40 X / 0.55~1.25 Y), 精度常数用
# 默认 5.0/16.0 —— 与 4B 的 spread(±0.50/0.45~1.05 + 3.5/35)区分开。
CFG = LaunchConfig(
    serve_x_range=LAUNCH_X_RANGE, serve_y_range=LAUNCH_Y_RANGE,
)

RESUME_FROM    = 'runs/sac_stage4_selfplay/final_model.zip'
RESUME_VECNORM = 'runs/sac_stage4_selfplay/vec_normalize.pkl'

RUN_NAME        = 'sac_stage4b_target'
TOTAL_TIMESTEPS = 150_000       # 4A 历史: 150k 步 → 命中 84.7% / rally 5.2
N_ENVS          = 4
SINGLE_PROCESS  = False

LEARNING_RATE    = 1e-4
BUFFER_SIZE      = 300_000
BATCH_SIZE       = 256
LEARNING_STARTS  = 5_000
CHECKPOINT_EVERY = 10_000
# ================================================

RESUME_CUSTOM_OBJECTS = {
    'learning_rate':   LEARNING_RATE,
    'lr_schedule':     lambda _: LEARNING_RATE,
    'buffer_size':     BUFFER_SIZE,
    'batch_size':      BATCH_SIZE,
    'learning_starts': LEARNING_STARTS,
}


def make_env(seed=0, render_mode=None):
    def _init():
        env = HittingEnvV4SelfPlay(render_mode=render_mode, verbose=False,
                                   launch_config=CFG)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def main():
    log_dir = run_dir(RUN_NAME)
    for pth in (RESUME_FROM, RESUME_VECNORM):
        if not os.path.exists(pth):
            raise FileNotFoundError(f'找不到 {pth} —— 4A 必须从 sac_stage4_selfplay 热启动')

    env_fns = [make_env(seed=i) for i in range(N_ENVS)]
    vec_env = setup_vecnormalize(
        make_vec_env(env_fns, N_ENVS, SINGLE_PROCESS), RESUME_VECNORM,
        required=True)

    # target 维统计量还原(父阶段 4A 之前用固定目标时方差趋零, 语义同 4B)
    for dim, (lo, hi) in ((7, HittingEnvV4SelfPlay.TARGET_X_RANGE),
                          (8, HittingEnvV4SelfPlay.TARGET_Y_RANGE)):
        vec_env.obs_rms.mean[dim] = (lo + hi) / 2.0
        vec_env.obs_rms.var[dim] = (hi - lo) ** 2 / 12.0

    model, reset_timesteps = resume_sac(
        RESUME_FROM, vec_env, log_dir,
        custom_objects=RESUME_CUSTOM_OBJECTS, reset_timesteps=True,
    )
    if model.ent_coef_optimizer is not None:
        with th.no_grad():
            model.log_ent_coef.fill_(float(np.log(0.05)))
        print('[stage4a] ent reset → coef=0.05')
    print('[stage4a] replay buffer 从零开始(v4 奖励与 v3 不同)')

    callbacks = build_callbacks(log_dir, CHECKPOINT_EVERY, N_ENVS,
                                RallyLogger(window=300))

    write_run_manifest(
        log_dir, run_name=RUN_NAME, resume_from=RESUME_FROM,
        resume_vecnorm=RESUME_VECNORM, config=CFG,
        total_timesteps=TOTAL_TIMESTEPS, n_envs=N_ENVS,
        notes='Stage 4A target 化(血缘复现脚本; 供 4B 热启动)',
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS, callback=callbacks,
        progress_bar=True, reset_num_timesteps=reset_timesteps, log_interval=4,
    )
    save_artifacts(model, vec_env, log_dir)
    print(f'[stage4a] done → {log_dir}')


if __name__ == '__main__':
    main()