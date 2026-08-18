# train_stage4_selfplay.py
"""Stage 4A/4B: 双臂自对弈, 单策略共享（A/B 同一套权重）— 薄启动器。

vs 旧版的关键修复(血缘, 勿改回):
  1. 【致命】加载父阶段的 VecNormalize。旧版直接 DummyVecEnv,
     策略收到未归一化 obs, 行为完全崩坏 —— 这是 90% missed 的主因。
  2. launcher 分布对齐父阶段, reset 时的来球不再是陌生分布。
  3. 不加载父阶段 replay buffer: v4 奖励函数与 v3 完全不同
     (R_MISS=-2, rally bonus 最高 +23), 旧样本的 reward 标签会毒化 critic。
  4. 修正 callback 的多环境索引 bug。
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
TARGET_X_RANGE = (-0.50, 0.50)
TARGET_Y_RANGE = (0.45, 1.05)

# 配置注入(替代类属性 monkey-patch): 发球落点 + 回球目标 + 整形奖励
CFG = LaunchConfig(
    serve_x_range=LAUNCH_X_RANGE, serve_y_range=LAUNCH_Y_RANGE,
    return_target_x_range=TARGET_X_RANGE, return_target_y_range=TARGET_Y_RANGE,
    r_landing_precision_decay=3.5, r_landing_precision_scale=35.0,
)

RESUME_FROM    = 'runs/sac_stage4b_target/final_model.zip'
RESUME_VECNORM = 'runs/sac_stage4b_target/vec_normalize.pkl'

RUN_NAME        = 'sac_stage4b_spread'
TOTAL_TIMESTEPS = 80_000
N_ENVS          = 4
SINGLE_PROCESS  = False      # 调试时改 True

LEARNING_RATE    = 1e-4    # 热启动, 别冲太猛
BUFFER_SIZE      = 300_000
BATCH_SIZE       = 256
LEARNING_STARTS  = 5_000
CHECKPOINT_EVERY = 10_000
# ================================================

# 热启动覆盖: 阶段不一致的网络配置以当前为准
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
    # RESUME 双文件必达(课程式热启动硬约束)
    for pth in (RESUME_FROM, RESUME_VECNORM):
        if not os.path.exists(pth):
            raise FileNotFoundError(f'找不到 {pth} —— 请改脚本顶部路径')

    print('[stage4] 双臂自对弈 / 单策略共享')
    print(f'[stage4]   launch X = {LAUNCH_X_RANGE}')
    print(f'[stage4]   launch Y = {LAUNCH_Y_RANGE}')
    print(f'[stage4]   log_dir  = {log_dir}')

    env_fns = [make_env(seed=i) for i in range(N_ENVS)]
    vec_env = setup_vecnormalize(
        make_vec_env(env_fns, N_ENVS, SINGLE_PROCESS), RESUME_VECNORM,
        required=True)

    # ---- 修复 target 通道统计量(Stage 4A 用固定目标跑了 150k, dim 7/8 方差被压向 0) ----
    # 按均匀分布解析值复原: U(a,b) → mean=(a+b)/2, var=(b-a)^2/12
    for dim, (lo, hi) in ((7, TARGET_X_RANGE), (8, TARGET_Y_RANGE)):
        vec_env.obs_rms.mean[dim] = (lo + hi) / 2.0
        vec_env.obs_rms.var[dim] = (hi - lo) ** 2 / 12.0

    print('[stage4b] obs_rms.mean =', np.round(vec_env.obs_rms.mean, 4))
    print('[stage4b] obs_rms.var  =', np.round(vec_env.obs_rms.var, 4))

    model, reset_timesteps = resume_sac(
        RESUME_FROM, vec_env, log_dir,
        custom_objects=RESUME_CUSTOM_OBJECTS, reset_timesteps=True,
    )

    # ent 重置: 热启动后把温度拉回 0.05(旧 stage4b 的关键调参)
    if model.ent_coef_optimizer is not None:
        with th.no_grad():
            model.log_ent_coef.fill_(float(np.log(0.05)))
        print('[stage4b] ent reset → coef=0.05, target_entropy=', model.target_entropy)
    print('[stage4b] replay buffer 从零开始(v4 奖励与 v3 不同, 旧样本不能用)')

    callbacks = build_callbacks(log_dir, CHECKPOINT_EVERY, N_ENVS,
                                RallyLogger(window=300))

    write_run_manifest(
        log_dir, run_name=RUN_NAME, resume_from=RESUME_FROM,
        resume_vecnorm=RESUME_VECNORM, config=CFG,
        total_timesteps=TOTAL_TIMESTEPS, n_envs=N_ENVS,
        notes='Stage 4B spread (4B 沿用 4A target 权重)',
    )

    print(f'[stage4] tensorboard --logdir {log_dir}')
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=reset_timesteps,
        log_interval=4,
    )

    save_artifacts(model, vec_env, log_dir)
    print(f'[stage4] done → {log_dir}')


if __name__ == '__main__':
    main()