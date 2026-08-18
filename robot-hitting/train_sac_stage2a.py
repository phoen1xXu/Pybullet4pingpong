"""SAC Stage 2a: 扩训练分布到 D/E 目标区间, 奖励函数保持不变 — 薄启动器。

从 Stage 1 (sac_stage1_ywide) 热启动, 目标是让 D 档 (Y 远 OOD) 和 E 档 (X 近边线)
的成功率从 76.7% / 85% 提升到 85%+ / 90%+, 同时 A/B/C 档不显著回退.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3.common.monitor import Monitor

from src.hitting_env_v3 import HittingEnvV3
from src.training.launch_config import LaunchConfig
from src.training.sb3_training import (
    OutcomeLogger, build_callbacks, make_vec_env, resume_sac, run_dir,
    save_artifacts, save_replay_buffer, setup_vecnormalize,
    try_load_replay_buffer, write_run_manifest,
)

# ==================== CURRICULUM ====================
# Stage 2a: 一次到位扩到 D+E 评估区间
#   X: ±0.48 * W = ±0.732m  (Stage 1 是 ±5/12*W ≈ ±0.635m)
#   Y: -0.45L ~ -0.20L = -1.233 ~ -0.548m  (Stage 1 是 -0.38L ~ -0.28L)
from src.config import TABLE_GEOMETRY
TABLE_W = TABLE_GEOMETRY.width
TABLE_L = TABLE_GEOMETRY.length
CFG = LaunchConfig(serve_x_range=(-0.48 * TABLE_W,  0.48 * TABLE_W),
                   serve_y_range=(-0.45 * TABLE_L, -0.20 * TABLE_L))
print(f"[TRAIN] Stage 2a - serve X range = {CFG.serve_x_range}")
print(f"[TRAIN] Stage 2a - serve Y range = {CFG.serve_y_range}")

# ==================== CONFIG ====================
TOTAL_TIMESTEPS = 35_000        # 补偿 replay buffer 冷启动的 ~5k 步热身
N_ENVS          = 4
SINGLE_PROCESS  = False
RUN_NAME        = 'sac_stage2a_wide'

# 从 Stage 1 热启动
RESUME_FROM        = 'runs/sac_stage1_ywide/final_model.zip'
RESUME_VECNORM     = 'runs/sac_stage1_ywide/vec_normalize.pkl'
RESUME_REPLAY_BUF  = 'runs/sac_stage1_ywide/replay_buffer.pkl'  # Stage 1 没存, 会跳过

# 微调阶段: 学习率降到 Stage 1 的 1/3, 避免破坏已学到的表征
LEARNING_RATE    = 1e-4
BUFFER_SIZE      = 200_000
BATCH_SIZE       = 256
LEARNING_STARTS  = 2_000        # 有热启动策略, 但 buffer 空的, 稍微填一点再更新
NET_ARCH         = [256, 256]
CHECKPOINT_EVERY = 5_000        # 总步数少, 存密一点
# ====================================================

# 热启动时覆盖模型里恢复的学习率(独立阶段, 半径见注释)
RESUME_CUSTOM_OBJECTS = {
    'learning_rate': LEARNING_RATE,
    'lr_schedule':   lambda _: LEARNING_RATE,
}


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
    # VecNormalize：从 Stage 1 加载继续更新统计量；缺失则新建
    vec_env = setup_vecnormalize(
        make_vec_env(env_fns, N_ENVS, SINGLE_PROCESS), RESUME_VECNORM)

    # Stage 2a 是独立阶段, 从 0 计步方便看曲线 → reset_timesteps=True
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
        total_timesteps=TOTAL_TIMESTEPS, n_envs=N_ENVS, notes='Stage 2a',
    )

    print(f"[train] run_name       = {RUN_NAME}")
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

    save_artifacts(model, vec_env, log_dir)
    save_replay_buffer(model, log_dir)   # 供 Stage 3 可选续用
    print(f"[train] done. saved to {log_dir}")


if __name__ == '__main__':
    main()