"""SAC Stage 2a: 扩训练分布到 D/E 目标区间, 奖励函数保持不变.

从 Stage 1 (sac_stage1_ywide) 热启动, 目标是让 D 档 (Y 远 OOD) 和 E 档 (X 近边线)
的成功率从 76.7% / 85% 提升到 85%+ / 90%+, 同时 A/B/C 档不显著回退.
"""
import os
import sys
from datetime import datetime
from collections import Counter, deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from src.hitting_env_v3 import HittingEnvV3
from src.training.launch_config import LaunchConfig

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
RESUME_REPLAY_BUF  = 'runs/sac_stage1_ywide/replay_buffer.pkl'  # Stage 1 没存, 不存在会跳过

# 微调阶段: 学习率降到 Stage 1 的 1/3, 避免破坏已学到的表征
LEARNING_RATE    = 1e-4
BUFFER_SIZE      = 200_000
BATCH_SIZE       = 256
LEARNING_STARTS  = 2_000        # 有热启动策略, 但 buffer 空的, 稍微填一点再更新
NET_ARCH         = [256, 256]
CHECKPOINT_EVERY = 5_000        # 总步数少, 存密一点
# ====================================================




class OutcomeLogger(BaseCallback):
    """把 outcome 分布写到 TensorBoard。"""
    def __init__(self, window=200, verbose=0):
        super().__init__(verbose)
        self.recent_outcomes = deque(maxlen=window)
        self.recent_landing_dist = deque(maxlen=window)

    def _on_step(self):
        for info in self.locals.get('infos', []):
            if 'outcome' in info:
                self.recent_outcomes.append(info['outcome'])
            if 'landing_dist_to_target' in info:
                self.recent_landing_dist.append(info['landing_dist_to_target'])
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


def make_env(seed=0, render_mode=None):
    def _init():
        env = HittingEnvV3(render_mode=render_mode, verbose=False,
                           launch_config=CFG)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def main():
    run_name = RUN_NAME or datetime.now().strftime('sac_%Y%m%d_%H%M%S')
    log_dir = os.path.join('runs', run_name)
    os.makedirs(log_dir, exist_ok=True)

    env_fns = [make_env(seed=i) for i in range(N_ENVS)]
    if SINGLE_PROCESS or N_ENVS == 1:
        vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = SubprocVecEnv(env_fns, start_method='spawn')

    # VecNormalize：从 Stage 1 加载, 继续在新分布上更新统计量
    if RESUME_VECNORM and os.path.exists(RESUME_VECNORM):
        print(f"[train] loading VecNormalize stats from {RESUME_VECNORM}")
        vec_env = VecNormalize.load(RESUME_VECNORM, vec_env)
        vec_env.training = True        # 关键: 让 obs mean/var 在新分布上继续更新
        vec_env.norm_reward = False
    else:
        print("[train] creating new VecNormalize (no stats to load)")
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    if RESUME_FROM and os.path.exists(RESUME_FROM):
        print(f"[train] resuming model from {RESUME_FROM}")
        # 关键: 加载模型后覆盖 learning_rate, 因为 SAC.load 会恢复旧 lr
        model = SAC.load(
            RESUME_FROM,
            env=vec_env,
            tensorboard_log=log_dir,
            custom_objects={
                'learning_rate': LEARNING_RATE,
                'lr_schedule':   lambda _: LEARNING_RATE,
            },
        )
        reset_timesteps = True   # Stage 2a 是独立阶段, 从 0 计步方便看曲线
    else:
        raise FileNotFoundError(
            f"Stage 2a 必须从 Stage 1 热启动, 但找不到 {RESUME_FROM}"
        )

    # 尝试加载 replay buffer (Stage 1 没存, 这里通常会跳过)
    if RESUME_REPLAY_BUF and os.path.exists(RESUME_REPLAY_BUF):
        print(f"[train] loading replay buffer from {RESUME_REPLAY_BUF}")
        model.load_replay_buffer(RESUME_REPLAY_BUF)
        print(f"[train] replay buffer size = {model.replay_buffer.size()}")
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

    # 关键改动: Stage 2a 结束时保存 replay buffer, 供 Stage 2b 续用
    model.save(os.path.join(log_dir, 'final_model'))
    vec_env.save(os.path.join(log_dir, 'vec_normalize.pkl'))
    model.save_replay_buffer(os.path.join(log_dir, 'replay_buffer.pkl'))
    print(f"[train] done. saved to {log_dir}")


if __name__ == '__main__':
    main()
