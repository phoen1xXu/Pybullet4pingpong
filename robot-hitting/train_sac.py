"""SAC training for HittingEnvV3 (single-step bandit).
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
# Stage 1: 保持 X 不变, 把 Y 从固定值 -0.913 扩展到 (-1.04, -0.77)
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
RUN_NAME        = 'sac_stage1_ywide'      # None => 自动用时间戳, 不会覆盖旧 run

# 续训: 从上一次的 final_model 热启动
# FRESH_START 仅在明确想从零训练时置 True；否则找不到 RESUME 直接报错，
# 防止路径写错时静默从零训出一条不可比的假 stage。
FRESH_START    = False
RESUME_FROM    = 'runs/sac_20260709_212941/final_model.zip'
RESUME_VECNORM = 'runs/sac_20260709_212941/vec_normalize.pkl'

LEARNING_RATE    = 3e-4
BUFFER_SIZE      = 200_000
BATCH_SIZE       = 256
LEARNING_STARTS  = 1_000       # 续训时其实可以设 0, 因为已经有策略了
NET_ARCH         = [256, 256]
CHECKPOINT_EVERY = 10_000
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

    # VecNormalize：续训时加载已有统计量
    if RESUME_VECNORM and os.path.exists(RESUME_VECNORM):
        print(f"[train] loading VecNormalize stats from {RESUME_VECNORM}")
        vec_env = VecNormalize.load(RESUME_VECNORM, vec_env)
        vec_env.training = True
        vec_env.norm_reward = False
    else:
        print("[train] creating new VecNormalize (no stats to load)")
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    if RESUME_FROM and os.path.exists(RESUME_FROM):
        print(f"[train] resuming model from {RESUME_FROM}")
        model = SAC.load(RESUME_FROM, env=vec_env, tensorboard_log=log_dir)
        reset_timesteps = False
    elif FRESH_START:
        print("[train] FRESH_START=True: 从零初始化新策略")
        model = SAC(
            'MlpPolicy',
            vec_env,
            learning_rate=LEARNING_RATE,
            buffer_size=BUFFER_SIZE,
            batch_size=BATCH_SIZE,
            gamma=0.99,
            tau=0.005,
            train_freq=1,
            gradient_steps=1,
            learning_starts=LEARNING_STARTS,
            ent_coef='auto',
            policy_kwargs=dict(net_arch=NET_ARCH),
            tensorboard_log=log_dir,
            verbose=1,
            device='auto',
        )
        reset_timesteps = True
    else:
        raise FileNotFoundError(
            f"找不到 RESUME_FROM: {RESUME_FROM}。"
            f"本脚本按课程式热启动设计，为避免静默从零训练出不可比结果，"
            f"请确认路径正确，或显式设 FRESH_START=True 表达从零训练的意图。"
        )

    callbacks = [
        CheckpointCallback(
            save_freq=max(CHECKPOINT_EVERY // N_ENVS, 1),
            save_path=os.path.join(log_dir, 'ckpts'),
            name_prefix='sac',
            save_vecnormalize=True,
        ),
        OutcomeLogger(window=200),
    ]

    print(f"[train] run_name    = {run_name}")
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

    model.save(os.path.join(log_dir, 'final_model'))
    vec_env.save(os.path.join(log_dir, 'vec_normalize.pkl'))
    print(f"[train] done. saved to {log_dir}")


if __name__ == '__main__':
    main()
