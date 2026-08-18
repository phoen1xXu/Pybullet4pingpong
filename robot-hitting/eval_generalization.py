"""Stage 1 模型评估: 跑 A/B/C 三档, 与 baseline 对比。

Baseline (Stage 0):
  A 训练点         85.0%
  B X 插值         75.0%
  C Y 分布外        8.3%   <- Stage 1 主要要改善的
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.hitting_env_v3 import HittingEnvV3
from src.scene_setup import BallisticBallLauncher


# ==================== CONFIG ====================
"""MODEL_PATH   = 'runs/sac_stage1_ywide/final_model.zip'
VECNORM_PATH = 'runs/sac_stage1_ywide/vec_normalize.pkl'"""
MODEL_PATH   = 'runs/sac_stage2a_wide/final_model.zip'
VECNORM_PATH = 'runs/sac_stage2a_wide/vec_normalize.pkl'

from src.config import TABLE_GEOMETRY
TABLE_W = TABLE_GEOMETRY.width
TABLE_L = TABLE_GEOMETRY.length

# 三档评估设置 (与原 eval_generalization.py 完全一致, 保证可对比)
TIERS = {
    'A_train_point': dict(
        n=80,
        x_range=(-5/12 * TABLE_W, 5/12 * TABLE_W),
        y_range=(-1/3 * TABLE_L, -1/3 * TABLE_L),
        desc='训练点 (Y 固定 -0.913)',
    ),
    'B_x_interp': dict(
        n=60,
        x_range=(-5/12 * TABLE_W, 5/12 * TABLE_W),
        y_range=(-1/3 * TABLE_L, -1/3 * TABLE_L),
        desc='X 插值 (Y 固定)',
    ),
    'C_y_ood': dict(
        n=60,
        x_range=(-5/12 * TABLE_W, 5/12 * TABLE_W),
        y_range=(-0.38 * TABLE_L, -0.28 * TABLE_L),
        desc='Y 分布外 (Stage 1 训练区间)',
    ),
    'D_y_far_ood': dict(
        n=60,
        x_range=(-5/12 * TABLE_W, 5/12 * TABLE_W),
        y_range=(-0.45 * TABLE_L, -0.20 * TABLE_L),
        desc='Y 远分布外 (比 Stage 1 更宽)',
    ),
    'E_x_ood': dict(
        n=60,
        x_range=(-0.48 * TABLE_W, 0.48 * TABLE_W),
        y_range=(-0.38 * TABLE_L, -0.28 * TABLE_L),
        desc='X 分布外 (逼近边线, Y 用 Stage 1 区间)',
    ),
}

BASELINE = {
    'A_train_point': 85.0,
    'B_x_interp':    75.0,
    'C_y_ood':        8.3,
    'D_y_far_ood':    0.0,   # 未测过, 占位
    'E_x_ood':        0.0,   # 未测过, 占位
}

# ================================================


def make_env():
    env = HittingEnvV3(render_mode=None, verbose=False)
    env = Monitor(env)
    return env


def load_model_and_env():
    vec_env = DummyVecEnv([make_env])
    vec_env = VecNormalize.load(VECNORM_PATH, vec_env)
    vec_env.training = False       # 冻结 obs 统计量
    vec_env.norm_reward = False
    model = SAC.load(MODEL_PATH, env=vec_env)
    return model, vec_env


def run_tier(model, vec_env, n, x_range, y_range):
    # 先改类属性, 再 reset, 保证首个球用新分布
    BallisticBallLauncher.TARGET_X_RANGE = x_range
    BallisticBallLauncher.TARGET_Y_RANGE = y_range

    outcomes = []
    dists = []
    obs = vec_env.reset()

    for _ in range(n):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, info = vec_env.step(action)
        info0 = info[0]
        if 'outcome' in info0:
            outcomes.append(info0['outcome'])
        if 'landing_dist_to_target' in info0:
            dists.append(info0['landing_dist_to_target'])
        # 单步 bandit, done 后 VecEnv 自动 reset, 下一 obs 已就绪

    return outcomes, dists


def print_tier(name, outcomes, dists, desc):
    total = len(outcomes)
    if total == 0:
        print(f'\n=== {name}: {desc} === (无数据)')
        return 0.0
    counts = Counter(outcomes)
    success = counts.get('hit_and_land_opponent', 0) / total * 100

    print(f'\n=== {name}: {desc} (n={total}) ===')
    print(f'  success_rate = {success:.1f}%')
    for k, v in counts.most_common():
        pct = v / total * 100
        print(f'    {k:35s} {pct:5.1f}%')
    if dists:
        print(f'  landing_dist mean={np.mean(dists):.3f}m  max={np.max(dists):.3f}m')
    return success


def main():
    if not os.path.exists(MODEL_PATH):
        print(f'[ERR] model not found: {MODEL_PATH}')
        return
    if not os.path.exists(VECNORM_PATH):
        print(f'[ERR] vecnorm not found: {VECNORM_PATH}')
        return

    print(f'[eval] model   = {MODEL_PATH}')
    print(f'[eval] vecnorm = {VECNORM_PATH}')

    model, vec_env = load_model_and_env()

    results = {}
    for name, cfg in TIERS.items():
        outcomes, dists = run_tier(
            model, vec_env,
            n=cfg['n'],
            x_range=cfg['x_range'],
            y_range=cfg['y_range'],
        )
        results[name] = print_tier(name, outcomes, dists, cfg['desc'])

    # 对比 baseline
    print('\n' + '=' * 62)
    print(f'{"档位":<20} {"Baseline":>12} {"Stage 1":>12} {"变化":>14}')
    print('-' * 62)
    for name in TIERS:
        base = BASELINE.get(name, 0.0)
        now = results[name]
        delta = now - base
        arrow = '↑' if delta > 0.5 else ('↓' if delta < -0.5 else '=')
        print(f'{name:<20} {base:>11.1f}% {now:>11.1f}% {arrow} {delta:+6.1f}pp')
    print('=' * 62)


if __name__ == '__main__':
    main()
