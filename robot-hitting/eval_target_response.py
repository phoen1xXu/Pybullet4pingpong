"""验证当前模型对 obs 中 target 通道是否有响应能力。

做法: 固定来球分布 (训练点 A 档), 变化 3 个回球 target,
     每组打 N 球, 看实际落点分布是聚在各自 target 附近, 还是都挤在默认 (0, 1.0)。

判定:
  - 若三组落点均值差异 << target 差异 → target 通道死 (target-blind)
  - 若落点均值跟着 target 走 → 通道活, 模型有指哪打哪能力

用法:
  python eval_target_response.py  # 用默认路径
  python eval_target_response.py --model runs/sac_stage3.5_short_focus/final_model.zip
  python eval_target_response.py --model runs/sac_stage3_target_random/ckpts/sac_40000_steps.zip
"""
import os
import sys
import argparse
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.hitting_env_v3 import HittingEnvV3
from src.training.launch_config import LaunchConfig


# ==================== CONFIG ====================
DEFAULT_MODEL_PATH   = 'runs/sac_stage3_target_random/final_model.zip'
DEFAULT_VECNORM_PATH = 'runs/sac_stage3_target_random/vec_normalize.pkl'

from src.config import TABLE_GEOMETRY
TABLE_W = TABLE_GEOMETRY.width
TABLE_L = TABLE_GEOMETRY.length

N_PER_TARGET = 30  # 每个 target 打多少球

# 来球分布固定为训练点 A 档, 排除接球本身的干扰
LAUNCH_X_RANGE = (-5/12 * TABLE_W, 5/12 * TABLE_W)
LAUNCH_Y_RANGE = (-1/3 * TABLE_L,  -1/3 * TABLE_L)

# 配置注入(替代类属性 monkey-patch)
CFG = LaunchConfig(serve_x_range=LAUNCH_X_RANGE, serve_y_range=LAUNCH_Y_RANGE)

# 三个测试 target: 中心 / 左近网 / 右底线
TARGETS = {
    'center      (0.0, 1.0)':  np.array([ 0.0, 1.0], dtype=np.float32),
    'left_short (-0.5, 0.5)':  np.array([-0.5, 0.5], dtype=np.float32),
    'right_deep (0.5, 1.3)':   np.array([ 0.5, 1.3], dtype=np.float32),
}
# ================================================


def make_env():
    env = HittingEnvV3(render_mode=None, verbose=False, launch_config=CFG)
    env = Monitor(env)
    return env


def load_model_and_env(model_path, vecnorm_path):
    vec_env = DummyVecEnv([make_env])
    vec_env = VecNormalize.load(vecnorm_path, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False
    model = SAC.load(model_path, env=vec_env)
    return model, vec_env


def reset_with_target(vec_env, target):
    """绕过 VecEnv 默认 reset, 传 options={'return_target_2d': target} 到底层 env, 手动归一化 obs。"""
    results = vec_env.env_method('reset', options={'return_target_2d': target.tolist()})
    raw_obs = np.stack([r[0] for r in results], axis=0).astype(np.float32)
    norm_obs = vec_env.normalize_obs(raw_obs)
    return norm_obs


def run_target(model, vec_env, target, n):
    outcomes = []
    landings = []
    dists = []

    for _ in range(n):
        obs = reset_with_target(vec_env, target)
        action, _ = model.predict(obs, deterministic=True)
        _, _, _, info = vec_env.step(action)
        info0 = info[0]
        outcomes.append(info0.get('outcome', 'unknown'))
        if 'landing_pos' in info0:
            landings.append(info0['landing_pos'][:2])
        if 'landing_dist_to_target' in info0:
            dists.append(info0['landing_dist_to_target'])

    return outcomes, np.array(landings, dtype=np.float32), np.array(dists, dtype=np.float32)


def summarize(name, target, outcomes, landings, dists):
    total = len(outcomes)
    counts = Counter(outcomes)
    n_land = counts.get('hit_and_land_opponent', 0)
    success = n_land / total * 100 if total else 0.0

    print(f'\n=== target = {name} ===')
    print(f'  n={total}  success (hit_and_land_opponent) = {success:.1f}%')
    for k, v in counts.most_common():
        print(f'    {k:35s} {v/total*100:5.1f}%')

    if len(landings) > 0:
        mean_xy = landings.mean(axis=0)
        std_xy  = landings.std(axis=0)
        offset  = mean_xy - target
        print(f'  landing mean = ({mean_xy[0]:+.3f}, {mean_xy[1]:+.3f})')
        print(f'  landing std  = ({std_xy[0]:.3f}, {std_xy[1]:.3f})')
        print(f'  target       = ({target[0]:+.3f}, {target[1]:+.3f})')
        print(f'  mean - target = ({offset[0]:+.3f}, {offset[1]:+.3f})  '
              f'|offset|={np.linalg.norm(offset):.3f}m')
    if len(dists) > 0:
        print(f'  landing_dist_to_target mean={dists.mean():.3f}m  max={dists.max():.3f}m')
    return landings.mean(axis=0) if len(landings) > 0 else None


def main():
    parser = argparse.ArgumentParser(description='评估模型对 target 通道的响应能力')
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL_PATH,
                        help=f'模型路径 (默认: {DEFAULT_MODEL_PATH})')
    parser.add_argument('--vecnorm', type=str, default=None,
                        help='VecNormalize 路径 (默认: 从 model 路径推断)')
    parser.add_argument('-n', '--num-episodes', type=int, default=N_PER_TARGET,
                        help=f'每个 target 测试次数 (默认: {N_PER_TARGET})')
    args = parser.parse_args()

    model_path = args.model
    # 自动推断 vecnorm 路径: 同目录下的 vec_normalize.pkl
    if args.vecnorm:
        vecnorm_path = args.vecnorm
    else:
        model_dir = os.path.dirname(model_path)
        vecnorm_path = os.path.join(model_dir, 'vec_normalize.pkl')

    if not os.path.exists(model_path):
        print(f'[ERR] model not found: {model_path}')
        return
    if not os.path.exists(vecnorm_path):
        print(f'[ERR] vecnorm not found: {vecnorm_path}')
        print(f'     请用 --vecnorm 指定正确路径')
        return

    print(f'[eval] model   = {model_path}')
    print(f'[eval] vecnorm = {vecnorm_path}')
    print(f'[eval] launch range: X={LAUNCH_X_RANGE}  Y={LAUNCH_Y_RANGE}')
    print(f'[eval] N per target = {args.num_episodes}')

    model, vec_env = load_model_and_env(model_path, vecnorm_path)

    mean_landings = {}
    for name, target in TARGETS.items():
        outcomes, landings, dists = run_target(model, vec_env, target, args.num_episodes)
        mean_landings[name] = summarize(name, target, outcomes, landings, dists)

    # ============ 最终判定 ============
    print('\n' + '=' * 66)
    print('final verdict:')
    print('  target 差异 vs 落点均值差异 (越接近 = 通道越活)')
    print('-' * 66)
    names = list(TARGETS.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            t1, t2 = TARGETS[n1], TARGETS[n2]
            l1, l2 = mean_landings[n1], mean_landings[n2]
            if l1 is None or l2 is None:
                print(f'  {n1} vs {n2}: 落点数据不足')
                continue
            d_target  = np.linalg.norm(t2 - t1)
            d_landing = np.linalg.norm(l2 - l1)
            ratio = d_landing / d_target if d_target > 1e-6 else 0.0
            tag = 'BLIND' if ratio < 0.15 else ('WEAK' if ratio < 0.5 else 'RESPONSIVE')
            print(f'  {n1:24s} vs {n2:24s}: '
                  f'Δtarget={d_target:.2f}m  Δlanding={d_landing:.2f}m  '
                  f'ratio={ratio:.2f}  [{tag}]')
    print('=' * 66)
    print('  ratio < 0.15 : target 通道基本无响应 (target-blind)')
    print('  0.15 ~ 0.5   : 有微弱响应, 权重被压得很小')
    print('  > 0.5        : 有实质响应能力')


if __name__ == '__main__':
    main()
