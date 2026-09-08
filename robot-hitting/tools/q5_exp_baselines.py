"""报告五基线对照实验(2026-09-08 审稿响应)。

三条无训练基线, 与 SAC 主训练序列同口径对照(下界参照):
  B1 均匀随机策略   : 9 维盒域内均匀采样动作
  B2 固定名义意图   : 常数 9 维动作开环(台面中线固定击球点+固定挥速)
  B3 几何启发式     : 击球点取预测轨迹上最晚可行点(可达窗口+接近时间约束),
                      法向与挥速固定朝对方(probe_traj.py 脚本化控制器移植 v3)

口径: A 档发球(x ∈ ±5/12·W, y 锁 −1/3·L), 目标固定 (0, 1.0),
      每基线 200 回合, 回合种子跨基线配对(同一发球序列)。
输出: data/q5/baselines.npz + 终端裸数值摘要。
"""
import os
import sys
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'archives', 'arch_v1_single_arm'))

import numpy as np

from src.hitting_env_v3 import HittingEnvV3
from src.training.launch_config import LaunchConfig
from src.config import TABLE_GEOMETRY

W, L = TABLE_GEOMETRY.width, TABLE_GEOMETRY.length
CFG = LaunchConfig(serve_x_range=(-5 / 12 * W, 5 / 12 * W),
                   serve_y_range=(-1 / 3 * L, -1 / 3 * L))

N_EP = 200
SEED_BASE = 20260908
TARGET = (0.0, 1.0)
OUT = os.path.join(REPO, 'data', 'q5')

FIXED_ACTION = np.array([0.0, -1.0, 1.0, 0.0, 1.0, 0.2, 0.0, 4.5, 0.6],
                        dtype=np.float32)

# 几何启发式窗口(probe_traj.py 同款)
GEO_Y_RANGE = (-1.2, -0.45)
GEO_Z_RANGE = (0.78, 1.25)


def geo_action(env):
    """预测轨迹上取最晚可行接触点, 固定法向/挥速; 无可行点返回零动作。"""
    traj = env.predicted_trajectory
    if not traj or len(traj) < 3:
        return np.zeros(9, dtype=np.float32)
    t = np.asarray(traj)
    half_swing = int(round((env.SWING_DURATION / 2) / env.SIM_TIME_STEP))
    min_appr = int(round((env.APPROACH_MIN_TIME) / env.SIM_TIME_STEP))
    cand = np.where((t[:, 1] > GEO_Y_RANGE[0]) & (t[:, 1] < GEO_Y_RANGE[1]) &
                    (t[:, 2] > GEO_Z_RANGE[0]) & (t[:, 2] < GEO_Z_RANGE[1]))[0]
    if len(cand) == 0:
        return np.zeros(9, dtype=np.float32)
    feasible = cand[cand >= half_swing + min_appr]
    if len(feasible) == 0:
        return np.zeros(9, dtype=np.float32)
    hp = t[int(feasible[-1])][:3]
    return np.array([hp[0], hp[1], hp[2], 0.0, 1.0, 0.2, 0.0, 4.5, 0.6],
                    dtype=np.float32)


def run_baseline(name, action_fn, rng):
    env = HittingEnvV3(render_mode=None, verbose=False, launch_config=CFG)
    outcomes, landings, dists = [], [], []
    lo = env.action_space.low.astype(np.float64)
    hi = env.action_space.high.astype(np.float64)
    for i in range(N_EP):
        env.reset(seed=SEED_BASE + i,
                  options={'return_target_2d': list(TARGET)})
        act = action_fn(env, lo, hi, rng)
        _, _, _, _, info = env.step(act)
        outcomes.append(str(info.get('outcome', 'unknown')))
        if 'landing_pos' in info:
            landings.append(np.asarray(info['landing_pos'])[:2])
        if 'landing_dist_to_target' in info:
            dists.append(float(info['landing_dist_to_target']))
        print(f'\r[{name}] {i + 1}/{N_EP}', end='', flush=True)
    env.close()
    print()

    cnt = Counter(outcomes)
    hit = cnt.get('hit_and_land_opponent', 0)
    land = np.array(landings) if landings else np.zeros((0, 2))
    dist = np.array(dists) if dists else np.zeros(0)
    keys = sorted(cnt)
    frac = np.array([cnt[k] / N_EP for k in keys])
    print(f'[{name}] hit={hit / N_EP * 100:.1f}%')
    print(f'  outcomes {keys}')
    print(f'  frac     {np.round(frac, 3).tolist()}')
    if len(land):
        print(f'  landing_mean {np.round(land.mean(axis=0), 3).tolist()}')
        print(f'  landing_std  {np.round(land.std(axis=0), 3).tolist()}')
    if len(dist):
        print(f'  dist_median {np.median(dist):.3f}')
    return outcomes, land, dist


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED_BASE)
    res = {}
    res['random'] = run_baseline(
        'B1 random', lambda env, lo, hi, r: r.uniform(lo, hi).astype(np.float32), rng)
    res['fixed'] = run_baseline(
        'B2 fixed', lambda env, lo, hi, r: FIXED_ACTION, rng)
    res['geo'] = run_baseline(
        'B3 geo', lambda env, lo, hi, r: geo_action(env), rng)

    path = os.path.join(OUT, 'baselines.npz')
    payload = {}
    for k, (outcomes, land, dist) in res.items():
        payload[f'{k}_outcomes'] = np.array(outcomes)
        payload[f'{k}_landings'] = land
        payload[f'{k}_dists'] = dist
    payload['meta'] = np.array([f'n={N_EP}', f'seed_base={SEED_BASE}',
                                f'target={TARGET}', 'serve=A档'])
    np.savez(path, **payload)
    print(f'saved {path}')


if __name__ == '__main__':
    main()
