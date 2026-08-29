#!/usr/bin/env python
# tools/regress_eval.py
"""v4 环境行为指纹: 同种子确定性评估, 供基类抽取前后对比(REFACTOR_PLAN §3.4 / V5_PLAN P1 门禁)。

确定性来源: np.random.seed 固定(发球器用模块级 np.random) + gym np_random 固定 + SAC 确定性策略。
输出: 逐拍 outcome 分布 / 各 agent 单拍命中率 / rally 统计, 可写 json。

用法: .venv311/Scripts/python.exe tools/regress_eval.py [--eps N] [--seed S] [--out path.json]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.config import TABLE_GEOMETRY
from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
from src.training.launch_config import LaunchConfig

CFG = LaunchConfig(
    serve_x_range=(-0.48 * TABLE_GEOMETRY.width, 0.48 * TABLE_GEOMETRY.width),
    serve_y_range=(-0.45 * TABLE_GEOMETRY.length, -0.20 * TABLE_GEOMETRY.length),
    return_target_x_range=(-0.50, 0.50),
    return_target_y_range=(0.45, 1.05),
    r_landing_precision_decay=3.5, r_landing_precision_scale=35.0,
)
RUN_DIR = "runs/sac_stage4b_spread"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None, help='结果 json 路径')
    args = ap.parse_args()

    np.random.seed(args.seed)
    base = HittingEnvV4SelfPlay(render_mode=None, verbose=False, launch_config=CFG)
    venv = VecNormalize.load(os.path.join(RUN_DIR, 'vec_normalize.pkl'),
                             DummyVecEnv([lambda: base]))
    venv.training = False
    venv.norm_reward = False
    model = SAC.load(os.path.join(RUN_DIR, 'final_model.zip'), env=venv)

    base.reset(seed=args.seed)  # 固化 gym np_random; 此后 venv.reset() 沿用
    per_hit, rally_lens, final_outcomes = [], [], []
    for ep in range(args.eps):
        obs = venv.reset()
        last = {}
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = venv.step(action)
            info = infos[0]
            last = info
            if 'outcome' in info:
                per_hit.append((info.get('agent'), info['outcome']))
            if dones[0]:
                break
        rally_lens.append(last.get('rally_length', last.get('rally', 0)))
        final_outcomes.append(last.get('outcome', 'unknown'))

    res = {'seed': args.seed, 'eps': args.eps, 'per_hit': per_hit,
           'rally_lens': rally_lens, 'final_outcomes': final_outcomes}

    hit_rates = {}
    for who in ('A', 'B'):
        hits = [oc for ag, oc in per_hit if ag == who]
        ok = sum(1 for oc in hits if oc == 'hit_and_land_opponent')
        hit_rates[who] = {'n': len(hits), 'ok': ok,
                          'rate': ok / len(hits) if hits else float('nan')}
    from collections import Counter
    print(f"eps={args.eps} seed={args.seed} strokes={len(per_hit)}")
    for who in ('A', 'B'):
        h = hit_rates[who]
        print(f"hit_rate_{who}={h['rate']:.4f} ({h['ok']}/{h['n']})")
    print("outcomes:", end='')
    for oc, cnt in Counter(oc for _, oc in per_hit).most_common():
        print(f" {oc}={cnt}", end='')
    print()
    rl = np.asarray(rally_lens, dtype=float)
    print(f"rally_mean={rl.mean():.3f} rally_max={rl.max():.0f}")

    if args.out:
        with open(args.out, 'w') as f:
            json.dump(res, f, indent=1)
        print(f"saved={args.out}")
    venv.close()


if __name__ == '__main__':
    main()