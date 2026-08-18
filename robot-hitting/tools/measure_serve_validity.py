# tools/measure_serve_validity.py
"""发球有效性测量(SPEC §7 三准则的验收口径 1/2)。

统计 N 个原始发球(拒绝采样关闭)的首接触事件分布——论文口径"首触本侧台
(TABLE_ARM)"为有效, NET/GROUND/TABLE_OPP 首触即坏球。

输出: 各首触事件占比 + 坏球率(baseline 用; σ 校准目标 = 过网失败率 ≤1%)。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/measure_serve_validity.py [--n 400] [--shape gauss]
"""
import argparse
import os
import sys
from collections import Counter

import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.v2.env import GoogleV1Env, MAX_EPISODE_STEPS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='发球首触事件分布(发球有效性验收)')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--shape', default='gauss', choices=['gauss', 'uniform'])
    ap.add_argument('--sigma-div', type=float, default=0,
                    help='gauss 时覆盖 σ=区间宽/该值(>0; 校准用, 不传则用 box/5)')
    args = ap.parse_args()

    if args.sigma_div > 0 and args.shape == 'gauss':
        import src.v2.ball as ball  # noqa: E402

        div = args.sigma_div
        orig = ball._sample

        def tight(lo, hi, shape):
            if shape == 'uniform':
                return orig(lo, hi, shape)
            while True:
                v = np.random.normal((lo + hi) / 2.0, (hi - lo) / div)
                if lo <= v <= hi:
                    return v
        ball._sample = tight

    first = Counter()
    steps_sum = 0
    for ep in range(args.n):
        env = GoogleV1Env(render=False, with_robot=False)
        try:
            env.reset(seed=ep, options={'serve_check': False})
            for _ in range(MAX_EPISODE_STEPS):
                _, _, done, _, info = env.step(np.zeros(8))
                if info['events']:
                    first[info['events'][0]] += 1
                    steps_sum += env.step_count
                    break
        finally:
            env.close()

    n = args.n
    total = sum(first.values())
    print(f'=== 首触事件分布 (n={n}, shape={args.shape}) ===')
    for k in ('TABLE_ARM', 'NET', 'TABLE_OPP', 'GROUND', 'ROBOT_BODY'):
        print(f'{k:10s}: {first[k]:4d} ({first[k] / n * 100:5.1f}%)')
    bad = n - first['TABLE_ARM']
    print(f'坏球率(首触≠TABLE_ARM): {bad} ({bad / n * 100:.2f}%)   [校准目标 ≤1%]')
    print(f'(总事件 {total}/{n}; 平均首触步数 {steps_sum / max(total, 1):.1f})')


if __name__ == '__main__':
    main()