# scripts/test_goal_env.py
"""快速验证 GoalHittingEnv 接口是否通了。

跑 3 个 episode:
    - Episode 1: 默认 target [0, 1]，用零动作
    - Episode 2: 自定义 target [0.3, 0.8]，用零动作
    - Episode 3: 自定义 target [-0.4, 0.5]，用零动作

不需要 SAC，只测接口。零动作大概率会 miss，但能验证:
    (a) reset 能吃 return_target_2d
    (b) info 里有 desired_goal_2d / achieved_goal_2d
    (c) obs 最后 3 维随 target 变化
"""
import os
import sys

# 假设这个文件在 robot-hitting/scripts 目录
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
from src.hitting_env_v3 import HittingEnvV3
from src.diffusion.env_wrapper import GoalHittingEnv


def main():
    base_env = HittingEnvV3(render_mode=None, verbose=False)
    env = GoalHittingEnv(base_env)

    test_targets = [
        None,                       # default [0, 1]
        [0.3, 0.8],
        [-0.4, 0.5],
    ]

    for i, tgt in enumerate(test_targets):
        options = {'return_target_2d': tgt} if tgt is not None else None
        obs, info = env.reset(seed=42 + i, options=options)

        print(f"\n=== Episode {i} ===")
        print(f"  desired_goal_2d = {info['desired_goal_2d']}")
        print(f"  obs last 3 dims = {obs[-3:]}  (should match target + table_height)")

        # 零动作：完全不动
        action = np.zeros(9, dtype=np.float32)
        obs2, reward, term, trunc, info = env.step(action)

        print(f"  outcome         = {info.get('outcome')}")
        print(f"  achieved_goal_2d= {info.get('achieved_goal_2d')}")
        print(f"  reward          = {reward:.3f}")

    env.close()
    print("\n[OK] Interface smoke test finished.")


if __name__ == '__main__':
    main()
