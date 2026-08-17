"""在训练环境里加载 SAC + VecNormalize 做推理评估。

用法（PyCharm 右键 Run 即可）：直接跑本文件。
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.hitting_env_v3 import HittingEnvV3


class SimRunner:
    def __init__(self, model_path: str, vecnorm_path: str, render: bool = False, seed: int = 0):
        for p in (model_path, vecnorm_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"[SimRunner] 文件不存在: {p}")

        render_mode = "human" if render else None

        def _make():
            env = HittingEnvV3(render_mode=render_mode, verbose=False)
            env.reset(seed=seed)
            return env

        vec_env = DummyVecEnv([_make])

        # 加载训练时的 obs 归一化统计量，切到推理模式
        vec_env = VecNormalize.load(vecnorm_path, vec_env)
        vec_env.training = False        # 冻结 running mean/var
        vec_env.norm_reward = False     # 训练时也没归一化 reward

        self.env = vec_env
        self.model = SAC.load(model_path, device="cpu")

    def run_episode(self, verbose: bool = True) -> dict:
        obs = self.env.reset()
        total_reward, steps = 0.0, 0
        info = {}
        while True:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = self.env.step(action)
            total_reward += float(rewards[0])
            steps += 1
            if dones[0]:
                info = infos[0]
                break

        result = {
            "steps": steps,
            "total_reward": total_reward,
            "outcome": info.get("outcome"),
            "landing_dist_to_target": info.get("landing_dist_to_target"),
        }
        if verbose:
            print(f"[SimRunner] steps={result['steps']}, "
                  f"reward={result['total_reward']:.3f}, "
                  f"outcome={result['outcome']}, "
                  f"landing_dist={result['landing_dist_to_target']}")
        return result

    def run_many(self, n_episodes: int = 100) -> dict:
        rewards, outcomes, dists = [], [], []
        for i in range(n_episodes):
            r = self.run_episode(verbose=False)
            rewards.append(r["total_reward"])
            if r["outcome"] is not None:
                outcomes.append(r["outcome"])
            if r["landing_dist_to_target"] is not None:
                dists.append(r["landing_dist_to_target"])

        counts = Counter(outcomes)
        total = max(len(outcomes), 1)
        summary = {
            "n_episodes": n_episodes,
            "reward_mean": float(np.mean(rewards)),
            "reward_std":  float(np.std(rewards)),
            "success_rate": counts.get("hit_and_land_opponent", 0) / total,
            "outcome_dist": {k: v / total for k, v in counts.items()},
            "landing_dist_mean": float(np.mean(dists)) if dists else None,
        }
        print("\n[SimRunner] ===== summary =====")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        return summary

    def close(self):
        self.env.close()


if __name__ == "__main__":
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    RUN_DIR = os.path.join(ROOT, "runs", "sac_20260709_212941")
    MODEL_PATH   = os.path.join(RUN_DIR, "final_model.zip")
    VECNORM_PATH = os.path.join(RUN_DIR, "vec_normalize.pkl")

    # 单次可视化：想看仿真窗口就把 render=True
    runner = SimRunner(MODEL_PATH, VECNORM_PATH, render=False)
    try:
        # 单集
        runner.run_episode()
        # 批量评估
        runner.run_many(n_episodes=200)
    finally:
        runner.close()
