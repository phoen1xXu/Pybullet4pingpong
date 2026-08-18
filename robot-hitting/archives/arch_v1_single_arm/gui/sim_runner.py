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

        raw_envs = []
        def _make():
            env = HittingEnvV3(render_mode=render_mode, verbose=False)
            env.reset(seed=seed)
            raw_envs.append(env)
            return env

        vec_env = DummyVecEnv([_make])

        # 加载训练时的 obs 归一化统计量，切到推理模式
        vec_env = VecNormalize.load(vecnorm_path, vec_env)
        vec_env.training = False        # 冻结 running mean/var
        vec_env.norm_reward = False     # 训练时也没归一化 reward

        self.env = vec_env
        self.env_raw = raw_envs[0]      # GUI 系需要直连 pybullet 的地方（physics_client_id 等）用这个
        self.model = SAC.load(model_path, device="cpu")

    def run_episode(self, verbose: bool = True,
                    serve_params=None, return_target_2d=None,
                    on_step=None, on_event=None) -> dict:
        # GUI 契约：SimThread 会传 serve_params/on_event。标准随机发球模式下
        # serve_params 暂不生效（自定义发球流是后续工作），on_event 暂无事件源。
        self.env_raw._on_step = on_step
        try:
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
        finally:
            self.env_raw._on_step = None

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
    import argparse
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="用训练好的 SAC 权重跑 v3 单臂环境评估")
    parser.add_argument("--model", default=os.path.join(ROOT, "runs", "sac_stage2a_wide", "final_model.zip"),
                        help="模型 .zip 路径（单臂 v3 权重，默认单臂链最强 sac_stage2a_wide）")
    parser.add_argument("--vecnorm", default=os.path.join(ROOT, "runs", "sac_stage2a_wide", "vec_normalize.pkl"),
                        help="VecNormalize 统计量 .pkl 路径")
    parser.add_argument("--render", action="store_true", help="弹出可视化窗口")
    args = parser.parse_args()

    # 单次可视化：想看仿真窗口就把 --render
    runner = SimRunner(args.model, args.vecnorm, render=args.render)
    try:
        # 单集
        runner.run_episode()
        # 批量评估
        runner.run_many(n_episodes=200)
    finally:
        runner.close()
