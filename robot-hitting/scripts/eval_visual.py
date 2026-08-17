"""加载训好的模型，开 GUI 看它打球。"""
import os
import sys
import time

# 项目根目录（scripts 的上一级）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from src.hitting_env_v3 import HittingEnvV3


# ==================== CONFIG ====================
RUN_DIR    = os.path.join(PROJECT_ROOT, 'runs', 'sac_20260709_212941')
MODEL_FILE = 'final_model.zip'
N_EPISODES = 100
DETERMINISTIC = True
SLOW_MO = 0.0
# ================================================


def main():
    model_path = os.path.join(RUN_DIR, MODEL_FILE)
    vec_path   = os.path.join(RUN_DIR, 'vec_normalize.pkl')

    def make_env():
        return HittingEnvV3(render_mode='human', verbose=True)

    vec_env = DummyVecEnv([make_env])
    vec_env = VecNormalize.load(vec_path, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    model = SAC.load(model_path, env=vec_env)

    outcomes = []
    for ep in range(N_EPISODES):
        obs = vec_env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=DETERMINISTIC)
            obs, reward, done, info = vec_env.step(action)
            if SLOW_MO > 0:
                time.sleep(SLOW_MO)
        outcome = info[0].get('outcome', 'unknown')
        dist = info[0].get('landing_dist_to_target', -1)
        outcomes.append(outcome)
        print(f"[ep {ep+1:2d}] outcome={outcome:30s}  landing_dist={dist:.2f}  reward={reward[0]:+.2f}")

    print("\n=== summary ===")
    from collections import Counter
    for k, v in Counter(outcomes).most_common():
        print(f"  {k:35s} {v}/{N_EPISODES}  ({v/N_EPISODES:.0%})")


if __name__ == '__main__':
    main()
