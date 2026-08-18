# eval_stage4_selfplay.py
"""Stage 4B 评估：可视化对打 + 落点跟踪统计。

顶部的类属性覆盖与 train_stage4_selfplay.py 的 make_env() 保持一致，
使评估所用的奖励参数与回球目标分布和训练时完全相同。
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
from src.scene_setup import BallisticBallLauncher

# ==================== CONFIG（与训练脚本对齐） ====================
from src.config import TABLE_GEOMETRY
TABLE_W, TABLE_L = TABLE_GEOMETRY.width, TABLE_GEOMETRY.length
LAUNCH_X_RANGE = (-0.48 * TABLE_W,  0.48 * TABLE_W)
LAUNCH_Y_RANGE = (-0.45 * TABLE_L, -0.20 * TABLE_L)
TARGET_X_RANGE = (-0.50, 0.50)
TARGET_Y_RANGE = (0.45, 1.05)

BallisticBallLauncher.TARGET_X_RANGE = LAUNCH_X_RANGE
BallisticBallLauncher.TARGET_Y_RANGE = LAUNCH_Y_RANGE
HittingEnvV4SelfPlay.TARGET_X_RANGE = TARGET_X_RANGE
HittingEnvV4SelfPlay.TARGET_Y_RANGE = TARGET_Y_RANGE
HittingEnvV4SelfPlay.R_LANDING_PRECISION_DECAY = 3.5
HittingEnvV4SelfPlay.R_LANDING_PRECISION_SCALE = 35.0

RUN_DIR      = ("runs/sac_stage4b_spread")
MODEL_PATH   = os.path.join(RUN_DIR, "final_model.zip")
VECNORM_PATH = os.path.join(RUN_DIR, "vec_normalize.pkl")
NUM_EPISODES = 20
RENDER = True
VERBOSE_TRACK = True     # 每次落地打一行 target/land/err
# =================================================================


def main():
    for pth in (MODEL_PATH, VECNORM_PATH):
        if not os.path.exists(pth):
            raise FileNotFoundError(pth)

    base = HittingEnvV4SelfPlay(
        render_mode='human' if RENDER else None, verbose=True)
    venv = DummyVecEnv([lambda: base])

    # 套上训练时的归一化统计量并冻结
    venv = VecNormalize.load(VECNORM_PATH, venv)
    venv.training = False
    venv.norm_reward = False

    model = SAC.load(MODEL_PATH, env=venv)

    per_hit = []          # (agent, outcome) 每次挥拍
    final_outcomes = []
    rally_lengths = []
    lands, targets = [], []

    for ep in range(NUM_EPISODES):
        obs = venv.reset()
        last_info = {}
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = venv.step(action)
            info = infos[0]
            last_info = info

            if 'outcome' in info:
                per_hit.append((info.get('agent'), info['outcome']))

            if 'land_xy' in info and 'target_2d' in info:
                land = np.asarray(info['land_xy'], dtype=float)
                tgt = np.asarray(info['return_target_2d'], dtype=float)
                lands.append(land)
                targets.append(tgt)
                if VERBOSE_TRACK:
                    print(f"    [track] target={np.round(tgt, 3)} "
                          f"land={np.round(land, 3)} "
                          f"err={np.linalg.norm(land - tgt):.3f}")

            if dones[0]:
                break

        rally = last_info.get('rally_length', last_info.get('rally', 0))
        rally_lengths.append(rally)
        final_outcomes.append(last_info.get('outcome', 'unknown'))
        print(f"[Episode {ep+1}] rally={rally} "
              f"final={last_info.get('outcome')} r={reward[0]:+.2f}\n")

    print("=" * 60)
    print("按 agent 分的击球成功率：")
    for who in ('A', 'B'):
        hits = [oc for ag, oc in per_hit if ag == who]
        if hits:
            ok = sum(1 for oc in hits if oc == 'hit_and_land_opponent')
            print(f"  {who}: {ok}/{len(hits)} = {100 * ok / len(hits):.1f}%")

    print(f"\nrally  avg={np.mean(rally_lengths):.2f} "
          f"max={np.max(rally_lengths)} min={np.min(rally_lengths)}")

    if per_hit:
        print("每次挥拍的 outcome 分布：")
        for oc, cnt in Counter(oc for _, oc in per_hit).most_common():
            print(f"  {oc:28s} {cnt:4d} ({100*cnt/len(per_hit):.1f}%)")

    print("episode 终止原因：")
    for oc, cnt in Counter(final_outcomes).most_common():
        print(f"  {oc:28s} {cnt:4d} ({100*cnt/len(final_outcomes):.1f}%)")

    print("=" * 60)
    if len(lands) > 5:
        arr, tgt = np.array(lands), np.array(targets)
        print(f"落点跟踪 (n={len(arr)})")
        print(f"  track_err avg={np.mean(np.linalg.norm(arr - tgt, axis=1)):.3f} "
              f"median={np.median(np.linalg.norm(arr - tgt, axis=1)):.3f}")
        for j, ax in enumerate('xy'):
            t, l = tgt[:, j], arr[:, j]
            if t.std() > 1e-6:
                print(f"  slope_{ax}={np.polyfit(t, l, 1)[0]:+.3f} "
                      f"corr_{ax}={np.corrcoef(t, l)[0, 1]:+.3f} "
                      f"(target std={t.std():.3f}, land std={l.std():.3f})")
            else:
                print(f"  {ax}: target std={t.std():.2e} —— 目标没变化，"
                      f"检查顶部 TARGET_{ax.upper()}_RANGE 是否生效")
    else:
        print(f"落点样本太少 (n={len(lands)})，无法算斜率")

    venv.close()


if __name__ == "__main__":
    main()
