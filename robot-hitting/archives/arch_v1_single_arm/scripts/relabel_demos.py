# scripts/relabel_demos.py
import sys
import numpy as np, os

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)                                   # ← 加这一行，跳到项目根
sys.path.insert(0, root)
from src.config import TABLE_GEOMETRY
src = os.path.join(root, 'data', 'expert_demos.npz')           # ← 用 root
dst = os.path.join(root, 'data', 'expert_demos_relabeled.npz') # ← 用 root

d = np.load(src, allow_pickle=True)
print("keys in npz:", list(d.keys()))   # ← 加一行确认（可选，调完可删）

obs = d['obs'].copy()
action = d['action']
outcome = d['outcome']
lp = d['landing_pos']

valid = (outcome == 'hit_and_land_opponent') & ~np.isnan(lp[:, 0])
print(f"Valid demos: {valid.sum()} / {len(outcome)} ({100*valid.mean():.1f}%)")

obs_v = obs[valid]
act_v = action[valid]
lp_v  = lp[valid]
out_v = outcome[valid]

obs_v[:, 7] = lp_v[:, 0]
obs_v[:, 8] = lp_v[:, 1]
obs_v[:, 9] = TABLE_GEOMETRY.height

print(f"target_x range: [{obs_v[:,7].min():.2f}, {obs_v[:,7].max():.2f}]")
print(f"target_y range: [{obs_v[:,8].min():.2f}, {obs_v[:,8].max():.2f}]")

np.savez(dst, obs=obs_v, action=act_v, outcome=out_v)
print(f"Saved: {dst}  shape={obs_v.shape}")
