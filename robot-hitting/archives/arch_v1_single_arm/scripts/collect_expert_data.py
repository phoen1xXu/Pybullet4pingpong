"""用训练好的 SAC rollout 采 (obs, action) 数据存到 npz。"""
import os
import sys
from collections import Counter

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
from tqdm import trange
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from src.hitting_env_v3 import HittingEnvV3

CONFIG = {
    'model_path':   'runs/sac_20260709_212941/final_model.zip',
    'vecnorm_path': 'runs/sac_20260709_212941/vec_normalize.pkl',
    'output_path':  'data/expert_demos.npz',
    'n_episodes':   12000,
    'deterministic': True,
    'seed': 0,
}


def _resolve(path):
    """相对路径 → 相对项目根目录的绝对路径。"""
    if os.path.isabs(path):
        return path
    return os.path.join(root_dir, path)


def make_env(seed=0):
    def _init():
        env = HittingEnvV3(render_mode=None, verbose=False)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def _safe_landing_pos(info0):
    """从 info 里稳妥地取出 2D 落点。没有就返回 (nan, nan)。

    环境只在 outcome == 'hit_and_land_opponent' 时写 info['landing_pos']（3D list）。
    这里只保留 (x, y)。
    """
    lp = info0.get('landing_pos', None)
    if lp is None:
        return np.array([np.nan, np.nan], dtype=np.float32)
    lp = np.asarray(lp, dtype=np.float32).reshape(-1)
    if lp.size < 2:
        return np.array([np.nan, np.nan], dtype=np.float32)
    return lp[:2].astype(np.float32)


def main():
    cfg = CONFIG
    model_path   = _resolve(cfg['model_path'])
    vecnorm_path = _resolve(cfg['vecnorm_path'])
    output_path  = _resolve(cfg['output_path'])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    vec_env = DummyVecEnv([make_env(seed=cfg['seed'])])
    vec_env = VecNormalize.load(vecnorm_path, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    model = SAC.load(model_path, env=vec_env)

    obs_l, act_l, rew_l, out_l, dist_l, lp_l = [], [], [], [], [], []
    obs = vec_env.reset()

    for _ in trange(cfg['n_episodes'], desc='collect'):
        raw_obs = vec_env.get_original_obs()[0].copy()
        action, _ = model.predict(obs, deterministic=cfg['deterministic'])
        obs, reward, done, info = vec_env.step(action)
        info0 = info[0]

        obs_l.append(raw_obs)
        act_l.append(action[0].copy())
        rew_l.append(float(reward[0]))
        out_l.append(info0.get('outcome', 'unknown'))

        d = info0.get('landing_dist_to_target', np.nan)
        dist_l.append(float(d) if d == d else np.nan)

        lp_l.append(_safe_landing_pos(info0))

    obs_arr  = np.stack(obs_l).astype(np.float32)
    act_arr  = np.stack(act_l).astype(np.float32)
    rew_arr  = np.array(rew_l, dtype=np.float32)
    out_arr  = np.array(out_l, dtype='U40')
    dist_arr = np.array(dist_l, dtype=np.float32)
    lp_arr   = np.stack(lp_l).astype(np.float32)     # (N, 2)

    counter = Counter(out_l)
    print("\n===== Outcome distribution =====")
    for k, v in counter.most_common():
        print(f"  {k:40s}: {v:4d} ({v/len(out_l)*100:.1f}%)")
    n_ok = counter.get('hit_and_land_opponent', 0)
    print(f"\nSuccess rate: {n_ok/len(out_l)*100:.1f}%")

    mask = out_arr == 'hit_and_land_opponent'
    if mask.any():
        print(f"Mean landing dist (success): {dist_arr[mask].mean():.3f} m")
        lp_ok = lp_arr[mask]
        print(f"Landing x range: [{lp_ok[:,0].min():+.2f}, {lp_ok[:,0].max():+.2f}]")
        print(f"Landing y range: [{lp_ok[:,1].min():+.2f}, {lp_ok[:,1].max():+.2f}]")

    np.savez(
        output_path,                              # ← 用 resolved 后的绝对路径
        obs=obs_arr, action=act_arr,
        reward=rew_arr, outcome=out_arr,
        landing_dist=dist_arr,
        landing_pos=lp_arr,                       # ← 新增字段
    )
    print(f"\n[OK] saved {len(obs_arr)} transitions → {output_path}")
    vec_env.close()


if __name__ == '__main__':
    main()
