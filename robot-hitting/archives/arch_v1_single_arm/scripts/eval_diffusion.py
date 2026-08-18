"""评估 diffusion policy 的 goal-conditioned 击球成功率。"""
import os
import sys
from collections import Counter
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
from tqdm import trange
from src.hitting_env_v3 import HittingEnvV3
from src.diffusion.policy import DenoiserMLP, DDPMScheduler, ActionNormalizer, ObsNormalizer


CONFIG = {
    'ckpt_path': 'runs/diffusion_v2_relabeled/diffusion_ep300.pt',
    'n_episodes': 200,
    'render': False,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'seed': 0,
    # 目标采样范围：从训练数据里取，或先大致估
    'target_x_range': (-0.15, 0.15),
    'target_y_range': ( 0.6, 1.15),
    'success_threshold': 0.30,   # 落点距 target < 30cm 算命中
}


def sample_target(rng, cfg):
    tx = rng.uniform(*cfg['target_x_range'])
    ty = rng.uniform(*cfg['target_y_range'])
    return np.array([tx, ty], dtype=np.float32)


def main():
    cfg = CONFIG
    device = cfg['device']
    ckpt = torch.load(os.path.join(root_dir, cfg['ckpt_path']), map_location=device, weights_only=False)
    tcfg = ckpt['config']

    env = HittingEnvV3(render_mode='human' if cfg['render'] else None, verbose=False)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    model = DenoiserMLP(action_dim=act_dim, obs_dim=obs_dim,
                       hidden_dim=tcfg['hidden_dim'], num_layers=tcfg['num_layers']).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    scheduler = DDPMScheduler(num_timesteps=tcfg['num_diffusion_steps'], device=device)
    obs_norm = ObsNormalizer(ckpt['obs_mean'], ckpt['obs_std'])
    act_norm = ActionNormalizer(ckpt['action_low'], ckpt['action_high'])

    rng = np.random.default_rng(cfg['seed'])
    outcomes, landing_errs, rewards, hits = [], [], [], []
    targets, landings = [], []

    for ep in trange(cfg['n_episodes'], desc='eval'):
        obs, _ = env.reset(seed=cfg['seed'] + ep)

        # === 关键：随机采 target，注入到 obs 里 ===
        target_xy = sample_target(rng, cfg)
        obs_input = obs.copy()
        obs_input[7] = target_xy[0]
        obs_input[8] = target_xy[1]
        # obs_input[9] 保持 env 给的值（桌高 0.76）

        obs_t = torch.from_numpy(obs_norm.normalize(obs_input)).float().unsqueeze(0).to(device)
        with torch.no_grad():
            a_norm = scheduler.p_sample_loop(model, obs_t, action_dim=act_dim)
        a_norm = np.clip(a_norm.cpu().numpy()[0], -1.0, 1.0)
        action = act_norm.denormalize(a_norm).astype(np.float32)

        _, reward, _, _, info = env.step(action)
        outcome = info.get('outcome', 'unknown')
        outcomes.append(outcome)
        rewards.append(float(reward))

        # 拿实际落点，相对采样 target 算距离
        lp = info.get('landing_pos', None)
        if lp is not None:
            lp = np.asarray(lp).reshape(-1)[:2]
            err = float(np.linalg.norm(lp - target_xy))
            landing_errs.append(err)
            hits.append(err < cfg['success_threshold'])
            targets.append(target_xy)
            landings.append(lp)
        else:
            landing_errs.append(np.nan)
            hits.append(False)
    # episode 结束后
        if outcome != 'hit_and_land_opponent':
            err_str = f"  err={landing_errs[-1]:.3f}m" if landing_errs[-1] == landing_errs[-1] else ""
            print(f"[MISS ep={ep:3d}] target=({target_xy[0]:+.3f}, {target_xy[1]:.3f})  "
                  f"outcome={outcome}{err_str}")
    # === Miss 分区统计 ===
        miss_targets = [t for t, o in zip(targets, outcomes) if o != 'hit_and_land_opponent']
        if miss_targets:
            mt = np.array(miss_targets)
            print(f"\n===== Miss 分区 (共 {len(mt)} 次) =====")
            print(f"  y >= 1.05 (远端):  {(mt[:,1] >= 1.05).sum()}")
            print(f"  y <= 0.70 (近端):  {(mt[:,1] <= 0.70).sum()}")
            print(f"  |x| >= 0.12 (边角): {(np.abs(mt[:,0]) >= 0.12).sum()}")
            print(f"  中间区域:          "
                  f"{((mt[:,1] > 0.70) & (mt[:,1] < 1.05) & (np.abs(mt[:,0]) < 0.12)).sum()}")

    env.close()

    counter = Counter(outcomes)
    print("\n===== Diffusion Policy Evaluation (goal-conditioned) =====")
    for k, v in counter.most_common():
        print(f"  {k:40s}: {v:4d} ({v/len(outcomes)*100:.1f}%)")

    n_land = counter.get('hit_and_land_opponent', 0)
    print(f"\nLand-on-opponent-table rate: {n_land/len(outcomes)*100:.1f}%")

    valid = np.array([e for e in landing_errs if e == e])
    if len(valid):
        print(f"Landing error to *sampled* target: "
              f"mean={valid.mean():.3f}m  median={np.median(valid):.3f}m  "
              f"min={valid.min():.3f}m  max={valid.max():.3f}m")
    hit_rate = np.mean(hits) * 100
    print(f"Hit rate (err < {cfg['success_threshold']}m): {hit_rate:.1f}%")
    print(f"Mean reward: {np.mean(rewards):.2f}")


if __name__ == '__main__':
    main()
