"""评估 diffusion policy 的 goal-conditioned 击球成功率（带可视化）。"""
import os
import sys
from collections import Counter

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import trange
from src.hitting_env_v3 import HittingEnvV3
from src.diffusion.policy import DenoiserMLP, DDPMScheduler, ActionNormalizer, ObsNormalizer


CONFIG = {
    'ckpt_path': 'runs/diffusion_v2_relabeled/diffusion_ep300.pt',
    'n_episodes': 200,
    'render': False,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'seed': 0,
    'target_x_range': (-0.15, 0.15),
    'target_y_range': (0.60, 1.15),
    'success_threshold': 0.30,
    'output_dir': 'runs/diffusion_v2_relabeled',
}


def sample_target(rng, cfg):
    tx = rng.uniform(*cfg['target_x_range'])
    ty = rng.uniform(*cfg['target_y_range'])
    return np.array([tx, ty], dtype=np.float32)


def plot_results(targets, landings, outcomes, errors, cfg):
    os.makedirs(cfg['output_dir'], exist_ok=True)
    targets = np.array(targets)
    landings_arr = np.array([l if l is not None else [np.nan, np.nan] for l in landings])

    # ---------- 图1：target vs landing 散点 + 误差分布 ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for t, l, o in zip(targets, landings_arr, outcomes):
        if np.any(np.isnan(l)):
            continue
        color = 'green' if o == 'hit_and_land_opponent' else 'red'
        alpha = 0.35 if o == 'hit_and_land_opponent' else 0.55
        ax1.plot([t[0], l[0]], [t[1], l[1]], color=color, alpha=alpha, lw=0.7)

    ax1.scatter(targets[:, 0], targets[:, 1], c='blue', s=35, marker='x',
                label='Target', zorder=5, linewidths=1.5)
    valid = ~np.isnan(landings_arr).any(axis=1)
    ax1.scatter(landings_arr[valid, 0], landings_arr[valid, 1],
                c='orange', s=22, alpha=0.7, label='Landing', zorder=4, edgecolors='k', linewidths=0.3)
    ax1.set_xlabel('X (m)', fontsize=11)
    ax1.set_ylabel('Y (m)', fontsize=11)
    ax1.set_title('Goal-Conditioned Hitting: Target vs Landing', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal', adjustable='box')

    err_vec = landings_arr - targets
    err_vec = err_vec[~np.isnan(err_vec).any(axis=1)]

    ax2.scatter(err_vec[:, 0], err_vec[:, 1], c='purple', s=35, alpha=0.45, edgecolors='k', linewidths=0.3)
    ax2.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    ax2.axvline(0, color='gray', linestyle='--', linewidth=0.8)
    circle = plt.Circle((0, 0), cfg['success_threshold'], color='green', fill=False,
                        linestyle='--', linewidth=2,
                        label=f"Success threshold ({cfg['success_threshold']} m)")
    ax2.add_patch(circle)
    ax2.set_xlabel('Error X (m)', fontsize=11)
    ax2.set_ylabel('Error Y (m)', fontsize=11)
    ax2.set_title('Landing Error Distribution', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    p1 = os.path.join(cfg['output_dir'], 'eval_scatter.png')
    plt.savefig(p1, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[saved] {p1}")

    # ---------- 图2：误差直方图 ----------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))

    ax1.hist(err_vec[:, 0], bins=30, color='steelblue', alpha=0.8, edgecolor='black')
    ax1.axvline(0, color='red', linestyle='--', linewidth=2)
    ax1.axvline(err_vec[:, 0].mean(), color='darkblue', linestyle='-', linewidth=1.5,
                label=f'mean={err_vec[:,0].mean():+.3f}')
    ax1.set_xlabel('X error (m)'); ax1.set_ylabel('count')
    ax1.set_title('X Error'); ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.hist(err_vec[:, 1], bins=30, color='coral', alpha=0.8, edgecolor='black')
    ax2.axvline(0, color='red', linestyle='--', linewidth=2)
    ax2.axvline(err_vec[:, 1].mean(), color='darkred', linestyle='-', linewidth=1.5,
                label=f'mean={err_vec[:,1].mean():+.3f}')
    ax2.set_xlabel('Y error (m)'); ax2.set_ylabel('count')
    ax2.set_title('Y Error'); ax2.legend(); ax2.grid(True, alpha=0.3)

    dist = np.linalg.norm(err_vec, axis=1)
    ax3.hist(dist, bins=30, color='seagreen', alpha=0.8, edgecolor='black')
    ax3.axvline(cfg['success_threshold'], color='red', linestyle='--', linewidth=2,
                label=f"threshold={cfg['success_threshold']}")
    ax3.axvline(np.median(dist), color='black', linestyle='-', linewidth=1.5,
                label=f'median={np.median(dist):.3f}')
    ax3.set_xlabel('Distance error (m)'); ax3.set_ylabel('count')
    ax3.set_title('Landing Distance Error'); ax3.legend(); ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    p2 = os.path.join(cfg['output_dir'], 'eval_error_hist.png')
    plt.savefig(p2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[saved] {p2}")

    # ---------- 图3：outcome 饼图 ----------
    fig, ax = plt.subplots(figsize=(7, 6))
    counter = Counter(outcomes)
    labels = list(counter.keys())
    sizes = list(counter.values())
    colors_map = {'hit_and_land_opponent': '#4CAF50', 'missed': '#F44336',
                  'hit_but_out': '#FF9800', 'unknown': '#9E9E9E'}
    colors = [colors_map.get(k, '#9E9E9E') for k in labels]
    ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
           startangle=90, textprops={'fontsize': 11})
    ax.set_title(f'Outcome Distribution (N={sum(sizes)})', fontsize=12, fontweight='bold')
    plt.tight_layout()
    p3 = os.path.join(cfg['output_dir'], 'eval_outcome_pie.png')
    plt.savefig(p3, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[saved] {p3}")


def main():
    cfg = CONFIG
    device = cfg['device']
    ckpt = torch.load(os.path.join(root_dir, cfg['ckpt_path']), map_location=device, weights_only=False)
    tcfg = ckpt['config']

    env = HittingEnvV3(render_mode='human' if cfg['render'] else None, verbose=False)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    model = DenoiserMLP(action_dim=act_dim, obs_dim=obs_dim,
                        hidden_dim=tcfg['hidden_dim'],
                        num_layers=tcfg['num_layers']).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    scheduler = DDPMScheduler(num_timesteps=tcfg['num_diffusion_steps'], device=device)
    obs_norm = ObsNormalizer(ckpt['obs_mean'], ckpt['obs_std'])
    act_norm = ActionNormalizer(ckpt['action_low'], ckpt['action_high'])

    rng = np.random.default_rng(cfg['seed'])
    outcomes, rewards, errors = [], [], []
    targets, landings = [], []

    for ep in trange(cfg['n_episodes'], desc='eval'):
        obs, _ = env.reset(seed=cfg['seed'] + ep)

        target_xy = sample_target(rng, cfg)
        obs_input = obs.copy()
        obs_input[7] = target_xy[0]
        obs_input[8] = target_xy[1]

        obs_t = torch.from_numpy(obs_norm.normalize(obs_input)).float().unsqueeze(0).to(device)
        with torch.no_grad():
            a_norm = scheduler.p_sample_loop(model, obs_t, action_dim=act_dim)
        a_norm = np.clip(a_norm.cpu().numpy()[0], -1.0, 1.0)
        action = act_norm.denormalize(a_norm).astype(np.float32)

        _, reward, _, _, info = env.step(action)
        outcome = info.get('outcome', 'unknown')
        outcomes.append(outcome)
        rewards.append(float(reward))
        targets.append(target_xy)

        lp = info.get('landing_pos', None)
        if lp is not None:
            lp = np.asarray(lp).reshape(-1)[:2]
            landings.append(lp)
            errors.append(float(np.linalg.norm(lp - target_xy)))
        else:
            landings.append(None)
            errors.append(np.nan)

    env.close()

    # ---------- 汇总打印 ----------
    print("\n===== Diffusion Policy Evaluation =====")
    counter = Counter(outcomes)
    total = len(outcomes)
    for k, v in counter.most_common():
        print(f"  {k:40s}: {v:4d} ({v/total*100:.1f}%)")

    land_rate = counter.get('hit_and_land_opponent', 0) / total
    print(f"\nLand-on-opponent rate: {land_rate*100:.1f}%")

    valid_errs = np.array([e for e in errors if not np.isnan(e)])
    if len(valid_errs) > 0:
        print(f"Landing error: mean={valid_errs.mean():.3f}m  "
              f"median={np.median(valid_errs):.3f}m  "
              f"min={valid_errs.min():.3f}m  max={valid_errs.max():.3f}m")
        hit = (valid_errs < cfg['success_threshold']).mean()
        print(f"Hit rate (err < {cfg['success_threshold']}m): {hit*100:.1f}%")
    print(f"Mean reward: {np.mean(rewards):.2f}")

    # 系统偏差分析
    tt = np.array(targets)
    ll = np.array([l if l is not None else [np.nan, np.nan] for l in landings])
    err_vec = ll - tt
    err_vec = err_vec[~np.isnan(err_vec).any(axis=1)]
    print(f"\nMean error vector: dx={err_vec[:,0].mean():+.4f}m  dy={err_vec[:,1].mean():+.4f}m")
    print(f"Std error vector:  dx={err_vec[:,0].std():.4f}m   dy={err_vec[:,1].std():.4f}m")

    # ---------- 出图 ----------
    plot_results(targets, landings, outcomes, errors, cfg)

    # ---------- 保存原始数据 ----------
    npz_path = os.path.join(cfg['output_dir'], 'eval_data.npz')
    np.savez(npz_path,
             targets=tt,
             landings=ll,
             outcomes=np.array(outcomes),
             rewards=np.array(rewards),
             errors=np.array(errors))
    print(f"[saved] {npz_path}")


if __name__ == '__main__':
    main()
