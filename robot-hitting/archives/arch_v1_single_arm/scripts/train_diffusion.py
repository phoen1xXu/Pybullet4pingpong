"""训练 conditional DDPM 模仿 SAC expert。"""
import os
import sys
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)



HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import trange

from src.hitting_env_v3 import HittingEnvV3
from src.diffusion.policy import (
    DenoiserMLP, DDPMScheduler, ActionNormalizer, ObsNormalizer,
)

def _resolve(p):
    """把相对路径 anchor 到项目根"""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)

CONFIG = {
    'data_path': 'data/expert_demos_relabeled.npz',
    'output_dir': 'runs/diffusion_v2_relabeled',
    'filter_success_only': True,
    'num_epochs': 300,
    'batch_size': 256,
    'lr': 2e-4,
    'weight_decay': 1e-6,
    'num_diffusion_steps': 100,
    'hidden_dim': 256,
    'num_layers': 4,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'save_every': 100,
}


class ExpertDataset(Dataset):
    def __init__(self, obs, action):
        self.obs = torch.from_numpy(obs).float()
        self.action = torch.from_numpy(action).float()

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, i):
        return self.obs[i], self.action[i]


def main():
    cfg = CONFIG
    cfg['output_dir'] = _resolve(cfg['output_dir'])   # 锚定到项目根，与 cwd 无关
    os.makedirs(cfg['output_dir'], exist_ok=True)
    device = cfg['device']

    data = np.load(_resolve(cfg['data_path']), allow_pickle=True)

    obs, action, outcome = data['obs'], data['action'], data['outcome']
    print(f"[train] loaded {len(obs)} transitions")

    if cfg['filter_success_only']:
        mask = outcome == 'hit_and_land_opponent'
        obs, action = obs[mask], action[mask]
        print(f"[train] filter → {len(obs)} success transitions")

    if len(obs) < cfg['batch_size']:
        raise RuntimeError(f"Too few samples ({len(obs)}) < batch_size ({cfg['batch_size']}). "
                           f"Collect more or disable filter_success_only.")

    env = HittingEnvV3(render_mode=None, verbose=False)
    action_norm = ActionNormalizer(env.action_space.low, env.action_space.high)
    env.close()

    obs_norm = ObsNormalizer.fit(obs)
    dataset = ExpertDataset(obs_norm.normalize(obs), action_norm.normalize(action))
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True, drop_last=True)

    model = DenoiserMLP(action_dim=action.shape[1], obs_dim=obs.shape[1],
                       hidden_dim=cfg['hidden_dim'], num_layers=cfg['num_layers']).to(device)
    scheduler = DDPMScheduler(num_timesteps=cfg['num_diffusion_steps'], device=device)
    optimizer = AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    print(f"[train] params={sum(p.numel() for p in model.parameters()):,} device={device}")

    def save_ckpt(path):
        torch.save({
            'model_state': model.state_dict(),
            'obs_mean': obs_norm.mean, 'obs_std': obs_norm.std,
            'action_low': action_norm.low, 'action_high': action_norm.high,
            'config': cfg,
        }, path)

    pbar = trange(cfg['num_epochs'], desc='train')
    for epoch in pbar:
        losses = []
        for obs_b, act_b in loader:
            obs_b, act_b = obs_b.to(device), act_b.to(device)
            B = act_b.shape[0]
            t = torch.randint(0, scheduler.T, (B,), device=device)
            noise = torch.randn_like(act_b)
            noisy = scheduler.q_sample(act_b, t, noise)
            noise_pred = model(noisy, obs_b, t)
            loss = torch.nn.functional.mse_loss(noise_pred, noise)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        pbar.set_postfix({'loss': f'{np.mean(losses):.4f}'})
        if (epoch + 1) % cfg['save_every'] == 0:
            save_ckpt(os.path.join(cfg['output_dir'], f'diffusion_ep{epoch+1}.pt'))

    save_ckpt(os.path.join(cfg['output_dir'], 'diffusion_final.pt'))
    print(f"[train] done → {cfg['output_dir']}/diffusion_final.pt")


if __name__ == '__main__':
    main()
