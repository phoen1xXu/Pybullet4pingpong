"""Conditional DDPM for single-step bandit: obs (10D) → action (9D)."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -emb)
        emb = t.float()[:, None] * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class DenoiserMLP(nn.Module):
    def __init__(self, action_dim=9, obs_dim=10, hidden_dim=256,
                 time_emb_dim=64, num_layers=4):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 2), nn.SiLU(),
            nn.Linear(time_emb_dim * 2, time_emb_dim),
        )
        in_dim = action_dim + obs_dim + time_emb_dim
        layers = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        layers += [nn.Linear(hidden_dim, action_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, noisy_action, obs, t):
        t_emb = self.time_mlp(t)
        return self.net(torch.cat([noisy_action, obs, t_emb], dim=-1))


class DDPMScheduler:
    def __init__(self, num_timesteps=100, beta_start=1e-4, beta_end=0.02, device='cpu'):
        self.T = num_timesteps
        self.device = device
        betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, dim=0)
        ac_prev = torch.cat([torch.ones(1, device=device), ac[:-1]])
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = ac
        self.sqrt_ac = torch.sqrt(ac)
        self.sqrt_one_minus_ac = torch.sqrt(1.0 - ac)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        self.posterior_var = betas * (1.0 - ac_prev) / (1.0 - ac)

    def q_sample(self, x0, t, noise):
        return self.sqrt_ac[t][:, None] * x0 + self.sqrt_one_minus_ac[t][:, None] * noise

    @torch.no_grad()
    def p_sample_loop(self, model, obs, action_dim=9):
        B = obs.shape[0]
        x = torch.randn(B, action_dim, device=self.device)
        for i in reversed(range(self.T)):
            t = torch.full((B,), i, device=self.device, dtype=torch.long)
            noise_pred = model(x, obs, t)
            mean = self.sqrt_recip_alphas[i] * (
                x - self.betas[i] / self.sqrt_one_minus_ac[i] * noise_pred
            )
            if i > 0:
                x = mean + torch.sqrt(self.posterior_var[i]) * torch.randn_like(x)
            else:
                x = mean
        return x


class ActionNormalizer:
    def __init__(self, low, high):
        self.low = np.asarray(low, dtype=np.float32)
        self.high = np.asarray(high, dtype=np.float32)

    def normalize(self, a):
        return 2.0 * (a - self.low) / (self.high - self.low) - 1.0

    def denormalize(self, a):
        return (a + 1.0) / 2.0 * (self.high - self.low) + self.low


class ObsNormalizer:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32)
        std = np.asarray(std, dtype=np.float32)
        self.std = np.where(std < 1e-6, 1.0, std)

    def normalize(self, x):
        return (x - self.mean) / self.std

    @classmethod
    def fit(cls, arr):
        return cls(mean=arr.mean(axis=0), std=arr.std(axis=0))
