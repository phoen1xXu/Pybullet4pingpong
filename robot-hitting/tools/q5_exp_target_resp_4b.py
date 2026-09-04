"""报告五补充核查: Stage 4B 目标通道响应判定(2026-09-04)。

与报告 §6.6(Stage 2a 目标通道响应)同口径的对照实验:
  - 固定来球分布, 回球目标分别固定为 训练值(0,1.0)/左短(-0.5,0.5)/右深(0.5,1.3),
    逐拍记录 (目标, 命令 9D, 落点, 结局);
  - 另加默认随机目标一组, 复现实验 B 的 目标-命令-落点 三环回归。
补足实验 B 原始数据未留档的可复现缺口。

用法: .venv311/Scripts/python.exe tools/q5_exp_target_resp_4b.py
      [--eps-fixed 25] [--eps-random 50] [--seed 20260904]
输出: data/q5/target_resp_4b.npz(逐拍原始记录) + 终端汇总表。
"""
import argparse
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'archives', 'arch_v1_single_arm'))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.config import TABLE_GEOMETRY
from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
from src.training.launch_config import LaunchConfig

OUT = os.path.join(ROOT, 'data', 'q5')
os.makedirs(OUT, exist_ok=True)
W, L = TABLE_GEOMETRY.width, TABLE_GEOMETRY.length
RUN_DIR = os.path.join(ROOT, 'archives', 'arch_v1_single_arm',
                       'runs', 'sac_stage4b_spread')

TARGETS = {'训练值': (0.0, 1.0), '左短': (-0.5, 0.5), '右深': (0.5, 1.3)}


def load():
    cfg = LaunchConfig(
        serve_x_range=(-0.48 * W, 0.48 * W),
        serve_y_range=(-0.45 * L, -0.20 * L),
        return_target_x_range=(-0.50, 0.50),
        return_target_y_range=(0.45, 1.05),
        r_landing_precision_decay=3.5, r_landing_precision_scale=35.0)
    base = HittingEnvV4SelfPlay(render_mode=None, verbose=False,
                                launch_config=cfg)
    venv = VecNormalize.load(os.path.join(RUN_DIR, 'vec_normalize.pkl'),
                             DummyVecEnv([lambda: base]))
    venv.training = False
    venv.norm_reward = False
    model = SAC.load(os.path.join(RUN_DIR, 'final_model.zip'), env=venv)
    return model, venv, base


def collect(model, venv, base, n_ep, target=None, tag=''):
    """跑 n_ep 回合, 逐拍记录 (target, action, outcome, land_xy)。"""
    recs = []
    for ep in range(n_ep):
        if target is not None:
            # VecNormalize.reset 不透传 options: 直接调底层 env 再手动归一化
            raw = venv.env_method('reset', options={'return_target_2d': target})[0][0]
            obs = venv.normalize_obs(np.asarray(raw, np.float32)[None])
        else:
            obs = venv.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = venv.step(action)
            done = bool(dones[0])
            info = infos[0]
            if 'outcome' in info:
                recs.append(dict(
                    target=np.asarray(info['return_target_2d'], float),
                    act=np.asarray(action[0], float),
                    outcome=info['outcome'],
                    land=(np.asarray(info['land_xy'], float)
                          if info.get('land_xy') is not None else None)))
        if (ep + 1) % 10 == 0:
            print(f'\r{tag} {ep + 1}/{n_ep} 拍={len(recs)}', end='', flush=True)
    print()
    return recs


def summarize_fixed(name, recs):
    n = len(recs)
    hit = sum(r['outcome'] == 'hit_and_land_opponent' for r in recs)
    lands = np.array([r['land'] for r in recs if r['land'] is not None])
    tgt = recs[0]['target']
    if len(lands):
        m = lands.mean(axis=0)
        print(f'{name}: n={n} 命中={hit}/{n}={hit / n:.1%} '
              f'落点均值=({m[0]:+.3f},{m[1]:+.3f}) 目标=({tgt[0]:+.1f},{tgt[1]:+.1f}) '
              f'dy={m[1] - tgt[1]:+.3f}')
    else:
        print(f'{name}: n={n} 命中={hit}/{n}={hit / n:.1%} 无落台记录')
    return dict(name=name, n=n, hit=hit,
                land_mean=lands.mean(axis=0).tolist() if len(lands) else None)


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else float('nan')


def summarize_random(recs):
    tg = np.array([r['target'] for r in recs])
    act = np.array([r['act'] for r in recs])
    hit_recs = [r for r in recs if r['land'] is not None]
    ld = np.array([r['land'] for r in hit_recs])
    tg_h = np.array([r['target'] for r in hit_recs])
    print(f'随机目标组: 拍={len(recs)} 落台={len(hit_recs)}')
    print(f'  目标X std={tg[:, 0].std():.2f} 目标Y std={tg[:, 1].std():.2f}')
    rows = [
        ('基准  目标X->落点X', corr(tg_h[:, 0], ld[:, 0])),
        ('基准  目标Y->落点Y', corr(tg_h[:, 1], ld[:, 1])),
        ('策略层 目标X->命令vx', corr(tg[:, 0], act[:, 6])),
        ('策略层 目标X->命令hitx', corr(tg[:, 0], act[:, 0])),
        ('策略层 目标Y->命令hity', corr(tg[:, 1], act[:, 1])),
        ('执行层 命令hitx->落点X', corr(
            np.array([r['act'][0] for r in hit_recs]), ld[:, 0])),
    ]
    for name, c in rows:
        print(f'  {name}: {c:+.2f}')
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps-fixed', type=int, default=25)
    ap.add_argument('--eps-random', type=int, default=50)
    ap.add_argument('--seed', type=int, default=20260904)
    args = ap.parse_args()

    np.random.seed(args.seed)
    model, venv, base = load()
    base.reset(seed=args.seed)

    all_fixed, summaries = {}, []
    for name, t in TARGETS.items():
        recs = collect(model, venv, base, args.eps_fixed, target=t, tag=name)
        all_fixed[name] = recs
        summaries.append(summarize_fixed(name, recs))

    recs_rand = collect(model, venv, base, args.eps_random, tag='随机')
    rows = summarize_random(recs_rand)

    def pack(recs):
        return np.array([(r['target'], r['act'], r['outcome'],
                          r['land'] if r['land'] is not None else np.full(2, np.nan))
                         for r in recs], object)

    np.savez(os.path.join(OUT, 'target_resp_4b.npz'),
             fixed_train=pack(all_fixed['训练值']),
             fixed_left=pack(all_fixed['左短']),
             fixed_right=pack(all_fixed['右深']),
             random=pack(recs_rand))
    print('saved', os.path.join(OUT, 'target_resp_4b.npz'))


if __name__ == '__main__':
    main()
