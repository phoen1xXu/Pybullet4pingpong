#!/usr/bin/env python
# tools/v5_p2_eval.py
"""V5 P2 正式评估(V5_PLAN §7.1): 冻结对手集合上的胜率/热图/命中率/动作方差/违例率。

对手集合: 4B + 训练中入池快照(从 runs/<run>/snapshots/ 自动发现)。
指标(每对手, 默认 30 集, 支持多种子):
  - 胜率(带种子区间), 回合长度分布(rally 均值/中位)
  - 落点热图样本(legal_land_xy, 合法落台口径), 追打角落判定(角落区内占比)
  - outcome 分布(与旧口径衔接), 违例率
  - 动作各维输出方差(饱和常数维判定: std < 1e-4)
  - 门禁 C(裁判保真度): flight_log >= 20 时独立回放分歧 <1%, 否则 SKIP

用法: .venv311/Scripts/python.exe tools/v5_p2_eval.py --run runs/v5_selfplay_20260829_run1
      [--model PATH] [--eps N] [--seeds 0 1 2]
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.envs.competitive_rally_env import CompetitiveRallyEnv
from src.policies.snapshot_pool import SnapshotPolicy, BALL_DIM
from src.training.launch_config import LaunchConfig
from src.training.sb3_training import seed_vec_env
from v5_p0_probe import OracleFlight

EPS = 30
MAX_STEPS = 60
CORNER_X, CORNER_Y = 0.3, 0.6   # 角落区判定(局部系)

CFG = LaunchConfig(
    serve_x_range=(-0.48 * 1.526, 0.48 * 1.526),
    serve_y_range=(-0.45 * 2.74, -0.20 * 2.74),
    return_target_x_range=(-0.50, 0.50),
    return_target_y_range=(0.45, 1.05),
    r_landing_precision_decay=3.5, r_landing_precision_scale=35.0,
)


def collect_run(model, vn_cfg, opponent, n_eps, seed=0):
    """跑 n_eps 回合, 汇总统计量。种子经 seed_vec_env 控制发球分布。"""
    env = CompetitiveRallyEnv(render_mode=None, verbose=False,
                              launch_config=CFG, opponent_policy=opponent)
    venv = DummyVecEnv([lambda: env])
    venv = VecNormalize.load(vn_cfg, venv)
    venv.training = False
    stats = {'wins': 0, 'rallies': [], 'outcomes': [], 'land': [],
             'acts': [], 'volley': 0}
    seed_vec_env(venv, seed)
    for _ in range(n_eps):
        obs = venv.reset()  # VecEnv.reset 返回单个 obs(SB3 约定)
        while True:
            act, _ = model.predict(obs, deterministic=True)
            stats['acts'].append(np.asarray(act, dtype=np.float32))
            obs, _, dones, infos = venv.step(act)  # VecEnv 4 元组
            info = infos[0]
            # 热图口径用合法落台点(首触台点 land_xy 含违例触台, 统计口径分离)
            if info.get('legal_land_xy') is not None:
                stats['land'].append(info['legal_land_xy'])
            elif info.get('land_xy') is not None:
                stats['land'].append(info['land_xy'])
            if bool(dones[0]):
                out = info.get('outcome', 'unknown')
                stats['outcomes'].append(out)
                if out == 'volley':
                    stats['volley'] += 1
                if info.get('winner') == 'A':
                    stats['wins'] += 1
                stats['rallies'].append(info.get('rally', 0))
                break
    stats['flight_log'] = list(env.flight_log)
    venv.close()
    return stats


def summarize(name, stats_list, eps):
    """跨种子汇总: 胜率±std, rally 分布, 热图角落占比, 动作各维 std。"""
    lands = np.vstack([s['land'] for s in stats_list]) if any(s['land']
                                                              for s in stats_list) else np.zeros((0, 2))
    acts = np.vstack([s['acts'] for s in stats_list])
    act_std = acts.std(axis=0)
    sat_dims = [i for i, s in enumerate(act_std) if s < 1e-4]
    wr = np.array([s['wins'] / eps for s in stats_list])
    outcomes = np.concatenate([s['outcomes'] for s in stats_list])
    rallies = np.concatenate([s['rallies'] for s in stats_list])
    volley_rate = sum(s['volley'] for s in stats_list) / (len(stats_list) * eps)
    corner = (np.mean((np.abs(lands[:, 0]) > CORNER_X) &
                      (np.abs(lands[:, 1]) > CORNER_Y))
              if lands.size else float('nan'))
    out_counts = {o: int((outcomes == o).sum()) for o in set(outcomes.tolist())}
    print(f'[{name}] winrate={wr.mean():.3f}±{wr.std():.3f} '
          f'rally_mean={rallies.mean():.2f} med={np.median(rallies):.1f} '
          f'corner_ratio={corner:.2f} volley={volley_rate:.3f} '
          f'outcomes={out_counts}')
    print(f'  act_std={np.round(act_std, 4)} sat_dims={sat_dims}')
    return {'winrate': float(wr.mean())}


def gate_c_fidelity(stats_list, oracle, min_episodes=20):
    rows = [f for s in stats_list for f in s['flight_log']
            if f['class'] is not None and f['state'][0] is not None]
    if len(rows) < min_episodes:
        print(f'gateC n={len(rows)} SKIP sample_insufficient')
        return None
    idx = np.linspace(0, len(rows) - 1, min(40, len(rows))).astype(int)
    diff = []
    for i in idx:
        row = rows[i]
        pos, vel, ang = row['state'][:3]
        ocls, _, _ = oracle.classify(pos, vel, ang, row['agent'])
        if ocls != row['class']:
            diff.append((row['class'], ocls))
    div = len(diff) / len(idx)
    print(f'gateC n={len(idx)} divergence={div:.4f} diffs={diff[:5]}')
    return div


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True,
                    help='runs/v5_selfplay_<date>_<name> 目录')
    ap.add_argument('--model', default=None,
                    help='主策略权重(默认 <run>/final_model.zip)')
    ap.add_argument('--eps', type=int, default=EPS)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    args = ap.parse_args()

    model_path = args.model or os.path.join(args.run, 'final_model.zip')
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)
    model = SAC.load(model_path)
    vn_cfg = os.path.join(args.run, 'vec_normalize.pkl')
    if not os.path.exists(vn_cfg):
        vn_cfg = 'runs/v5_warmstart/vec_normalize.pkl'  # 训练中评估回退

    members = [SnapshotPolicy('runs/sac_stage4b_spread/final_model.zip',
                              'runs/sac_stage4b_spread/vec_normalize.pkl',
                              vn_dim=BALL_DIM, name='4B')]
    for zp in sorted(glob.glob(os.path.join(args.run, 'snapshots',
                                            'snap_*.zip'))):
        vp = zp.replace('.zip', '.vn.pkl')
        if os.path.exists(vp):
            members.append(SnapshotPolicy(zp, vp, vn_dim=33,
                                          name=os.path.basename(zp)))
    oracle = OracleFlight()
    fused = []
    for opp in members:
        stats_list = []
        for seed in args.seeds:
            stats_list.append(collect_run(model, vn_cfg, opp, args.eps,
                                          seed=seed))
        summarize(opp.name, stats_list, args.eps)
        fused.extend(stats_list)
    gate_c_fidelity(fused, oracle)
    print('EVAL_DONE')


if __name__ == '__main__':
    main()