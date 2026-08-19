# tools/probe_cold_start.py — P3e 探路: 量化 cold-start 信号 + 机器预算标定
"""用法: python tools/probe_cold_start.py [--iters 30] [--n-directions 10] [--workers 8]

输出三份事实:
1. 随机策略事件率: 100 集随机 θ → PADDLE_ARM/hit>0 比例(零梯度信号的直接证据);
2. BGS 探路训练: 每迭代 best/mean/diff_std + wall time(信号是否抬升 + 集速);
3. 结论建议(是否需要信号增强)。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.v2.bgs import BGS, RunningNormalizer            # noqa: E402
from src.v2.policy_net import PolicyNet                 # noqa: E402
from src.v2.rollout import OBS_DIM, RolloutWorker       # noqa: E402
from src.v2.trainer import PoolBatchEvaluator, _init_worker  # noqa: E402


def measure_random_policy_hit_rate(env_kwargs, n_episodes=100, theta_scale=0.5, seed=0):
    """随机 θ 的 PADDLE_ARM/hit 事件率(每集 1 次 hintay 上限)。"""
    w = RolloutWorker(seed=seed, **env_kwargs)
    rng = np.random.default_rng(seed)
    theta = rng.normal(scale=theta_scale, size=PolicyNet().flat_size)
    hits = lands = 0
    rewards = []
    try:
        for _ in range(n_episodes):
            rew, _, infos = w.evaluate(theta, n_episodes=1)
            rewards.append(rew[0])
            info = infos[0]
            if info['episode_reward'] > 2.0 + 1e-6:
                hits += 1
            if info.get('outcome') == 'DONE_P1_WINPOINT':
                lands += 1
    finally:
        w.close()
    return dict(n=n_episodes, hits=hits, winpoints=lands, mean=float(np.mean(rewards)),
                std=float(np.std(rewards)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=30)
    ap.add_argument('--n-directions', type=int, default=10)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--sigma', type=float, default=0.05)
    ap.add_argument('--alpha', type=float, default=0.01)
    ap.add_argument('--hit-scan', type=int, default=60, help='事件率扫描集数')
    args = ap.parse_args()

    env_kwargs = {}
    n_workers = args.workers or os.cpu_count() or 1
    print(f'== P3e 探路 ==  workers={n_workers} dim={PolicyNet().flat_size}')

    # ---- 阶段 1: 随机策略事件率 ----
    t0 = time.time()
    probe = measure_random_policy_hit_rate(env_kwargs, n_episodes=args.hit_scan)
    print(f'[随机策略] {args.hit_scan} 集: hit_rate={probe["hits"]/probe["n"]:.1%}  '
          f'winpoints={probe["winpoints"]}  reward mean={probe["mean"]:.2f}±{probe["std"]:.2f}  '
          f'({time.time()-t0:.0f}s)')

    # ---- 阶段 2: BGS 探路训练 ----
    import multiprocessing as mp
    pool = mp.Pool(n_workers, initializer=_init_worker, initargs=(0, env_kwargs))
    bgs = BGS(dim=PolicyNet().flat_size, n_directions=args.n_directions,
              m_repeats=1, k_elites=max(1, args.n_directions // 3),
              sigma=args.sigma, alpha=args.alpha, seed=0)
    normalizer = RunningNormalizer(dim=OBS_DIM)
    ev = PoolBatchEvaluator(pool)
    t0 = time.time()
    rows = []
    for it in range(1, args.iters + 1):
        dirs = bgs.sample_directions()
        points = bgs.perturbation_points(dirs)
        rp, rm, _, stats = ev.evaluate_batch(points, bgs.m_repeats, normalizer.mean_std())
        for s in stats:
            normalizer.merge(*s)
        info = bgs.update_from_diffs(dirs, rp, rm)
        rows.append(dict(iter=it,
                         best=info['best_reward'],
                         mean=float(np.mean(np.concatenate([rp, rm]))),
                         diff_std=info['diff_std'],
                         nonzero=int(np.count_nonzero((rp - rm) > 1e-9)),
                         theta_norm=info['theta_norm']))
        if it <= 5 or it % 5 == 0:
            r = rows[-1]
            print(f'  it={r["iter"]:>2} best={r["best"]:.2f} mean={r["mean"]:.2f} '
                  f'diff_std={r["diff_std"]:.2e} 非零差分={r["nonzero"]}/{args.n_directions} '
                  f'theta={r["theta_norm"]:.3f}')
    wall = time.time() - t0
    pool.close()
    pool.join()

    # ---- 阶段 3: 结论 ----
    best_curve = [r['best'] for r in rows]
    n_units = 2 * args.n_directions                 # ± 各一批(每批 1 集)
    iters_per_hour = 3600 / (wall / args.iters)
    print(f'== 标定 ==  迭代耗时 {wall/args.iters:.1f}s/迭代({n_units} 集/迭代, '
          f'≈{n_units/(wall/args.iters):.1f} 集/s, 理论 {iters_per_hour:.0f} 迭代/h)')
    print(f'best_reward 曲线: 初始 {best_curve[0]:.2f} → 末 {best_curve[-1]:.2f} '
          f'(峰值 {max(best_curve):.2f})')
    signal = any(r['nonzero'] > 0 for r in rows)
    improved = best_curve[-1] > best_curve[0] + 0.1 or max(best_curve) > best_curve[0]
    verdict = ('信号增强不必要, 可全配跑训练口径' if (signal and improved)
               else '需要信号增强: ' +
               ('方向差分非零但未抬升改善(建议: 只结算 2.0 常数太强, 事件奖励需稀释结算/加稠密信号)'
                if signal else '方向差分全零=纯常数结算掩蔽(建议: 延迟期不计限值结算 / 加拍接近惩罚 / 课程发球)'))
    print(f'== 结论 ==  {verdict}')


if __name__ == '__main__':
    main()