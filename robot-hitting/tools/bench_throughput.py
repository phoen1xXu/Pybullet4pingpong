# tools/bench_throughput.py — BGS 吞吐标定: 不同 worker 数下的集速曲线
"""用法: python tools/bench_throughput.py [--workers "8,12,16,20,24,28,32"] [--n-dirs 20] [--m 2]

逐 worker 数建 Pool → PoolBatchEvaluator 评估 2×n_dirs 个零 θ 小扰动点(每点 m 集;
零 θ = 静止策略 = 每集足 80 步(2.0s 上限 @40Hz, 静止无事件必跑满), 工作量确定且与训练一致) → 墙钟集速 + 峰值 RSS。
输出一行/配置: workers | 集/s | 相对 8 worker 加速比 | RSS。
"""
import argparse
import os
import sys
import time

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.v2.policy_np import PolicyNp                        # noqa: E402
from src.v2.trainer import PoolBatchEvaluator, _init_worker  # noqa: E402


def bench(workers, n_dirs, m):
    import multiprocessing as mp
    pool = mp.Pool(workers, initializer=_init_worker, initargs=(0, {'net_backend': 'np'}))
    try:
        dim = PolicyNp().flat_size
        points = np.zeros((2 * n_dirs, dim), dtype=np.float32)
        rng = np.random.default_rng(0)              # 小扰动破同种子缓存, 保持静止主体
        points += rng.normal(0.0, 0.01, points.shape).astype(np.float32)
        mean_std = (np.zeros(176, dtype=np.float64), np.ones(176, dtype=np.float64))
        ev = PoolBatchEvaluator(pool)
        t0 = time.time()
        ev.evaluate_batch(points, m, mean_std)   # 4 元返回(rp, rm, event_best, stats), 这里只测速
        wall = time.time() - t0
        return 2 * n_dirs * m / wall, wall
    finally:
        pool.close()
        pool.join()


def peak_rss_mb():
    try:
        import psutil
    except ImportError:
        return None
    return sum(ch.memory_info().rss
               for ch in psutil.Process().children(recursive=True)) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', default='8,12,16,20,24,28,32')
    ap.add_argument('--n-dirs', type=int, default=20)
    ap.add_argument('--m', type=int, default=2)
    args = ap.parse_args()
    base = None
    for w in [int(x) for x in args.workers.split(',')]:
        eps, wall = bench(w, args.n_dirs, args.m)
        if base is None:
            base = eps
        rss = peak_rss_mb()
        rss_txt = f'  RSS={rss:.0f}MB' if rss else ''
        print(f'workers={w:>2}  集/s={eps:6.2f}  加速={eps/base:4.1f}x  '
              f'墙钟={wall:5.1f}s{rss_txt}', flush=True)


if __name__ == '__main__':
    main()
