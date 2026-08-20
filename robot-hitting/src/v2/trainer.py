# src/v2/trainer.py
"""BGS 训练循环(SPEC §8.2 / P3d): 并行 rollout + 统计合并 + 检查点/日志/solve。

并行架构(Windows spawn 兼容):
- multiprocessing.Pool, initializer 在每个 worker 进程内构造常驻
  RolloutWorker(独立 pybullet DIRECT + 独立种子, §8.2);
- 每迭代: BGS 现采正交方向 → 组 (2N, d) 扰动点批 → pool.map 逐点评估(m 集/点,
  任务返回值 = (奖励均值, 该任务观测统计)) → 主进程合并归一化统计(§8.1.6)
  → update_from_diffs(差分精英 + σ_R 归一更新, 公式 2);
- 求值器可注入(evaluate_batch): 测试/toy/串行路径通吃, 池仅默认。
"""
import json
import os
import time

import numpy as np

from src.v2.bgs import BGS, RunningNormalizer
from src.v2.policy_np import PolicyNp
from src.v2.rollout import OBS_DIM, RolloutWorker

_WORKER = None                       # 每个 worker 进程的常驻实例
_WORKER_ENV_KWARGS = {}


def _init_worker(seed, env_kwargs):
    global _WORKER, _WORKER_ENV_KWARGS
    _WORKER_ENV_KWARGS = env_kwargs
    # 每 worker 单 BLAS 线程: 物理步是串行小矩阵, 多线程只超订抢核(bench 标定 16+ worker 反而变慢)
    try:
        import os
        os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
        os.environ.setdefault('OMP_NUM_THREADS', '1')
    except Exception:
        pass
    _WORKER = RolloutWorker(seed=seed, **_WORKER_ENV_KWARGS)


def _eval_task(task):
    """task = (point, n_episodes, mean, std); 返回 (平均奖励, 事件奖励峰值, 观测统计)。

    事件奖励峰值 = m 集里 hit+land 事件奖励的最大值(评估口径 §1), 仅作日志:
    solve 判定改用纯 θ 评估钩子(见 BGSTrainer.train)——峰值对探索早期过于乐观。
    """
    point, n_ep, mean, std = task
    rew, event_rew, _ = _WORKER.evaluate(point, n_episodes=n_ep, apply_stat=(mean, std))
    return float(rew.mean()), float(event_rew.max()), _WORKER.drain_obs_stat()


def _theta_eval_task(task):
    """纯 θ 评估(不扰动): 返回 n 集事件奖励均值(评估口径 §1, solve 判定量)。"""
    theta, n_ep, mean, std = task
    _, event_rew, _ = _WORKER.evaluate(np.asarray(theta, dtype=np.float32),
                                       n_episodes=n_ep, apply_stat=(mean, std))
    return float(event_rew.mean())


class PoolBatchEvaluator:
    """BGS 扰动点批并行评估器: 每点 m 集。"""

    def __init__(self, pool):
        self._pool = pool

    def evaluate_batch(self, points, m_repeats, mean_std):
        """points (2N, d) → r_plus, r_minus, event_best, stats。

        r_plus/r_minus: 差分更新用(全组件平均奖励); event_best (2N,):
        每扰动点的事件奖励峰值(仅日志; solve 用纯 θ 评估钩子), 行序 [pos..., neg...]。
        """
        mean, std = mean_std
        tasks = [(p.astype(np.float32), m_repeats, mean, std) for p in points]
        results = self._pool.map(_eval_task, tasks)
        n = points.shape[0] // 2
        r_plus = np.array([r for r, _, _ in results[:n]], dtype=np.float64)
        r_minus = np.array([r for r, _, _ in results[n:]], dtype=np.float64)
        event_best = np.array([e for _, e, _ in results], dtype=np.float64)
        stats = [s for _, _, s in results]
        return r_plus, r_minus, event_best, stats


class BGSTrainer:
    def __init__(self, config, run_dir, seed=None, workers=None, evaluate_batch=None,
                 evaluate_theta=None, pool_factory=None):
        self.cfg = dict(config)
        seed = self.cfg.get('seed', 0) if seed is None else seed
        dim = PolicyNp().flat_size
        self.bgs = BGS(dim=dim,
                       n_directions=self.cfg['n_directions'],
                       m_repeats=self.cfg['m_repeats'],
                       k_elites=self.cfg['k_elites'],
                       sigma=self.cfg['sigma'],
                       alpha=self.cfg['alpha'],
                       seed=seed)
        self.normalizer = RunningNormalizer(dim=OBS_DIM)
        self.run_dir = run_dir
        os.makedirs(os.path.join(run_dir, 'ckpts'), exist_ok=True)
        self._log_f = open(os.path.join(run_dir, 'train.jsonl'), 'w', encoding='utf-8')
        self.solved = False
        self.solve_threshold = self.cfg.get('solve_threshold', 3.9)
        self._iter = 0
        if evaluate_batch is not None:
            self._evaluate_batch = evaluate_batch
            self._evaluate_theta = evaluate_theta
            self._pool = None
        else:
            n_workers = workers or self.cfg.get('workers', 1)
            env_kwargs = dict(self.cfg.get('env', {}))
            # worker 进程强制 numpy 前向: 免每进程 import torch(~1GB) 内存爆炸
            # (bench_throughput 标定 24+ worker 崩溃 / 16 worker 页文件抖动), 见 policy_np.py
            env_kwargs.setdefault('net_backend', 'np')
            self._pool = (pool_factory or _default_pool)(n_workers, seed, env_kwargs)
            self._evaluate_batch = PoolBatchEvaluator(self._pool).evaluate_batch
            self._evaluate_theta = lambda theta, n_ep: self._pool.apply(
                _theta_eval_task, ((theta, n_ep, *self.normalizer.mean_std()),))
        # 评估钩子(纯 θ 评估solve: 与"50 集纯评估"验收口径同构, 见 §1/§8.2)
        self.eval_every = int(self.cfg.get('eval_every', 0))
        self.n_episodes_eval = int(self.cfg.get('n_episodes_eval', 50))

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
        self._log_f.close()

    # ---------- 迭代与训练 ----------
    def iterate(self):
        dirs = self.bgs.sample_directions()
        points = self.bgs.perturbation_points(dirs)
        r_plus, r_minus, event_best, stats = self._evaluate_batch(
            points, self.bgs.m_repeats, self.normalizer.mean_std())
        for s in stats:
            self.normalizer.merge(*s)
        info = self.bgs.update_from_diffs(dirs, r_plus, r_minus)
        info['event_best'] = float(event_best.max())
        self._iter += 1
        row = dict(iter=self._iter, mean_reward=float(np.mean(np.concatenate([r_plus, r_minus]))),
                   median_reward=float(np.median(np.concatenate([r_plus, r_minus]))),
                   best_reward=info['best_reward'], event_best=info['event_best'],
                   diff_std=info['diff_std'], theta_norm=info['theta_norm'])
        self._log_f.write(json.dumps(row) + '\n')
        self._log_f.flush()
        return row, info

    def train(self, n_iterations=None, callback=None):
        """连跑 n_iterations(默认取 config); callback(info, row) 每迭代后调用。

        solve 判定用"纯 θ 评估钩子"(每 eval_every 迭代, 不扰动跑 n_episodes_eval 集,
        事件奖励均值 ≥ 阈值即达标) —— 与"50 集纯评估 ≥97.5%×2.0"验收口径同构。
        批量扰动峰值 event_best 只作日志(探路 §3.3: 峰值在探索早期对单个扰动点过于乐观)。
        """
        n = n_iterations if n_iterations is not None else self.cfg.get('n_iterations', 10000)
        for i in range(1, n + 1):
            row, info = self.iterate()
            self.save_checkpoint()                       # 每迭代落盘(§8.2)
            if not self.solved and self.eval_every and i % self.eval_every == 0:
                eval_mean = self._evaluate_theta(self.bgs.theta, self.n_episodes_eval)
                row['eval_event_mean'] = eval_mean
                info['eval_event_mean'] = eval_mean
                if eval_mean >= self.solve_threshold:
                    self.solved = True
                    row['solved'] = True
                    self._log_f.write(json.dumps({'iter': row['iter'], 'solved': True,
                                                  'eval_event_mean': eval_mean}) + '\n')
                    self._log_f.flush()
                    self.save_checkpoint('solve')
            if callback is not None:
                callback(row, info)

    def save_checkpoint(self, tag=None):
        name = f"ckpt_{tag or f'{self._iter:05d}'}.npz"
        mean, std = self.normalizer.mean_std()
        np.savez(os.path.join(self.run_dir, 'ckpts', name), theta=self.bgs.theta,
                 mean=mean, std=std, normalizer_sum=self.normalizer._sum,
                 normalizer_sumsq=self.normalizer._sumsq,
                 normalizer_count=self.normalizer.count, solved=self.solved)
        return name

    def load_checkpoint(self, path):
        z = np.load(path)
        self.bgs.theta = z['theta'].astype(self.bgs.dtype)
        self.normalizer._sum = z['normalizer_sum']
        self.normalizer._sumsq = z['normalizer_sumsq']
        self.normalizer.count = int(z['normalizer_count'])
        self.solved = bool(z['solved'])


def _default_pool(n_workers, seed, env_kwargs):
    import multiprocessing as mp
    return mp.Pool(n_workers, initializer=_init_worker, initargs=(seed, env_kwargs))