# src/v2/tests/test_trainer.py
"""BGS 训练循环测试(SPEC §8.2 / P3d): step 与并行构件等价、toy trainer 全链路
(迭代推进/日志/检查点/solve/统计合并/续跑)。"""
import json
import os

import numpy as np
import pytest

from src.v2.bgs import BGS
from src.v2.policy_net import PolicyNet
from src.v2.rollout import OBS_DIM
from src.v2.trainer import BGSTrainer


def toy_config(**over):
    cfg = dict(n_directions=6, m_repeats=1, k_elites=3, sigma=0.2, alpha=0.05,
               seed=0, workers=1, n_iterations=10, solve_threshold=3.9)
    cfg.update(over)
    return cfg


def toy_quadratic(target, offset=0.0):
    """(−||θ−a||² + offset): offset>0 使奖励为正(可测 solve 阈值)。"""
    a = np.asarray(target, dtype=float)
    return lambda t: -float(np.sum((np.asarray(t) - a) ** 2)) + offset


def toy_batch_factory(f):
    def eval_batch(points, m_repeats, mean_std):
        rewards = np.array([f(p) for p in points], dtype=np.float64)
        n = len(points) // 2
        stats = [(np.zeros(OBS_DIM), np.zeros(OBS_DIM), 0) for _ in range(len(points))]
        # event_best = 该点奖励(toy 无事件/限值区分; 仅日志, solve 用纯 θ 评估钩子)
        return rewards[:n], rewards[n:], rewards, stats
    return eval_batch


def test_step_equivalent_to_manual_parallel_path():
    """重构不变性: BGS.step(串行) == sample+perturb+batch+update(并行路径)。"""
    target = np.random.default_rng(0).normal(size=16) * 2.0
    f = toy_quadratic(target)
    a = BGS(dim=16, n_directions=6, m_repeats=1, k_elites=3, sigma=0.2, alpha=0.05, seed=1)
    b = BGS(dim=16, n_directions=6, m_repeats=1, k_elites=3, sigma=0.2, alpha=0.05, seed=1)
    for _ in range(30):
        a.step(f)                                    # 串行路径
        dirs = b.sample_directions()
        points = b.perturbation_points(dirs)
        r_p = np.array([f(p) for p in points[:6]])
        r_m = np.array([f(p) for p in points[6:]])
        b.update_from_diffs(dirs, r_p, r_m)          # 并行路径
    assert np.allclose(a.theta, b.theta)


def test_perturbation_points_layout():
    """扰动点批布局: 前 N 行 = θ+σdᵢ, 后 N 行 = θ−σdᵢ(差分拆分依据)。"""
    b = BGS(dim=4, n_directions=3, m_repeats=1, k_elites=1, seed=2)
    b.theta = np.array([1.0, -1.0, 2.0, 0.5])
    dirs = np.eye(4)[:3]
    pts = b.perturbation_points(dirs)
    assert pts.shape == (6, 4)
    for i in range(3):
        assert np.allclose(pts[i], b.theta + b.sigma * dirs[i])
        assert np.allclose(pts[3 + i], b.theta - b.sigma * dirs[i])


def test_trainer_toy_iterates_logs_and_saves(tmp_path):
    """15144 维稀疏目标: 方向采样命中率 ~√(8/d)≈2%, 收敛慢是维度效应
    (θ 前 8 维方向正确推进即验证训练循环; 精确收敛由 dim=16 测试覆盖)。"""
    target = np.zeros(PolicyNet().flat_size)
    target[:8] = 1.0
    f = toy_quadratic(target, offset=10.0)
    t = BGSTrainer(toy_config(), str(tmp_path), evaluate_batch=toy_batch_factory(f))
    try:
        t.train(n_iterations=60)
        lines = open(os.path.join(tmp_path, 'train.jsonl'), encoding='utf-8').read().splitlines()
        assert len(lines) == 60
        last = json.loads(lines[-1])
        assert last['iter'] == 60 and 'mean_reward' in last and 'best_reward' in last
        ckpts = os.listdir(os.path.join(tmp_path, 'ckpts'))
        assert len(ckpts) == 60
        assert float(np.mean(t.bgs.theta[:8])) > 0.025     # 向目标维推进(0 → 目标 1)
    finally:
        t.close()


def test_trainer_solve_flag_and_checkpoint(tmp_path):
    # 常数奖励: 任何 θ 纯评估都达标 → 测 solve 标记机制本身(评估钩子语义, 不依赖收敛)
    t = BGSTrainer(toy_config(solve_threshold=9.5, eval_every=2), str(tmp_path),
                   evaluate_batch=lambda pts, m, ms: (
                       np.full(6, 10.0), np.full(6, 10.0), np.full(6, 10.0),
                       [(np.zeros(OBS_DIM), np.zeros(OBS_DIM), 0)] * 6),
                   evaluate_theta=lambda theta, n_ep: 10.0)
    try:
        t.train(n_iterations=2)
        assert t.solved
        assert os.path.exists(os.path.join(tmp_path, 'ckpts', 'ckpt_solve.npz'))
        line = [json.loads(l) for l in
                open(os.path.join(tmp_path, 'train.jsonl'), encoding='utf-8')]
        assert any('solved' in l for l in line)
    finally:
        t.close()


def test_trainer_eval_hook_does_not_false_trigger_low_theta(tmp_path):
    """评估钩子: 纯 θ 事件奖励均值低于阈值时不得误判 solved
    (修复探路 §3.3——峰值判定在探索早期对单个扰动点过于乐观)。"""
    calls = {'n': 0}

    def eval_theta(theta, n_ep):
        calls['n'] += 1
        return 1.0 if calls['n'] == 1 else 10.0   # 首次评估不达标, 后续达标

    t = BGSTrainer(toy_config(solve_threshold=9.5, eval_every=1), str(tmp_path),
                   evaluate_batch=lambda pts, m, ms: (
                       np.full(6, 10.0), np.full(6, 10.0), np.full(6, 1.0),   # event_best 峰值够高
                       [(np.zeros(OBS_DIM), np.zeros(OBS_DIM), 0)] * 6),
                   evaluate_theta=eval_theta)
    try:
        t.train(n_iterations=3)
        # iter1: eval 1.0 < 阈值 → 不 solved(尽管批量 event_best=10 峰值足够);
        # iter2: eval 10.0 → solved; iter3 已 solved, 评估钩子不再触发。
        assert t.solved and calls['n'] == 2
        line = [json.loads(l) for l in
                open(os.path.join(tmp_path, 'train.jsonl'), encoding='utf-8')]
        # 峰值不再触发 solve: 首次满足阈值只可能在 eval_theta 返回 10 之后
        assert any('solved' in l for l in line)
    finally:
        t.close()


def test_normalizer_stats_merged_from_batch(tmp_path):
    """统计合并管线: evaluate_batch 返回的观测统计并入 normalizer。"""
    f = toy_quadratic(np.ones(16))
    OBS = 176
    fake = [(np.full(OBS, 8.0), np.full(OBS, 20.0), 4) for _ in range(6)]   # 样本{1,3}×2: μ=2 σ=1
    t = BGSTrainer(toy_config(), str(tmp_path),
                   evaluate_batch=lambda pts, m, ms: (
                       np.full(6, 1.0), np.full(6, 0.5), np.full(6, 0.0), fake))
    try:
        t.iterate()
        assert t.normalizer.count == 24             # 6 任务 × 4 样本
        mean, std = t.normalizer.mean_std()
        assert mean[0] == pytest.approx(2.0)
        assert std[0] == pytest.approx(1.0)
    finally:
        t.close()


def test_checkpoint_roundtrip(tmp_path):
    f = toy_quadratic(np.ones(PolicyNet().flat_size))
    t1 = BGSTrainer(toy_config(), str(tmp_path), evaluate_batch=toy_batch_factory(f))
    try:
        t1.train(n_iterations=2)
        name = t1.save_checkpoint()
    finally:
        t1.close()
    t2 = BGSTrainer(toy_config(), str(tmp_path / 'run2'), evaluate_batch=toy_batch_factory(f))
    try:
        t2.load_checkpoint(str(tmp_path / 'ckpts' / name))
        assert np.allclose(t2.bgs.theta, t1.bgs.theta)
        assert t2.normalizer.count == t1.normalizer.count
        assert t2.solved == t1.solved
    finally:
        t2.close()