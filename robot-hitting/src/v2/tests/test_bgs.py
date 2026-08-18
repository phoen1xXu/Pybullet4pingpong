# src/v2/tests/test_bgs.py
"""BGS 核心测试(SPEC §8.1 / §11): 超参表锁存、正交采样无退化、更新公式单步
锁存、2D 二次函数 toy 收敛(解析最优可达)、归一化统计。"""
import numpy as np
import pytest

from src.v2.bgs import BGS, RunningNormalizer, orthogonalize, sample_directions


def quadratic(a):
    """无噪声二次函数(负平方距离): 最优= a, 全局凸。差分估计为精确解析值。"""
    a = np.asarray(a, dtype=float)

    def f(theta):
        return -float(np.sum((np.asarray(theta) - a) ** 2))
    return f


def test_defaults_match_table_iv():
    b = BGS(dim=8)
    assert (b.n_directions, b.m_repeats, b.k_elites) == (200, 15, 60)
    assert b.sigma == pytest.approx(0.025)
    assert b.alpha == pytest.approx(0.00375)
    assert b.theta.shape == (8,) and not b.theta.any()


def test_orthogonalize_unit_orthogonal_and_deterministic():
    rng1, rng2 = np.random.default_rng(0), np.random.default_rng(0)
    d1 = orthogonalize(sample_directions(6, 8, rng1), rng1)
    d2 = orthogonalize(sample_directions(6, 8, rng2), rng2)
    assert np.allclose(d1, d2)
    assert np.allclose(np.linalg.norm(d1, axis=1), 1.0)
    assert np.allclose(d1 @ d1.T, np.eye(6), atol=1e-8)    # 单位正交(行数 ≤ 维数)
    assert np.linalg.matrix_rank(d1) == 6                   # 满秩


def test_orthogonalize_rejects_n_over_dim():
    """R^d 至多 d 个正交向量: 超定方向组显式报错(论文 N=200 << d≈27k 不触发)。"""
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        orthogonalize(sample_directions(12, 3, rng), rng)


def test_step_update_matches_formula_exactly():
    """注入方向单步锁存公式(2): θ 仅沿精英差分方向移动, 幅度 = α/σ_R · Σ diff·δ。"""
    b = BGS(dim=2, n_directions=2, m_repeats=1, k_elites=1, sigma=0.05, alpha=0.01)
    dirs = np.array([[1.0, 0.0], [0.0, 1.0]])
    f = quadratic([5.0, 0.0])                   # 最优沿 +x
    info = b.step(f, directions=dirs)
    # diff₁(沿 +x)= f(σ,0)-f(-σ,0) > 0; diff₂ = 0
    assert info['diffs'][0] > 0 and info['diffs'][1] == pytest.approx(0.0)
    assert list(info['elite']) == [0]
    expected = info['diffs'][0] * info['diff_std'] ** -1 \
        * b.alpha * dirs[0]
    assert np.allclose(b.theta, expected)       # 公式(2)精确成立
    assert b.theta[1] == pytest.approx(0.0)     # 无差分的正交方向不动


def test_toy_quadratic_converges_to_optimum():
    """2D 二次函数 toy(按论文 N/k 比例放大到 d=32): BGS 收敛到最优邻域。

    可达精度受**方向重采样采样噪声**限制(波动 ~ √k·单方向幅度, 与 α 同标度,
    实测 α=0.025 残差 0.07/初值 17 ≈ 0.4%), 收敛判据取该噪声带上的裕量。
    精英截断只沿差分正方向修正 → 方向必须每迭代重采样(算法语义, 非缺陷)。
    """
    target = np.random.default_rng(3).normal(size=32) * 3.0
    init_norm = float(np.linalg.norm(target))
    b = BGS(dim=32, n_directions=16, m_repeats=1, k_elites=8,
            sigma=0.2, alpha=0.025, seed=0)
    traj = []
    for _ in range(1500):
        b.step(quadratic(target), record=traj)
    err = float(np.linalg.norm(b.theta - target))
    assert err < 0.2 and err < init_norm * 0.05, f'未收敛: err={err:.3f}'
    assert traj[-1]['theta_norm'] == pytest.approx(np.linalg.norm(b.theta))
    # 确定性: 同 seed 重跑得到相同轨迹
    b2 = BGS(dim=32, n_directions=16, m_repeats=1, k_elites=8,
             sigma=0.2, alpha=0.025, seed=0)
    for _ in range(1500):
        b2.step(quadratic(target))
    assert np.allclose(b2.theta, b.theta)


def test_nonconvex_landscape_improves_and_stays_finite():
    """非凸曲面(二次凹陷 + 正弦波纹)冒烟: 迭代不崩、差分信号非零、奖励显著改善。"""
    a = np.random.default_rng(11).normal(size=12) * 2.0

    def f(theta):
        t = np.asarray(theta)
        return -float(np.sum((t - a) ** 2)) + 0.6 * np.sin(5 * t[0]) * np.sin(5 * t[1])

    b = BGS(dim=12, n_directions=6, m_repeats=1, k_elites=3,
            sigma=0.4, alpha=0.05, seed=4)
    span, best = 0.0, f(np.zeros(12))
    for _ in range(200):
        info = b.step(f)
        span += info['diff_std']
        assert np.all(np.isfinite(b.theta))
        best = max(best, f(b.theta))
    assert span > 0.0                                # 差分信号非零
    assert best >= f(np.zeros(12)) + 5.0             # 非凸面上显著改善(实测 +43)


def test_normalizer_tracks_and_normalizes():
    n = RunningNormalizer(dim=2)
    assert np.allclose(n.normalize([10.0, 3.0]), [10.0, 3.0])   # warm-up count<min: 恒等
    rng = np.random.default_rng(7)
    xs = rng.normal([2.0, -1.0], [0.5, 2.0], size=(2000, 2))
    for x in xs:
        n.update(x)
    mean, std = n.mean_std()
    assert np.allclose(mean, [2.0, -1.0], atol=0.15)      # se≈0.045, 3σ 容忍
    assert np.allclose(std, [0.5, 2.0], atol=0.15)
    z = n.normalize(xs)
    assert np.allclose(z.mean(axis=0), 0.0, atol=0.1)
    assert np.allclose(z.std(axis=0), 1.0, atol=0.1)


def test_normalizer_accumulates_over_batches():
    n = RunningNormalizer(dim=1)
    n.update(np.ones(5)[:, None])                  # 5 个样本一批
    n.update(np.array([[2.0]]))
    mean, _ = n.mean_std()
    assert mean[0] == pytest.approx(7.0 / 6.0)
    assert len(n.normalize([0.0])) == 1