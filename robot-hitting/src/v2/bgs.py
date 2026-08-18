# src/v2/bgs.py
"""BGS 训练器核心(REF §7.1 数学定义, 忠实公式 1-2; 纯 numpy, 不依赖 env)。

算法与 ARS 的区别点(论文重点, 复现口径):
- **差分精英选择**: 按 (R⁺-R⁻) 大小选 top k, 而非 ARS 对正扰动独立排序;
- **正交扰动采样**: 每迭代的方向 δ_i 经修正 Gram-Schmidt 正交化 + 单位化
  (SPEC §8.1 决议; REF 未给实现细节, 正交化在 N≤d 时无损)。
- σ_R 归一化: 更新幅度除以**全部 N 方向差分奖励的标准差**(数值稳定, 防除零)。

更新(公式 2): θ ← θ + α/σ_R · Σ_{elites} (R⁺_i − R⁻_i) · δ_i
超参默认值 = Table IV(N/m/k/σ/α); 观测归一化归属训练器侧(§8.1.6), 见 RunningNormalizer。
"""
import numpy as np


class BGS:
    def __init__(self, dim, n_directions=200, m_repeats=15, k_elites=60,
                 sigma=0.025, alpha=0.00375, seed=0, dtype=np.float64):
        self.dim = int(dim)
        self.n_directions = int(n_directions)
        self.m_repeats = int(m_repeats)
        self.k_elites = int(k_elites)
        assert 0 < self.k_elites <= self.n_directions, 'k 须在 (0, N]'
        self.sigma = float(sigma)
        self.alpha = float(alpha)
        self.rng = np.random.default_rng(seed)
        self.dtype = dtype
        self.theta = np.zeros(self.dim, dtype=dtype)

    # ---------- 迭代 ----------
    def step(self, evaluate, directions=None, record=None):
        """执行一次迭代(串行路径, 同 P3a 语义)。

        evaluate(theta) -> float: 单点评估(含随机时调用方负责重复)。
        directions: 注入方向矩阵 (N, d)(测试用); None=按正交化流程现采样。
        record: 可选 list, 逐迭代追加 dict(日志/测试钩子)。
        返回 info dict(同 update_from_diffs)。
        """
        dirs = self.sample_directions() if directions is None else np.asarray(
            directions, dtype=self.dtype)
        assert dirs.shape == (self.n_directions, self.dim)
        r_plus = np.empty(self.n_directions, dtype=self.dtype)
        r_minus = np.empty(self.n_directions, dtype=self.dtype)
        for i in range(self.n_directions):
            d = dirs[i]
            r_plus[i] = self._mean_repeat(evaluate, self.theta + self.sigma * d)
            r_minus[i] = self._mean_repeat(evaluate, self.theta - self.sigma * d)
        return self.update_from_diffs(dirs, r_plus, r_minus, record=record)

    def sample_directions(self):
        """现采 N 个正交单位方向((N, d))——并行训练器用它一次组批全部扰动点。"""
        return orthogonalize(sample_directions(self.n_directions, self.dim, self.rng))

    def perturbation_points(self, dirs):
        """扰动点批 (2N, d): 行 = [θ+σd₁, θ−σd₁, θ+σd₂, ...](并行评估用)。"""
        d = np.asarray(dirs, dtype=self.dtype)
        pos = self.theta + self.sigma * d
        neg = self.theta - self.sigma * d
        return np.concatenate([pos, neg], axis=0)

    def update_from_diffs(self, dirs, r_plus, r_minus, record=None):
        """差分 → 精英 → 归一更新(公式 2)。并行训练器: 批量评估回填 r_plus/r_minus 后调用。"""
        dirs = np.asarray(dirs, dtype=self.dtype)
        r_plus = np.asarray(r_plus, dtype=self.dtype).ravel()
        r_minus = np.asarray(r_minus, dtype=self.dtype).ravel()
        assert dirs.shape == (self.n_directions, self.dim)
        assert r_plus.shape == r_minus.shape == (self.n_directions,)
        diffs = r_plus - r_minus
        elite_idx = np.argsort(diffs)[-self.k_elites:]      # 差分精英: 取最大 k 个
        std_r = float(np.std(diffs))
        if std_r < 1e-12:
            std_r = 1.0                                      # 全差分同值 → 无更新信号
        grad = np.sum(diffs[elite_idx, None] * dirs[elite_idx], axis=0)
        self.theta = self.theta + (self.alpha / std_r) * grad
        info = dict(theta_norm=float(np.linalg.norm(self.theta)), diff_std=std_r,
                    elite=elite_idx, r_plus=r_plus, r_minus=r_minus, diffs=diffs,
                    best_reward=float(np.max(np.concatenate([r_plus, r_minus]))))
        if record is not None:
            record.append({**info, 'elite': set(int(i) for i in elite_idx)})
        return info

    def _mean_repeat(self, evaluate, point):
        return float(np.mean([evaluate(point) for _ in range(self.m_repeats)]))


# ---------- 方向采样与正交化 ----------
def sample_directions(n, dim, rng):
    """n × dim 标准正态扰动(未归一)。"""
    return rng.normal(0.0, 1.0, size=(n, dim))


def orthogonalize(dirs, rng=None, eps=1e-9):
    """修正 Gram-Schmidt + 单位化(SPEC §8.1: 正交扰动采样)。

    每行与已输出行做投影消减, 输出单位正交矩阵。N 不得超过参数维 d
    (d 维空间至多有 d 个正交向量; 论文 N=200 << d≈27k, 该前提天然成立);
    数值退化(采样方向线性相关, 概率 ~0)时用 rng 重采样兜底。
    """
    n, dim = dirs.shape
    if n > dim:
        raise ValueError(f'正交方向数 N={n} 超过参数维 {dim}(R^dim 至多 dim 个正交向量)')
    out = np.zeros_like(dirs)
    for i in range(n):
        v = dirs[i].copy()
        for j in range(i):
            v -= np.dot(v, out[j]) * out[j]
        norm = float(np.linalg.norm(v))
        if norm < eps:
            if rng is None:
                out[i] = 0.0
                continue
            v = rng.normal(0.0, 1.0, size=dim)
            for j in range(i):
                v -= np.dot(v, out[j]) * out[j]
            norm = float(np.linalg.norm(v))
            assert norm >= eps, f'退化方向重采样仍失败 (i={i}, rank 已满)'
        out[i] = v / norm
    return out


# ---------- 观测归一化(训练器侧, §8.1.6) ----------
class RunningNormalizer:
    """在线均值/方差跟踪 + 归一化(与 V1 VecNormalize 同思路, 独立实现)。

    update(x):    新样本入统计(warm-up 前 count 未满时直接累计);
    normalize(x): (x - mean) / (std + eps), 返回副本。
    """

    def __init__(self, dim, eps=1e-6, min_count=1):
        self.dim = int(dim)
        self.eps = float(eps)
        self.min_count = min_count
        self._sum = np.zeros(self.dim)
        self._sumsq = np.zeros(self.dim)
        self.count = 0

    def update(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        assert x.shape[1] == self.dim
        self._sum += x.sum(axis=0)
        self._sumsq += np.square(x).sum(axis=0)
        self.count += x.shape[0]

    def mean_std(self):
        n = max(self.count, 1)
        mean = self._sum / n
        var = np.maximum(self._sumsq / n - mean * mean, 0.0)
        if self.count < self.min_count:
            mean = np.zeros(self.dim)
            var = np.ones(self.dim)
        return mean, np.sqrt(var)

    def merge(self, sum_, sumsq, count):
        """并入一批统计(trainer 并行路径: worker 端逐集累加后主进程合并)。"""
        self._sum = self._sum + np.asarray(sum_, dtype=float)
        self._sumsq = self._sumsq + np.asarray(sumsq, dtype=float)
        self.count += int(count)

    def normalize(self, x):
        if self.count < self.min_count:
            return np.asarray(x, dtype=float).copy()      # warm-up: 恒等
        mean, std = self.mean_std()
        return (np.asarray(x, dtype=float) - mean) / (std + self.eps)